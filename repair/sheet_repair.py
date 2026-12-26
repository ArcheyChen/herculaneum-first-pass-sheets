#!/usr/bin/env python3
"""Find and repair the places where a traced papyrus surface leaves its sheet.

  init   MESH SITE --ct URL --prediction URL [--rows A B] [--cols C D] [--step 9]
  map    SITE OUT.png                  where the surface leaves the predicted sheets
  cut    SITE OUT.png "x0,y0,x1,y1" .. cross-sections of the CT along lines on the sheet
  move   SITE NEW POINTS.txt           move the surface by offsets given at points
  agree  SITE NEW A.txt B.txt          move it only where two inspectors gave the same correction
  snap   SITE NEW [--reach 6]          settle on the nearest predicted sheet, as one smooth surface
  carry  SITE NEW --y Y --x X0 X1 --length L [--up]
                                       carry the sheet on from one good row through a steep turn, by the CT alone

MESH is a tifxyz folder (x.tif, y.tif, z.tif, meta.json) in voxels of the CT. A SITE is a folder with a piece of it on a
finer grid (mesh/, also tifxyz) and site.json. Positions on the sheet are given in canvas pixels, 1 pixel = 1 voxel: x along
the columns, y along the rows of the mesh. Offsets are in voxels along the normal of the surface, + is up in the pictures.
CT and prediction are zarr arrays (format 2), on disk or at a http address; what is read from the net is kept in --cache.
No ink is read anywhere in this program.
"""

import argparse
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numcodecs
import numpy as np
import tifffile
from scipy import ndimage as ndi
from scipy.interpolate import griddata

MARK, SHEET, EDGE = (0, 220, 255), (0, 200, 0), (90, 90, 90)
HALF = 36  # voxels shown on both sides of the surface


class Volume:
    """A zarr array read block by block. A block the server does not have is empty space; one that cannot be read is an error."""

    def __init__(self, where, cache):
        self.where, self.net = where.rstrip("/"), where.startswith("http")
        self.cache = Path(cache) / "_".join(self.where.split("/")[-3:]) if self.net else Path(self.where)
        self.lock, self.kept = threading.Lock(), {}
        head = self._file(".zarray")
        if head is None:
            raise SystemExit(f"no zarr array (format 2) at {self.where}: the address must end with the level, as in .../NAME.zarr/0")
        head = json.loads(head)
        self.shape, self.chunks, self.dtype = head["shape"], np.array(head["chunks"]), np.dtype(head["dtype"])
        self.sep, self.fill = head.get("dimension_separator", "."), head["fill_value"] or 0
        self.codec = numcodecs.get_codec(head["compressor"]) if head["compressor"] else None

    def _file(self, name):
        path, none = self.cache / name, self.cache / (name + ".none")
        if path.exists():
            return path.read_bytes()
        if not self.net or none.exists():
            return None
        for t in range(6):
            try:
                with urllib.request.urlopen(f"{self.where}/{name}", timeout=30) as f:
                    data = f.read()
                break
            except urllib.error.HTTPError as e:
                if e.code in (403, 404):
                    none.parent.mkdir(parents=True, exist_ok=True)
                    none.touch()
                    return None
                error = e
            except OSError as e:
                error = e
            time.sleep(1 + 2 * t)
        else:
            raise OSError(f"{self.where}/{name}: {error}")
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.part")
        part.write_bytes(data)
        part.replace(path)
        return data

    def block(self, k):
        with self.lock:
            if k in self.kept:
                return self.kept[k]
        data = self._file(self.sep.join(map(str, k))) if min(k) >= 0 else None
        if data is None:
            b = None
        else:
            b = np.frombuffer(self.codec.decode(data) if self.codec else data, self.dtype).reshape(self.chunks)
        with self.lock:
            if len(self.kept) > 1500:
                self.kept.clear()
            self.kept[k] = b
        return b

    def at(self, points):
        """Values at points (.., 3) = x, y, z, linear between voxels. Reads the blocks it needs in parallel."""
        q = points.reshape(-1, 3)[:, ::-1]
        low = np.floor(q).astype(int)
        part = (q - low).astype("f4")
        corners = [low + c for c in np.ndindex(2, 2, 2)]
        code = lambda k: (k[:, 0] << 40) + (k[:, 1] << 20) + k[:, 2]
        keys = [c // self.chunks for c in corners]
        names = np.unique(np.concatenate([np.unique(code(np.maximum(k, 0))) for k in keys]))
        all_ = [(int(n >> 40), int(n >> 20 & 0xFFFFF), int(n & 0xFFFFF)) for n in names]
        with ThreadPoolExecutor(24) as pool:
            blocks = list(pool.map(self.block, all_))
        out = np.zeros(len(q), "f4")
        for c, k, o in zip(corners, keys, np.ndindex(2, 2, 2), strict=True):
            w = np.prod([part[:, i] if o[i] else 1 - part[:, i] for i in range(3)], 0)
            i = np.searchsorted(names, code(np.maximum(k, 0)))
            r, order = c - k * self.chunks, np.argsort(i, kind="stable")
            edges = np.searchsorted(i[order], np.arange(len(names) + 1))
            for n, b in enumerate(blocks):
                s = order[edges[n] : edges[n + 1]]
                if len(s):
                    out[s] += w[s] * (self.fill if b is None else b[tuple(r[s].T)])
        return out.reshape(points.shape[:-1])


class Site:
    def __init__(self, folder, cache="cache"):
        self.folder, self.facts = Path(folder), json.loads((Path(folder) / "site.json").read_text())
        self.points = load(self.folder / "mesh")
        self.step, self.there, self.cache = self.facts["step"], self.points[..., 2] > 0, cache
        self.smooth = spread(self.points, self.there, 1.2)
        self.normal = normals(self.smooth)

    ct = property(lambda self: Volume(self.facts["ct"], self.cache))
    prediction = property(lambda self: Volume(self.facts["prediction"], self.cache))

    def moved(self, new, by, note):
        points = self.points + by[..., None] * self.normal
        points[~self.there] = -1
        save(new, points, dict(self.facts, history=[*self.facts["history"], note]))
        print(f"{new}: moved over 3 voxels: {(abs(by) > 3)[self.there].mean():.1%} of the surface, farthest {abs(by[self.there]).max():.1f}")
        for name, p in (("before", self.points), ("after", points)):
            print(f"  on a predicted sheet {name}: {(self.prediction.at(p[self.there][::7]) > 0).mean():.1%}")


def load(folder):
    return np.stack([tifffile.imread(Path(folder) / f"{c}.tif") for c in "xyz"], -1).astype("f8")


def save(folder, points, facts):
    mesh = Path(folder) / "mesh"
    mesh.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate("xyz"):
        tifffile.imwrite(mesh / f"{c}.tif", points[..., i].astype("f4"))
    there, name = points[..., 2] > 0, Path(folder).name
    box = [points[there].min(0).tolist(), points[there].max(0).tolist()]
    (mesh / "meta.json").write_text(json.dumps(dict(type="seg", format="tifxyz", uuid=name, name=name, scale=[1 / facts["step"]] * 2, bbox=box)))
    (Path(folder) / "site.json").write_text(json.dumps(facts, indent=1))


def spread(points, there, width):
    w = np.maximum(ndi.gaussian_filter(there.astype("f8"), width), 1e-6)
    return np.stack([ndi.gaussian_filter(np.where(there, points[..., c], 0), width) / w for c in range(3)], -1)


def normals(points):
    n = np.cross(np.gradient(points, axis=1), np.gradient(points, axis=0))
    return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)


def filled(points, there):
    near = ndi.distance_transform_edt(~there, return_distances=False, return_indices=True)
    return points[tuple(near)]


def init(a):
    points, facts = load(a.mesh), json.loads((Path(a.mesh) / "meta.json").read_text())
    r, c = slice(*(a.rows or (0, None))), slice(*(a.cols or (0, None)))
    points, old = points[r, c], round(1 / facts["scale"][0], 3)
    there = np.isfinite(points).all(-1) & (points > 0).all(-1)
    finer = [np.arange(0, (n - 1) * old + 0.01, a.step) / old for n in there.shape]
    grid = np.meshgrid(*finer, indexing="ij")
    on = ndi.map_coordinates(there.astype("f4"), grid, order=1) > 0.99
    whole = filled(points, there)
    out = np.stack([ndi.map_coordinates(whole[..., i], grid, order=1) for i in range(3)], -1)
    out[~on] = -1
    save(a.site, out, dict(ct=a.ct, prediction=a.prediction, step=a.step, mesh=str(a.mesh), rows=a.rows, cols=a.cols, history=[]))
    print(f"{a.site}: canvas x 0..{int(out.shape[1] * a.step)}, y 0..{int(out.shape[0] * a.step)}, {on.mean():.0%} of it is surface")


def map_(a):
    """Red: the way between two neighbouring points leaves the predicted sheets, so the surface changes sheet there."""
    s = Site(a.site, a.cache)
    prediction, bad = s.prediction, np.zeros(s.there.shape, bool)
    along = np.linspace(0, 1, 9)[:, None]
    for axis in (0, 1):
        p, q = (np.take(s.points, range(i, s.points.shape[axis] - 1 + i), axis) for i in (0, 1))
        both = np.take(s.there, range(s.there.shape[axis] - 1), axis) & np.take(s.there, range(1, s.there.shape[axis]), axis)
        way = p[both][:, None] + along * (q - p)[both][:, None]
        near = np.max([prediction.at(way + d * np.array(e)) for e in np.eye(3) for d in (-1, 1)], 0) > 0
        m = np.zeros(both.shape, bool)
        m[both] = ~near.all(1)
        bad[tuple(slice(0, n) for n in m.shape)] |= m
    picture = np.full((*bad.shape, 3), 255, "u1")
    picture[~s.there], picture[bad] = 190, (0, 0, 255)
    k = max(1, round(s.step * 0.4))
    picture = cv2.resize(picture, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
    for v in range(0, int(max(bad.shape) * s.step), 200):
        x = int(v / s.step * k)
        cv2.putText(picture, str(v), (x, 11), 0, 0.36, (160, 80, 0), 1)
        cv2.putText(picture, str(v), (0, x + 11), 0, 0.36, (160, 80, 0), 1)
    cv2.imwrite(a.out, picture)
    print(f"{a.out}: the surface leaves the predicted sheets at {bad[s.there].mean():.1%} of its points")


def cut(a):
    s = Site(a.site, a.cache)
    ct, prediction, strips = s.ct, s.prediction, []
    depth, whole = np.arange(HALF, -HALF - 0.1, -0.5), np.where(s.there[..., None], s.points, s.smooth)
    for line in a.lines:
        x0, y0, x1, y1 = map(float, line.split(","))
        n = int(np.hypot(x1 - x0, y1 - y0) / 2)
        x, y = np.linspace(x0, x1, n), np.linspace(y0, y1, n)
        at = [y / s.step, x / s.step]
        on = ndi.map_coordinates(s.there.astype("f4"), at, order=1) > 0.99
        p, d = (np.stack([ndi.map_coordinates(f[..., i], at, order=1, mode="nearest") for i in range(3)], -1) for f in (whole, s.normal))
        way = p + depth[:, None, None] * d
        both = []
        for v in (ct, prediction):
            g = np.zeros(way.shape[:2], "f4")
            g[:, on] = v.at(way[:, on])
            both.append(g)
        low, high = np.percentile(both[0][:, on], (1, 99.7)) if on.any() else (0, 1)
        grey = lambda g, l, h: cv2.cvtColor(
            cv2.resize(((g - l) / (h - l + 1e-6) * 255).clip(0, 255).astype("u1"), (n, 2 * len(depth))), cv2.COLOR_GRAY2BGR
        )
        plain = grey(both[0], low, high)
        shown = [plain.copy(), plain, grey(both[1], 0, max(both[1].max(), 1))]
        for i, g in enumerate(shown):
            if i != 1:
                cv2.line(g, (0, len(depth)), (n, len(depth)), SHEET, 1)
            for d in (-30, -20, -10, 10, 20, 30):
                h = int(len(depth) - 4 * d)
                cv2.putText(g, f"{d:+d}", (0, h + 4), 0, 0.33, MARK, 1)
                cv2.line(g, (26, h), (34, h), MARK, 1)
            for k in range(0, n, 50):
                cv2.line(g, (k, 0), (k, 6), MARK, 1)
        top, between = np.zeros((34, n, 3), "u1"), np.full((3, n, 3), EDGE[0], "u1")
        for k in range(0, n, 100):
            cv2.putText(top, str(int(x[k] if abs(x1 - x0) >= abs(y1 - y0) else y[k])), (k, 14), 0, 0.4, MARK, 1)
        cv2.putText(top, line, (4, 29), 0, 0.38, (120, 255, 120), 1)
        strips.append(np.vstack([top, shown[0], between, shown[1], between, shown[2], np.full((8, n, 3), 60, "u1")]))
    wide = max(p.shape[1] for p in strips)
    cv2.imwrite(a.out, np.vstack([cv2.copyMakeBorder(p, 0, 0, 0, wide - p.shape[1], cv2.BORDER_CONSTANT) for p in strips]))


def offsets(site, file):
    """The offsets of a list of points (x y offset), linear between them, on the grid of the site."""
    t = np.loadtxt(file, ndmin=2)
    grid = tuple(np.mgrid[0 : site.there.shape[0], 0 : site.there.shape[1]] * site.step)
    inside = griddata(t[:, [1, 0]], t[:, 2], grid, "linear")
    return np.where(np.isnan(inside), griddata(t[:, [1, 0]], t[:, 2], grid, "nearest"), inside)


def move(a):
    s = Site(a.site, a.cache)
    s.moved(a.new, ndi.gaussian_filter(offsets(s, a.points), 0.7), f"move {Path(a.points).name}")


def agree(a):
    s = Site(a.site, a.cache)
    one, two = offsets(s, a.first), offsets(s, a.second)
    both = (abs(one) >= 3) & (abs(two) >= 3)
    same = both & (abs(one - two) < a.tolerance) & s.there
    for name, m in (("first", abs(one) >= 3), ("second", abs(two) >= 3), ("both", both), ("both, the same way", same)):
        print(f"corrected by {name}: {(m & s.there).sum() / s.there.sum():.1%} of the surface")
    same = ndi.binary_closing(same, iterations=2) | same
    s.moved(a.new, ndi.gaussian_filter(np.where(same, (one + two) / 2, 0), 1.3), f"agree {Path(a.first).name} {Path(a.second).name}")


def depths(s, volume, frame, normal, half, finer=3):
    """The volume around the surface: one column of samples along the normal for every point of a finer grid."""
    h, w = s.there.shape
    grid = np.meshgrid(np.arange((h - 1) * finer + 1) / finer, np.arange((w - 1) * finer + 1) / finer, indexing="ij")
    p, n = (np.stack([ndi.map_coordinates(f[..., i], grid, order=1) for i in range(3)], -1) for f in (frame, normal))
    o, out = np.arange(-half, half + 1), []
    for r in range(0, len(p), 32):
        out.append(volume.at(p[r : r + 32, :, None] + o[:, None] * n[r : r + 32, :, None]))
    return np.concatenate(out)


def solve(cost, slope, bend):
    """One surface through the cheapest depths; neighbours differ by at most `slope` voxels, every voxel of step costs `bend`."""
    import maxflow

    h, w, d = cost.shape
    never, step = 10**8, np.diff(cost, axis=-1)
    g = maxflow.GraphInt(h * w * d, 9 * h * w * d)
    node = g.add_grid_nodes((h, w, d))
    source, sink = np.zeros(cost.shape, "i8"), np.zeros(cost.shape, "i8")
    source[..., 1:], sink[..., 1:] = np.where(step < 0, -step, 0), np.where(step > 0, step, 0)
    source[..., 0] = never
    g.add_grid_tedges(node, source, sink)

    def link(p, q, there, back=0):
        g.add_edges(p.ravel(), q.ravel(), np.full(p.size, there), np.full(p.size, back))

    link(node[..., 1:], node[..., :-1], never)
    for p, q in ((node[1:], node[:-1]), (node[:, 1:], node[:, :-1])):
        link(p[..., slope:], q[..., :-slope], never)
        link(q[..., slope:], p[..., :-slope], never)
        if bend:
            link(p, q, bend, bend)
    g.maxflow()
    return (~g.get_grid_segments(node)).sum(-1) - 1


def settle(score, depth):
    """Depth between the voxels: the centre of the score around the cut."""
    d = score.shape[-1]
    near = np.clip(depth[..., None] + np.arange(-2, 3), 0, d - 1)
    p = np.take_along_axis(score, near, 2) + 1e-3
    return ndi.gaussian_filter((p * (near - d // 2)).sum(-1) / p.sum(-1), 0.8)


def snap(a):
    s = Site(a.site, a.cache)
    frame = filled(s.points, s.there)
    score = depths(s, s.prediction, frame, s.normal, a.reach) / 255
    score = ndi.uniform_filter(score.clip(0, 1), (3, 3, 1))[::3, ::3]
    cost = np.round(1000 * (1 - score)).astype("i8")
    cost[~s.there] = 1000
    by = settle(score, solve(cost, 2, 40))
    s.moved(a.new, np.where(s.there, by, 0), f"snap {a.reach}")


def carry(a):
    """Walk from a row of the surface, 4 voxels at a time. The direction of the walk turns with the papyrus layers ahead
    (structure tensor of a small slab of CT); a shift of up to 3 voxels keeps the profile across the layers like the one before."""
    s = Site(a.site, a.cache)
    ct, way = s.ct, -1 if a.up else 1
    even = lambda f, w: ndi.gaussian_filter1d(f, w, axis=0, mode="nearest")
    unit = lambda f: f / (np.linalg.norm(f, axis=-1, keepdims=True) + 1e-9)
    x = np.arange(a.x[0], a.x[1] + 0.1, 5) / s.step

    def row(y):
        r = min(max(round(y / s.step), 0), len(s.there) - 1)
        on = np.flatnonzero(s.there[r])
        if len(on) < 2:
            raise SystemExit(f"no surface at y {y}")
        return np.stack([np.interp(x, on, s.points[r, on, i]) for i in range(3)], -1)

    front, back = even(row(a.y), 1), row(a.y - way * 40)
    ahead = unit(even(row(a.y) - back, 3))
    side = unit(np.gradient(even(front, 4), axis=0))
    normal = -way * unit(np.cross(side, ahead))
    ahead = unit(np.cross(normal, side))
    ahead *= np.sign((ahead * (row(a.y) - back)).sum(-1))[:, None]
    steps, depth = np.arange(-6, 14.1, 2), np.arange(-28, 29.0)
    weight = np.exp(-((depth / 9) ** 2) / 2) * np.exp(-(((steps - 4) / 6) ** 2) / 2)[:, None]
    shifts, usual, path, like = np.arange(-3, 4), None, [], []
    for _ in range(int(a.length) // 4 + 1):
        slab = front[:, None, None] + steps[:, None, None] * ahead[:, None, None] + depth[:, None] * normal[:, None, None]
        slab = ndi.gaussian_filter(ct.at(slab), (2, 0.7, 1))
        profile = ndi.gaussian_filter1d(slab[:, 3], 4, axis=0)
        profile = (profile - profile.mean(1, keepdims=True)) / (profile.std(1, keepdims=True) + 1)
        same = np.ones(len(front))
        if usual is not None:
            match = even(np.stack([(usual[:, 4:-4] * profile[:, 4 + i : len(depth) - 4 + i]).mean(1) for i in shifts], 1), 8)
            best = match.argmax(1).clip(1, 5)
            low, same, high = (match[np.arange(len(match)), best + i] for i in (-1, 0, 1))
            part = np.clip((low - high) / (2 * (low - 2 * same + high - 1e-6)), -0.5, 0.5)
            sure = np.clip(same, 0, 1)
            front = front + 0.5 * (even((shifts[best] + part) * sure, 8) / (even(sure, 8) + 0.1))[:, None] * normal
        usual = profile if usual is None else 0.93 * usual + 0.07 * profile
        path.append(front)
        like.append(same)
        along, across = np.gradient(slab, 2, 1, axis=(1, 2))
        aa, cc, ac = (even((f * weight).sum((1, 2)), 8) for f in (along * along, across * across, along * across))
        turn = -0.6 * np.clip(0.5 * np.arctan2(2 * ac, cc - aa), -0.35, 0.35)[:, None]
        ahead = ahead * np.cos(turn) + normal * np.sin(turn)
        front = front + 4 * ahead
        front = front + 0.1 * (even(front, 2) - front)
        side = unit(np.gradient(even(front, 4), axis=0))
        ahead = unit(even(unit(ahead - (ahead * side).sum(-1, keepdims=True) * side), 2))
        new = unit(np.cross(side, ahead))
        normal = new * np.sign((new * normal).sum(-1))[:, None]
    rows, cols = np.arange(0, 4 * len(path) - 4 + 0.1, s.step) / 4, np.arange(0, 5 * len(x) - 5 + 0.1, s.step) / 5
    grid = np.meshgrid(rows, cols, indexing="ij")
    points = np.stack([ndi.map_coordinates(np.stack(path)[..., i], grid, order=1) for i in range(3)], -1)
    save(a.new, points[::way], dict(s.facts, history=[*s.facts["history"], f"carry y {a.y} x {a.x} length {a.length}"]))
    print(f"{a.new}: {a.length} voxels walked, likeness of the profile (10 %, median): {np.percentile(like, (10, 50)).round(2)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", default="cache", help="folder for blocks read from the net")
    c = p.add_subparsers(dest="command", required=True)
    q = c.add_parser("init")
    q.add_argument("mesh")
    q.add_argument("site")
    q.add_argument("--ct", required=True)
    q.add_argument("--prediction", required=True)
    q.add_argument("--rows", nargs=2, type=int)
    q.add_argument("--cols", nargs=2, type=int)
    q.add_argument("--step", type=float, default=9)
    for name, more in dict(map=["out"], cut=["out"], move=["new", "points"], agree=["new", "first", "second"], snap=["new"], carry=["new"]).items():
        q = c.add_parser(name)
        q.add_argument("site")
        for m in more:
            q.add_argument(m)
        if name == "cut":
            q.add_argument("lines", nargs="+")
        if name == "agree":
            q.add_argument("--tolerance", type=float, default=6)
        if name == "snap":
            q.add_argument("--reach", type=int, default=6)
        if name == "carry":
            q.add_argument("--y", type=float, required=True, help="the good row to start from")
            q.add_argument("--x", type=float, nargs=2, required=True, help="its two ends")
            q.add_argument("--length", type=float, default=600)
            q.add_argument("--up", action="store_true", help="towards smaller y")
    a = p.parse_args()
    dict(init=init, map=map_, cut=cut, move=move, agree=agree, snap=snap, carry=carry)[a.command](a)


if __name__ == "__main__":
    main()
