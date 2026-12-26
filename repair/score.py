"""score.py KNOWN MATRIX.json SITE ... : how far each site lies from a sheet traced and read by people (KNOWN, tifxyz, in the scan MATRIX leads to), along that sheet's normal. The first site is the one before the repair."""
import json, sys
import numpy as np
from scipy.spatial import cKDTree
from sheet_repair import load, normals
known, matrix = load(sys.argv[1])[..., ::-1], np.array(json.load(open(sys.argv[2]))["matrix_zyx"])
there = (known > 0).all(-1); n = normals(np.where(there[..., None], known, np.nan)); good = np.isfinite(n).all(-1); tree = cKDTree(known[good])
def far(site):
    p = load(site + "/mesh")[..., ::-1]; on = (p > 0).all(-1); q = p[on] @ matrix[:, :3].T + matrix[:, 3]
    d, i = tree.query(q, distance_upper_bound=60, workers=8); ok = np.isfinite(d); out = np.full(on.shape, np.nan); e = np.full((len(q), 3), np.nan); e[ok] = q[ok] - known[good][i[ok]]
    along = np.full(len(q), np.nan); along[ok] = (e[ok] * n[good][i[ok]]).sum(-1); side = np.sqrt(np.maximum((e**2).sum(-1) - along**2, 0)); along[side > 8] = np.nan; out[on] = along; return out
maps = {s: far(s) for s in sys.argv[3:]}; first = maps[sys.argv[3]]; both = np.all([np.isfinite(m) for m in maps.values()], 0); bias = np.median(first[both & (abs(first) < 8)]); b = abs(first - bias); print(f"{both.sum()} points compared, usual distance {bias:.1f} vx (taken off)")
for s, m in maps.items():
    a = abs(m - bias); g = lambda w: f"{(a[w] < 5).mean():.3f} / {(a[w] >= 8).mean():.3f}"
    print(f"{s:10s} within 5 vx / 8 vx and more away: all {g(both)} | places that were wrong ({(both & (b >= 8)).sum()}) {g(both & (b >= 8))} | places that were right ({(both & (b < 5)).sum()}) {g(both & (b < 5))}"); np.save(s + "/far.npy", m - bias)
