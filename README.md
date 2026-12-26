# First-pass sheets for eight Herculaneum scrolls, and a tool to repair them

**What you get**

1. **Unrolled windings of eight scrolls** that are not in sheetwalk's own release: 962 windings, 8.1 m² of surface, tifxyz, one folder per winding.
   For PHerc. 306B we know of no other whole-scroll unrolling. The others are also in [HerculeX](https://huggingface.co/datasets/broekzak/herculex_sheets), 483A, 490A, 846A and 846B only in its deprecated older version.
2. **`sheet_repair.py`**, a small program to find and repair the places where such a sheet jumps to its neighbour, by CT cross-sections, with AI agents as inspectors.
3. **A patch for sheetwalk**, which could not finish most of these scrolls on a 16-thread machine.

The sheets are a first pass, meant as a starting point: take a winding, look at it in the CT, and repair the part you want to read.

## 1. The sheets

They were made with [sheetwalk](https://github.com/musicowololo-source/sheetwalk) (MIT) at its default settings, from the public CT and the public surface predictions of the Vesuvius Challenge.
The Challenge has no Lasagna direction fields for these scrolls; we used the ones published by [SharpMeow](https://huggingface.co/SharpMeow).
The method is entirely sheetwalk's; we ran it on the scrolls its own release does not have, finished them with the patch below, and checked them.

| Scroll | Scan | Windings | Area, cm² | Within 25° of the papyrus | Over 45° off | Confidence 50 or more | Use |
|---|---|---|---|---|---|---|---|
| PHerc. 175A | 20250521115057 | 132 | 10,918 | **95 %** | 2 % | 82 % | sharp folds followed too |
| PHerc. 483B | 20251124083638 | 119 | 7,684 | 88 % | 4 % | 57 % | not the crushed core |
| PHerc. 306B | 20250521133212 | 114 | 11,434 | 87 % | 5 % | 74 % | |
| PHerc. 175B | 20250521125822 | 147 | 16,432 | 86 % | 5 % | 58 % | not where the sheets lie flat in the slice |
| PHerc. 846B | 20250804142305 | 107 | 7,625 | 84 % | 6 % | 57 % | outer part; the lines in the crushed core are wrong |
| PHerc. 846A | 20250728152254 | 86 | 6,359 | 80 % | 9 % | 63 % | no windings in the pressed core |
| PHerc. 483A | 20250521140913 | 100 | 9,825 | 84 % | 6 % | 68 % | **local sheets only, do not trust the winding numbers** |
| PHerc. 490A | 20250521151210 | 157 | 11,142 | 79 % | 9 % | 45 % | **local sheets only, do not trust the winding numbers** |

*How we checked.* In 60 random blocks of 512 voxels per scroll we compared the direction of each sheet with the direction of the papyrus layers in the raw CT (structure tensor), where the CT shows a clear direction
(56 to 90 % of the points). This uses no prediction and no tracing by hand. It tells whether a sheet runs along the papyrus, **not** whether it stays on the same sheet. We also looked at a cross-section of every scroll
(`pictures/`; neighbouring windings in three colours). In PHerc. 483A and 490A sheetwalk's own count of the windings did not come out consistent, so the numbers there are only labels.
PHerc. 490B failed the check (61 % and 19 %) and is not included.

| PHerc. 175A | PHerc. 175B |
|---|---|
| ![](pictures/PHerc0175A_cut.jpg) | ![](pictures/PHerc0175B_cut.jpg) |

**Next to HerculeX.** [HerculeX](https://github.com/adambetka2/HerculeX) by Adam Betka has published three of these scrolls in its current version. We measured both in the same 60 blocks of raw CT per scroll:

| Scroll | Within 25° of the papyrus: this release | HerculeX | Papyrus that has a sheet: this release | HerculeX |
|---|---|---|---|---|
| PHerc. 175A | 96 % | 96 % | **83 %** | 68 % |
| PHerc. 175B | 90 % | 89 % | **76 %** | 65 % |
| PHerc. 483B | 91 % | 92 % | **73 %** | 64 % |

Both follow the papyrus equally well; this release covers more of it. "Papyrus that has a sheet" is the share of the bright CT with a clear layer direction that has a sheet within about 12 voxels; it does not tell whether that is the right winding.
HerculeX stores a scroll as one strip, with triangles that bridge its jumps. We left out cells larger than 2.5 times the median in both sets, so these bridges do not count against it.
The blocks are not those of the table above, so the numbers differ a little.

**Files.** The sheets are attached to the release of this repository, one archive per scroll. `PHercXXXX-windings.tar.xz` (unpack with `tar xf`): one tifxyz folder per winding, one point every 18 voxels, with `confidence.tif` (0 to 100, by sheetwalk).
To keep the archives small, coordinates are rounded to 1/16 voxel (0.6 µm). `windings.csv` lists every winding with its area, z range and confidence.
Coordinates are voxels of the scan named in the table. As in sheetwalk's own release the windings are stored mirrored: flip a rendering left to right before reading it.

## 2. Repairing a sheet

`repair/sheet_repair.py` needs Python with numpy, scipy, opencv, tifffile, numcodecs (and PyMaxflow for `snap`). It reads CT and prediction directly from the open data server and never looks at ink.

```sh
pip install -r repair/requirements.txt
D=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0483B
python repair/sheet_repair.py init PHerc0483B/w060 SITE --rows 250 290 --cols 300 340 \
    --ct $D/volumes/20251124083638-8.640um-1.2m-116keV-masked.zarr/0 \
    --prediction $D/representations/predictions/surfaces/20251124083638-surface-20260413222639-surface-m7-L0-th0.2.zarr/0
python repair/sheet_repair.py map SITE map.png                    # where the sheet leaves the predicted sheets
python repair/sheet_repair.py cut SITE cut.png "50,350,650,350"   # CT cross-section along a line on the sheet (pixels of the map)
python repair/sheet_repair.py agree SITE NEW a_points.txt b_points.txt                  # apply what two inspectors agree on
python repair/sheet_repair.py carry SITE NEW --y 350 --x 100 600 --length 300           # walk on from a good row by the CT alone
```

**The procedure.** Two inspectors work separately with `BRIEF.md`. They see only CT cross-sections, follow the sheet outwards from a place they are sure of, and write down corrections as points. Only corrections that both made
are applied. We used vision-language agents; people can do it with the same files.

**Test on a sheet with a known answer.** We cut a 2.2 × 3.1 cm piece out of sheetwalk's winding 35 of PHerc. 358, where the [sheet of the awarded First Letters submission](https://github.com/l-pommeret/PHerc0358-first-letters) is public. The inspectors were not told that an answer exists.
Afterwards we measured the distance to that sheet at 58,194 points.

| | Within 5 voxels | 8 or more away | Points that were right and stayed right |
|---|---|---|---|
| Before | 72.9 % | 16.1 % | |
| Moved to the nearest predicted sheet (`snap`) | 71.9 % | 16.3 % | 94.1 % |
| **Two inspectors, where they agree** | **74.1 %** | **15.3 %** | **99.7 %** |

![](pictures/repair_test.jpg)

*Top: the CT along one line, sheet in green, before and after. Bottom: distance to the known sheet (white 0, red and blue 20 voxels).*

Both found the same jump to the neighbouring sheet in the middle of the piece, and the correction puts it back on the known sheet without harming the rest. They corrected nothing in the pressed margins, where most of the error is (red at the
top right), and listed those as undecidable. So: use it for jumps in papyrus whose layers can be told apart, not for crushed parts.

**Walking on by the CT alone.** `carry` starts from one good row and follows the layers of the CT, also through steep turns where the prediction breaks off. On the same piece, 600 voxels up and down from one row, 93 % and 91 % of the points lay
within 5 voxels of the known sheet. It drifts after that: on four longer walks from a wider row, 59 to 71 % were within 5 voxels between 600 and 1000 voxels from the start. Walk 400 voxels at a time and check.

## 3. Patch for sheetwalk

`patch/unroll.patch`, two small changes to `sheetwalk/unroll.py` and a test, also sent to its author as [pull request 1](https://github.com/musicowololo-source/sheetwalk/pull/1). All of sheetwalk's own tests pass. Apply it with `git am unroll.patch`.

- The last step lays as many windings flat at once as the machine has threads. With 16 threads and a limit of 13 GB it was killed on 8 of our 9 scrolls. With 4 at a time all of them finished within 12 to 14 GB.
- A winding of which nothing could be laid flat ended the whole run with an error (PHerc. 490B). It is now left out.

## Licence and credit

Code: MIT. Sheets and pictures: CC BY-NC 4.0, like the data they come from.

- [sheetwalk](https://github.com/musicowololo-source/sheetwalk) made the sheets.
- Lasagna direction fields of these scrolls: [SharpMeow](https://huggingface.co/datasets/SharpMeow/pherc0306b-lasagna) (one dataset per scroll), CC BY-NC 4.0.
- CT scans and surface predictions: [Vesuvius Challenge](https://scrollprize.org/data). Please cite *Vesuvius Challenge - CT Scans of Herculaneum Papyri* (Angelotti, Parsons, Johnson, et al.).
- The sheet of PHerc. 358 used as the known answer: [The Greek Library Team](https://github.com/l-pommeret/PHerc0358-first-letters) (Jules Deret, Thibault Wagret, Luc Pommeret), MIT.
