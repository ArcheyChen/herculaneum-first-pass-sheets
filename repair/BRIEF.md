# Task: check and repair a traced papyrus surface on CT cross-sections

A carbonised papyrus scroll was scanned by CT. A program traced ONE papyrus sheet as a surface. In places the surface may leave its sheet: it jumps
to the neighbouring sheet, floats in a gap, or cuts through a fold. Find such places on CT cross-sections and correct them, so that the whole
piece lies on ONE continuous sheet. Judge from the CT only.

## Tools
Replace HOST, WORKDIR, SITE and TAG first. Every command runs on HOST, in WORKDIR: `ssh HOST 'cd WORKDIR; python sheet_repair.py COMMAND ...'`
1. `cut SITE OUT.png "x0,y0,x1,y1" "..."` draws cross-sections along 1-3 lines. Name the picture `TAG_something.png`, copy it with scp to your own
   folder and look at it with the Read tool. Every section has three strips: the CT with the surface as a green line at depth 0, the same CT without the line,
   and an automatic prediction of the sheets (white) with the green line. Horizontal axis: position on the canvas in pixels (1 pixel = 1 voxel; numbers on top). Vertical
   axis: depth in voxels, + is up. Papyrus is bright, gaps are dark. Neighbouring sheets are about 10-17 voxels apart. The prediction is a help, not the truth.
2. Corrections: write `TAG_points.txt` with lines `x y d` (canvas pixels, offset in voxels, + = up in the pictures) and run
   `move SITE TAG_site TAG_points.txt`. Offsets are linear between your points, so also give points with d = 0 around every corrected place and at
   the corners of the canvas. Always start from the original SITE with the complete list of points.
3. Check: `cut TAG_site ...` at the same places AND at places you did not use.

## Procedure
- The reference is the sheet the surface lies on over most of the piece. Say where you are sure of it (the anchor), and follow it outwards from there.
- Look at sections along x every 150-200 pixels in y, and at a few along y that connect them. At a doubtful place make closer sections (every 40 pixels)
  from both sides, and go around it, before you decide.
- A place on the neighbouring sheet needs about one sheet distance over its whole extent and d = 0 just outside it, with points on both sides
  of the border 15-20 pixels apart. Give enough points that the correction follows the outline of the place.
- Correct only what the CT supports. Where two ways are equally possible, do NOT guess: leave the surface and list the place with both options.
  Wobbles below 3 voxels need no correction.
- Limit: about 45 pictures. A section takes 10-30 s; start several in one call with & and wait.

## Rules
Work only with the files named here. Do not modify or delete other files, start other programs, or look for other data about this scroll.
Another inspector does the same task separately; do not look for their files.

## Report (under 300 words)
1. The anchor. 2. A table: place (x range, y range), what was wrong, correction, confidence (sure / likely / open). 3. Open places with both options.
4. Which parts are certainly on the same sheet as the anchor, and which are not decidable. 5. Whether the sections at unused places were good.
