Every winding of 21 Herculaneum scrolls, unrolled, all 13 of the 2027 Grand Prize among them: 2,278 windings, 23.3 m²
of surface.

New since [scrolls-1.0.0](https://github.com/musicowololo-source/sheetwalk/releases/tag/scrolls-1.0.0):

- PHerc. 0125 and PHerc. 1218. Along windings 44 to 46 of PHerc. 0125 an open ink detector shows lines, and in some of
  them shapes of Greek letters: [the pictures and the controls](https://github.com/musicowololo-source/sheetwalk/blob/main/docs/pherc0125.md).
- For every step from one winding to the next, whether a second reading of the surface prediction says the same:
  `certificate.tif` in the folder of every winding, `certified.csv`, and `certified_windings.json` for the spiral fit.
- `meta.json` of every winding names the scan in which it lies, for VC3D.

The surfaces of the other 19 scrolls are those of scrolls-1.0.0.

Four files per scroll, all made with this repository on GitHub's own machines (the logs are under Actions): the
counts with commits `efe3968`, `b16362e` and `6427bc4`, the windings laid flat with `bca7ad1` (PHerc. 0268 with
`524d49a`), their loose pieces put in place and the patches cut with `e63a490`; PHerc. 0125 and PHerc. 1218 laid
flat and cut with `36a64eb`.

- `SCROLL-windings.tar.xz`: the windings, one tifxyz surface each, from the innermost, `w001`,
  outward. Each is laid flat the way the papyrus was before it was rolled: from row to row it goes
  along the scroll, from column to column along the papyrus in the direction in which the spiral runs
  outward, one point every 18 voxels of the scan, each with a confidence (`confidence.tif`), and with the
  share of its steps to the next winding that are confirmed (`certificate.tif`). A row runs the way a line of
  text does, once around the scroll and a little further. Where the sheet is torn the grid has a gap, and
  loose pieces lie at their height and their turn around the axis.
  This is all you need to render a winding or to look for ink.
  How to open one in VC3D, and which scan goes with it, is
  [here](https://github.com/musicowololo-source/sheetwalk#open-a-winding-in-vc3d).
- `SCROLL-sheet.png`: the whole papyrus at a glance, all windings joined to one sheet the way it lay
  before it was rolled, broken into lines that are read from the left to the right. It begins with
  the outer end at the top left. One pixel is one point of the surfaces.
- `PHercParis4-text.jpg`: the same sheet with its text. The ink is the 3D ink map that the team has
  published for this scroll; there is none for the others yet.
- `SCROLL-count.tar.xz`: what came before. The counted rays (`winding_inference/`), rows of numbered
  points across the sheets (`relative_windings.json`), rows from winding to winding in which every step is
  certified (`certified_windings.json`, and `certified.csv` with their share for every winding), strips of
  points along the sheets (`same_windings.json`), a closed surface around the outermost winding (`outer_shell/`), the axis
  (`umbilicus.json`), and the manifest for villa's spiral fit (`spiral-inputs.json`). Unpacked
  beside the windings it is the folder that `sheetwalk read`, `patches` and `view` work on.
- `SCROLL-patches.tar.xz`: the sure parts of all windings, cut into patches (`patches/`), and points
  on them with the number of their winding (`abs_winding.json`). Together with the count this is
  everything the spiral fit asks for, see "With the spiral fit" in the README.

All points are in voxels of the volume that `spiral-inputs.json` names, of the size given there
(`voxel_size_um`): a scan at 8 to 9.4 um is meant as it is, one at 2.4 um at its level 2. The new scans
of December 2026 have another frame, and
[new_scans.json](https://github.com/musicowololo-source/sheetwalk/blob/main/docs/new_scans.json) says
how to get there.

The scrolls are not equally good. The table "All scrolls" in the README tells how far the numbers and
surfaces of each can be trusted, and `confidence.tif` tells it for every point.
[windings.csv](https://github.com/musicowololo-source/sheetwalk/blob/main/docs/windings.csv) tells where to
begin: for every winding its size, how much of it is sure, and where its surest 2 x 2 cm lie.

All of this is derived from surface predictions and Lasagna volumes published by the Vesuvius
Challenge and is under the licence of those data,
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Whoever uses it should cite:

> Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul
> Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey,
> Youssef Nader, C. Seth Parker, W. Brent Seales. *Vesuvius Challenge - CT Scans of Herculaneum
> Papyri*. Vesuvius Challenge.
