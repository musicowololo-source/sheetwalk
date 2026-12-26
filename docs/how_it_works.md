# How it works

- [What it is for](#what-it-is-for)
- [The method, in ten steps](#the-method-in-ten-steps)
- [What the folder holds](#what-the-folder-holds)
- [The ink](#the-ink)
- [Other scrolls](#other-scrolls)

## What it is for

Before a scroll can be read, every sheet in its scan has to be followed around the axis, up to a hundred times,
through places where the sheets touch, tear and fold. The [spiral
fit](https://scrollprize.org/tutorial_spiral) does this on a GPU, and does it best with patches and fibres that
people traced, and with a store of counted rays that a neural network makes along an earlier fit. For most scrolls
none of these exist.

sheetwalk needs only the two predictions that are public for every scroll, the surfaces and the Lasagna volumes. It
gives each sheet the number of its winding with an exact method from graph theory, and turns the numbers into
surfaces.

The Vesuvius Challenge has [said what it wants](https://scrollprize.org/open_problems/winding_annotations) from a
method that counts windings:

| | sheetwalk |
|---|---|
| right, or able to say where it is not | as good as the published fit by the rows that people counted, although the fit was given these rows; a confidence at every point, with which the surest 80 % of all points on patches are right to 93.3 %; and a [certificate](how_right.md#the-certificate) for the step from one winding to the next |
| fast enough for whole scrolls | two hours for PHerc. Paris 4, 18,948 slices, on four processor cores |
| easy to check | every winding is a surface that opens in VC3D, with its confidence at every point |
| of use to a global fit | rays, sure patches with the number of their winding, numbered rows, strips, axis and outer shell in the formats that the spiral fit reads, and a [small test](spiral_fit.md#a-small-test) of them |

![Cross-section of a scroll with all its windings](section.jpg)

*PHerc. Paris 4 at z = 15,552. Grey is the scan, every coloured line one winding, the numbers count from the axis. In
the crumpled wedge on the right torn papyrus lies folded on itself; the lines there are a guess.*

## The method, in ten steps

1. **Rays.** From points all over the surface prediction a short straight ray is sent along the
   normal of the sheet, in both directions. Where it crosses a sheet is decided by seven parallel
   rays together, so that holes and specks of the prediction do not count.
2. **Two opinions on every gap.** Between two neighbouring sheets on a ray, the Lasagna density
   says how many windings should fit. Independently, both sheets are followed sideways in eight
   directions: as long as they do not tear, the number of sheets between them cannot change, so a
   hidden one comes to light somewhere. Where both say "one winding", the two crossings are linked.
3. **The same sheet.** Crossings of neighbouring rays that lie on one sheet are linked too.
4. **One number each.** All links of the whole scroll ask for differences between numbers, and
   some of them are wrong. The numbers that contradict the links as little as possible are found
   with minimum cuts, first in slabs of 192 slices, then through all of them at once. Once around the
   axis the number has to grow by one.
5. **And how sure it is.** The same is done four more times with the weight of every link multiplied
   by chance, which is worth a new sample of the evidence. Sheets that stay at the same distance in
   all five counts can be trusted; between the others the evidence is thin.
6. **A field.** Number plus angle is a value that grows steadily outward. It is spread from the
   crossings over the whole volume, along the sheets rather than across them.
7. **Contours.** In each slice, the line where this value is n is winding n. It is followed cell
   by cell, which cannot get lost, however sharp a fold is.
8. **Side by side.** Papyrus hardly stretches, so the rows are put side by side in the way that
   keeps all lengths. Where a piece has broken away the gap counts as the way around the axis, so
   what lies beyond it keeps its place. This is done for 288 slices at a time; where two such parts
   do not quite agree the difference fades out over the rows. Then every winding is pulled onto the
   predicted sheet next to it, a few voxels at most, and what does not lie near any sheet is left
   out.
9. **Laying flat.** A slice cuts a sheet at a slant wherever the scroll is folded or leans over, and
   rows of slices show it sheared there. So in the end every winding is laid flat once more, as a
   whole and as rigidly as possible: each of its small triangles is to keep its shape. On the grids
   that are written 19 % of all papyrus is stretched or squeezed by more than a tenth in any
   direction, and 4.1 % by more than a quarter; before this step it is 73 % and 50 %.
   The rows run the way the text does, from the beginning of a winding to the place where its end lies
   on top of it. Where the sheet is torn the grid has a gap; a piece that hangs together with
   nothing is set upright and put next to the papyrus that lies around it on the same turn, or,
   where there is none, to where its height and its turn around the axis belong.

   ![A torn winding of PHerc. 0268, its pieces scattered over three turns and then in their places](torn.png)

   *Winding 143 of PHerc. 0268, a scroll pressed to one dense block, before and after its loose pieces
   were put where they belong.*
10. **Reading.** The writing faces the axis and begins at the outer end, so the sense of the spiral
    tells which way is up and where a line starts. Every winding goes on a little after it has come
    around, so its end lies on the same papyrus as the beginning of the next one. There the two are
    joined.

The minimum cut algorithm of step 4 is the one of Y. Boykov and V. Kolmogorov, *An experimental comparison of
min-cut/max-flow algorithms for energy minimization in vision*, IEEE PAMI 26(9), 2004.
[lattice-unroll](https://github.com/mrwatts88/lattice-unroll) by Matt Watts gives whole surface tracks an integer
winding with exact minimum cuts too. The idea of cutting is the same; here the nodes are the crossings of rays, and a
second volume has a say in every gap.

## What the folder holds

| after `sheetwalk make PHercParis4 p4` and so on, folder `p4` | |
|---|---|
| `windings/w001` ... | every winding as a tifxyz surface, one point every 18 voxels, laid flat the way the papyrus was before it was rolled: from row to row it goes along the scroll, from column to column along the papyrus, and lengths and angles are kept. It opens in VC3D and renders with `vc_render_tifxyz`. `confidence.tif` tells at every point how sure its number is, in percent. `meta.json` names the winding and its scan, see [scans.md](scans.md#what-metajson-says) |
| `read/` | the papyrus and its ink in the direction of reading, 9.4 um per pixel, and as `page` the one on the other. With `--join` consecutive windings also as one strip, made smaller where it would get too large: a line of text runs on from one winding to the next. With `--overview` all windings in one small picture, with `--overview --join` as one sheet; there `--ink` shows all ink that was read before |
| `patches/`, `abs_winding.json` | the sure parts of all windings, cut into patches for the spiral fit, and points on them with the number of their winding |
| `winding_inference/` | the counted rays, in the format of villa's exporter: what the spiral fit asks for in its default mode. The team has published such a store for PHerc. Paris 4, windcon one for PHerc. 0332 and windsync some for six scrolls. Three more arrays give the winding of every crossing, how firm it is, and where four recounts put it |
| `relative_windings.json` | rows of points across the scroll with the number of each sheet, for VC3D and the fit. Only sheets that all five counts number alike are in one row |
| `same_windings.json` | strips of points along the sheets, up to two turns long. They end where one of the counts sees it differently |
| `windings/w001/certificate.tif` ..., `certified_windings.json`, `certified.csv` | what `certify` writes: how surely the prediction shows one step from a winding to the next, rows of points in which every step is certified, and a table of the windings, see [the certificate](how_right.md#the-certificate) |
| `spiral-inputs.json`, `umbilicus.json`, `outer_shell/` | the manifest of the fit, the axis (found, where none is published), and a surface around the outermost winding |

## The ink

`--map` shows a 3D ink map of the whole scroll on the windings, at any size of the pixels (`--pixel`). There is one for
PHerc. Paris 4; another one made on the same scan can be given by its address, `--map ADDRESS`. The two pictures of the
text on the [first page](../README.md#the-text-of-pherc-paris-4) were drawn like this: the last three columns with `read
--windings 9 17 --join --map --pixel 38.4`, which takes less than a minute, and the whole scroll with `read --overview
--join --map`. The picture of the whole scroll is five times as large as the one shown there, and the ink is drawn darker
there.

`--ink` is for all other scrolls: an open detector reads the windings from the scan itself, without a GPU.

```sh
pip install "sheetwalk[ink] @ git+https://github.com/musicowololo-source/sheetwalk"

sheetwalk read PHercParis4 p4 --windings 36 36 --ink
```

`[ink]` brings PyTorch; without an NVIDIA card take its small version first: `pip install torch --index-url
https://download.pytorch.org/whl/cpu`.

<img src="column.jpg" width="640" alt="A column of Greek on winding 36 of PHerc. Paris 4">

*What it draws, here the upper 11 cm of winding 36, 7 cm wide. οὐ μὴν προχείρως can be read in the third line and τρίτον
in the sixth; the rest is for papyrologists. The detector was partly trained on this scroll, the surface was not.*

![A line of Greek on one winding of PHerc. Paris 4: the papyrus, the ink, and the control](letters.jpg)

*A line of Greek on winding 38, slices 15,264 to 15,840. Top: the papyrus. Middle: the ink. Bottom: the control, the
same detector with the layers in reverse order (`--control`).*

`--ink` uses [Argus V3](https://huggingface.co/ruiconte/argus-v3). It reads a square centimetre in 10 seconds on four
processor cores that know bfloat16 (AVX-512 or AMX), and in 38 seconds on the older ones that GitHub lends out.
`--patch 640` takes half the time and draws nearly the same: the two pictures of a strip of PHerc. 0125, 6 mm high, correlate
with 0.89, and where people have marked the ink, on segment w058 of PHerc. 1447, the average precision is 0.74 with both.
Neighbouring windings share most of what has to be fetched from the scan, so give `read` many of them at once: one whole
winding of PHerc. Paris 4 needs about 30 GB, four of them together 42 GB.

`--detector reader-v4` takes [Reader V4](https://huggingface.co/domenicor046/reader-v4) instead, the same network trained
from scratch, which draws strokes as wide as the pen and is as fast; `--detector rectina-m6` takes [Rectina
m6](https://huggingface.co/evilaliv3/rectina) by evilaliv3, the same network again, trained on 87 segments of eight scrolls.
`--detector reader-v5` takes the 3D part of [Reader V5](https://huggingface.co/domenicor046/reader-v5), which is four times
as slow and made for scrolls no detector has been trained on. `--detector studio` takes [Studio](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt) by Priyank
Aranke, the network behind the First Letters of PHerc. 211. It sees 1.2 mm of the papyrus at a time, less than half a letter,
and so cannot make one up; but it takes four minutes for a square centimetre, two with `--stride 96`. Any other weights of
these networks, such as the team's `ink_9um` models, can be given as a file or an address. `--control` reads every winding a
second time with its layers in reverse order: what still shows then is no ink.
`--newest` looks for the ink in the scans that the team made anew on 23 December ([which
scrolls](scans.md#the-scans-of-23-december)).

## Other scrolls

A scroll that is not in the list of `sheetwalk scrolls` can be described in a JSON file with the fields of
[scrolls.json](../sheetwalk/scrolls.json): all it takes is a surface prediction, a Lasagna volume in the same frame, and
for the pictures the scan and, where there is one, a 3D ink map.
