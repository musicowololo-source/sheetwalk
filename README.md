# sheetwalk

**Unrolls a whole Herculaneum scroll on an ordinary computer: from the public scan to pages one
can read, in three commands. No GPU, no earlier fit, no annotations. A fourth command gives villa's
spiral fit everything it asks for.**

![The last three columns of PHerc. Paris 4](docs/end_of_the_book.jpg)

*The end of PHerc. Paris 4: its last three columns, 24 cm of papyrus on windings 17 to 9, joined
here. οὔτε καθόλου περὶ ἡδονῆς, "nor about pleasure in general", stands in the fourth and fifth
line of the middle column, where the [edition of
2024](https://www.iris.unina.it/handle/11588/985203) has it. On the right the text ends with a
sign in the margin, and the rest of the papyrus is blank. These surfaces were found without
anything that people have traced. The ink on them is the 3D ink map that the Vesuvius Challenge
team has [published](https://scrollprize.org/data_browser/PHercParis4) for this scroll. Drawing it
takes 39 seconds (`read --windings 9 17 --join --map --pixel 38.4`).*

![All of PHerc. Paris 4 as one sheet, with its text](docs/whole_text.jpg)

*All of it, two hours after the first command on four processor cores: the 136 windings joined to
one sheet of 14.4 m, the way it lay before it was rolled, with a column of text every 7.9 cm. It
begins at the upper left with the shreds of the outermost winding and ends at the lower right with
the columns above (`read --overview --join --map`; the picture is five times as large, and the ink
is drawn darker here).*

## Three commands

```sh
pip install git+https://github.com/musicowololo-source/sheetwalk

sheetwalk make   PHercParis4 p4                          # give every sheet its winding number
sheetwalk unroll PHercParis4 p4                          # write every winding as a flat surface
sheetwalk read   PHercParis4 p4 --overview --join --map  # draw them as one sheet, with the ink
```

The volumes are read over the network while they are needed; nothing has to be downloaded first. The
first two commands take two hours and 6 GB of memory for PHerc. Paris 4, the picture
three minutes and 8 GB. `sheetwalk scrolls` lists the 21 scrolls it knows by name, among them the 13
of the grand prize. Its tests pass on Linux, on Windows and on a Mac.

### The ink

`--map` shows a 3D ink map of the whole scroll on the windings, at any size of the pixels
(`--pixel`). There is one for PHerc. Paris 4; another one made on the same scan can be given by its
address, `--map ADDRESS`.

`--ink` is for all other scrolls: an open detector reads the windings from the scan itself,
without a GPU.

```sh
pip install "sheetwalk[ink] @ git+https://github.com/musicowololo-source/sheetwalk"

sheetwalk read PHercParis4 p4 --windings 36 36 --ink
```

<img src="docs/column.jpg" width="640" alt="A column of Greek on winding 36 of PHerc. Paris 4">

*What it draws: winding 36 from its upper edge to the end of a column, 7 cm wide. οὐ μὴν προχείρως
can be read in the third line and τρίτον in the sixth; the rest is for papyrologists. The detector
was partly trained on this scroll, the surface was not.*

All commands take a slice of the scroll with `--z`. That is the quick way to try them: with
`--z 15264 15840` and winding 38 the first letters are there after nine minutes.

![A line of Greek on one winding of PHerc. Paris 4: the papyrus, the ink, and the control](docs/letters.jpg)

*A line of Greek on that slice, 576 voxels high. Top: the papyrus. Middle: the ink. Bottom: the
control, the same detector with the layers in reverse order (`--control`).*

`[ink]` brings PyTorch; without an NVIDIA card take its small version first: `pip install torch
--index-url https://download.pytorch.org/whl/cpu`.

## What it is for

Before a scroll can be read, every sheet in its scan has to be followed around the axis, up to a
hundred times, through places where the sheets touch, tear and fold. The
[spiral fit](https://scrollprize.org/tutorial_spiral) does this on a GPU, and does it best with
patches and fibres that people traced, and with a store of counted rays that a neural network
makes along an earlier fit. For most scrolls none of these exist.

sheetwalk needs only the two predictions that are public for every scroll, the surfaces and the
Lasagna volumes. It gives each sheet the number of its winding with an exact method from graph
theory, and turns the numbers into surfaces.

The Vesuvius Challenge has [said what it
wants](https://scrollprize.org/open_problems/winding_annotations) from a method that counts
windings:

| | sheetwalk |
|---|---|
| right, or able to say where it is not | as good as the published fit by the rows that people counted, although the fit was given these rows; a confidence at every point, with which the surest 80 % of all points on patches are right to 93.2 % |
| fast enough for whole scrolls | two hours for PHerc. Paris 4, 18,948 slices, on four processor cores |
| easy to check | every winding is a surface that opens in VC3D, with its confidence at every point |
| of use to a global fit | rays, sure patches with the number of their winding, numbered rows, strips, axis and outer shell in the formats that the spiral fit reads. With these files alone it puts 73.4 % of the traced patches on the right winding after 5,000 steps on two processor cores, with the published rays alone 39.1 % |

| folder `p4` | |
|---|---|
| `windings/w001` ... | every winding as a tifxyz surface, one point every 18 voxels. Rows run along the scroll, columns along the papyrus, lengths are kept: it opens in VC3D and renders with `vc_render_tifxyz`. `confidence.tif` tells at every point how sure its number is, in percent |
| `read/` | the papyrus and its ink in the direction of reading, 9.4 um per pixel, and as `page` the one on the other. With `--join` consecutive windings also as one strip, made smaller where it would get too large: a line of text runs on from one winding to the next. With `--overview` all windings in one small picture, with `--overview --join` as one sheet; there `--ink` shows all ink that was read before |
| `patches/`, `abs_winding.json` | the sure parts of all windings, cut into patches for the spiral fit, and points on them with the number of their winding |
| `winding_inference/` | the counted rays, in the format of villa's exporter: what the spiral fit asks for in its default mode, and what exists for PHerc. Paris 4 only. Three more arrays give the winding of every crossing, how firm it is, and where four recounts put it |
| `relative_windings.json` | rows of points across the scroll with the number of each sheet, for VC3D and the fit. Only sheets that all five counts number alike are in one row |
| `same_windings.json` | strips of points along the sheets, up to two turns long. They end where one of the counts sees it differently |
| `spiral-inputs.json`, `umbilicus.json`, `outer_shell/` | the manifest of the fit, the axis (found, where none is published), and a surface around the outermost winding |

![Cross-section of a scroll with all its windings](docs/section.jpg)

*PHerc. Paris 4 at z = 15,552. Grey is the scan, every coloured line one winding, the numbers
count from the axis. In the crumpled wedge on the right torn papyrus lies folded on itself; the
lines there are a guess.*

## How right is it?

People have marked more on PHerc. Paris 4 than on any other scroll, so this is where a count can be
checked. sheetwalk has never read any of these marks. The published fit ("generation 19", 41,000
steps on an RTX 5090) had those with a star among its inputs. All numbers are for the whole scroll.

**Is the number right?** Both are judged by the same points, those for which both have a number.
The fit has one everywhere, sheetwalk has none for 7 % of the points.

| what people marked | | sheetwalk | published fit |
|---|---|---:|---:|
| rows of points from sheet to sheet, each with its number \* | 202 rows | 151 exactly right | **152** exactly right |
| the longest of these, 30 to 51 windings each \* | 11 rows | **11** exactly right | 8 exactly right |
| points numbered from the axis \* | 56 points | **54** right | 52 right |
| strips of points along one sheet | 5,035 points | **95.4 %** on one winding | 90.4 % on one winding |

So it counts as well as the fit on the rows that the fit was given, and better on the strips that
neither of them was given. The outer half of the scroll is hard for both: beyond winding 65
sheetwalk has 17 of 39 rows right, the fit 18. But their mistakes differ. Around slice 15,500 the
fit loses windings there: people counted 104 on these rows, sheetwalk has 105, the fit 79. Of the
wrong rows 29 are wrong in both, 21 in the fit alone and 22 in sheetwalk alone; 37 of ours are off
by one. The weights of sheetwalk were chosen on slices 8,448 to 11,520. In the rest of the scroll
it has 82 of 106 rows right, and so has the fit.

**Is the surface on the sheet?** A verified patch, a fibre or one of the strips above runs on one
sheet, so one and the same winding has to lie on it from end to end. `on it` is the share of all
traced points that have a winding within 4 voxels, `right` the share that have the right winding
within 4 voxels.

| | | on it | right | nearest |
|---|---|---|---|---|
| 21,141 patches \*, 2,000,000 points | sheetwalk | **93.2 %** | **80.4 %** | 83.8 % |
| | published fit | 73.4 % | 67.9 % | **87.5 %** |
| 645 fibres \*, 595,130 points | sheetwalk | **68.7 %** | 46.5 % | 62.4 % |
| | published fit | 55.7 % | **48.6 %** | **81.0 %** |
| 125 strips, 5,413 points | sheetwalk | **96.2 %** | **94.4 %** | **97.0 %** |
| | published fit | 76.4 % | 71.9 % | 89.8 % |

`nearest` asks for less: the nearest winding, up to 20 voxels away, is the right one. There the
fit is better on patches, and on fibres by far. Its windings are smoother and keep their order
through bad places, but they often run beside the sheet; those of sheetwalk lie on it, which is
what a rendering needs. Of all points on them 84.0 % lie on a predicted sheet, of those of the fit
48.7 %, and 97.1 % of the predicted sheets have a winding, with the fit 63.7 %. In exchange 15.1 %
of our points share their sheet with another winding, where the numbers do not fit the papyrus;
with the fit it is 6.5 %.

**Is the ink on the surface?** sheetwalk does not look at the 3D ink map when it unrolls, so this
is one more check. Of all ink in the map, all along the scroll, so much has a winding nearby:

| ink with a winding within | 4 voxels | 6 voxels | 10 voxels |
|---|---:|---:|---:|
| sheetwalk | **66.7 %** | **82.4 %** | **92.8 %** |
| published fit | 57.1 % | 75.0 % | 89.7 % |

So nearly all of the text is on both. From the surfaces of sheetwalk one has to look less far for
it.

![The published fit and sheetwalk, side by side](docs/side_by_side.jpg)
*z = 15,552, half-way between the axis and the edge in four fixed directions. Left the scan, in
the middle the published fit, right sheetwalk. Equal colours mean equal numbers, after one shift
for the whole slice, because the two begin to count at different sheets.*

**It knows where it is unsure.** Every scroll is counted five times, four of them with the weight of
all evidence changed by chance. Where little holds a number it comes out differently. This gives
every point of a winding a confidence, `confidence.tif`:

| right, if one keeps the surest | 100 % | 90 % | 80 % | 70 % | 50 % | 30 % |
|---|---:|---:|---:|---:|---:|---:|
| patches | 88.3 % | 91.5 % | 93.2 % | 94.0 % | 94.5 % | 93.6 % |
| fibres | 67.7 % | 70.1 % | 72.5 % | 75.1 % | 80.5 % | 85.3 % |

The three numbers of the formula behind it were fitted on slices 8,448 to 11,520. The same
recounts decide what goes into `relative_windings.json`: two sheets stay in one row only where all
five counts agree on the distance between them. Of all pairs of sheets in the rows that people
counted 84.1 % have the right distance, of those on which the counts agree 87.1 %.

**By 9,414 patches on 15 scrolls.**
[ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) by Samir Lerognon holds small
surfaces from 28 scrolls, about 4 mm wide, each of them traced on one sheet. sheetwalk has never
read them, and nothing was tuned on these scrolls. `on it` is again the share of their points that
have one of our windings within 4 voxels, `one winding` the share of these that have the same
winding as the rest of their patch, and `where sure` the same for the points to which sheetwalk
gives a confidence of 80 % or more ([atlas.py](bench/atlas.py)):

| scroll | patches | on it | one winding | where sure |
|---|---:|---:|---:|---:|
| PHerc. 0139 | 1,178 | 96.4 % | 94.9 % | 97.6 % |
| PHerc. 0800 | 2,022 | 90.7 % | 94.6 % | 98.8 % |
| PHerc. 1447 | 1,477 | 89.8 % | 95.7 % | 98.4 % |
| PHerc. 0358 | 86 | 89.7 % | 91.0 % | 97.8 % |
| PHerc. 0191 | 68 | 88.8 % | 88.3 % | 95.0 % |
| PHerc. 1203 | 812 | 88.7 % | 90.8 % | 98.0 % |
| PHerc. 0343 | 67 | 88.0 % | 91.9 % | 97.7 % |
| PHerc. 0125 | 1,038 | 87.3 % | 90.7 % | 98.2 % |
| PHerc. 0211 | 103 | 87.3 % | 92.3 % | 98.8 % |
| PHerc. 0826 | 618 | 85.5 % | 88.6 % | 97.3 % |
| PHerc. 0257 | 44 | 84.0 % | 75.5 % | 95.9 % |
| PHerc. 0813 | 580 | 83.9 % | 85.9 % | 97.4 % |
| PHerc. 1545 | 685 | 82.9 % | 87.3 % | 98.1 % |
| PHerc. 0268 | 22 | 78.7 % | 74.1 % | 97.1 % |
| PHerc. 0814 | 614 | 57.8 % | 84.0 % | 97.1 % |
| all | 9,414 | 87.2 % | 92.0 % | 98.2 % |

So the confidence means the same on scrolls that nobody has checked: where it is high, the winding
stays on its sheet, whatever the scroll. What such small patches cannot tell is whether the number
of the winding is right from one end of the scroll to the other.

**Beside windings that someone else has made.** Apart from those of PHerc. Paris 4 we know of one
more set of complete windings: on 21 December GreenTomato5
[published](https://huggingface.co/datasets/GreenTomato5/herculaneum-winding-meshes) PHerc. 1451,
a quarter of PHerc. 0814, and PHerc. 0841, which is not on our list. They are flattened along the
fibres, which ours are not, and the letters one can see on them have been labelled. How well they
follow the sheets can be compared in PHerc. 0814, where the team has published the way from one
scan to the other. On the 61 patches of ATLAS-15k that both come near, 91.5 % of the points have
one of our windings within 4 voxels and 61.4 % one of theirs. Of these, 90.4 and 66.2 % have the
same winding as the rest of their patch ([others.py](bench/others.py), then
[atlas.py](bench/atlas.py)).

**PHerc. 0139, by 37 published windings.** Nothing was tuned on this scroll. The published windings
cover slices 800 to 7,700. Of the points on them 87.1 % have one of our windings within 4 voxels.
With one shift for the whole scroll, because the first number is a matter of choice, it is the right
winding for 84.4 % of these, and the right one or its neighbour for 97.8 %. Between slices 3,000 and
7,000 it is right for 90 %, towards both ends for fewer. Left out are places where two of the
published windings run on the same sheet, 16.3 % of their area.

**By letters that were read there before.** Two of this autumn's First Letters prizes went to
scrolls of our list, [PHerc. 343](https://github.com/Nieuwlaar/pherc343-first-letters) by Erwin
Nieuwlaar and [PHerc. 211](https://scrollprize.substack.com/p/first-letters-emerge-from-pherc-211)
by Priyank Aranke. Both surfaces began as a spiral fit on a GPU, the second was then refined by
hand. sheetwalk knew nothing of this. On its windings one detector that everybody can download
sees the same letters in the same places:

![Three lines of PHerc. 211 on the winner's surface and on ours, with the control](docs/three_lines.jpg)
*PHerc. 211, three lines on 5.6 cm. Top: the published surface, with the ink picture that was published
along with it. Middle: windings 19 and 18 of sheetwalk, cut out of its unrolling of the whole scroll
just as they are and moved into the frame of that surface, so that one can compare them. In the second
line stands καὶ ... τῆι διαφ..., as the papyrology team of the Vesuvius Challenge reads it. Bottom: the
control, with the layers in reverse order. The correlation of our ink with the published picture is 0.79, that of
the control 0.02. Argus V3 made all three; it was not trained on this scroll.*

![A line of PHerc. 343 on the winner's surface and on ours, with the control](docs/known_line.jpg)
*PHerc. 343, πᾶν τὸ γινόμε\[νον, in the same order. The line runs across windings 23 and 22, and the seam
between the two goes through the first O. Argus V3 was trained on another piece of this scroll, not on
this one. In both pictures grey is where there is no surface, or where ours lies more than 6 voxels
beside the published one.*

For the line of PHerc. 343 this is all it took, on four processor cores in half an hour, and the
ink in another quarter of one:

```sh
sheetwalk make   PHerc0343 p343 --z 9408 11136
sheetwalk unroll PHerc0343 p343 --z 9408 11136
sheetwalk read   PHerc0343 p343 --z 9408 11136 --windings 22 23 --ink --control --join
```

### All scrolls

Where nobody has traced anything, only the scan can be asked: how much of the windings lies on a
predicted sheet, and how many of the predicted sheets have a winding. These 20 scrolls were
counted and unrolled from end to end on GitHub's own machines, four processor cores each (their
logs are [here](https://github.com/musicowololo-source/sheetwalk/actions/runs/51457015525),
[here](https://github.com/musicowololo-source/sheetwalk/actions/runs/51511118432),
[here](https://github.com/musicowololo-source/sheetwalk/actions/runs/51511342226),
[here](https://github.com/musicowololo-source/sheetwalk/actions/runs/51519660183) and
[here](https://github.com/musicowololo-source/sheetwalk/actions/runs/51521390023)). `sure` is the
papyrus on which the confidence is 80 % or more, and it tells best how far to trust a scroll.

| scroll | windings | papyrus | sure | on a sheet | sheets that have a winding | shared with another winding | |
|---|---:|---:|---:|---:|---:|---:|---|
| PHerc. MAN B | 115 | 0.52 m² | 0.34 m² | 88.5 % | 94.1 % | 4.6 % | windings from 80 on are a piece beside the roll |
| PHerc. 0332 | 67 | 0.17 m² | 0.08 m² | 89.2 % | 97.5 % | 9.0 % |  |
| PHerc. 0139 | 129 | 1.35 m² | 0.53 m² | 81.9 % | 95.8 % | 14.8 % |  |
| PHerc. Paris 4 | 136 | 2.06 m² | 0.76 m² | 84.0 % | 97.1 % | 15.1 % |  |
| PHerc. 1447 | 119 | 1.45 m² | 0.51 m² | 79.5 % | 89.1 % | 7.8 % | a large fold lies flat in it |
| PHerc. 1451 | 91 | 0.48 m² | 0.16 m² | 86.4 % | 96.4 % | 12.1 % |  |
| PHerc. 0800 | 156 | 2.85 m² | 0.61 m² | 68.1 % | 90.5 % | 9.4 % |  |
| PHerc. 0826 | 77 | 0.86 m² | 0.14 m² | 78.9 % | 88.4 % | 8.1 % |  |
| PHerc. 0125 | 104 | 1.64 m² | 0.26 m² | 76.9 % | 92.5 % | 9.0 % |  |
| PHerc. 1203 | 103 | 1.31 m² | 0.18 m² | 75.1 % | 91.1 % | 10.2 % |  |
| PHerc. 0211 | 94 | 1.39 m² | 0.17 m² | 73.5 % | 90.7 % | 10.1 % |  |
| PHerc. 0343 | 146 | 1.45 m² | 0.18 m² | 72.0 % | 88.9 % | 9.8 % |  |
| PHerc. 0814 | 80 | 0.86 m² | 0.08 m² | 74.2 % | 83.8 % | 10.3 % | pressed flat |
| PHerc. 1545 | 92 | 1.17 m² | 0.10 m² | 75.1 % | 90.1 % | 8.8 % |  |
| PHerc. 0358 | 145 | 1.40 m² | 0.12 m² | 70.2 % | 92.6 % | 15.8 % |  |
| PHerc. 0191 | 111 | 2.02 m² | 0.16 m² | 67.3 % | 86.1 % | 10.1 % | core destroyed |
| PHerc. 0813 | 111 | 1.59 m² | 0.10 m² | 70.9 % | 88.6 % | 12.9 % |  |
| PHerc. 1299 | 51 | 0.15 m² | 0.01 m² | 81.5 % | 79.8 % | 4.1 % | pressed flat, one side broken away |
| PHerc. 0257 | 106 | 1.23 m² | 0.04 m² | 63.1 % | 86.6 % | 9.2 % | core destroyed |
| PHerc. 0268 | 162 | 3.06 m² | 0.09 m² | 47.7 % | 75.6 % | 7.9 % | one dense block, only its rim is clear |
| all | 2,195 | 27.0 m² | 4.6 m² | | | | |

Every number here comes from a script in [bench](bench).

## How it works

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
8. **Laying flat.** Papyrus hardly stretches, so the rows are put side by side in the way that
   keeps all lengths. Where a piece has broken away the gap counts as the way around the axis, so
   what lies beyond it keeps its place. This is done for 288 slices at a time; where two such parts
   do not quite agree the difference fades out over the rows. Then every winding is pulled onto the
   predicted sheet next to it, a few voxels at most, and what does not lie near any sheet is left
   out.
9. **Reading.** The writing faces the axis and begins at the outer end, so the sense of the spiral
   tells which way is up and where a line starts. Every winding goes on a little after it has come
   around, so its end lies on the same papyrus as the beginning of the next one. There the two are
   joined.

## Where it fails

- **Broken papyrus.** Where a gap or a crushed layer runs through the scroll, the count on its far
  side can be off by one, two or three windings. The windings beyond are still whole and in the
  right order, only their number is wrong. PHerc. 1447 has such places.
- **A destroyed or flattened core.** In PHerc. 0191 and PHerc. 0257 the innermost sheets are gone or
  folded over themselves; PHerc. 1299 and PHerc. 0814 are pressed flat. There more windings are
  counted at some heights than at others, while the outer windings keep their numbers all along the
  scroll. Winding 1 is then the innermost one that is found anywhere, and the numbers of the inner
  windings are a guess. [heights.py](bench/heights.py) shows how steady the numbers of a count are.
- **Large folds lying flat.** Where a stack of sheets folds back on itself, a ray along the normal
  meets the same sheets twice. On PHerc. 1447 the numbers jump by four to six across one such fold.
- **It is no better than the surface prediction.** Where the prediction has no sheet for more than
  a few millimetres, the winding has a hole; where it has merged two sheets, one of them is
  missing. The programs in [bench](bench) show how much that is.
- **No guarantee at a single place.** The published numbers are averages. Before a line of text
  hangs on one winding, look at the cross-section.

## With the spiral fit

The [spiral fit](https://github.com/ScrollPrize/villa/tree/main/spiral-fitting) follows what people
have traced and counted, and for most scrolls nobody has. `sheetwalk patches` cuts the sure parts of
all windings into patches, each with points on it that tell the number of its winding. With what
`make` has written before, that is everything the fit asks for, and its importer takes it as it is:

```sh
sheetwalk patches PHerc1447 PHerc1447 --z 12864 13440     # after `make` and `unroll`
sheetwalk lasagna PHerc1447 PHerc1447 --z 12864 13440     # the part of the Lasagna arrays it reads
ingest="vc_object_ingest --db PHerc1447.vcobj --author me --derive-uuids $(uuidgen) \
    --volume-uuid 20250521151220 --scale-factor 1"
$ingest --tag spiral-outer-shell --surface PHerc1447/outer_shell
$ingest --surface PHerc1447/patches
for points in abs_winding relative_windings same_windings; do
    $ingest --point-collections PHerc1447/$points.json
done
FIT_SPIRAL_CONFIG_OVERRIDES='{"z_begin": 12864, "z_end": 13440}' \
    python fit_spiral.py --inputs PHerc1447/spiral-inputs.json --object-store PHerc1447.vcobj
```

We have no GPU, so we tried this on two processor cores with settings to match: 5,000 steps instead
of the usual 30,000, a flow field half as fine, fewer samples per step and a higher learning rate
([small_fit.json](bench/small_fit.json)). The fit knew nothing but the files of sheetwalk, the
Lasagna volume and the published axis. This is how it did on slices 15,264 to 15,840 of PHerc.
Paris 4, by the same judge as above:

| | patches: on it | right | nearest | fibres: on it | right | nearest |
|---|---:|---:|---:|---:|---:|---:|
| spiral fit with the files of sheetwalk alone, 5,000 steps | 66.5 % | 63.1 % | 73.4 % | 51.8 % | 40.8 % | 62.1 % |
| spiral fit with the published rays alone, 5,000 steps | 46.1 % | 20.6 % | 39.1 % | 50.6 % | 24.3 % | 41.4 % |
| published fit, 41,000 steps, with these patches and fibres among its inputs | 76.7 % | 75.3 % | 93.9 % | 56.1 % | 50.9 % | 85.4 % |
| the windings of sheetwalk themselves | 93.6 % | 88.1 % | 91.8 % | 66.5 % | 55.1 % | 74.5 % |

The first two rows differ in nothing but the files. It is the patches and their numbers that do it:
with our rays alone the same fit did no better than with the published ones.

## Other scrolls, other detectors

A scroll that is not in the list can be described in a JSON file with the fields of
[scrolls.json](sheetwalk/scrolls.json): all it takes is a surface prediction, a Lasagna volume in
the same frame, and for the pictures the scan and, where there is one, a 3D ink map.

`read --ink` uses [Argus V3](https://huggingface.co/ruiconte/argus-v3). It reads a square centimetre
in 10 seconds on four processor cores that know bfloat16 (AVX-512 or AMX), and in 38 seconds on the
older ones that GitHub lends out. `--stride 192` saves up to half of that and shows nearly the same.
Neighbouring windings share most of what has to be fetched from the scan, so give `read` many of
them at once: one whole winding of PHerc. Paris 4 needs about 30 GB, four of them together 42 GB.

`--detector reader-v5` takes the 3D part of [Reader
V5](https://huggingface.co/domenicor046/reader-v5) instead, which is four times as slow and made for
scrolls no detector has been trained on. Any other weights of the same two networks, such as the
team's `ink_9um` models or Reader V4, can be given as a file or an address. `--control` reads every
winding a second time with its layers in reverse order: what still shows then is no ink.

**The scans of 23 December.** The team is making its scans anew from the raw images, with a better
model of the scanner and finer detail (`vctomo` in their names). A place in such a volume is not
where it was in the old one, in which all predictions, published segments and windings lie: the
slices begin up to 77 voxels earlier and are 0.3 % closer together.
[new_scans.json](docs/new_scans.json) tells for ten scrolls of our list where every point has
gone, for half of the places to less than a voxel. Where the team has published its own map, for
the volume of PHerc. 0125 of 2 December, ours differs from it by a quarter of a voxel.
[newscan.py](bench/newscan.py) has measured this, and takes any surface along, one of ours or of
anybody else:

```sh
python bench/newscan.py move PHerc0813 PHerc0813/windings/w036 w036_new
```

## Earlier work

- The [spiral fit](https://github.com/ScrollPrize/villa/tree/main/spiral-fitting), the store format
  and the [winding model](https://huggingface.co/scrollprize/winding_model_9um) that fills it for
  Paris 4 are by the Vesuvius Challenge team, and so are the m7 surfaces and the Lasagna volumes
  this program reads, the 3D ink map that it shows, and the design of the ink network.
- The ink is read with [Argus V3](https://huggingface.co/ruiconte/argus-v3) by ruiconte, which goes
  on from [Reader V3](https://github.com/DomRusso2/reader-v3) by Domenico Russo, or with his
  [Reader V5](https://github.com/DomRusso2/reader-v5).
- [lattice-unroll](https://github.com/mrwatts88/lattice-unroll) by Matt Watts gives whole surface
  tracks an integer winding with exact minimum cuts, on a laptop. The idea of cutting is the same;
  here the nodes are the crossings of rays, and a second volume has a say in every gap.
- [windcon](https://github.com/praysimanjuntak/windcon) by Pray Apostel finds paths that stay on one
  winding and shows how much such constraints help a fit.
- [winding-field](https://github.com/LimeGS/winding-field) by Leonel Wainer and
  [HercUnwrap](https://github.com/jimmylomro/hercUNet) by Jaime Lomeli-Rodriguez are other ways to a
  winding number at every place, [HerculeX](https://github.com/adambetka2/HerculeX) by Adam Betka
  another way to surfaces without a GPU.
- The minimum cut algorithm is the one of Y. Boykov and V. Kolmogorov, *An experimental comparison
  of min-cut/max-flow algorithms for energy minimization in vision*, IEEE PAMI 26(9), 2004.

## Who wrote this

The code, the measurements and this text were made by an AI, Claude by Anthropic, at the request
of the owner of this repository. No human has read the code line by line, so judge it by the
numbers above: the scripts in [bench](bench) reproduce them.

## Licence

The code is under the [MIT licence](LICENSE). What it makes, and the pictures on this page, are
derived from the open data of the [Vesuvius Challenge](https://scrollprize.org/data) and carry its
licence, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Whoever uses them should
cite:

> Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul
> Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey,
> Youssef Nader, C. Seth Parker, W. Brent Seales. *Vesuvius Challenge - CT Scans of Herculaneum
> Papyri*. Vesuvius Challenge.
