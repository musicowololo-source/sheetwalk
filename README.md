# sheetwalk

**Unrolls a whole Herculaneum scroll on an ordinary computer: from the public scan to pages one
can read, in three commands. No GPU, no earlier fit, no annotations. A fourth command gives villa's
spiral fit everything it asks for.**

![The last three columns of PHerc. Paris 4](docs/end_of_the_book.jpg)

*The end of PHerc. Paris 4: its last three columns, 24 cm of papyrus on windings 17 to 9, joined
and laid flat here, from the upper edge to the lower one. οὔτε καθόλου περὶ ἡδονῆς, "nor about
pleasure in general", stands in the fourth and fifth line of the middle column, where the [edition
of 2024](https://www.iris.unina.it/handle/11588/985203) has it. On the right the text ends with a
sign in the margin, and the rest of the papyrus is blank. These surfaces were found without
anything that people have traced. The ink on them is the 3D ink map that the Vesuvius Challenge
team has [published](https://scrollprize.org/data_browser/PHercParis4) for this scroll. Drawing it
takes less than a minute (`read --windings 9 17 --join --map --pixel 38.4`).*

![All of PHerc. Paris 4 as one sheet, with its text](docs/whole_text.jpg)

*All of it, two hours after the first command on four processor cores: the 136 windings joined to
one sheet of 14.2 m, the way it lay before it was rolled, with a column of text every 7.9 cm. It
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
three minutes and 4 GB. `sheetwalk scrolls` lists the 21 scrolls it knows by name, among them the 13
of the grand prize. Its tests pass on Linux, on Windows and on a Mac.

### Or take the finished windings

![19 scrolls as sheets of papyrus, all at one scale](docs/all_scrolls.jpg)

*All windings of 19 scrolls, each of them joined to one sheet the way it lay before it was rolled,
all at the same scale and broken into lines. Every sheet begins with the outer end at the upper
left.*

They are in the
[release](https://github.com/musicowololo-source/sheetwalk/releases/tag/scrolls-1.0.0): 20.8 m² of
papyrus as tifxyz surfaces, ready to render or to look for ink on. What the scrolls are like
differs a lot, and so does the result: the [table](#all-scrolls) tells how far to trust each of
them, and [windings.csv](docs/windings.csv) where to begin, for each of the 2,092 windings how
much of it is sure and where its surest 2 × 2 cm lie. With the count beside the windings all
commands work on them as if they had been made here:

```sh
release=https://github.com/musicowololo-source/sheetwalk/releases/download/scrolls-1.0.0
curl -L "$release/PHerc0332-{windings,count}.tar.xz" -o "#1.tar.xz"
tar -xJf windings.tar.xz; tar -xJf count.tar.xz
sheetwalk read PHerc0332 PHerc0332 --windings 40 41 --ink
```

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

*What it draws, here the upper 11 cm of winding 36, 7 cm wide. οὐ μὴν προχείρως can
be read in the third line and τρίτον in the sixth; the rest is for papyrologists. The detector was
partly trained on this scroll, the surface was not.*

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
| right, or able to say where it is not | as good as the published fit by the rows that people counted, although the fit was given these rows; a confidence at every point, with which the surest 80 % of all points on patches are right to 93.3 % |
| fast enough for whole scrolls | two hours for PHerc. Paris 4, 18,948 slices, on four processor cores |
| easy to check | every winding is a surface that opens in VC3D, with its confidence at every point |
| of use to a global fit | rays, sure patches with the number of their winding, numbered rows, strips, axis and outer shell in the formats that the spiral fit reads. In a small fit on 576 slices of PHerc. Paris 4 (5,000 steps on two processor cores, no surface tracks) these files alone put 73.4 % of the traced patches nearest to the right winding, the rays of the team's winding inference model alone 39.1 % |

| folder `p4` | |
|---|---|
| `windings/w001` ... | every winding as a tifxyz surface, one point every 18 voxels, laid flat the way the papyrus was before it was rolled: from row to row it goes along the scroll, from column to column along the papyrus, and lengths and angles are kept. It opens in VC3D and renders with `vc_render_tifxyz`. `confidence.tif` tells at every point how sure its number is, in percent |
| `read/` | the papyrus and its ink in the direction of reading, 9.4 um per pixel, and as `page` the one on the other. With `--join` consecutive windings also as one strip, made smaller where it would get too large: a line of text runs on from one winding to the next. With `--overview` all windings in one small picture, with `--overview --join` as one sheet; there `--ink` shows all ink that was read before |
| `patches/`, `abs_winding.json` | the sure parts of all windings, cut into patches for the spiral fit, and points on them with the number of their winding |
| `winding_inference/` | the counted rays, in the format of villa's exporter: what the spiral fit asks for in its default mode. The team has published such a store for PHerc. Paris 4, windcon one for PHerc. 0332 and windsync some for six scrolls. Three more arrays give the winding of every crossing, how firm it is, and where four recounts put it |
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
within 4 voxels. Where the sheets lie as close together as here, some surface is near any place at
all. So every judge asks a second time, after moving each point by 10 to 60 voxels in a random
direction across the scroll. What comes out by chance in this way stands in brackets, here and in
all tables below.

| | | on it | right | nearest |
|---|---|---|---|---|
| 21,141 patches \*, 2,000,000 points | sheetwalk | **93.2 %** (55) | **80.6 %** (23) | 84.0 % (41) |
| | published fit | 73.4 % (52) | 67.9 % (23) | **87.5 %** (45) |
| 645 fibres \*, 595,130 points | sheetwalk | **68.6 %** (59) | 46.2 % (20) | 62.5 % (32) |
| | published fit | 55.7 % (59) | **48.6 %** (21) | **81.0 %** (37) |
| 125 strips, 5,413 points | sheetwalk | **95.7 %** (47) | **93.6 %** (35) | **97.0 %** (70) |
| | published fit | 76.4 % (48) | 71.9 % (33) | 89.8 % (65) |

`nearest` asks for less: the nearest winding, up to 20 voxels away, is the right one. There the
fit is better on patches, and on fibres by far. Its windings are smoother and keep their order
through bad places, but they often run beside the sheet; those of sheetwalk lie on it, which is what
a rendering needs. Of all points on them 82.9 % (50) lie on a predicted sheet, of those of the fit
48.7 % (42), and 97.0 % (58) of the predicted sheets have a winding, with the fit
63.7 % (54). In exchange 12.7 % of our points share their
sheet with another winding, where the numbers do not fit the papyrus; with the fit it is 6.5 %.

![Two windings of PHerc. Paris 4 on the published fit and on sheetwalk](docs/fibres.jpg)

*The papyrus itself on two windings, between slices 11,600 and 15,000, drawn from the scan in the
same way for both. Where a surface leaves its sheet it runs through the gap beside it and is
black. Where it cuts across many sheets their edges show like the grain of wood, as near both ends
of winding 90 of the fit. White is where sheetwalk has no surface.*

**Is the ink on the surface?** sheetwalk does not look at the 3D ink map when it unrolls, so this
is one more check. Of all ink in the map, all along the scroll, so much has a winding nearby:

| ink with a winding within | 4 voxels | 6 voxels | 10 voxels |
|---|---:|---:|---:|
| sheetwalk | **65.8 %** (55) | **82.0 %** (73) | **92.3 %** (88) |
| published fit | 57.1 % (54) | 75.0 % (72) | 89.7 % (88) |

The windings lie so close together that chance alone does much here. Beyond it sheetwalk has 11.2
points more within 4 voxels, the fit 3.2. A third of what the map calls ink is still farther than
that from any of our windings; how much of it is writing we have not looked into.

![The published fit and sheetwalk, side by side](docs/side_by_side.jpg)
*z = 15,552, half-way between the axis and the edge in four fixed directions. Left the scan, in
the middle the published fit, right sheetwalk. Equal colours mean equal numbers, after one shift
for the whole slice, because the two begin to count at different sheets.*

**It knows where it is unsure.** Every scroll is counted five times, four of them with the weight of
all evidence changed by chance. Where little holds a number it comes out differently. This gives
every point of a winding a confidence, `confidence.tif`:

| right, if one keeps the surest | 100 % | 90 % | 80 % | 70 % | 50 % | 30 % |
|---|---:|---:|---:|---:|---:|---:|
| patches | 88.4 % | 91.6 % | 93.3 % | 94.0 % | 94.5 % | 93.5 % |
| fibres | 67.3 % | 69.6 % | 72.0 % | 74.5 % | 79.9 % | 84.8 % |

The three numbers of the formula behind it were fitted on slices 8,448 to 11,520. The same
recounts decide what goes into `relative_windings.json`: two sheets stay in one row only where all
five counts agree on the distance between them. Of all pairs of sheets in the rows that people
counted 84.1 % have the right distance, of those on which the counts agree 87.1 %.

**By 8,376 patches on 14 scrolls.**
[ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) by Samir Lerognon holds small
surfaces from 28 scrolls, about 4 mm wide, each of them traced on one sheet. sheetwalk has never
read them, and nothing was tuned on these scrolls. `on it` is again the share of their points that
have one of our windings within 4 voxels, `one winding` the share of these that have the same
winding as the rest of their patch, and `where sure` the same for the points to which sheetwalk
gives a confidence of 80 % or more ([atlas.py](bench/atlas.py)):

| scroll | patches | on it | one winding | where sure |
|---|---:|---:|---:|---:|
| PHerc. 0139 | 1,178 | 96.1 % (53) | 94.9 % (62) | 97.6 % (64) |
| PHerc. 0800 | 2,022 | 89.3 % (52) | 94.9 % (73) | 98.9 % (76) |
| PHerc. 1447 | 1,477 | 88.9 % (54) | 95.9 % (74) | 98.5 % (77) |
| PHerc. 0358 | 86 | 88.7 % (59) | 91.4 % (58) | 97.7 % (60) |
| PHerc. 1203 | 812 | 87.4 % (58) | 91.0 % (64) | 98.1 % (68) |
| PHerc. 0191 | 68 | 87.4 % (59) | 88.6 % (61) | 96.9 % (65) |
| PHerc. 0343 | 67 | 86.9 % (59) | 92.3 % (68) | 97.8 % (68) |
| PHerc. 0211 | 103 | 86.1 % (56) | 92.6 % (64) | 98.8 % (70) |
| PHerc. 0826 | 618 | 84.1 % (54) | 89.2 % (69) | 97.5 % (73) |
| PHerc. 0257 | 44 | 82.7 % (64) | 75.7 % (50) | 96.9 % (56) |
| PHerc. 1545 | 685 | 81.6 % (58) | 87.7 % (66) | 98.2 % (73) |
| PHerc. 0813 | 580 | 79.8 % (56) | 87.2 % (64) | 97.3 % (70) |
| PHerc. 0268 | 22 | 77.9 % (55) | 75.4 % (70) | 97.6 % (89) |
| PHerc. 0814 | 614 | 55.8 % (39) | 84.6 % (60) | 97.5 % (68) |
| all | 8,376 | 85.8 % (53) | 92.5 % (68) | 98.3 % (72) |

So the confidence means the same on every one of these scrolls: where it is high, the winding stays
on its sheet. What such small patches cannot tell is whether the number of the winding is right from
one end of the scroll to the other.

**Beside windings that someone else has made.** The team has fitted whole spirals to PHerc. Paris 4
and PHerc. 0332. [HerculeX](https://github.com/adambetka2/HerculeX) by Adam Betka has laid out [14
scrolls](https://huggingface.co/datasets/broekzak/herculex_sheets), ten of them also here, each as one
strip joined from tens of thousands of pieces; where the pieces join, and their order along the roll,
are approximate, says its page. On 21 December GreenTomato5
[published](https://huggingface.co/datasets/GreenTomato5/herculaneum-winding-meshes) PHerc. 1451,
a quarter of PHerc. 0814, and PHerc. 0841, which is not on our list. They are turned so that the
fibres run straight, and the letters one can see on them have been labelled. How well they follow
the sheets can be compared in PHerc. 0814, where the team has published the way from one scan to
the other. On the 61 patches of ATLAS-15k where both have a winding, 90.6 % (64) of all points lie
within 4 voxels of one of ours and 90.1 % (61) of these on one and the same; with theirs it is
61.5 % (50) and 66.1 % (55), and no shift of theirs as a whole makes it better
([others.py](bench/others.py), then [atlas.py](bench/atlas.py)).

**PHerc. 0139, by 37 published windings.** Nothing was tuned on this scroll. The published
windings cover slices 800 to 7,700. Of the points on them 88.1 % (55) have one of our windings
within 4 voxels. With one shift for the whole scroll, because the first number is a matter of
choice, it is the right winding for 84.7 % (17) of these, and the right one or its neighbour for
97.8 % (51). Left out are places where two of the published windings run on the same sheet, 16.3 %
of their area.

**By letters that were read there before.** Three of this autumn's First Letters prizes went to
scrolls of our list: [PHerc. 343](https://github.com/Nieuwlaar/pherc343-first-letters) by Erwin
Nieuwlaar, [PHerc. 211](https://scrollprize.substack.com/p/first-letters-emerge-from-pherc-211) by
Priyank Aranke, and [PHerc. 358](https://github.com/l-pommeret/pherc0358-first-letters) by The
Greek Library Team, Jules Deret, Thibault Wagret and Luc Pommeret. Their surfaces were made for
one place each: the first two began as a spiral fit on a GPU, the second was then refined by hand,
and scripts followed the third through a fold. sheetwalk knew nothing of this. On its windings one
detector that everybody can download sees the same letters in the same places:

![Three lines of PHerc. 211 on the winner's surface and on ours, with the control](docs/three_lines.jpg)
*PHerc. 211, three lines on 5.6 cm. Top: the published surface, with the ink picture that was published
along with it. Middle: windings 19 and 18 of sheetwalk, cut out of its unrolling of the whole scroll
just as they are and moved into the frame of that surface, so that one can compare them. In the second
line stands καὶ ... τῆι διαφ..., as the papyrology team of the Vesuvius Challenge reads it. Bottom: the
control, with the layers in reverse order. The correlation of our ink with the published picture is
0.79, that of the control 0.03. Argus V3 made all three; it was not trained on this scroll.*

![Four lines of PHerc. 358 on the winners' surface and on ours, with the control](docs/four_lines.jpg)
*PHerc. 358, 3.0 × 2.2 cm of the four lines in which the winners read λόγον οὐ, the second one here. Left their
picture, made with Reader V3. In the middle windings 35 and 36 of sheetwalk, read with Argus V3, on the
right the control. The correlation is 0.73, that of the control 0.00. This is the hardest of the three:
the sheet is crumpled there, and ours has holes and bad spots where theirs has none.*

![A line of PHerc. 343 on the winner's surface and on ours, with the control](docs/known_line.jpg)
*PHerc. 343, πᾶν τὸ γινόμε\[νον, in the same order as PHerc. 211. The line runs across windings 21 and 20,
and the seam between the two goes through the first O. The correlation is 0.77, that of the control
0.11. Argus V3 was trained on another piece of this scroll, not on this one. In all these pictures grey is where there is no surface, or where ours lies more
than 6 voxels beside the published one.*

We knew where to look. That a detector shows letters on these windings where nobody has read any
is not shown here.

**Where to look first.** One can ask the other way round: would our windings have led to these
places? Take all papyrus of a scroll in the order of how much of the 2 × 2 cm around it is sure.
Nothing in that knows of ink. The published pieces then have their turn after so much of the
papyrus, where by chance it would be 50 % ([index.py](bench/index.py) `--turn`):

| where letters were read | on winding | after | on winding | after |
|---|---:|---:|---:|---:|
| PHerc. 211 | 19 | 1.1 % | 18 | 1.3 % |
| PHerc. 343 | 21 | 14.6 % | 20 | 12.4 % |
| PHerc. 358 | 35 | 14.9 % | 36 | 29.5 % |

So [windings.csv](docs/windings.csv), which names the surest place of every winding, is a good
list to begin with.

For the line of PHerc. 343 this is all it takes, on four processor cores in half an hour, and the
ink in another quarter of one (counted in this slice alone, the two windings are 23 and 22):

```sh
sheetwalk make   PHerc0343 p343 --z 9408 11136
sheetwalk unroll PHerc0343 p343 --z 9408 11136
sheetwalk read   PHerc0343 p343 --z 9408 11136 --windings 22 23 --ink --control --join
```

### All scrolls

Where nobody has traced anything, only the scan can be asked: how much of the windings lies on a
predicted sheet, and how many of the predicted sheets have a winding. These 19 scrolls were
counted from end to end on GitHub's own machines, four processor cores each, all their windings
laid flat there ([PHerc.
0268](https://github.com/musicowololo-source/sheetwalk/actions/runs/51592228744), [all
others](https://github.com/musicowololo-source/sheetwalk/actions/runs/51578555073)), and the loose
pieces of torn ones put in place and everything judged by [one
run](https://github.com/musicowololo-source/sheetwalk/actions/runs/51631105612) of the code of the
release (the logs of the counts are
[here](https://github.com/musicowololo-source/sheetwalk/actions/runs/51457015525),
[here](https://github.com/musicowololo-source/sheetwalk/actions/runs/51511118432),
[here](https://github.com/musicowololo-source/sheetwalk/actions/runs/51511342226),
[here](https://github.com/musicowololo-source/sheetwalk/actions/runs/51519660183) and
[here](https://github.com/musicowololo-source/sheetwalk/actions/runs/51521390023)). `sure` is the
papyrus on which the confidence is 80 % or more, and it tells best how far to trust a scroll. In
brackets again what it is by chance:

| scroll | windings | papyrus | sure | on a sheet | sheets that have a winding | shared with another winding | |
|---|---:|---:|---:|---:|---:|---:|---|
| PHerc. MAN B | 115 | 0.48 m² | 0.35 m² | 90.3 % (45) | 91.2 % (43) | 3.8 % | windings from 80 on are a piece beside the roll |
| PHerc. 0332 | 67 | 0.17 m² | 0.09 m² | 88.3 % (50) | 97.3 % (53) | 7.8 % |  |
| PHerc. 0139 | 129 | 1.31 m² | 0.60 m² | 81.2 % (50) | 95.7 % (59) | 12.6 % |  |
| PHerc. 1447 | 119 | 1.23 m² | 0.54 m² | 78.7 % (47) | 86.7 % (49) | 5.6 % | a large fold lies flat in it |
| PHerc. Paris 4 | 136 | 1.98 m² | 0.83 m² | 80.8 % (49) | 96.7 % (58) | 11.8 % |  |
| PHerc. 1451 | 91 | 0.47 m² | 0.19 m² | 85.1 % (51) | 96.0 % (56) | 9.8 % |  |
| PHerc. 0800 | 156 | 2.24 m² | 0.67 m² | 67.1 % (40) | 87.4 % (47) | 5.2 % |  |
| PHerc. 0826 | 77 | 0.70 m² | 0.16 m² | 78.4 % (46) | 86.6 % (48) | 5.6 % |  |
| PHerc. 1203 | 103 | 1.14 m² | 0.22 m² | 73.3 % (45) | 89.3 % (52) | 6.8 % |  |
| PHerc. 0211 | 94 | 1.12 m² | 0.20 m² | 71.9 % (46) | 87.9 % (53) | 6.7 % |  |
| PHerc. 0343 | 146 | 1.20 m² | 0.21 m² | 70.3 % (44) | 87.0 % (51) | 6.0 % |  |
| PHerc. 0814 | 80 | 0.74 m² | 0.10 m² | 72.3 % (47) | 80.5 % (49) | 6.6 % | pressed flat |
| PHerc. 1545 | 92 | 1.04 m² | 0.14 m² | 73.4 % (47) | 88.4 % (54) | 6.2 % |  |
| PHerc. 0191 | 111 | 1.58 m² | 0.20 m² | 65.3 % (43) | 83.3 % (52) | 6.2 % | core destroyed |
| PHerc. 0358 | 145 | 1.23 m² | 0.15 m² | 68.0 % (45) | 90.7 % (58) | 11.3 % |  |
| PHerc. 0813 | 111 | 1.22 m² | 0.13 m² | 68.6 % (45) | 84.7 % (53) | 7.5 % |  |
| PHerc. 1299 | 51 | 0.13 m² | 0.01 m² | 80.6 % (48) | 75.1 % (39) | 2.3 % | pressed flat, one side broken away |
| PHerc. 0268 | 163 | 1.78 m² | 0.10 m² | 46.7 % (32) | 61.3 % (37) | 3.3 % | one dense block, only its rim is clear |
| PHerc. 0257 | 106 | 1.09 m² | 0.06 m² | 60.5 % (40) | 83.5 % (52) | 6.0 % | core destroyed |
| all | 2,092 | 20.8 m² | 5.0 m² | | | | |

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

   ![A torn winding of PHerc. 0268, its pieces scattered over three turns and then in their places](docs/torn.png)

   *Winding 143 of PHerc. 0268, a scroll pressed to one dense block, before and after its loose pieces
   were put where they belong.*
10. **Reading.** The writing faces the axis and begins at the outer end, so the sense of the spiral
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

The [spiral fit](https://github.com/ScrollPrize/villa/tree/main/spiral-fitting) does best with what people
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
| spiral fit with the rays of the team's winding inference model alone, 5,000 steps | 46.1 % | 20.6 % | 39.1 % | 50.6 % | 24.3 % | 41.4 % |
| published fit, 41,000 steps, with these patches and fibres among its inputs | 76.7 % | 75.3 % | 93.9 % | 56.1 % | 50.9 % | 85.4 % |
| the windings of sheetwalk themselves | 93.8 % | 88.4 % | 92.1 % | 65.9 % | 54.7 % | 74.7 % |

Neither of the first two rows had the surface tracks that villa's fit can also read; with them and with
rays of the team's model [windcon](https://github.com/praysimanjuntak/windcon/tree/main/experiments/annotation_free)
has fitted all of PHerc. 0332 without annotations. The first two rows differ in nothing but the files. It is the patches and their numbers that do it:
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
  on from [Reader V3](https://github.com/DomRusso2/reader-v3) by Domenico Russo, or with
  [Reader V5](https://github.com/DomRusso2/reader-v5) by the same author.
- [lattice-unroll](https://github.com/mrwatts88/lattice-unroll) by Matt Watts gives whole surface
  tracks an integer winding with exact minimum cuts, on a laptop. The idea of cutting is the same;
  here the nodes are the crossings of rays, and a second volume has a say in every gap.
- [windcon](https://github.com/praysimanjuntak/windcon) by Pray Apostel finds paths that stay on one
  winding, shows how much such constraints help a fit, and was the first to [fit a whole
  scroll](https://github.com/praysimanjuntak/windcon/tree/main/experiments/annotation_free), PHerc.
  0332, without any annotation of it, from surface tracks and rays of the team's winding model, on a GPU.
- [winding-field](https://github.com/LimeGS/winding-field) by Leonel Wainer and
  [HercUnwrap](https://github.com/jimmylomro/hercUNet) by Jaime Lomeli-Rodriguez are other ways to a
  winding number at every place.
- [HerculeX](https://github.com/adambetka2/HerculeX) by Adam Betka lays out whole scrolls on a laptop
  too, and did so before us: it numbers the sheets slab by slab, also with exact minimum cuts and with
  several counts, joins the slabs, and has published [14 scrolls](https://huggingface.co/datasets/broekzak/herculex_sheets)
  as one strip each. [ScrollFiesta](https://github.com/Hob3rMallow/scrollfiesta_public) by Ben Kyles
  unwraps large regions or whole scrolls in one go. Here a scroll is counted as a whole, every winding
  is a surface of its own, with its number and a confidence at every point, and both are checked against
  what people have traced.
- [vesuvius-eligible-meshes](https://github.com/pscamillo/vesuvius-eligible-meshes) by pscamillo holds
  618 pieces of windings on eight of these scrolls, from small spiral fits. Others have rendered them
  and searched them for ink, which shows how much such surfaces are wanted.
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
