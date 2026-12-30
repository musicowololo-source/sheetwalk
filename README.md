# sheetwalk

**The windings of a whole Herculaneum scroll, each as one flat, numbered surface with a confidence at
every point. On an ordinary computer: no GPU, no earlier fit, no annotations. 21 scrolls are done, all 13
of the 2027 Grand Prize among them, and [ready to
download](https://github.com/musicowololo-source/sheetwalk/releases/tag/scrolls-1.1.0).**

![21 scrolls as sheets of papyrus, all at one scale](docs/all_scrolls.jpg)

*2,278 windings of 21 scrolls, 23.3 m² of surface. Each scroll is joined to one sheet the way it lay
before it was rolled, all at one scale and broken into lines. Every sheet begins with the outer end at
the upper left.*

| | |
|---|---|
| **New here** | the windings one by one, each from end to end of its scroll, with its number, and at every point how sure that number is |
| **Letters** | on PHerc. 0125, a scroll of the Grand Prize, open detectors show lines on nine neighbouring windings, a sheet of 1.0 m, and at the clearest places whole lines of [shapes of Greek letters](#letters-on-pherc-0125), five detectors alike |
| **Used by others** | [scrollread](https://github.com/phantom755/scrollread) by phantom755 has looked for ink on all 2,092 windings of our first release. Where people have marked the ink, it finds it on our windings nearly as well as on the surfaces that they traced by hand. [ArcheyChen](https://github.com/ArcheyChen/herculaneum-first-pass-sheets) has unrolled eight more scrolls with sheetwalk: 962 windings, 8.1 m². [winding-join](https://github.com/phantom755/winding-join), by phantom755 too, makes one surface of two neighbouring windings of ours where a passage crosses from one to the other. [lighter-scroll-work](https://github.com/samuelemuccio/lighter-scroll-work), by samuelemuccio, turns our 67 windings of PHerc. 0332 into training labels in 30 seconds. [jury](https://github.com/RaduGoga/jury) by RaduGoga joins our count with those of three others ([more](#how-right-is-it)) |
| **How right** | by 10,153 patches of [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) on 16 scrolls: where the confidence is 80 % or more, 98.2 % of the points have the winding of the rest of their patch (by chance 73 %). That is nearly a quarter of the papyrus, and the files say which |
| **Beside the team's spiral fit** | measured by another author: [spiral-fit-repair](https://github.com/TAUIL-Abd-Elilah/spiral-fit-repair) follows 92 m of fibres that people traced on three scrolls. A fibre runs in one sheet; of their length 45 % stays within a quarter of a winding with sheetwalk, 35 % with a fit by the team's recipe, which is behind on each of the nine parts. Between published segments of PHerc. 0139 that lie 35 windings apart our count is right on 91 % of the lines, that of the fit on none ([more](#how-right-is-it)) |
| **Beside HerculeX** | on the ten scrolls that both have, 84.7 % of the points of such patches lie within 4 voxels of one of our windings (82.5 to 86.3, by chance 54 %), 70.3 % within 4 voxels of its strip (68.3 to 72.2, by chance 43 %) |
| **Beside the team's winding model** | on rows of sheets that people counted on PHerc. Paris 4, our number is right for 93.5 % of 3,317 pairs (90.0 to 96.2, by chance 23 %), the model's for 86.7 % (83.0 to 89.8), and as often as ours where three or more of its rays agree. These are its published rays, of the model of August as far as we can tell; [ToukoUrsin](https://github.com/ToukoUrsin/wsm-v3-bridge) finds the one of December level with them on neighbouring windings. Both know this scroll |
| **Beside turncount** | on 2 million points of patches that people verified on PHerc. Paris 4, the right winding lies within 4 voxels for 80.6 % with ours (by chance 23 %), for 54.1 % with its turns (17 %). On the rows that people counted both numbers are right equally often, and where the two agree and `certify` confirms both, for 99.9 % of 6,301 pairs ([more](docs/how_right.md#beside-turncount)) |
| **Beside other new programs** | measured by another author: on hand-traced segments at two heights of PHerc. Paris 4 that [SpiraFolia](https://github.com/saksham-loonker/SpiraFolia) had not used for its settings, 97.9 and 96.5 % of the points with a surface lie on the right turn with sheetwalk, 95.1 and 93.6 % with its own program, 94.3 and 93.9 % with turncount. On PHerc. 0139 its own is ahead, 91.5 to 88.8 % ([more](#how-right-is-it)) |
| **Open one** | [in VC3D, in five steps](#open-a-winding-in-vc3d); its own renderer draws them as they are, tried on three scrolls |
| **Begin here** | [the surest place of every winding](docs/windings.csv), and the [table of all scrolls](#all-scrolls) |
| **Make them yourself** | [four commands](#the-commands); PHerc. Paris 4 takes two hours on four processor cores |
| **For the spiral fit** | numbered patches, rows, strips, rays, axis and shell, [as villa reads them](#with-the-spiral-fit); for PHerc. 0125 also [rows on which two programs agree](docs/how_right.md#beside-turncount) |
| **Where it fails** | [where papyrus is broken, crushed or folded back](#where-it-fails) |

![One place of PHerc. 0813: a winding laid flat, the scan cut there with our windings, and with the sheet of HerculeX](docs/one_place.jpg)

*PHerc. 0813, 6 mm wide. Left: winding 24 laid flat, with the fibres of the papyrus; the dashed line is
the height of the cut. Middle: the scan cut there, with our windings, winding 24 as the thick line. Right:
the same cut with the sheet of HerculeX. White dots: patches of ATLAS-15k, which sheetwalk has never read.
The place was chosen by rules, not by its looks: the scroll on which the two differ by nearly as much as on
all ten, the slice and the window with the most patches, and the winding nearest to the middle of the window
([one_place.py](bench/one_place.py)). The cut holds a fold: there our windings turn sharply round the tips of the
gaps, and nobody has checked by hand whether each of them stays on one sheet; the lines of HerculeX end.*

## Letters on PHerc. 0125

![Lines of PHerc. 0125 with shapes of Greek letters: large the ink, small the papyrus, one detector alone and the control](docs/pherc0125_five.jpg)

*Lines of PHerc. 0125, on windings 46, 41, 42, 48 and 47. Large the ink in the team's scan of 23 December, the mean of five
public detectors, [Argus V3](https://huggingface.co/ruiconte/argus-v3), [Reader
V4](https://huggingface.co/domenicor046/reader-v4), [Reader V5](https://huggingface.co/domenicor046/reader-v5),
[Studio](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt) and [Rectina
m6](https://huggingface.co/evilaliv3/rectina); small, a third as large, the papyrus, the ink by Studio alone, and the control,
for which the detectors were shown the layers in reverse order. Studio, the network behind the First Letters of PHerc. 211,
sees 1.2 mm of the papyrus at a time, less than half a letter, and so cannot make one up. Rectina m6 we asked only when the
places had been chosen; its ink correlates with the mean of the others with 0.87 to 0.91. All five came out before this scan
did, and none names this scroll among those that it learned from.*

![Windings 49 to 41 of PHerc. 0125 joined to one sheet of 1.0 m, the ink on the papyrus](docs/pherc0125_sheet.jpg)

*Windings 49 to 41 laid flat and joined to one sheet of 1.0 m, with the ink that Argus V3 finds. The frames show where the
lines above and other clear places lie. The wide dark patches show in the control too and are hardly ink. [Every winding by
itself, larger](docs/pherc0125_windings.md).*

PHerc. 0125 is a scroll of the 2027 Grand Prize. When these pictures went online, on 25 December 2026, we knew of no
published reading of it; on the 28th the [First Letters prize](https://scrollprize.substack.com/p/santa-brought-letters-first-letters)
for this scroll went to the team Urim and Thummim, for letters on an unrolling of their own. On our nine
windings the ink stands in columns of lines, one every 4.9 to 5.7 mm, that run on from winding to winding and end 3 cm
above the lower edge. At 57 of 100 places along the sheet they are clearer than chance makes them there in any
of 1,000 trials, in the control at one. A rule that looks for single clear lines finds 85 of its 108 best places
clearer than the best one in the controls. We are no papyrologists and give no reading. [All pictures, the controls, and
what this does not show](docs/pherc0125.md), and [labels to train a detector
with](docs/pherc0125.md#labels-to-train-with).

## Get the windings

Every scroll is one archive of tifxyz surfaces, 35 to 763 MB, in the
[release](https://github.com/musicowololo-source/sheetwalk/releases/tag/scrolls-1.1.0), ready to render or
to look for ink on. They are not equally good: the [table](#all-scrolls) tells how far to trust each
scroll, [windings.csv](docs/windings.csv) how much of each winding is sure and where its surest 2 × 2 cm lie.

```sh
release=https://github.com/musicowololo-source/sheetwalk/releases/download/scrolls-1.1.0
curl -L "$release/PHerc0332-{windings,count}.tar.xz" -o "#1.tar.xz"
tar -xJf windings.tar.xz; tar -xJf count.tar.xz
```

`PHerc0332/windings/w035` is then one winding, a grid with one point every 18 voxels; its `confidence.tif`
tells how sure the number is at every point, in percent. With the count beside the windings all commands
below work on them as if they had been made here.

### Open a winding in VC3D

1. Get VC3D from the [releases of villa](https://github.com/ScrollPrize/villa/releases).
2. `File > Open Data Catalog...`, choose PHerc. 0332, `Open Sample`. In the list of volumes choose the scan
   `20251211183505`, and set the box `L` beside it to 2.
3. `File > Stores > Import from Folder...`: "tifxyz surfaces", and the folder `PHerc0332/windings/w035`.
4. Press `New` beside "UUID namespace", leave "Bind to the active volume" ticked, and type 1 as "Scale".
5. Click the winding in the list of surfaces. Its confidence comes with it as a channel.

For the other scrolls the [table](#all-scrolls) names the scan, the `L` and a winding to begin with. We took
these steps from the source of VC3D of 21 December 2026 and have not clicked through them ourselves.

This draws a winding without opening anything (where `L` is 0, leave out `#vc-base-scale=2`; full names of
the scans: [scans.md](docs/scans.md)):

```sh
vc_render_tifxyz -s PHerc0332/windings/w035 --scale 1 -g 0 --tif-output w035 -v "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr#vc-base-scale=2"
```

This one we have tried, with the ready-made VC3D of 25 December (`54e1f07`): in the middle of winding 35 of PHerc.
0332, 52 of PHerc. 0813 and 103 of PHerc. Paris 4, on 5,000 × 5,000 pixels each, what VC3D draws and what
sheetwalk reads there correlate by 0.97 to 0.98, and by 0.24 at most when one is 40 pixels aside
([the program](bench/vc3d.py), [the run](https://github.com/musicowololo-source/sheetwalk/actions/runs/51764433264)).

## The text of PHerc. Paris 4

![The last three columns of PHerc. Paris 4](docs/end_of_the_book.jpg)

*The end of the scroll: its last three columns, 24 cm of papyrus on windings 17 to 9. οὔτε καθόλου περὶ
ἡδονῆς, "nor about pleasure in general", stands in the fourth and fifth line of the middle column, where the
[edition of 2024](https://www.iris.unina.it/handle/11588/985203) has it. On the right the text ends with a
sign in the margin, and the rest of the papyrus is blank. These surfaces were found without anything that
people have traced. The ink on them is the 3D ink map that the Vesuvius Challenge team has
[published](https://scrollprize.org/data_browser/PHercParis4) for this scroll.*

![All of PHerc. Paris 4 as one sheet, with its text](docs/whole_text.jpg)

*All of it, two hours after the first command on four processor cores: the 136 windings joined to one sheet
of 14.2 m, with a column of text every 7.9 cm. It ends at the lower right with the columns above. The ink is
drawn darker here.*

## The commands

```sh
pip install git+https://github.com/musicowololo-source/sheetwalk

sheetwalk make    PHercParis4 p4                          # give every sheet its winding number
sheetwalk unroll  PHercParis4 p4                          # write every winding as a flat surface
sheetwalk read    PHercParis4 p4 --overview --join --map  # draw them as one sheet, with the ink
sheetwalk certify PHercParis4 p4                          # mark where a second reading says the same
```

The volumes are read over the network as needed; nothing has to be downloaded first. The first two
commands take two hours and 6 GB of memory for PHerc. Paris 4, the picture three minutes and 4 GB, `certify`
18 minutes and less than 4 GB. `sheetwalk scrolls` lists the 21 scrolls it knows by name, among them the 13
of the grand prize. To try it, take a slice: with `--z 15264 15840` and winding 38 the first letters are there
after nine minutes. [How it works](docs/how_it_works.md) has the method in ten steps and all files that come
out.

**Which numbers hang together.** `certify` reads the surface prediction once more, without the count: from
every point of a winding straight across to the next one. Where no other sheet shows in between and a gap
parts the two, that step is certified. `certificate.tif` in the folder of a winding holds the share of such
lines, in blocks of 0.7 mm, and `certified_windings.json` rows of certified steps for the spiral fit. The
release holds these files for every scroll.

**The ink.** `--map` shows a published 3D ink map; there is one for PHerc. Paris 4. For all other scrolls an
open detector reads the scan itself, without a GPU ([more](docs/how_it_works.md#the-ink)):

```sh
pip install "sheetwalk[ink] @ git+https://github.com/musicowololo-source/sheetwalk"
sheetwalk read PHerc0332 PHerc0332 --windings 40 41 --ink
```

## How right is it?

[All tests in full](docs/how_right.md), scroll by scroll, with the programs that repeat them and what
went against us. In brackets: what comes out by chance, after the points were moved by 10 to 60 voxels
across the scroll. The sheets lie so close together that this is a lot. Ranges hold 95 % of the results when
the rows, or bands of the scrolls, are drawn again.

**Used and measured by others.** [scrollread](https://github.com/phantom755/scrollread) by phantom755 has read all windings
of our first release for ink, 19 scrolls in 10.7 hours on one rented graphics card. "Without them there would be nothing to
read here", it says of them. On our windings of PHerc. 139 it shows again the title that the Vesuvius Challenge has published,
"Philodemus, On Gods, book 8"; its networks had learned from other parts of this scroll. On 19 segments of four scrolls
people have marked the ink. There it compares its reading on our windings with the same on the surfaces that people had
traced, by the average precision (1 would be perfect):

| | PHerc. Paris 4 | PHerc. 139 | PHerc. 814 | PHerc. 1447 |
|---|---:|---:|---:|---:|
| on the windings of sheetwalk | 0.935 | 0.868 | 0.871 | 0.714 |
| on the surfaces traced by hand | 0.949 | 0.896 | 0.908 | 0.693 |

Its detectors had learned from the marks on the first three, so there it shows how well known ink is found again. At 1 to 3 %
of the marked papyrus we have no winding; these places are left out, counted as missed they cost 0.006 to 0.023.

[winding-join](https://github.com/phantom755/winding-join) by phantom755 (26 December) takes two neighbouring windings of
version 1.1 and makes one small surface where a passage runs from one on to the other. It has asked for 837 such pieces on
three of our scrolls, and 734 passed its checks.

[herculaneum-first-pass-sheets](https://github.com/ArcheyChen/herculaneum-first-pass-sheets) by ArcheyChen (26 December)
holds eight scrolls that our release does not have, unrolled with sheetwalk: 962 windings and 8.1 m² of PHerc. 175A, 175B,
306B, 483A, 483B, 490A, 846A and 846B. It asks the scan itself whether a sheet runs along the layers of the papyrus: within
25 degrees at 79 to 95 % of the points. In the same blocks of three of these scrolls HerculeX follows the layers equally
well, but there 64 to 68 % of the papyrus has a sheet, with sheetwalk 73 to 83 %. What went wrong is there, too: on PHerc.
483A and 490A the count did not hang together, so their numbers are labels only, PHerc. 490B failed, and with 16 threads the
last step of `unroll` ran out of memory. ArcheyChen has sent
[the repair for that](https://github.com/musicowololo-source/sheetwalk/pull/1) as well; it is in the program since 26 December.

[jury](https://github.com/RaduGoga/jury) by RaduGoga (26 December) joins the published counts of four projects into one. On five
slabs of PHerc. Paris 4 that had no part in its settings, the share of pairs of marks with the right number of windings between
them, by its own reading, where a pair without an answer counts as wrong:

| marks made by people | sheetwalk | turncount | voluta-paris4 | scrollturns | the four joined |
|---|---:|---:|---:|---:|---:|
| counted rows | **85.3 %** | 73.7 % | 85.1 % | 77.5 % | 87.9 % |
| verified patches | **85.4 %** | 69.4 % | 83.4 % | 80.3 % | 92.1 % |
| strips on one sheet | 92.0 % | 74.7 % | **93.5 %** | 82.1 % | 96.6 % |
| fibres | 47.8 % | 32.1 % | **54.2 %** | 44.7 % | 58.3 % |

On PHerc. 0139, where voluta is the best of its four and sheetwalk the second, joining gains less than one point. jury also
publishes how many turns the joined count adds at each point of our surfaces, and that shows where our count drifts. On PHerc.
Paris 4 (slices 6000 to 18000) hardly anything changes up to our winding 55; from about 61 on most points need one turn more,
from about 98 on two. The only two counted rows that cross these places agree: ours is two or more short there. On PHerc. 0139
(slices 1200 to 8400) hardly anything changes up to about 65; from 68 on most points need one turn less, from 87 on two, near
the rim up to five. So trust the order of windings that lie close together, not a difference of numbers across those places.
[Why it drifts, how often each kind of link is wrong, and which repairs did not work](docs/drift.md).

Five more projects have measured our windings with programs of their own.
[spiral-fit-repair](https://github.com/TAUIL-Abd-Elilah/spiral-fit-repair) by TAUIL-Abd-Elilah (version 1.2, 26 December)
compares them with the team's own way, the spiral fit, on fibres that people traced. A fibre runs in one sheet: how much of its
length stays within a quarter of a winding? The sums over the parts are ours, by length:

| | fibres | sheetwalk | a fit by the team's recipe | that fit, repaired |
|---|---:|---:|---:|---:|
| PHerc. 0139, four parts | 49.5 m | **47.4 %** | 32.9 % | 42.5 % |
| PHerc. 1451, three parts | 32.2 m | 36.9 % | 33.4 % | **38.9 %** |
| PHerc. MAN B, two parts | 10.1 m | **55.4 %** | 53.2 % | 51.3 % |

On each of the nine parts sheetwalk is ahead of the recipe, which reads the team's newest winding model. On the two parts that
nobody had opened before it is ahead of the repaired fit too, by 6.5 points (95 % range 5.4 to 7.6) on PHerc. 0139 and 2.8
(1.2 to 4.4) on MAN B. Between published segments of PHerc. 0139 that lie 35 windings apart our count is right on 91 % of the
lines, that of the fit on none, once repaired on 91 %; between others, 17 windings apart, on slices opened only once, on 92, 5
and 96 %. The unrollings of Andreas Hadjinicolaou keep more of the fibres on the two scrolls that have them: 50.2 % on PHerc.
0139, where these fibres helped to choose between settings, and 45.8 % on PHerc. 1451. The project uses our count as well: it
chose one setting by it, and found with it where its own unrolling still loses windings.

[voluta-paris4](https://github.com/AndreasHad04/voluta-paris4) by Andreas Hadjinicolaou on 1,919 steps from sheet to sheet
that people counted on PHerc. Paris 4:

| | sheetwalk | voluta-paris4 | turncount | 28 strips of the team |
|---|---:|---:|---:|---:|
| both sheets are there, within 48 µm | **94.9 %** | 92.7 % | 80.6 % | 86.8 % |
| of these, the step is right | 97.1 % | 96.9 % | **98.4 %** | 96.4 % |
| papyrus that has a sheet within 77 µm | 86.9 % | **88.8 %** | 59.2 % | 69.7 % |
| surface that is drawn twice | 6.1 % | 1.7 % | **1.6 %** | 4.7 % |

Its turns also keep single papyrus fibres better: 51 % of their length within a quarter of a winding, ours 41 %.
[scrollturns](https://github.com/NikhilGogu/scrollturns) by NikhilGogu finds 68.5 % of the points on hand-traced lines of
PHerc. 0332 on our surface of the right turn, 70.3 % on that of the published fit, and 88.9 % on its own. On fibres of PHerc.
Paris 4 ours and its are level (55.0 %, and 54.7 to 59.6 %), behind the team's newest fit, which has read these fibres
(70.4 %). These two projects run the team's winding model of December on a graphics card; sheetwalk needs none.

[SpiraFolia](https://github.com/saksham-loonker/SpiraFolia) by saksham-loonker (its version 0.5.0, 27 December) scores the
surfaces that three programs have written by one rule. Of the points on segments that people traced, how many have a surface
within 3 voxels that lies on the right turn? As a share of the points that have a surface so near, in brackets of all points:

| | sheetwalk | foliation (SpiraFolia) | turncount |
|---|---:|---:|---:|
| PHerc. Paris 4, slices 15232 to 16000 | **97.9 %** (77.9) | 95.1 % (75.1) | 94.3 % (68.8) |
| PHerc. Paris 4, slices 13824 to 14592 | **96.5 %** (74.6) | 93.6 % (72.8) | 93.9 % (67.5) |
| PHerc. 0139, slices 3072 to 7936 | 88.8 % (60.1) | **91.5 %** (68.4) | 61.6 % (40.5) |

The two heights of PHerc. Paris 4 had no part in the settings of foliation. At the two where these were chosen it is about one
point ahead of ours. On PHerc. 0139 nearly all errors of the three are off by one turn, and where foliation and ours both have
a surface they give it the same number at 95.5 % of the points.

[vesuvius-wraps](https://github.com/axquiles/vesuvius-wraps) by axquiles compares on 3,072 slices of PHerc. Paris 4, where
both have a number. Of 6,509 pairs of points that people counted, our number is right for 93.5 % and its own for 94.4 %, a
tie; where the two say the same and ours is at least 80 % sure, it is right for 98.8 %. On 700 patches traced by hand 91.9 %
of the points keep one number with ours, 87.1 % with its own, which numbers a little more of the papyrus.

**By rows that people counted, beside the team's winding model.** On PHerc. Paris 4 people gave every sheet
along 202 short rows a number. sheetwalk has never read them. For two places of a row near each other, is
the number of windings between them right?

| | pairs | right | range |
|---|---:|---:|---:|
| sheetwalk, wherever both places have a winding | 8,953 | 94.0 % (26) | 90.9 to 96.4 |
| the same, where every step between them is certified | 8,251 | 97.6 % (26) | 95.7 to 98.9 |
| sheetwalk, where the team's model has an answer too | 3,317 | 93.5 % | 90.0 to 96.2 |
| the team's winding inference model, the same pairs | 3,317 | 86.7 % | 83.0 to 89.8 |

The model was read from single published rays; where three or more agree it is as right as sheetwalk (93.4
and 92.2 % of 679 pairs). Both know this scroll. The certificate reads the same prediction as the count: it
lets 37 % of our wrong numbers through, on traced fibres 61 to 74 %, and our own confidence picks the right
ones about as well.

**Beside the published fit of this scroll** ("generation 19"). It had the marks with a star among its
inputs, sheetwalk none:

| what people marked on PHerc. Paris 4 | sheetwalk | published fit |
|---|---:|---:|
| 202 rows \*: exactly right | 151 | **152** |
| 5,035 points on strips along one sheet: on one winding | **95.4 %** | 90.4 % |
| 21,141 patches \*: points with a winding within 4 voxels | **93.2 %** (55) | 73.4 % (52) |
| with the right winding within 4 voxels | **80.6 %** (23) | 67.9 % (23) |
| nearest winding, up to 20 voxels away, is the right one | 84.0 % (41) | **87.5 %** (45) |

Its windings are smoother and keep their order through bad places, but they often run beside the sheet; ours
lie on it, which is what a rendering needs. Beyond winding 65 both have less than half of the rows right.

![Windings 30 and 90 of PHerc. Paris 4 on the published fit and on sheetwalk](docs/fibres.jpg)

*The papyrus itself, slices 11,600 to 15,000, drawn from the scan in the same way on both. Where a surface has
left its sheet it runs through the gap beside it and is black. White: sheetwalk has no surface there.*

**By ATLAS-15k**, small surfaces by Samir Lerognon, about 4 mm wide, each traced on one sheet. Nothing was
tuned on these 16 scrolls:

| 10,153 patches | |
|---|---:|
| points within 4 voxels of one of our windings | 85.3 % (54) |
| of these, on the same winding as the rest of their patch | 92.1 % (68) |
| the same where our confidence is 80 % or more | 98.2 % (73) |

Such small patches cannot tell whether a number is right from one end of the scroll to the other.

**By the patches of sheetvote**, which reach further. It traces every place of a scroll about five times and keeps what the
tracings agree on, 81,664 patches on six of our scrolls. Two places on one patch, 1 to 1.5 cm apart, lie on one winding of ours in
61 to 89 % (29 to 41), and in 88 to 95 % (31 to 50) where our confidence is 80 % or more; on PHerc. 0125 in 77.8 % (41) with ours and
in 56.4 % (35) with the turns of turncount. sheetvote reads the same surface prediction as we do, so both can be wrong at the same
place ([scroll by scroll](docs/how_right.md#by-the-patches-of-sheetvote-on-six-scrolls)).

**Beside HerculeX** by Adam Betka, which lays a scroll out as one strip; ten scrolls are in both:

| 3,331 patches of ATLAS-15k | sheetwalk | HerculeX |
|---|---:|---:|
| points with a surface within 4 voxels | **84.7 %** (54), 82.5 to 86.3 | 70.3 % (43), 68.3 to 72.2 |
| pairs one letter apart that keep their distance on the flat sheet | **64.9 %** (17), 61.3 to 67.9 | 43.1 % (11), 39.8 to 46.1 |
| the same, of the pairs that both have | **91.2 %** (62), 89.4 to 92.7 | 79.8 % (53), 76.8 to 82.3 |

What HerculeX does better: its strip has no seams, while 10.2 % of our pairs lie on two windings and count as
lost; its grid is finer, 8 voxels against 18; and it holds less papyrus twice. Where both have a surface,
its surface lies as close to the sheet as ours.

**Beside turncount** by Youssef Zidan, which came out on 25 December, a day after our release, and numbers the
turns of whole scrolls by another route:

| PHerc. Paris 4 | sheetwalk | turncount |
|---|---:|---:|
| patches: points with a winding within 4 voxels | **93.2 %** (55) | 76.4 % (42) |
| with the right winding within 4 voxels | **80.6 %** (23) | 54.1 % (17) |
| 9,782 pairs of places on counted rows: both on a winding | **91.5 %** | 80.5 % |
| of these, the right number of windings between them | 94.0 % (26) | 93.1 % (25) |
| the same, where every step between them is certified | 97.6 % (26) | **99.0 %** (26) |

The last line is our `certify` on both: it works on the windings of anybody, and better on those of turncount than on ours.
Best is to ask both: where they give the same number and every step is certified on both, it is right for 99.9 % of 6,301
pairs (99.7 to 100.0, by chance 26 %). What turncount has shown and we have not: its lines make a small spiral fit better
([all of it](docs/how_right.md#beside-turncount)).

**By windings that somebody else has corrected.** Of the 37 published windings of PHerc. 0139, ten came out
again on 25 December without their slips to neighbouring sheets, undone with
[layerslip](https://github.com/cwklurks/layerslip) by cwklurks. Our numbers there agree with the first
version on 74.9 % (14) of the points and with the corrected one on **96.7 %** (16). On the other 27 windings
ours points to [49 more places](docs/slips_PHerc0139.csv) that look wrong
([how far to trust this list](docs/how_right.md#pherc-0139-by-37-published-windings)).

**By letters that were read there before.** Seven First Letters prizes of autumn 2026 went to scrolls of
our list. The [last four](https://scrollprize.substack.com/p/santa-brought-letters-first-letters), of 28
December (PHerc. 125, 257, 1218 and 1545), came after this test. The other three are [PHerc. 343](https://github.com/Nieuwlaar/pherc343-first-letters) by Erwin Nieuwlaar, [PHerc.
211](https://scrollprize.substack.com/p/first-letters-emerge-from-pherc-211) by Priyank Aranke, and [PHerc.
358](https://github.com/l-pommeret/pherc0358-first-letters) by The Greek Library Team, Jules Deret, Thibault
Wagret and Luc Pommeret. On our windings one detector that everybody can download sees the same letters in
the same places. Here is the second; [the other two](docs/how_right.md#letters-that-were-read-there-before).

![Three lines of PHerc. 211 on the winner's surface and on ours, with the control](docs/three_lines.jpg)

*Three lines on 5.6 cm: on the published surface, on windings 19 and 18 of sheetwalk, and the control, with
the layers in reverse order. In the second line stands καὶ ... τῆι διαφ..., as the papyrology team of the
Vesuvius Challenge reads it. The correlation of our ink with the published picture is 0.79, that of the
control 0.03.*

The scan of 23 December, made anew by the team, shows the same lines darker ([side by
side](docs/scans.md#the-scans-of-23-december)): `sheetwalk read --newest` finds every point of a winding there.

There we knew where to look. On PHerc. 0125 [we did not](#letters-on-pherc-0125).

## All scrolls

`sure` is the papyrus on which the confidence is 80 % or more, and it tells best how far to trust a scroll.
`begin with` is the winding with the most of it, `scan` and `L` say where the windings open in VC3D. How well
they lie on the sheets is in the [full table](docs/how_right.md#all-scrolls-by-the-scan-alone). 163 of the windings are scraps of less
than 1 cm².

| PHerc. | windings | papyrus, m² | sure, m² | begin with: sure cm² | scan | `L` | |
|---|---:|---:|---:|---|---|---:|---|
| MAN B | 115 | 0.48 | 0.35 | w031: 139 of 148 | 20260323091048 | 2 | windings from 80 on are a piece beside the roll |
| 0332 | 67 | 0.17 | 0.09 | w035: 28 of 34 | 20251211183505 | 2 | |
| 0139 | 129 | 1.31 | 0.60 | w060: 107 of 158 | 20260102150214 | 2 | |
| 1447 | 119 | 1.23 | 0.54 | w051: 101 of 191 | 20250521151220 | 0 | a large fold lies flat in it |
| Paris 4 | 136 | 1.98 | 0.83 | w103: 116 of 230 | 20260411134726 | 2 | |
| 1451 | 91 | 0.47 | 0.19 | w044: 46 of 81 | 20260319101107 | 2 | |
| 0800 | 156 | 2.24 | 0.67 | w067: 123 of 247 | 20250521135224 | 0 | |
| 0826 | 77 | 0.70 | 0.16 | w055: 56 of 191 | 20250821151701 | 0 | |
| 0125 | 104 | 1.51 | 0.32 | w036: 88 of 189 | 20250821151825 | 0 | |
| 1203 | 103 | 1.14 | 0.22 | w057: 42 of 177 | 20250820131727 | 0 | |
| 0211 | 94 | 1.12 | 0.20 | w069: 58 of 227 | 20250821151803 | 0 | |
| 0343 | 146 | 1.20 | 0.21 | w043: 44 of 114 | 20250521140437 | 0 | |
| 0814 | 80 | 0.74 | 0.10 | w060: 30 of 158 | 20260309142202 | 2 | pressed flat |
| 1545 | 92 | 1.04 | 0.14 | w072: 43 of 210 | 20250821151648 | 0 | |
| 0191 | 111 | 1.58 | 0.20 | w083: 44 of 261 | 20250821151635 | 0 | core destroyed |
| 1218 | 82 | 0.94 | 0.12 | w044: 36 of 180 | 20250521120456 | 0 | |
| 0358 | 145 | 1.23 | 0.15 | w068: 26 of 130 | 20250821151737 | 0 | |
| 0813 | 111 | 1.22 | 0.13 | w052: 27 of 162 | 20250821151723 | 0 | |
| 1299 | 51 | 0.13 | 0.01 | w036: 4 of 42 | 20260309130042 | 2 | pressed flat, one side broken away |
| 0268 | 163 | 1.78 | 0.10 | w146: 23 of 137 | 20251110183117 | 0 | one dense block, only its rim is clear |
| 0257 | 106 | 1.09 | 0.06 | w056: 15 of 173 | 20250821151750 | 0 | core destroyed |
| all | 2,278 | 23.3 | 5.4 | | | | |

## With the spiral fit

The [spiral fit](https://github.com/ScrollPrize/villa/tree/main/spiral-fitting) does best with what people
have traced and counted, and for most scrolls nobody has. `sheetwalk patches` cuts the sure parts of all
windings into patches, each with the number of its winding. With what `make` has written before, that is
everything the fit asks for ([the commands](docs/spiral_fit.md)).

In a small fit on 576 slices of PHerc. Paris 4, 5,000 steps on two processor cores without surface tracks,
these files alone put 73.4 % of the points on patches nearest to the right winding, the rays of the team's
winding model alone 39.1 %, the published fit, which was given these patches, 93.9 %. Chance was not measured
on these slices; on the whole scroll it gives 41 to 45 % by this measure. So with rays alone the fit found
nothing in 5,000 steps, with ours no more than with the model's: the gain comes from the numbered patches. With
surface tracks and the team's rays
[windcon](https://github.com/praysimanjuntak/windcon/tree/main/experiments/annotation_free) has fitted all of
PHerc. 0332 without annotations. We have not run a fit of a whole scroll.

## Where it fails

- **Broken papyrus.** Where a gap or a crushed layer runs through the scroll, the count on its far side can
  be off by one, two or three windings. The windings beyond are still whole and in the right order, only
  their number is wrong. PHerc. 1447 has such places. On PHerc. 0125 three counts differ: where we count 90
  windings, turncount counts 85 and the team's winding model of December 96 ([more](docs/how_right.md#beside-turncount)).
- **A destroyed or flattened core.** In PHerc. 0191 and PHerc. 0257 the innermost sheets are gone or folded
  over themselves; PHerc. 1299 and PHerc. 0814 are pressed flat; PHerc. 0268 is one dense block of which only
  the rim is clear (47 % of its windings lie on a predicted sheet, by chance 32 %). There the numbers of the
  inner windings are a guess; the outer ones keep theirs all along the scroll.
- **Large folds lying flat.** Where a stack of sheets folds back on itself, a ray along the normal meets the
  same sheets twice. On PHerc. 1447 the numbers jump by four to six across one such fold.
- **It is no better than the surface prediction.** Where the prediction has no sheet for more than a few
  millimetres, the winding has a hole; where it has merged two sheets, one of them is missing.
- **No guarantee at a single place.** The published numbers are averages. Before a line of text hangs on one
  winding, look at the cross-section.

## Work of others

- By the Vesuvius Challenge team are the spiral fit, the store format, the [winding
  model](https://huggingface.co/scrollprize/winding_model_9um), the m7 surfaces and the Lasagna volumes this
  program reads, the 3D ink map that it shows, and the design of the ink network.
- The ink is read with [Argus V3](https://huggingface.co/ruiconte/argus-v3) by ruiconte, which goes on from
  [Reader V3](https://github.com/DomRusso2/reader-v3) by Domenico Russo, or with [Reader
  V4](https://github.com/DomRusso2/reader-v4) or [Reader V5](https://github.com/DomRusso2/reader-v5) by the same author,
  with [Rectina m6](https://huggingface.co/evilaliv3/rectina) by evilaliv3, or with
  [Studio](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt) by Priyank Aranke.
- [HerculeX](https://github.com/adambetka2/HerculeX) by Adam Betka lays out whole scrolls on a laptop too, and
  did so before us: slab by slab, also with exact minimum cuts and several counts. [21
  scrolls](https://huggingface.co/datasets/broekzak/herculex_sheets) are published, as one strip each: 14 in
  its present mode, ten of them also here, and seven in an older one, PHerc. 0268 among them.
- [turncount](https://github.com/YKZidan/turncount) by Youssef Zidan has the same aim as sheetwalk and also needs only four
  processor cores: it cuts the predicted sheets into small pieces, numbers them with minimum cuts, solves again with disturbed
  evidence to see which numbers hold, and writes lines for the spiral fit and a surface for every turn, in slabs. PHerc.
  Paris 4, 0125, 1447 and a part of PHerc. 0139 are done.
- [voluta-paris4](https://github.com/AndreasHad04/voluta-paris4) by Andreas Hadjinicolaou, 133 turns of PHerc. Paris 4 to
  open in a browser, and [scrollturns](https://github.com/NikhilGogu/scrollturns) by NikhilGogu, all of PHerc. 0332 and 1667
  and most of Paris 4, both came out on 25 December. They number whole scrolls with the team's winding model of December, and
  [have measured sheetwalk](#how-right-is-it) beside their own. From the same day and the same author as the first is
  [voluta-pherc1451](https://github.com/AndreasHad04/voluta-pherc1451), 82 turns of PHerc. 1451 with ink.
- [vesuvius-wraps](https://github.com/axquiles/vesuvius-wraps) by axquiles, of 25 December too, numbers every line of the
  surface prediction in one solution for all, finds out by itself which way the scroll is wound, and shows where published
  surfaces change sheets. From its numbers alone it also writes the store of winding crossings for a spiral fit; a fit with
  nothing from people came out better with it than with the store of the team's network.
- [spiral-fit-repair](https://github.com/TAUIL-Abd-Elilah/spiral-fit-repair) by TAUIL-Abd-Elilah finds where a spiral fit runs
  on the wrong winding and moves it back; all of PHerc. 1451 is done.
- [SpiraFolia](https://github.com/saksham-loonker/SpiraFolia) by saksham-loonker (25 to 27 December) numbers the pieces of a
  surface prediction with one minimum cut, whose optimum it certifies, and flattens every turn piece by piece. A band of
  PHerc. 0139 and four of Paris 4 are done, and it [has measured sheetwalk](#how-right-is-it) beside its own.
- [layercount](https://github.com/arandomhooman/layercount) by arandomhooman numbers all sheets around one click and lays the
  clicked one flat, a few square centimetres at a time, on a processor alone, and writes pairs of windings for the spiral fit.
- [scrollread](https://github.com/phantom755/scrollread) by phantom755 looks for ink on every winding of a whole scroll on a
  graphics card, in 6 to 68 minutes; it takes the windings from here. So does
  [winding-join](https://github.com/phantom755/winding-join) by the same author, which joins two of them where a passage
  crosses. [herculaneum-first-pass-sheets](https://github.com/ArcheyChen/herculaneum-first-pass-sheets) by ArcheyChen has
  run the program itself on eight more scrolls, and has a tool that repairs a sheet where it jumps to its neighbour.
- [UrimAndThummim](https://github.com/StewartSethA/UrimAndThummim-PHerc0125) by Seth Stewart (26 December) shows lines of
  letters on another place of PHerc. 0125 than [ours](#letters-on-pherc-0125), on windings of a spiral fit of the whole scroll.
- [InkTab](https://github.com/pifulicaa/inktab) by pifulicaa looks for ink in a browser, without any installation. It reads
  tifxyz surfaces such as ours, [for example these](docs/pherc0125.md#see-it-in-your-browser).
- [lattice-unroll](https://github.com/mrwatts88/lattice-unroll) by Matt Watts gives whole surface tracks an
  integer winding with exact minimum cuts, on a laptop.
  [windvote](https://github.com/Polymindefinitivo/windvote) by Polymindefinitivo (26 December) does so with patches of the
  Lasagna volume, for all of PHerc. 0332 and 1667 on two processor cores. On the 51 lines of PHerc. 0332 that people traced,
  65.3 % of its points lie within a quarter of a winding, with the best published fit 60.0 %. Of the scrolls of the Grand
  Prize it has tried three, a slab each.
- [windcon](https://github.com/praysimanjuntak/windcon) by Pray Apostel finds paths that stay on one winding,
  and was the first to fit a whole scroll without any annotation of it, on a GPU.
- [winding-field](https://github.com/LimeGS/winding-field) by Leonel Wainer and
  [HercUnwrap](https://github.com/jimmylomro/hercUNet) by Jaime Lomeli-Rodriguez give every place a winding
  number, [ScrollFiesta](https://github.com/Hob3rMallow/scrollfiesta_public) by Ben Kyles unwraps large regions
  or whole scrolls in one go.
- [GreenTomato5](https://huggingface.co/datasets/GreenTomato5/herculaneum-winding-meshes) has published
  single numbered windings of three scrolls (21 December), two of them ours (PHerc. 1451 and part of PHerc.
  0814), and [strips](https://huggingface.co/datasets/GreenTomato5/herculaneum-strips) of them and of PHerc.
  0139. [pscamillo](https://github.com/pscamillo/vesuvius-eligible-meshes) has published 618 pieces of
  windings on eight scrolls, 278 of them on seven of ours.
- [windsync](https://huggingface.co/datasets/mevlanayalcin/vesuvius-windsync-scrolls) makes rows and ray
  stores for the spiral fit from rays of the team's models, for bands of six scrolls. Rows made by program
  are therefore not new here; ours come from the surface prediction alone and cover whole scrolls.
- [layerslip](https://github.com/cwklurks/layerslip) finds where a published winding changes sheets and
  undoes it. Its [set of 25 December](https://huggingface.co/datasets/connaaa/PHerc0139-windings-40-49-layerslip)
  corrects ten of the 37 windings of PHerc. 0139 that we are judged by (see above).
  [onesheet](https://github.com/praysimanjuntak/onesheet) by Pray Apostel finds such places, too, and cuts there;
  [sheetvote](https://github.com/samvsnvsn/sheetvote) by samvsnvsn traces every place about five times, cuts where the tracings
  disagree, and has published the patches that are left for six scrolls, all of them here too;
  [windcert](https://github.com/Raj037/windcert) by Raj037 keeps only rays whose steps close to a loop.
- [pherc139-unrolled](https://github.com/AndreasHad04/pherc139-unrolled) by Andreas Hadjinicolaou lays out PHerc. 0139
  turn by turn, 108 numbered turns over the whole height, also without any trace.
- [wsm-v3-bridge](https://github.com/ToukoUrsin/wsm-v3-bridge) by ToukoUrsin turns the team's newest winding model into rays
  for the spiral fit, for PHerc. 0125, 0358 and 1447. [winding-sync](https://github.com/abundantjoe/winding-sync) by Joseph
  Balmaceda takes the steps from the scan itself and makes them agree as whole numbers, and
  [winding-ruler](https://github.com/pscamillo/winding-ruler) by pscamillo has measured what windings counted by people give
  the spiral fit.
- Maps from the older scans into those of 23 December: [vctomo-align](https://github.com/AndreasHad04/vctomo-align),
  [scroll-relink](https://github.com/milosontheGIT/scroll-relink) and [carryover](https://github.com/vidigoat/carryover) have
  them for 19 to 21 scrolls. Ours cover eleven and [agree with the first two](docs/scans.md#the-scans-of-23-december).
- The minimum cut algorithm is the one of Y. Boykov and V. Kolmogorov (IEEE PAMI 26(9), 2004).

## Who wrote this

The code, the measurements and this text were made by an AI, Claude by Anthropic, at the request of the owner
of this repository. No human has read the code line by line, so judge it by the numbers above: the scripts in
[bench](bench) are there to repeat these tests. The program's own tests pass on Linux,
Windows and a Mac:

```sh
git clone https://github.com/musicowololo-source/sheetwalk; cd sheetwalk
pip install ".[test]"; pytest -q
```

## Licence

The code is under the [MIT licence](LICENSE). What it makes, and the pictures on this page, are derived from
the open data of the [Vesuvius Challenge](https://scrollprize.org/data) and carry its licence, [CC BY-NC
4.0](https://creativecommons.org/licenses/by-nc/4.0/). Whoever uses them should cite:

> Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau,
> Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth
> Parker, W. Brent Seales. *Vesuvius Challenge - CT Scans of Herculaneum Papyri*. Vesuvius Challenge.
