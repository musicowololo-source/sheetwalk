# PHerc. 0125: lines with shapes of Greek letters

**On nine neighbouring windings of PHerc. 0125, a scroll of the 2027 Grand Prize, public ink detectors show columns of lines
with shapes of Greek letters, at the clearest places a whole line of them side by side. Five detectors by four authors draw
the same shapes, one of them although it sees only 1.2 mm of papyrus at a time, less than half a letter, and one that was
asked only when the places had been chosen. The nine windings, read from edge to edge and joined, are a sheet of 1.0 m. At 57
of 100 places on it lines stand out beyond chance, one every 4.9 to 5.7 mm, in the control at one. We are no papyrologists
and give no reading. When this page went online, on 25 December 2026, we knew of no published reading of this scroll. On the 28th the
[First Letters prize](https://scrollprize.substack.com/p/santa-brought-letters-first-letters) for it went to the team Urim and Thummim, for
letters on an unrolling of their own ([its code](https://github.com/StewartSethA/UrimAndThummim-PHerc0125)). An AI (Claude, by Anthropic) made
the pictures, the tests and this page.**

![Lines of PHerc. 0125 on windings 46, 41, 42, 48 and 47: large the ink, small the papyrus, one detector alone and the control](pherc0125_five.jpg)

*The clearest lines, on windings 46, 41, 42, 48 and 47 (frames c, g, f, a and b below): large the ink, the plain mean of five
detectors; small, a third as large, the papyrus, the ink by Studio alone, the detector that sees least at a time, and the
control, the mean of the detectors when they are shown the layers of the papyrus in reverse order. Grey: no papyrus, or not
read.*

![Windings 49 to 41 of PHerc. 0125 joined to one sheet of 1.0 m, the ink on the papyrus](pherc0125_sheet.jpg)

*Windings 49 to 41 as sheetwalk lays them flat, joined to one sheet of 1.0 m, the way it lay before it was rolled, the
outermost on the left of the first row. On the papyrus as the team's scan of 23 December shows it stands in black the ink
that [Argus V3](https://huggingface.co/ruiconte/argus-v3) finds there. The wide dark patches show in [the
control](#the-lines-stand-in-columns) too and are hardly ink. White: no papyrus, or not read. Nothing is drawn on the picture
but the frames. [Every winding by itself, larger](pherc0125_windings.md).*

## Seven places, detector by detector

The ink was read in the team's scan of 23 December by five detectors, each with its published weights: [Argus
V3](https://huggingface.co/ruiconte/argus-v3) by ruiconte, [Reader V4](https://huggingface.co/domenicor046/reader-v4) and
[Reader V5](https://huggingface.co/domenicor046/reader-v5) by Domenico Russo,
[Studio](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt/releases/tag/studio-softloss-20261023) by Priyank
Aranke, the network behind the First Letters of PHerc. 211 and one of the two behind [those of PHerc.
1545](https://github.com/GreenTomato5/First-Letters-PHerc1545), and [Rectina m6](https://huggingface.co/evilaliv3/rectina) by
evilaliv3. All five came out before this scan did, and none names PHerc. 0125 among the scrolls that it learned from.

| | winding, cm from its left and its upper edge | what stands there | their inks correlate with each other | moved to 300 other places, at most | each with its own control | Rectina m6 with the mean of the others (moved) |
|---|---|---|---:|---:|---:|---:|
| a | 48, 8.2 to 11.2 and 1.0 to 3.0 | a line of some eight shapes | 0.61 to 0.80 | 0.27 | 0.10 to 0.25 | 0.87 (0.22) |
| b | 47, 1.4 to 5.7 and 1.4 to 4.7 | two such lines and parts of others | 0.65 to 0.84 | 0.28 | 0.01 to 0.13 | 0.90 (0.25) |
| c | 46, 2.4 to 6.2 and 0.9 to 4.1 | five lines at the head of a column, on four of them four to nine shapes | 0.76 to 0.85 | 0.29 | 0.14 to 0.36 | 0.90 (0.27) |
| d | 45, 10.0 to 12.4 and 11.9 to 15.0 | five lines | 0.66 to 0.82 | 0.27 | 0.11 to 0.28 | 0.88 (0.25) |
| e | 44, 1.6 to 6.0 and 3.7 to 8.8 | ten lines of a column, by four detectors | 0.72 to 0.84 | 0.31 | 0.14 to 0.19 | 0.90 (0.24) |
| f | 42, 7.2 to 10.7 and 5.7 to 7.5 | a line of some nine shapes | 0.70 to 0.89 | 0.32 | 0.09 to 0.28 | 0.91 (0.30) |
| g | 41, 1.0 to 5.6 and 13.0 to 16.6 | the last lines of a column, the lowest of some twelve shapes | 0.69 to 0.86 | 0.20 | 0.01 to 0.11 | 0.90 (0.20) |

Rectina m6 we asked last, on 26 December, when these places already stood on this page, so it had no say in the choice. Its
ink follows the mean of the others with 0.87 to 0.91, moved to 300 other places with 0.30 at most. The controls of g by
Reader V5 and Studio are missing so far. The inks of the seven places as numbers, one by one and with their controls:
[pherc0125_inks.npz](pherc0125_inks.npz), for numpy: `e_rectina-m6` is the ink of frame e by Rectina m6 and `e_rectina-m6_c`
its control, from 0 to 63 as in the pictures from white to black, in pixels of 0.0374 mm; `places` says where the frames lie.

![Frame e: ten lines of a column on winding 44, the mean of four ink detectors, the papyrus, each detector alone, and the controls](pherc0125_lines.jpg)

*Frame e, ten lines one below the other on winding 44; the middle lies at z 15,016, y 3,394, x 4,436 of the scan
20250821151825. The large picture is the plain mean of the four detectors that have read this frame (all but Studio), below
it each of them alone and the controls that we have so far. The ink and the control of a detector have the same greys.*

![Frame g: the lower end of a column on winding 41, the mean of five ink detectors, the papyrus, each detector alone, and the controls](pherc0125_w41.jpg)

*Frame g, the lower end of a column on winding 41; the middle lies at z 6,343, y 3,610, x 4,637. In the same way, the mean
here of all five detectors.*

![The whole column on winding 41 from the upper edge 17 cm down: the papyrus, the ink and the control](pherc0125_column.jpg)

*The whole column that ends in frame g, from the upper edge 17 cm down, by Argus V3. The ticks beside it are 5.7 mm apart:
there lines at one distance, which rise a little to the right, would meet its left edge. [This piece as a surface for
VC3D](pherc0125_column.tar.xz), upright as here, 1.5 MB.*

![Frame b: two lines on winding 47, the mean of five ink detectors, the papyrus, each detector alone, and the controls](pherc0125_w47.jpg)

*Frame b, winding 47; the middle lies at z 18,028, y 3,099, x 5,033. In the same way: [frame a](pherc0125_w48.jpg), winding
48, middle at z 19,112, y 4,717, x 4,169, and [frame f](pherc0125_w42.jpg), winding 42, middle at z 14,595, y 5,028, x
3,730.*

![The same place by Studio alone, beside the mean of the three other detectors, and both controls](pherc0125_studio.jpg)

*Frame b by Studio alone, beside the mean of the three others. Studio sees 1.2 mm at a time, the square below the pictures:
less than half a letter. Which layer it wants first we found out on labelled pieces of PHerc. 0139, not here.*

![Frame c: five lines at the head of a column on winding 46, the mean of five ink detectors, the papyrus, each detector alone, and the controls](pherc0125_letters.jpg)

*Frame c, five lines at the head of a column on winding 46; the middle lies at z 18,649, y 3,054, x 4,300. Studio alone draws
[these lines](pherc0125_studio46.jpg) too.*

![Frame d: five lines at the right edge of winding 45, the mean of five ink detectors, the papyrus, each detector alone, and the controls](pherc0125_right.jpg)

*Frame d, five lines at the right edge of winding 45; the middle lies at z 7,747, y 4,691, x 5,725. The lines begin one below
the other, with little ink to the left of them.*

## The clearest lines, found by a rule

The frames we chose by eye. So we let a rule choose too ([ink_lines.py](../bench/ink_lines.py)): a band 3 cm long and 2.6 mm
high, as dark as can be, with papyrus as bare as can be in the 1.3 mm above and below it, level or rising or falling by up to
14 mm in 10 cm. It takes the twelve best places of every winding, and the twelve best in its control.

![Left the twelve clearest lines in the ink, right the twelve clearest in the control, all found by the same rule](pherc0125_clearest.jpg)

*The twelve clearest of the nine windings, on the left in the ink, on the right in the controls, both by Argus V3 as on the
sheet. Every piece is 4 cm wide and turned until its line lies level. Grey: no papyrus, or not read.*

**85 of the 108 places in the ink score more than the best one in the nine controls.** On windings
41, 42, 44 and 47 all twelve of the winding do, on winding 48 three and on winding 43 four.

## See it in your browser

[InkTab](https://pifulicaa.github.io/inktab/) by [pifulicaa](https://github.com/pifulicaa/inktab) runs the first three of
these detectors in Chrome or Edge on your own graphics card, with nothing to install. Choose *tifxyz from links*, paste the
line below and press *Find ink*: it is a [folder](browser) with the seven places as small surfaces in the scan of 23
December, upright as above. InkTab reads each of them a second time with the layers in reverse order.

```
https://github.com/musicowololo-source/sheetwalk/tree/main/docs/browser
```

We have not run InkTab ourselves. That the seven surfaces hold the papyrus of our pictures we have checked.

## Labels to train with

What the detectors agree on at the seven places, as pictures to train a detector with: [docs/labels](labels), for each of
the small surfaces in the folder [browser](browser) two of them, one pixel for one voxel, of the size that VC3D gives the
surface at scale 1. `..._inklabels.png` is white where at least three detectors see ink and their controls do not,
`..._supervision_mask.png` where that is sure: there, and where none of them sees any
([ink_labels.py](../bench/ink_labels.py)). Nobody has drawn these labels by hand: what all the detectors get wrong, they get
wrong too. That labels and surfaces fit we have checked: we cut the layers along the small surface of frame f anew, and
there the ink of Rectina m6 lies on its labels to the voxel (correlation 0.93).

## Could it be chance?

- **What the control is.** A detector gets 16 to 21 thin layers of papyrus, always the outermost one first. For the control
  it gets them in reverse order: cracks and fibres stay, ink should go. On a piece of PHerc. 0841 where the ink is known,
  Argus V3 then does no better than a coin, [writes its author](https://huggingface.co/ruiconte/argus-v3).
- **Those that see little at a time cannot make up a letter.** Argus V3, the two Readers and Rectina m6 see 3.6 to 4.8 mm
  at a time, more than a letter, and might complete one. Studio sees 1.2 mm, less than half of one, and draws the same shapes.
- **Eight networks by six authors show the ink in the same places.** On frame c, each with its published weights:

  | | by | sees at a time | its ink correlates with that of Argus V3 | the same, moved to 300 other places, at most | its ink with its own control |
  |---|---|---:|---:|---:|---:|
  | [Argus V3](https://huggingface.co/ruiconte/argus-v3) | ruiconte | 4.8 mm | | | 0.14 |
  | [Reader V4](https://huggingface.co/domenicor046/reader-v4) | Domenico Russo | 4.8 mm | **0.82** | 0.22 | 0.23 |
  | [Reader V5](https://huggingface.co/domenicor046/reader-v5) | Domenico Russo | 3.6 mm | **0.83** | 0.24 | 0.36 |
  | [Studio](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt), soft loss | Priyank Aranke | 1.2 mm | **0.76** | 0.23 | 0.14 |
  | [Rectina m6](https://huggingface.co/evilaliv3/rectina) | evilaliv3 | 4.8 mm | **0.84** | 0.22 | 0.24 |
  | [ink_9um](https://huggingface.co/scrollprize/ink_9um), two networks | the team | 1.2 mm | **0.43** and **0.46** | 0.14 | 0.21 and 0.18 |
  | [V8](https://huggingface.co/YoussefMoNader/ink-8um-v8in), 1.8 cm of two lines | Youssef Nader | 0.6 mm | **0.53** | 0.24 | |

- **What that does not prove.** The networks have much in common: Argus V3 goes on from an earlier Reader, and all of them
  learned partly from the same scrolls and labels, by what their authors write none from this one. Detectors agree on bare
  papyrus too, on the controls of frame c Argus V3 and Reader V4 with 0.78. That it is ink say the controls: they show
  patches and not the letters. The control of Reader V5 says less than the others: it looks by itself for the depth at which
  the ink lies, and with the layers in reverse order it still draws a part of the strokes.
- **Turned, mirrored, moved.** With winding 46 turned, mirrored, or moved by half a tile Argus V3 draws the same shapes (six
  runs, correlation 0.94 to 0.96), and nearly the same on the older volume of the scroll, made from the same X-ray images
  (0.88). Two layers of papyrus further out or further in it draws them too (0.94 and 0.96, frame g).
- **The lines stand in columns, at one distance.** See below.

## The lines stand in columns

A test that needs no letter ([ink_rows.py](../bench/ink_rows.py)): take a piece 4 cm wide, average its ink along straight
lines that run right across it, and ask along which slope, and at which distance between 4 and 7 mm, it repeats best on the
way down, from 0.8 to 16.6 cm below the upper edge. We slid this piece along the joined sheet, centimetre by centimetre.

![The joined sheet: the ink, its control, how much of both repeats along straight lines, and how strongly these lines stand out at every height](pherc0125_across.jpg)

*The sheet of windings 49 to 41 from edge to edge, 1.0 m long and 20 cm high. Grey: no papyrus, or not read. In the charts
blue is the ink and grey the control; the dashed line is the most that the same place gives in 1,000 trials in which its rows
are cut into pieces of 3 to 5 mm and put together in another order.*

- **The lines run on from winding to winding.** At 57 of 100 places more of the ups and downs of the ink repeats than the
  same place gives in any of 1,000 trials; by chance alone one place in a thousand would. At 30 of them it is more than any
  of the 100 places gives by chance, 27 %. One line comes every 4.9 to 5.7 mm. It is most, 45 %, on winding 41, and 43 %
  where winding 45 ends and winding 44 begins. In the control there is one such place, and it is 17 % at most.
- **Every winding shows them alone.** The same test on each of the nine by itself, and on winding 36, finds such places on
  every one, 56 of 98 in all, and one of 98 in the controls ([table and pictures](pherc0125_windings.md)). They are clearest
  on winding 41, where 46 % repeats every 5.7 mm, by chance 21 % at most, in the control 10 %. Lines that bend this test does
  not find.
- **It is not the detector's grid.** It reads tiles whose middles lie 4.2 mm apart, the lines stand 4.9 to 5.7 mm apart, and
  the control, read in the same tiles, has none.
- **Reader V4 draws them too.** We have asked it at the two places where Argus V3 shows the lines best: 38 % repeats on the
  left column of winding 44, every 5.23 mm, and 30 % on the right one of winding 45, every 5.26 mm. By chance it is 22 %
  there at most, and its controls reach 12 and 16 %.
- **The upper half foretells the lower one** ([ink_halves.py](../bench/ink_halves.py)). We took the places, slopes and
  distances from the upper half of the sheet alone, and asked how strongly the ink of the lower half rises and falls with
  these lines, and the other way round (the last chart). From 1 to 16.5 cm below the upper edge the share of dark papyrus
  swings by 4 to 9 percentage points between a line and the gap beside it, in the control at the same places by 1 to 3.
- **The lines end at one height.** Below 17 cm, 3 cm above the lower edge, the ink swings hardly more than the control, by 2
  to 3 points. The first line stands 11 to 12 mm below the upper edge. That is what columns of some 30 lines with a margin
  above and below would look like. In published rolls lines stand as close: in PHerc. 330 and 332 23 or 24 of them fill 11 cm
  ([D'Angelo 2023, p.
  100](https://iris.unina.it/retrieve/a1ef59a2-3d4a-4b64-987f-cb77b729920d/D_ANGELO%20PapLup%202023.pdf)), in PHerc. Paris 4
  18 of them 11.4 cm ([Nicolardi and others 2024, p.
  10](https://iris.unina.it/retrieve/f31997bd-f357-4043-b7ec-f70fae920d3b/2024_CErc_Nicolardi%20et%20alii.pdf)).
- **Every strip by itself.** The same question to upright strips 3.7 mm wide, each alone: on winding 44 13 of 33 strips, side
  by side, give the same distance, 5.2 to 5.3 mm, by chance 4 at most in 99 of 100 trials, in the control 2. On windings 45
  and 46 hardly more strips agree than chance allows. This test we wrote down before the detector had seen the scan, the one
  above after we had seen that the lines rise.
- **It is each winding's own ink.** Where two windings touch, the same ink can show on both. Without all places closer than
  0.11 mm to a neighbour the lines still stand out, on winding 44 with 51 and 42 % (by chance at most 38 %), on winding 45
  with 42 % (31 %). And along the upper edge, where the same ink would show, the pictures of two neighbours correlate with
  0.09 to 0.20, elsewhere with 0.08 to 0.19 at most: a little shows twice, most does not.

## What this does not show

- No reading. Which letters these are only a papyrologist can say, and none has seen them yet.
- The frames are the clearest places. On most of the sheet the detector shows lines, but single strokes rather than letters,
  and between them dark patches that the control shows too. At two other places on winding 46 it shows so little that another
  AI, which was given the pictures without their names, took them for controls.
- Where one column ends and the next begins we do not know. The lines are clear at two places of nearly every winding and
  weak between them, but these two lie half a turn apart, on the same two sides of the scroll in all windings. So its shape
  may be the reason, and not a gap between columns.
- Of the 104 windings we have read these nine and winding 36 from edge to edge. On the upper 4 cm of windings 32, 40, 50, 55
  and 60 we saw no shapes of letters, or hardly any.
- [aneova](https://github.com/aneova/PAPIRUS) suspects a few letters in the raw scan at another place, and calls them
  tentative. We have not looked there. [keethesh](https://github.com/keethesh/vctomo-ink) found no letters with another
  detector on 37 published pieces of five scrolls, this one among them.

## Repeat it

```sh
pip install "sheetwalk[ink] @ git+https://github.com/musicowololo-source/sheetwalk" "vc-delta3d>=0.3"
# PHerc0125-windings.tar.xz and PHerc0125-count.tar.xz from the release, unpacked here
sheetwalk read PHerc0125 PHerc0125 --windings 47 47 --ink --control --newest --z 16300 19900  # frame b
sheetwalk read PHerc0125 PHerc0125 --windings 48 48 --ink --control --newest --z 17900 20300  # frame a
sheetwalk read PHerc0125 PHerc0125 --windings 41 41 --ink --control --newest --z 4500 8300  # frame g
sheetwalk read PHerc0125 PHerc0125 --windings 46 46 --ink --control --newest --z 16900 20900  # frame c
sheetwalk read PHerc0125 PHerc0125 --windings 42 42 --ink --control --newest --z 13600 15600  # frame f
# the same with --detector rectina-m6, reader-v4 or reader-v5 (its 3D part alone) writes over the first; Studio takes an hour a line:
sheetwalk read PHerc0125 PHerc0125 --windings 47 47 --ink --newest --z 16700 17600 --detector studio  # the lower line
# the sheet: about a day on four processor cores; we took larger steps from tile to tile, which is three times as fast
sheetwalk read PHerc0125 PHerc0125 --windings 41 49 --ink --control --newest --join --patch 640
python bench/ink_rows.py PHerc0125 49 48 47 46 45 44 43 42 41 41-49 --from 8 --to 166 --across 40
python bench/ink_halves.py PHerc0125 41-49  # the upper half foretells the lower one
python bench/ink_labels.py  # the labels, from docs/pherc0125_inks.npz
python bench/ink_rows.py PHerc0125 44 45 46
python bench/ink_lines.py PHerc0125 41 42 43 44 45 46 47 48 49 --picture clearest.jpg
```

