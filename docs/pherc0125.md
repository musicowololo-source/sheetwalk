# PHerc. 0125: lines with shapes of Greek letters

**On eight neighbouring windings of PHerc. 0125, a scroll of the 2027 Grand Prize, public ink detectors show lines, and at
three places, on windings 44, 45 and 46, shapes of Greek letters. Four detectors by three authors draw the same shapes, one of
them although it sees only 1.2 mm of papyrus at a time, less than half a letter. These three windings, read from edge to edge
and joined, are a sheet of 36 cm with columns of lines, one every 5.2 to 5.3 mm, that run on from winding to winding and end 3
cm above its lower edge. We are no papyrologists and give no reading. We know of no published reading of this scroll (26
December 2026). An AI (Claude, by Anthropic) made the pictures, the tests and this page.**

![Windings 46, 45 and 44 of PHerc. 0125 joined to one sheet of 36 cm, the ink on the papyrus, and below three places of it enlarged, with shapes of Greek letters](pherc0125_sheet.jpg)

*Above: windings 46, 45 and 44 as sheetwalk lays them flat, joined to one sheet, the way it lay before it was rolled. On the
papyrus as the team's scan of 23 December shows it stands in black the ink that [Argus
V3](https://huggingface.co/ruiconte/argus-v3) finds there. The wide dark patches, as those 10 to 12 cm from the left edge, show
in [the control](#the-lines-stand-in-columns) too and are hardly ink. White: no papyrus, or not read. Below: the three frames
3.4 times as large, a and b the plain mean of four detectors, c of three. Nothing is drawn on the pictures but the frames.*

## Three places, detector by detector

![Five lines at the head of a column on winding 46: the mean of four ink detectors, the papyrus, each detector alone, and the controls](pherc0125_letters.jpg)

*Frame a: winding 46, 2.4 to 6.2 cm from its left edge and 0.9 to 4.1 cm from the upper one; the middle lies
at z 18,649, y 3,054, x 4,300 of the scan 20250821151825. The ink was read in the team's scan of 23 December by four detectors,
each with its published weights: [Argus V3](https://huggingface.co/ruiconte/argus-v3) by ruiconte, [Reader
V4](https://huggingface.co/domenicor046/reader-v4) and [Reader V5](https://huggingface.co/domenicor046/reader-v5) by Domenico
Russo, and [Studio](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt/releases/tag/studio-softloss-20261023) by
Priyank Aranke. All four came out before this scan did, and none names PHerc. 0125 among the scrolls that it learned from. The
large picture is the plain mean of the four. The ink and the control of a detector have the same greys. Nothing is drawn on
the pictures.*

![The same five lines by Studio alone, beside the mean of the three other detectors, and both controls](pherc0125_studio.jpg)

*The same five lines by Studio alone, beside the mean of the three others. Studio, the network behind the First Letters of
PHerc. 211 and one of the two behind [those of PHerc. 1545](https://github.com/GreenTomato5/First-Letters-PHerc1545), sees 1.2
mm at a time, the square below the pictures: less than half a letter. Which layer it wants first we found out on labelled
pieces of PHerc. 0139, not here.*

![Five lines at the right edge of winding 45: the mean of four ink detectors, the papyrus, each detector alone, and the controls](pherc0125_right.jpg)

*Frame b: five lines at the right edge of the next winding, 45, by the same four detectors: 10.0 to 12.4 cm from its left
edge and 11.9 to 15.0 cm from the upper one; the middle lies at z 7,747, y 4,691, x 5,725. The lines begin one below the
other, with little ink to the left of them.*

![Ten lines of a column on winding 44: the mean of three ink detectors, the papyrus, each detector alone, and the controls](pherc0125_lines.jpg)

*Frame c and what lies below it: ten lines of one column on winding 44, 1.6 to 6.0 cm from its left edge and 3.7 to 8.8 cm
from the upper one, read in the same way by the first three, the controls by the first two; the middle lies at z 15,016, y
3,394, x 4,436.*

![The whole column on winding 44 from the upper edge 16 cm down: the papyrus, the ink and the controls of both detectors](pherc0125_column.jpg)

*The whole column, from the upper edge 16 cm down. The ticks beside it are 5.25 mm apart; the lines rise to the right, by
about 8 mm in 10 cm. Grey: no papyrus, or not read by both. [This piece as a surface for VC3D](pherc0125_column.tar.xz), upright as
here, 1 MB.*

![The upper 4 cm of windings 49 to 42 from end to end: the ink on the left, the control on the right](pherc0125_edge.jpg)

*The upper 4.2 cm of windings 49 to 42 from end to end, the outermost above, in the order in which the scroll unrolls: 1.1 m
of the scroll, with 262 cm² of papyrus. On the left the ink, the mean of Argus V3 and Reader V4, on the right the control.
Grey: no papyrus, or not read. [The same eight pieces as surfaces for VC3D](pherc0125_edge.tar.xz), upright as here, 5 MB.*

## See it in your browser

[InkTab](https://pifulicaa.github.io/inktab/) by [pifulicaa](https://github.com/pifulicaa/inktab) runs the first three of
these detectors in Chrome or Edge on your own graphics card, with nothing to install. Choose *tifxyz from links*, paste the
line below and press *Find ink*: it is a [folder](browser) with the five lines of winding 46, the five of winding 45 and the ten of
winding 44 as three small surfaces in the scan of 23 December, upright as above. InkTab reads each of them a second time with the layers in
reverse order.

```
https://github.com/musicowololo-source/sheetwalk/tree/main/docs/browser
```

We have no graphics card and have not run InkTab ourselves. That the three surfaces hold the papyrus of our pictures we have
checked.

## Could it be chance?

- **What the control is.** A detector gets 16 to 21 thin layers of papyrus, always the outermost one first. For the control it
  gets them in reverse order: cracks and fibres stay, ink should go. On a piece of PHerc. 0841 where the ink is known, Argus V3
  then does no better than a coin, [writes its author](https://huggingface.co/ruiconte/argus-v3).
- **Seven networks by five authors show the ink in the same places.** On the papyrus of the first picture, each with its
  published weights:

  | | by | sees at a time | its ink correlates with that of Argus V3 | the same, moved to 300 other places, at most | its ink with its own control |
  |---|---|---:|---:|---:|---:|
  | [Argus V3](https://huggingface.co/ruiconte/argus-v3) | ruiconte | 4.8 mm | | | 0.14 |
  | [Reader V4](https://huggingface.co/domenicor046/reader-v4) | Domenico Russo | 4.8 mm | **0.82** | 0.22 | 0.23 |
  | [Reader V5](https://huggingface.co/domenicor046/reader-v5) | Domenico Russo | 3.6 mm | **0.83** | 0.24 | 0.36 |
  | [Studio](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt), soft loss | Priyank Aranke | 1.2 mm | **0.76** | 0.23 | 0.14 |
  | [ink_9um](https://huggingface.co/scrollprize/ink_9um), two networks | the team | 1.2 mm | **0.43** and **0.46** | 0.14 | 0.21 and 0.18 |
  | [V8](https://huggingface.co/YoussefMoNader/ink-8um-v8in), 1.8 cm of two lines | Youssef Nader | 0.6 mm | **0.53** | 0.24 | |

  On the five lines of winding 45 the first four correlate with each other with 0.66 to 0.82, moved 0.27 at most, and each with
  its own control with 0.11 to 0.28. On the ten lines of winding 44 the first three correlate with 0.72 to 0.79, moved 0.20 at
  most, and on the whole column there Argus V3 and Reader V4 with 0.72, moved 0.13 at most. So the shapes are in the scan, and
  not in one network.
- **What that does not prove.** The networks have much in common: Argus V3 goes on from an earlier Reader, and all of them
  learned partly from the same scrolls and labels, by what their authors write none from this one. Detectors agree on bare
  papyrus too, on the controls of the first picture Argus V3 and Reader V4 with 0.78. That it is ink say the controls: they
  show patches, most of them towards the right edge, and not the letters. The control of Reader V5 says less than the others:
  it looks by itself for the depth at which the ink lies, and with the layers in reverse order it still draws a part of the
  strokes.
- **Those that see little at a time cannot make up a letter.** The first three see more than a letter at once and might
  complete one. Studio sees less than half of one, V8 a quarter. V8 marks places and draws no letters; shown 1.2 mm at a time
  its ink correlates with that of Argus V3 with 0.58, and with the layers reversed with 0.08.
- **Turned, mirrored, moved.** With the winding turned, mirrored, or moved by half a tile Argus V3 draws the same shapes (six
  runs, correlation 0.94 to 0.96), and nearly the same on the older volume of the scroll, made from the same X-ray images
  (0.88). Moved to other places, 99 of 100 correlate with less than 0.19.
- **The first line stands at one height.** On windings 44 to 47 it is 11 to 12 mm below the edge of the papyrus, too far for
  the detector to see the edge from there, with little ink above it. Winding 47 is not as clean as the other three: it has
  some ink above that line, and a dark patch on its control. Windings 48 and 49 have such patches too.
- **The lines stand in columns, at one distance.** See below.

## The lines stand in columns

A test that needs no letter ([ink_rows.py](../bench/ink_rows.py)): take a piece 4 cm wide, average its ink along straight
lines that run right across it, and ask along which slope, and at which distance between 4 and 7 mm, it repeats best on the
way down, from 0.8 to 16.6 cm below the upper edge. We slid this piece along the joined sheet, centimetre by centimetre.

![Windings 46, 45 and 44 joined to one sheet of 36 cm: the ink by Argus V3, its control, how much of both repeats along straight lines, and how dark the papyrus is at every height](pherc0125_across.jpg)

*The sheet of windings 46, 45 and 44 from edge to edge, 36 cm long and 20 cm high. Grey: no papyrus, or not read. In the
charts blue is the ink and grey the control; the dashed line is the most that any place gave in 1,000 trials in which the
rows were cut into pieces of 3 to 5 mm and put together in another order.*

- **The lines run on from winding to winding.** At 13 of 33 places more of the ups and downs of the ink repeats than chance
  gives at any of the 33, 26 %, and always with one line every 5.2 to 5.3 mm. It is most, 41 %, where winding 45 ends and
  winding 44 begins. In the control it is 17 % at most, by chance 22 %.
- **Each winding shows them alone.** Winding 44: 39 % repeats at 1 to 5 cm from its left edge, 27 % at 9 to 13 cm. Winding
  45: 39 % at 9 to 13 cm. Winding 46: 31 % at 7 to 11 cm. By chance it is nowhere on them more than 22 to 25 %. The controls
  reach 16 to 18 %, by chance 20 to 23 %. With pieces of 3 cm the lines stand out at the same four places, with pieces of 5
  cm at three of them. Lines that bend, as those in the left half of winding 46 seem to, this test does not find.
- **So do the two others that we have read from edge to edge**, both at their left edge: 26 % repeats on winding 43, every 5.1
  mm, and 30 % on winding 36, every 5.7 mm. By chance it is 22 % on them at most, and the controls reach 14 and 11 %.
- **Reader V4 draws them too.** We have asked it at the two places where Argus V3 shows the lines best: 38 % repeats on the
  left column of winding 44, every 5.23 mm, and 30 % on the right one of winding 45, every 5.26 mm. By chance it is 22 %
  there at most, and its controls reach 12 and 16 %.
- **The lines end at one height.** 16.5 to 17 cm below the upper edge, 3 cm above the lower one, the ink becomes less on all
  three windings: it covers 17 to 20 % of the papyrus just above (14 to 16.5 cm) and 6 to 9 % below (17 to 20 cm), the
  control 11 to 14 % and 9 to 11 %. On winding 36 it is 23 and 7 %, with 9 and 8 % in the control; on winding 43 both fall by
  half. With the first line 11 to 12 mm below the upper edge that is what columns of some 30 lines with a margin above and
  below would look like.
- **Every strip by itself.** The same question to upright strips 3.7 mm wide, each alone: on winding 44 13 of 33 strips, side
  by side, give the same distance, 5.2 to 5.3 mm, by chance 4 at most in 99 of 100 trials, in the control 2. Wherever the
  cuts lie it is 11 to 14. Reader V4 has read the 14 strips of the left column there: 12 of them give the same distance, by
  chance 3, in the control 2 or 3. On windings 45 and 46 hardly more strips agree than chance allows. This test we wrote down
  before the detector had seen the scan, the one above after we had seen that the lines rise.
- **The upper edge of eight windings.** The part from 8 to 42 mm below it is too short for a winding alone, but all strips of
  windings 42 to 49 together are clear: 18 % of the ups and downs repeat every 5.4 mm by Argus V3, 15 % every 5.3 mm by Reader
  V4, wherever the cuts lie, and in 1,000 trials never more than 13 and 12 %. The controls repeat most at 7 mm, where the
  range of the test ends, with 10 to 11 %, about what chance gives.
- **It is each winding's own ink.** Where two windings touch, the same ink can show on both. Without all places closer than
  0.11 mm to a neighbour the lines still stand out, on winding 44 with 51 and 42 % (by chance at most 38 %), on winding 45
  with 42 % (31 %). And along the upper edge, where the same ink would show, the pictures of two neighbours correlate with
  0.09 to 0.20, elsewhere with 0.08 to 0.19 at most: a little shows twice, most does not.

## What this does not show

- No reading. Which letters these are only a papyrologist can say, and none has seen them yet.
- These are the clearest places. At two others on winding 46, one 4 cm below the five lines and one 1 cm to the right of
  them, the detector shows so little that another AI, which was given the pictures without their names, took them for
  controls.
- The older volume led us to windings 44 and 45. In the scan of 23 December we have read the upper edge of windings 42 to
  49 and parts of six more of the 104: winding 36 shows shapes of letters too, windings 32, 40, 50, 55 and 60 none or
  hardly any. Below the upper 4 cm only windings 36 and 43 to 46 have been read so far.
- [aneova](https://github.com/aneova/PAPIRUS) suspects a few letters in the raw scan at another place, and calls them
  tentative. We have not looked there. [keethesh](https://github.com/keethesh/vctomo-ink) found no letters with another
  detector on 37 published pieces of five scrolls, this one among them.

## Repeat it

```sh
pip install "sheetwalk[ink] @ git+https://github.com/musicowololo-source/sheetwalk" "vc-delta3d>=0.3"
# PHerc0125-windings.tar.xz and PHerc0125-count.tar.xz from the release, unpacked here
sheetwalk read PHerc0125 PHerc0125 --windings 46 46 --ink --control --newest --z 16900 20900  # the five lines
sheetwalk read PHerc0125 PHerc0125 --windings 46 46 --ink --control --newest --z 16900 20900 --detector reader-v4  # writes over the first
sheetwalk read PHerc0125 PHerc0125 --windings 46 46 --ink --control --newest --z 16900 20900 --detector reader-v5  # its 3D part alone
sheetwalk read PHerc0125 PHerc0125 --windings 46 46 --ink --newest --z 18330 18970 --detector studio  # the third line, an hour
sheetwalk read PHerc0125 PHerc0125 --windings 42 49 --ink --control --newest --z 16200 20900  # the upper edge
sheetwalk read PHerc0125 PHerc0125 --windings 44 46 --ink --control --newest --join  # a night on four processor cores
python bench/ink_rows.py PHerc0125 44 45 46 44-46 --from 8 --to 166 --across 40
python bench/ink_rows.py PHerc0125 44 45 46
python bench/ink_rows.py PHerc0125 42 43 44 45 46 47 48 49 --from 8 --to 42 --least 25 --shift 0 --pool
```

The pictures and the table were made with tiles of 512 pixels, `read` takes 256, as Argus V3 was trained; with `--patch 640` it
takes half the time. Of Reader V5 `read`
runs the 3D part alone; its picture of the five lines correlates with that of the complete one, which we ran apart, with
0.95. Studio looked at a new place every 80 pixels, `read` takes 64. We have run the first of these commands on the files of
the release, 17 minutes on four processor cores: its ink correlates with that of the picture of the five lines with 0.87, and
moved to other places of the winding with 0.24 at most.