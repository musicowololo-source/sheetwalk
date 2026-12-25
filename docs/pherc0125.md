# PHerc. 0125: lines with shapes of Greek letters

**On eight neighbouring windings of PHerc. 0125, a scroll of the 2027 Grand Prize, a public ink detector shows lines, and in
some of them shapes of Greek letters. A second one, trained separately, draws the same shapes. With the layers in reverse
order there are none. We are no papyrologists and give no reading. We know of no published reading of this scroll (25
December 2026). An AI (Claude, by Anthropic) made the pictures, the tests and this page.**

![Five lines at the head of a column on winding 46: the ink as two detectors show it, the papyrus, and both controls](pherc0125_letters.jpg)

*Winding 46 as sheetwalk lays it flat, 2.4 to 6.2 cm from its left edge and 0.9 to 4.1 cm from the upper one; the middle lies
at z 18,649, y 3,054, x 4,300 of the scan 20250821151825. The ink was read in the team's scan of 23 December, by [Argus
V3](https://huggingface.co/ruiconte/argus-v3) by ruiconte and by [Reader V4](https://huggingface.co/domenicor046/reader-v4) by
Domenico Russo, both as published. PHerc. 0125 is not among the scrolls that they learned from. Reader V4 was trained from
scratch, on labels thinned to the middle of the strokes. The ink and the control of a detector have the same greys. Nothing
is drawn on the pictures. All further pictures are by Argus V3 where they name no other.*

![Ten lines of a column on winding 44: the ink as two detectors show it, the papyrus, and both controls](pherc0125_lines.jpg)

*Ten lines of one column on winding 44, 1.6 to 6.0 cm from its left edge and 3.7 to 8.8 cm from the upper one, read in the
same way; the middle lies at z 15,016, y 3,394, x 4,436.*

![The whole column on winding 44 from the upper edge 16 cm down: the papyrus, the ink and the controls of both detectors](pherc0125_column.jpg)

*The whole column, from the upper edge 16 cm down. The ticks beside it are 5.25 mm apart, and where the first one stands comes
from Argus V3 alone. At 21 of the 28 its line stands out from the gaps above and below more than at any tick of its control,
halfway between the ticks at 2 of 27. With Reader V4 it is 23, and 3. Grey: no papyrus, or not read by both. [This piece
as a surface for VC3D](pherc0125_column.tar.xz), upright as here, 1 MB.*

![The upper 4 cm of windings 49 to 42 from end to end: the ink on the left, the control on the right](pherc0125_edge.jpg)

*The upper 4.2 cm of windings 49 to 42 from end to end, the outermost above, in the order in which the scroll unrolls: 1.1 m
of the scroll, with 262 cm² of papyrus. On the left the ink, on the right the control. Grey: no papyrus, or not read. [The
same eight pieces as surfaces for VC3D](pherc0125_edge.tar.xz), upright as here, 5 MB.*

## See it in your browser

[InkTab](https://pifulicaa.github.io/inktab/) by [pifulicaa](https://github.com/pifulicaa/inktab) runs the same two detectors in
Chrome or Edge on your own graphics card, with nothing to install. Choose *tifxyz from links*, paste the line below and press
*Find ink*: it is a [folder](browser) with the five lines of winding 46 and the ten of winding 44 as two small surfaces in the
scan of 23 December, upright as above. InkTab reads each of them a second time with the layers in reverse order.

```
https://github.com/musicowololo-source/sheetwalk/tree/main/docs/browser
```

We have no graphics card and have not run InkTab ourselves. That the two surfaces hold the papyrus of our pictures we have
checked.

## Could it be chance?

- **What the control is.** The detector gets 17 thin layers of papyrus, always the outermost one first. For the control it
  gets them in reverse order: cracks and fibres stay, ink should go. On a piece of PHerc. 0841 where the ink is known, the
  detector then does no better than a coin, [writes its author](https://huggingface.co/ruiconte/argus-v3).
- **Two detectors draw the same shapes.** On the papyrus of the first picture the ink of Reader V4 correlates with that of
  Argus V3 with 0.82, moved to 300 other places with 0.22 at most, and with the layers reversed with 0.22. On the whole
  column of winding 44 it is 0.72, 0.13 and 0.13. The team's own two detectors
  ([ink_9um](https://huggingface.co/scrollprize/ink_9um)), which learned from pieces of 1.2 mm, show more noise, and on the
  first picture the same ink: 0.43 and 0.46, moved 0.14 at most, reversed 0.06 and 0.12. So the shapes are in the scan, and
  not in one network. But detectors agree on bare papyrus too, on the two controls of that picture with 0.78: that it is ink
  say the controls and the next point.
- **One that cannot make up a letter shows ink in the same places.** These two see 5 mm at a time, more than a letter.
  [V8](https://huggingface.co/YoussefMoNader/ink-8um-v8in) by Youssef Nader, another network, sees 0.6 mm at a time, a quarter
  of a letter. On 1.8 cm of the third and fourth line of the same picture its ink correlates with that of Argus V3
  with 0.53, and moved to 300 other places nearby with 0.24 at most. Shown 1.2 mm at a time it is 0.58, and with the layers
  reversed 0.08. It marks places and draws no letters. All three have learned from some of the same scrolls, none from this
  one.
- **Turned, mirrored, moved.** With the winding turned, mirrored, or moved by half a tile Argus V3 draws the same shapes (six
  runs, correlation 0.94 to 0.96), and nearly the same on the older volume of the scroll, made from the same X-ray images
  (0.88). Moved to other places, 99 of 100 correlate with less than 0.19.
- **The first line stands at one height.** On windings 44 to 47 it is 11 to 12 mm below the edge of the papyrus, too far for
  the detector to see the edge from there, with little ink above it. Winding 47 is not as clean as the other three: it has
  some ink above that line, and a dark patch on its control. Windings 48 and 49 have such patches too.
- **The lines keep their distance.** See below.

![Two lines on winding 46: Argus V3, V8 with two window sizes, and V8 with the layers in reverse order](pherc0125_v8.jpg)

*The same 1.8 cm of the third and fourth line of winding 46 four times. The two pictures of V8 with windows of 1.2 mm have
the same greys.*

## Every strip by itself

A test that needs no letter ([ink_rows.py](../bench/ink_rows.py)): cut the winding into upright strips 3.7 mm wide, and ask
each alone at which distance between 4 and 7 mm its ink repeats on the way down. Bare papyrus answers anything, the strips of
one column give the same answer. We wrote the test down before the detector had seen this scan, but the older volume had
already shown us the lines on windings 44 and 45.

![Every strip of three windings with the distance at which its ink repeats](pherc0125_rows.png)

| | all strips together: share that repeats | by chance at most \* | mm between lines | neighbouring strips that agree | by chance at most \* |
|---|---:|---:|---:|---:|---:|
| winding 44 | **11.3 %** | 4.8 % | 5.27 | **13** of 33 | 4 |
| the same, control | 3.3 % | 3.4 % | 5.93 | 2 | 3 |
| winding 45 | **7.4 %** | 4.2 % | 5.23 | 4 of 34 | 4 |
| the same, control | 3.6 % | 3.6 % | 6.56 | 3 | 4 |
| winding 46 | **6.2 %** | 4.1 % | 5.27 | 4 of 34 | 3 |
| the same, control, upper 9 cm only | 6.2 % | 6.6 % | 6.08 | 2 | 4 |
| the column on winding 44 by Reader V4 | **14.8 %** | 5.9 % | 5.23 | **12** of 14 | 3 |
| the same, control | 3.1 % | 3.7 % | 5.98 | 2 | 3 |

\* in 99 of 100 trials in which the ink was cut into pieces of 3 to 5 mm and put together in another order

So the ink of all three windings repeats at nearly the same distance, more than chance would have it, and none of the controls
does. Strip by strip only winding 44 is clear, between 1 and 6 cm from its left edge; on the other two the strips between 9
and 12 cm come near to it, but hardly more of them agree than chance allows. With the strips cut at three other places it is
11 to 14 strips on winding 44, 5 on winding 45 and 4 to 8 on winding 46; all together they repeat as much as before, on
winding 46 twice every 5.45 mm. Reader V4 has read the column on winding 44 only, 1.2 to 6.5 cm from the left edge: wherever
the cuts lie, 12 of its 14 strips give the same distance, and 2 or 3 of its control.

The part from 8 to 42 mm below the upper edge of the eight windings is too short for single strips. All strips together
repeat more than in 99 of 100 trials on 6 of the eight windings, with the cuts moved by 0.9, 1.9 and 2.8 mm on 7, 5 and 6.
None of the controls ever does.

Where two windings touch, the same ink can show on both. Without all places closer than 0.11 mm to a neighbour it is still
11 strips of 30 on winding 44. And along the upper edge, where the same ink would show, the pictures of two neighbours
correlate with 0.09 to 0.20, elsewhere with 0.08 to 0.19 at most: a little shows twice, most of the ink is each winding's
own.

## What this does not show

- No reading. Which letters these are only a papyrologist can say, and none has seen them yet.
- These are the clearest places. At two others on winding 46, one 4 cm below the five lines and one 1 cm to the right of
  them, the detector shows so little that another AI, which was given the pictures without their names, took them for
  controls.
- The older volume led us to windings 44 and 45. In the scan of 23 December we have read the upper edge of windings 42 to
  49 and parts of six more of the 104: winding 36 shows shapes of letters too, windings 32, 40, 50, 55 and 60 none or
  hardly any. Below the upper 4 cm only windings 44 to 46 have been read, without the lowest 4 of their 21 cm.
- [aneova](https://github.com/aneova/PAPIRUS) suspects a few letters in the raw scan at another place, and calls them
  tentative. We have not looked there. [keethesh](https://github.com/keethesh/vctomo-ink) found no letters with another
  detector on 37 published pieces of five scrolls, this one among them.

## Repeat it

```sh
pip install "sheetwalk[ink] @ git+https://github.com/musicowololo-source/sheetwalk" vc-delta3d
# PHerc0125-windings.tar.xz and PHerc0125-count.tar.xz from the release, unpacked here
sheetwalk read PHerc0125 PHerc0125 --windings 46 46 --ink --control --newest --z 16900 20900  # the five lines
sheetwalk read PHerc0125 PHerc0125 --windings 46 46 --ink --control --newest --z 16900 20900 --detector reader-v4  # writes over the first
sheetwalk read PHerc0125 PHerc0125 --windings 42 49 --ink --control --newest --z 16200 20900  # the upper edge
sheetwalk read PHerc0125 PHerc0125 --windings 44 46 --ink --control --newest  # a night on four processor cores
python bench/ink_rows.py PHerc0125 44 45 46
python bench/ink_rows.py PHerc0125 42 43 44 45 46 47 48 49 --from 8 --to 42 --least 25 --shift 0
```

The pictures and the table were made with tiles of 512 pixels, `read` takes 256, as the detector was trained. We have run the
first of these commands on the files of the release, 17 minutes on four processor cores: its ink correlates with that of the
picture of the five lines with 0.87, and moved to other places of the winding with 0.24 at most.
