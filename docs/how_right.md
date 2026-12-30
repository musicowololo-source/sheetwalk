# How right is it?

All our tests of [sheetwalk](../README.md) in full. The [README](../README.md#how-right-is-it) has the short
version, and what five other projects have measured on our windings with programs of their own.

- [What the numbers mean](#what-the-numbers-mean)
- PHerc. Paris 4, by what people marked there: [the number](#is-the-number-right), [the
  surface](#is-the-surface-on-the-sheet), [the ink](#is-the-ink-on-the-surface), [the
  confidence](#it-knows-where-it-is-unsure)
- [The certificate](#the-certificate), and [beside the team's winding model](#beside-the-teams-winding-model)
- 16 scrolls, [by the patches of ATLAS-15k](#by-10153-patches-on-16-scrolls), and six [by those of
  sheetvote](#by-the-patches-of-sheetvote-on-six-scrolls)
- Beside others: [HerculeX](#beside-herculex), [turncount](#beside-turncount), [the windings of
  GreenTomato5](#beside-the-windings-of-greentomato5),
  [37 published windings of PHerc. 0139](#pherc-0139-by-37-published-windings)
- [Letters that were read there before](#letters-that-were-read-there-before), [shapes of letters on PHerc.
  0125](pherc0125.md), and [where to look first](#where-to-look-first)
- [All scrolls, by the scan alone](#all-scrolls-by-the-scan-alone)
- [Where the count drifts, and why](drift.md)
- [The programs that repeat these tests](#the-programs-that-repeat-these-tests)

## What the numbers mean

Where the sheets lie as close together as here, some surface is near any place at all. So every judge asks a
second time, after moving each point by 10 to 60 voxels in a random direction across the scroll. What comes
out by chance in this way stands in brackets, in all tables below. Where a range is given, the rows, the fibres or
the parts of the scrolls were drawn again 2,000 times, and 95 % of what came out lies in it.

People have marked more on PHerc. Paris 4 than on any other scroll, so this is where a count can be checked.
sheetwalk has never read any of these marks. The published fit ("generation 19", 41,000 steps on an RTX 5090)
had those with a star among its inputs. All numbers of the next four sections are for the whole scroll.

## Is the number right?

Both are judged by the same points, those for which both have a number. The fit has one everywhere, sheetwalk
has none for 7 % of the points.

| what people marked | | sheetwalk | published fit |
|---|---|---:|---:|
| rows of points from sheet to sheet, each with its number \* | 202 rows | 151 exactly right | **152** exactly right |
| the longest of these, 30 to 51 windings each \* | 11 rows | **11** exactly right | 8 exactly right |
| points numbered from the axis \* | 56 points | **54** right | 52 right |
| strips of points along one sheet | 5,035 points | **95.4 %** on one winding | 90.4 % on one winding |

So it counts as well as the fit on the rows that the fit was given, and better on the strips that neither of
them was given. The outer half of the scroll is hard for both: beyond winding 65 sheetwalk has 17 of 39 rows
right, the fit 18. But their mistakes differ. Around slice 15,500 the fit loses windings there: people counted
104 on these rows, sheetwalk has 105, the fit 79. Of the wrong rows 29 are wrong in both, 21 in the fit alone
and 22 in sheetwalk alone; 37 of ours are off by one. The weights of sheetwalk were chosen on slices 8,448 to
11,520. In the rest of the scroll it has 82 of 106 rows right, and so has the fit.

## Is the surface on the sheet?

A verified patch, a fibre or one of the strips above runs on one sheet, so one and the same winding has to lie
on it from end to end. `on it` is the share of all traced points that have a winding within 4 voxels, `right`
the share that have the right winding within 4 voxels.

| | | on it | right | nearest |
|---|---|---|---|---|
| 21,141 patches \*, 2,000,000 points | sheetwalk | **93.2 %** (55) | **80.6 %** (23) | 84.0 % (41) |
| | published fit | 73.4 % (52) | 67.9 % (23) | **87.5 %** (45) |
| 645 fibres \*, 595,130 points | sheetwalk | **68.6 %** (59) | 46.2 % (20) | 62.5 % (32) |
| | published fit | 55.7 % (59) | **48.6 %** (21) | **81.0 %** (37) |
| 125 strips, 5,413 points | sheetwalk | **95.7 %** (47) | **93.6 %** (35) | **97.0 %** (70) |
| | published fit | 76.4 % (48) | 71.9 % (33) | 89.8 % (65) |

`nearest` asks for less: the nearest winding, up to 20 voxels away, is the right one. There the fit is better
on patches, and on fibres by far. Its windings are smoother and keep their order through bad places, but they
often run beside the sheet; those of sheetwalk lie on it, which is what a rendering needs. Of all points on
them 82.9 % (50) lie on a predicted sheet, of those of the fit 48.7 % (42), and 97.0 % (58) of the predicted
sheets have a winding, with the fit 63.7 % (54). In exchange 12.7 % of our points share their sheet with
another winding, where the numbers do not fit the papyrus; with the fit it is 6.5 %.

![Two windings of PHerc. Paris 4 on the published fit and on sheetwalk](fibres.jpg)

*The papyrus itself on two windings, between slices 11,600 and 15,000, drawn from the scan in the same way for
both. Where a surface leaves its sheet it runs through the gap beside it and is black. Where it cuts across many
sheets their edges show like the grain of wood, as near both ends of winding 90 of the fit. White is where
sheetwalk has no surface.*

![The published fit and sheetwalk, side by side](side_by_side.jpg)

*z = 15,552, half-way between the axis and the edge in four fixed directions. Left the scan, in the middle the
published fit, right sheetwalk. Equal colours mean equal numbers, after one shift for the whole slice, because
the two begin to count at different sheets.*

## Is the ink on the surface?

sheetwalk does not look at the 3D ink map when it unrolls, so this is one more check. Of all ink in the map, all
along the scroll, so much has a winding nearby:

| ink with a winding within | 4 voxels | 6 voxels | 10 voxels |
|---|---:|---:|---:|
| sheetwalk | **65.8 %** (55) | **82.0 %** (73) | **92.3 %** (88) |
| published fit | 57.1 % (54) | 75.0 % (72) | 89.7 % (88) |

The windings lie so close together that chance alone does much here. Beyond it sheetwalk has 11.2 points more
within 4 voxels, the fit 3.2. A third of what the map calls ink is still farther than that from any of our
windings; how much of it is writing we have not looked into.

## It knows where it is unsure

Every scroll is counted five times, four of them with the weight of all evidence changed by chance. Where little
holds a number it comes out differently. This gives every point of a winding a confidence, `confidence.tif`:

| right, if one keeps the surest | 100 % | 90 % | 80 % | 70 % | 50 % | 30 % |
|---|---:|---:|---:|---:|---:|---:|
| patches | 88.4 % | 91.6 % | 93.3 % | 94.0 % | 94.5 % | 93.5 % |
| fibres | 67.3 % | 69.6 % | 72.0 % | 74.5 % | 79.9 % | 84.8 % |

The three numbers of the formula behind it were fitted on slices 8,448 to 11,520. The same recounts decide what
goes into `relative_windings.json`: two sheets stay in one row only where all five counts agree on the distance
between them. Of all pairs of sheets in the rows that people counted 84.1 % have the right distance, of those on
which the counts agree 87.1 %.

## The certificate

`sheetwalk certify` asks the surface prediction once more, without the count. From every point of a winding it
goes straight across to the next winding and reads the prediction on the way. If no other sheet shows in between
and a gap parts the two, the step from this winding to the next is one step. `certificate.tif` in the folder of
every winding gives the share of such lines, 0 to 100, for every 4 × 4 points of its grid (72 voxels, 0.7 mm), and
255 where nothing can be said. From 80 on the step is called certified. `certified_windings.json` holds rows of
points from winding to winding in which every step is certified, in the format of `relative_windings.json`, and
`certified.csv` the certified share of every winding. PHerc. 0332 takes two minutes and 1.2 GB, PHerc. Paris 4 18
minutes and less than 4 GB, on three processor cores. A certified step lies under 83 % of the papyrus of PHerc.
0332, 80 % of PHerc. 1451 and 82 % of PHerc. Paris 4.

People say how many windings lie between two places: on the rows they counted, and along a fibre they traced,
where one turn on is the next winding. Our number is the difference of the two winding numbers. The pairs are
those of which both places lie on one of our windings and between which we count one winding or more; the
certificate has nothing to say about two places on one winding. sheetwalk has read none of these marks.

| | pairs | our number right | certified | right when certified | right when not |
|---|---:|---:|---:|---:|---:|
| rows that people counted, PHerc. Paris 4 | 8,953 | 94.0 % (26) | 92 % | **97.6 %** (26) | 52 % |
| the next turn of a traced fibre, PHerc. 0332 | 240 | 87.1 % (18) | 95 % | **89.9 %** (22) | 33 % |
| PHerc. 1451 | 436 | 82.3 % (27) | 85 % | **87.3 %** (34) | 55 % |
| PHerc. Paris 4 | 279 | 90.7 % (31) | 90 % | **93.6 %** (33) | 64 % |

So a certified number is 3 to 5 points more often right: +3.6 (1.9 to 5.8) on the rows, +2.8 (0.9 to 4.9), +4.9
(3.0 to 7.1) and +2.9 (1.2 to 5.9) on the fibres. What the certificate turns down is right in a third to two
thirds of the cases. Drawing the rows or fibres again moves the bold numbers by 2 points on the rows and by 4 to 8
on the fibres. Nothing was chosen on PHerc. 1451.

What went against us:

- Of our wrong numbers 37 % are certified all the same on the rows, and 61 to 74 % on the fibres, where a wrong
  number is always a winding too many.
- With every second winding left out 7 % of the papyrus of PHerc. 0332 and 12 % of PHerc. Paris 4 are still
  certified (measured on 2,000 and 500 slices).
- Our own confidence picks the right numbers about as well: at the same share kept the certificate is ahead by 1.4
  points (-0.4 to 3.3) on the rows and by 0.4, 1.9 and 1.2 on the fibres, and every range holds zero.
- Half of the gain on the rows and a third of it on the fibres comes from easy places.
- A block of lines is no more right than one line.
- It is weakest where it matters most: on windings 80 to 100 of PHerc. Paris 4 a certified number is right in 83 %
  (63 to 100), where our confidence is 50 to 80 in 77 % (61 to 92).
- It does not see a winding that has changed its sheet: 8 to 11 % of the pairs on fibres that could be judged.
- On fibres 42 to 65 % of the pairs cannot be judged at all, because no winding of ours lies within 4 voxels of the
  fibre at one of the two places.
- It reads the same prediction as the count. It is a second reading, no second source, and it repairs nothing.
- Whether a spiral fit gains from these rows was not tried.

## Beside the team's winding model

The team has published the rays that its [winding inference
model](https://huggingface.co/scrollprize/winding_model_9um) counted on PHerc. Paris 4. On the rows that people
counted there, a ray has an answer for a pair if it passes both places within 20 voxels:

| 3,317 pairs of sheets that both can answer | right | range |
|---|---:|---:|
| the team's winding inference model | 86.7 % | 83.0 to 89.8 |
| sheetwalk | 93.5 % | 90.0 to 96.2 |
| sheetwalk, the 94 % that it certifies | 96.1 % | 93.3 to 98.1 |

By chance our number is right in 23 % of all pairs and a certified one in 26 %; chance was not asked of the rays.
What makes the difference smaller than it looks:

- The model was read from single published rays, which pass a little beside the places. Where three or more of its
  rays agree it is as right as sheetwalk: 93.4 % (89.0 to 96.7) against 92.2 % (87.4 to 96.0) of 679 pairs, a
  fifth of all.
- Both know this scroll. The weights of sheetwalk were chosen on a sixth of it, and the public description of the
  model names it among its training sets. On PHerc. 0332 and PHerc. 1451 we have no rays of the model to compare
  with.
- sheetwalk has no number for 8.5 % of all pairs. On the 244 of them that a ray answers the model is right in
  74.2 % (64.9 to 82.8).
- We take this model, the winding model of August, to be the one behind the published rays. The [winding surface
  models](https://huggingface.co/scrollprize/winding_surface_model) of December, to which the rules of the Progress
  Prizes point, were not run by us. ToukoUrsin has made rays from one of them
  ([wsm-v3-bridge](https://github.com/ToukoUrsin/wsm-v3-bridge)) and finds it level with the published rays on this
  scroll: right for 94.7 and 94.6 % of 1,542 pairs of places that lie one winding apart.

The model is a good second opinion where it has a ray: where it says what we say, for 87.1 % of the 3,317 pairs, we
are right in 96.6 % (94.4 to 98.2), and with the certificate on top in 98.0 % (96.3 to 99.1) of the 83.1 % that both
keep.

## By 10,153 patches on 16 scrolls

[ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) by Samir Lerognon holds small surfaces from 28
scrolls, about 4 mm wide, each of them traced on one sheet. sheetwalk has never read them, and nothing was tuned on
these scrolls. `on it` is again the share of their points that have one of our windings within 4 voxels, `one
winding` the share of these that have the same winding as the rest of their patch, and `where sure` the same for the
points to which sheetwalk gives a confidence of 80 % or more ([atlas.py](../bench/atlas.py)):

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
| PHerc. 0125 | 1,038 | 85.7 % (58) | 90.9 % (68) | 98.3 % (76) |
| PHerc. 0826 | 618 | 84.1 % (54) | 89.2 % (69) | 97.5 % (73) |
| PHerc. 0257 | 44 | 82.7 % (64) | 75.7 % (50) | 96.9 % (56) |
| PHerc. 1545 | 685 | 81.6 % (58) | 87.7 % (66) | 98.2 % (73) |
| PHerc. 0813 | 580 | 79.8 % (56) | 87.2 % (64) | 97.3 % (70) |
| PHerc. 1218 | 739 | 79.1 % (55) | 88.9 % (69) | 96.7 % (76) |
| PHerc. 0268 | 22 | 77.9 % (55) | 75.4 % (70) | 97.6 % (89) |
| PHerc. 0814 | 614 | 55.8 % (39) | 84.6 % (60) | 97.5 % (68) |
| all | 10,153 | 85.3 % (54) | 92.1 % (68) | 98.2 % (73) |

So the confidence means the same on every one of these scrolls: where it is high, the winding stays on its sheet.
What such small patches cannot tell is whether the number of the winding is right from one end of the scroll to the
other.

## By the patches of sheetvote on six scrolls

[sheetvote](https://github.com/samvsnvsn/sheetvote) by samvsnvsn came out on 25 December, after our windings. It traces every
place of a scroll about five times from random starts and keeps the patches on which the tracings agree, 81,664 of them on
these six scrolls. They are wider than those of ATLAS-15k, so they can ask over the length of a word: how often do two places
on one patch lie on one and the same winding of ours ([votes.py](../bench/votes.py))? `sure` is again where our confidence is
80 % or more, here at both places.

| scroll | patches | on it | 2 to 4 mm apart | 10 to 15 mm apart | 2 to 4 mm, sure | 10 to 15 mm, sure |
|---|---:|---:|---:|---:|---:|---:|
| PHerc. 0125 | 18,401 | 92.0 % (52) | 81.4 % (52) | 77.8 % (41) | 97.1 % (68) | 91.1 % (49) |
| PHerc. 0191 | 12,371 | 87.0 % (52) | 78.9 % (46) | 71.6 % (29) | 96.1 % (57) | 89.5 % (31) |
| PHerc. 0211 | 10,958 | 91.3 % (53) | 81.9 % (50) | 79.6 % (37) | 96.6 % (62) | 89.8 % (40) |
| PHerc. 0257 | 7,589 | 85.1 % (50) | 73.0 % (44) | 61.0 % (30) | 96.6 % (64) | 88.1 % (50) |
| PHerc. 1203 | 12,633 | 91.4 % (53) | 79.7 % (45) | 76.2 % (30) | 95.7 % (55) | 88.9 % (31) |
| PHerc. 1447 | 19,712 | 87.7 % (48) | 87.1 % (56) | 88.6 % (39) | 96.2 % (63) | 95.1 % (42) |

Not all that is missing need be our mistake. By ATLAS-15k 3 to 10 % of the pairs on a patch of sheetvote lie on two sheets, says
its own page. And it reads the same prediction of the sheets as we do: where that runs from one sheet into the next, both can
follow it.

The turns of [turncount](#beside-turncount) for PHerc. 0125 by the same patches: 63.8 % (33) of the places have a turn within 4
voxels, and two places 2 to 4 mm apart lie on one turn in 84.5 % (58), 10 to 15 mm apart in 56.4 % (35).

## Beside HerculeX

[HerculeX](https://github.com/adambetka2/HerculeX) by Adam Betka has laid out [14
scrolls](https://huggingface.co/datasets/broekzak/herculex_sheets), each as one strip joined from tens of thousands of
pieces; where the pieces join, and their order along the roll, are approximate, says its page. Ten of them are also
here. [herculex.py](../bench/herculex.py) judges both by the same patches of ATLAS-15k, in 12 bands of each scroll
drawn by a fixed seed. `on it`: points with a surface within 4 voxels. `kept`: pairs of points of one patch, one
letter apart (2 to 3 mm), that are as far apart on the flat sheet, to a tenth. `sure`: our points with a confidence of
80 % or more. The range comes from drawing the bands again.

| scroll | patches | on it: sheetwalk | on it: HerculeX | kept, of all pairs: sheetwalk | kept, of all pairs: HerculeX | kept, where both have the pair: sheetwalk | kept, where both have the pair: HerculeX | sure: share of points | sure: kept |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PHerc. 0191 | 68 | 85.6 % (57) | 72.2 % (46) | 60.8 % (15) | 44.9 % (11) | 85.8 % (51) | 75.9 % (47) | 21.1 % | 95.3 % |
| PHerc. 0211 | 103 | 83.8 % (54) | 76.1 % (46) | 63.8 % (16) | 49.2 % (10) | 90.9 % (54) | 80.3 % (47) | 46.9 % | 96.7 % |
| PHerc. 0257 | 35 | 77.0 % (57) | 56.6 % (39) | 41.0 % (11) | 25.6 % (6) | 80.4 % (39) | 70.4 % (36) | 8.7 % | 96.4 % |
| PHerc. 0358 | 86 | 86.5 % (57) | 70.4 % (45) | 65.1 % (15) | 35.8 % (9) | 89.2 % (47) | 69.6 % (42) | 57.7 % | 97.8 % |
| PHerc. 0800 | 964 | 87.3 % (52) | 71.6 % (40) | 70.7 % (18) | 45.6 % (10) | 94.6 % (68) | 80.8 % (57) | 63.5 % | 98.2 % |
| PHerc. 0813 | 369 | 76.1 % (52) | 62.3 % (39) | 48.2 % (14) | 31.7 % (8) | 83.3 % (54) | 73.6 % (48) | 23.9 % | 91.7 % |
| PHerc. 0826 | 358 | 83.9 % (55) | 66.2 % (43) | 59.9 % (18) | 37.3 % (10) | 86.6 % (61) | 76.3 % (52) | 25.7 % | 95.9 % |
| PHerc. 1203 | 374 | 84.4 % (57) | 68.2 % (45) | 62.4 % (17) | 37.6 % (9) | 88.5 % (55) | 74.9 % (45) | 38.0 % | 96.2 % |
| PHerc. 1447 | 615 | 89.1 % (53) | 75.6 % (44) | 78.6 % (20) | 55.3 % (13) | 96.7 % (68) | 87.9 % (60) | 74.9 % | 98.4 % |
| PHerc. 1545 | 359 | 79.6 % (55) | 70.5 % (47) | 54.2 % (17) | 40.2 % (12) | 84.7 % (58) | 76.2 % (52) | 22.4 % | 90.2 % |
| all 10 | 3,331 | 84.7 % (54) | 70.3 % (43) | 64.9 % (17) | 43.1 % (11) | 91.2 % (62) | 79.8 % (53) | 48.3 % | 97.4 % |
| 95 % range |  | 82.5 to 86.3 | 68.3 to 72.2 | 61.3 to 67.9 | 39.8 to 46.1 | 89.4 to 92.7 | 76.8 to 82.3 | 41.7 to 53.8 | 96.3 to 98.1 |
| mean of the scrolls |  | 83.3 % (55) | 69.0 % (43) | 60.5 % (16) | 40.3 % (10) | 88.1 % (56) | 76.6 % (49) | 38.3 % | 95.7 % |

They are not the numbers of the section before. Here at most 12 bands of a scroll were judged, and the distance is the
one to the surface between the points of a grid, without the squares that have a side longer than two steps;
[atlas.py](../bench/atlas.py) takes the distance across the sheet at the nearest point of the grid. Both methods are
measured in the same way.

How far sheetwalk is ahead, in points of a hundred, with the range:

| scroll | bands | patches | on it | kept, of all pairs | kept, where both have the pair |
|---|---:|---:|---:|---:|---:|
| PHerc. 0191 | 8 of 8 | 68 of 68 | +13.4 (+4.4 to +23.6) | +15.9 (+7.8 to +25.0) | +9.9 (+4.2 to +16.4) |
| PHerc. 0211 | 8 of 8 | 103 of 103 | +7.6 (+3.6 to +12.5) | +14.6 (+4.5 to +26.5) | +10.6 (+0.3 to +27.2) |
| PHerc. 0257 | 12 of 13 | 35 of 44 | +20.3 (+14.8 to +36.0) | +15.4 (+6.0 to +21.2) | +10.0 (-14.6 to +23.6) |
| PHerc. 0358 | 11 of 11 | 86 of 86 | +16.1 (+10.5 to +21.5) | +29.3 (+15.6 to +36.2) | +19.6 (+10.1 to +25.9) |
| PHerc. 0800 | 12 of 28 | 964 of 2,022 | +15.7 (+13.8 to +18.5) | +25.1 (+20.6 to +30.5) | +13.7 (+9.1 to +22.5) |
| PHerc. 0813 | 12 of 19 | 369 of 580 | +13.7 (+8.1 to +18.8) | +16.5 (+11.3 to +21.5) | +9.7 (+3.4 to +14.6) |
| PHerc. 0826 | 12 of 20 | 358 of 618 | +17.7 (+13.1 to +23.1) | +22.6 (+17.4 to +27.5) | +10.3 (+2.9 to +17.3) |
| PHerc. 1203 | 12 of 23 | 374 of 812 | +16.2 (+13.7 to +18.5) | +24.8 (+20.5 to +28.7) | +13.7 (+9.4 to +18.4) |
| PHerc. 1447 | 12 of 30 | 615 of 1,477 | +13.6 (+5.8 to +20.9) | +23.3 (+14.8 to +31.0) | +8.8 (+6.0 to +12.8) |
| PHerc. 1545 | 12 of 24 | 359 of 685 | +9.1 (+5.1 to +13.5) | +14.0 (+9.2 to +19.3) | +8.6 (+4.9 to +13.3) |
| all 10 | 111 of 184 | 3,331 of 6,495 | +14.4 (+12.6 to +16.2) | +21.8 (+19.5 to +24.2) | +11.4 (+9.3 to +14.0) |

sheetwalk covers more of the papyrus, and chance rises with that: beyond chance, `on it` is 31 % against 27 %. What
HerculeX does better: it is one strip, where 10.2 % of our pairs lie on two windings and count as lost; its grid is
finer (8 voxels against 18); and it holds the same papyrus twice less often. Its surface lies as close as ours: where
each has one, it is 1.30 (sheetwalk) and 1.33 voxels (HerculeX) from the points in the median. But for 16 % of the pairs
that both have, its two points lie on pieces far apart on the strip. HerculeX is ahead in 6 of the 111 bands, and for
4.8 % of the points only it has a surface.

<details><summary>All numbers of the total</summary>

```
                                              sheetwalk                     HerculeX                      sheetwalk ahead by
points: 2,554,696
  a surface within 4 voxels                   84.7% (54)  82.5 to 86.3      70.3% (43)  68.3 to 72.2      +14.4  +12.6 to +16.2
  within 2 voxels                             59.4% (28)  57.5 to 61.0      48.7% (22)  47.0 to 50.4      +10.7  +9.3 to +12.1
  within 8 voxels                             95.1% (88)  93.3 to 96.4      81.1% (75)  79.3 to 82.8      +14.0  +12.1 to +15.8
  of those within 4: at two places or more    6.4% (7)  5.4 to 7.5          1.8% (3)  1.6 to 2.0          +4.6  +3.7 to +5.6
  the same, without the seams of ours         3.6% (4)  3.0 to 4.5          
pairs one letter apart: 498,106
  both points on the surface                  73.4% (31)  70.6 to 75.5      54.8% (21)  52.1 to 57.4      +18.6  +16.6 to +20.8
  kept to a tenth, of all pairs               64.9% (17)  61.3 to 67.9      43.1% (11)  39.8 to 46.1      +21.8  +19.5 to +24.2
  of the 242,931 pairs that both have         91.2% (62)  89.4 to 92.7      79.8% (53)  76.8 to 82.3      +11.4  +9.3 to +14.0
  kept to a quarter, of all pairs             65.5% (18)  61.8 to 68.3      44.9% (11)  41.5 to 48.2      +20.6  +18.3 to +22.9
  of the pairs that both have                 91.7% (62)  90.0 to 93.0      83.1% (56)  80.2 to 85.7      +8.6  +6.6 to +11.0
  of its pairs: on two sheets only            10.2% (41)  8.7 to 12.0       0.0% (0)  0.0 to 0.0          +10.2  +8.7 to +12.0
where our confidence is 80 % or more
  points, of all                              48.3%  41.7 to 53.8           
  points, of those on our surface             57.0%  50.1 to 62.6           
  of these: on the surface of HerculeX                                      81.2%  78.3 to 83.9           
  pairs of two such points: 177,384
  both points on the surface                  100.0% (100)  100.0 to 100.0  72.9% (67)  68.5 to 76.9      +27.1  +23.1 to +31.5
  kept to a tenth                             97.4% (66)  96.3 to 98.1      62.6% (40)  57.5 to 67.2      +34.8  +30.3 to +39.6
  of the 129,283 that HerculeX has too        97.9% (68)  97.0 to 98.4      85.9% (60)  82.4 to 88.6      +12.0  +9.3 to +15.4
  kept to a quarter                           97.9% (66)  97.3 to 98.4      65.5% (42)  60.2 to 70.1      +32.4  +27.9 to +37.5
check: a surface within 4 voxels, if the surface is moved across the sheet by so many voxels
  sheetwalk  -4: 52.2%  -3: 65.9%  -2: 76.6%  -1: 82.7%  +0: 84.7%  +1: 83.0%  +2: 77.1%  +3: 66.6%  +4: 53.1%
  HerculeX   -4: 43.2%  -3: 54.7%  -2: 63.7%  -1: 68.8%  +0: 70.3%  +1: 68.5%  +2: 63.2%  +3: 54.1%  +4: 42.5%
```

</details>

[The picture on the first page](one_place.jpg) shows one place of these ten scrolls. All of it was chosen by rules:
PHerc. 0813, because its lead `on it` (+13.7) is nearest to that of all ten (+14.4); the slice through which most of the
drawn patches pass, and in it the square of 640 voxels that holds points of the most patches; and for the flat piece
the winding that passes nearest to the middle of this square ([one_place.py](../bench/one_place.py)).

## Beside turncount

[turncount](https://github.com/YKZidan/turncount) by Youssef Zidan came out on 25 December, a day after our first release,
with the same aim and by another route: it cuts the predicted sheets into small pieces, numbers them with minimum cuts,
solves again with disturbed evidence to see which numbers hold, and writes lines for the spiral fit and one surface per
turn, in slabs of 1,200 slices. These are its own published surfaces of PHerc. Paris 4, judged like ours and at the same
places ([turncount.py](../bench/turncount.py), then [surfaces.py](../bench/surfaces.py) and
[certify.py](../bench/certify.py)):

| PHerc. Paris 4 | sheetwalk | turncount |
|---|---:|---:|
| 2 million points on patches: a winding within 4 voxels | 93.2 % (55) | 76.4 % (42) |
| the right winding within 4 voxels | 80.6 % (23) | 54.1 % (17) |
| points on fibres: the right winding within 4 voxels | 46.2 % (20) | 27.1 % (13) |
| points on strips along one sheet: the right winding within 4 voxels | 93.6 % (35) | 82.5 % (28) |
| 9,782 pairs of places on counted rows: both on a winding | 91.5 % | 80.5 % |
| of these, the right number of windings between them | 94.0 % (26), 90.9 to 96.4 | 93.1 % (25), 89.9 to 95.8 |
| the same, where our certificate confirms every step | 97.6 % of 8,251, 95.7 to 98.9 | 99.0 % of 6,713, 98.0 to 99.8 |

So the numbers of both are right equally often, and ours has more of the papyrus. The certificate was made for our windings,
but it asks the prediction only and works on the windings of anybody. On those of turncount it is better than on ours: it
lets 12 % of the wrong numbers through, 37 % of ours.

Best of all is to ask both. For 7,590 pairs both have a number ([agree.py](../bench/agree.py)):

| of these pairs | share | right |
|---|---:|---:|
| both say the same | 93.9 % | 97.7 %, 95.7 to 98.9 |
| the same, and every step certified on ours | 88.8 % | 99.2 %, 98.4 to 99.7 |
| the same, and every step certified on both | 83.0 % | **99.9 %**, 99.7 to 100.0 |
| they differ: ours, theirs | 6.1 % | 53 %, 38 % |

By chance, with the second place of every pair moved, the same number from both is right in 22 %, and in 26 % where it is
certified on both. Both programs read the same prediction of the sheets, and both were tuned on parts of this scroll.

The points of turncount are 20 voxels apart, ours 18. A finer grid changes little: with one more point between every two, in
both, the right winding lies within 4 voxels for 94.1 % of the points on strips with ours and 84.1 % with turncount, and for
47.2 and 29.5 % on fibres. Its own page says that 71 % of its points on patches lie on the main turn of their patch, which
agrees with what comes out here (72.6 % of the points that lie on a turn; 88.4 % with ours).

**PHerc. 0125**, of which nobody has counted a row that we know of. 1,038 patches of ATLAS-15k lie on it: 86 % (58) of their
points have one of our windings within 4 voxels, 57 % (36) one of turncount's. The numbers part: between the same places
turncount counts 5 % fewer windings than we do, and the rays that ToukoUrsin has read from the team's [winding model of
December](https://github.com/ToukoUrsin/wsm-v3-bridge) 7 % more. Over the 90 windings where all three have enough to say that is
85, 90 and 96 ([counts.py](../bench/counts.py)). We do not know who is right.

Over a few windings they agree much better. Where turncount has a turn at both ends of a certified step of ours, it counts one
winding there, too, in 92 % of the steps. So we have kept the rows in which it says the same at every step and its certificate
confirms it, the rule that is right for 99.9 % of the pairs above: 45,182 rows of 3 to 26 windings with 205,663 points, in the
format of `relative_windings.json` ([agreed_PHerc0125.json.xz](agreed_PHerc0125.json.xz), by
[agreed_rows.py](../bench/agreed_rows.py)). Whether a spiral fit gains from them has not been tried.

What turncount has shown and we have not: in a small spiral fit (400 slices, 2,000 steps, two runs) neighbouring turns have
the right distance for 92.5 and 90.8 % of the pairs with its lines and for 85.5 and 82.7 % without, or for 89.0 and 86.1 %
when the spacing of the fit without them is corrected afterwards by the best single number.

## Beside the windings of GreenTomato5

The team has fitted whole spirals to PHerc. Paris 4 and PHerc. 0332. On 21 December GreenTomato5
[published](https://huggingface.co/datasets/GreenTomato5/herculaneum-winding-meshes) PHerc. 1451, a quarter of PHerc.
0814, and PHerc. 0841, which is not on our list. They are turned so that the fibres run straight, and the letters one can
see on them have been labelled. How well they follow the sheets can be compared in PHerc. 0814, where the team has
published the way from one scan to the other. On the 61 patches of ATLAS-15k where both have a winding, 90.6 % (64) of
all points lie within 4 voxels of one of ours and 90.1 % (61) of these on one and the same; with theirs it is 61.5 % (50)
and 66.1 % (55), and no shift of theirs as a whole makes it better ([others.py](../bench/others.py), then
[atlas.py](../bench/atlas.py)).

## PHerc. 0139, by 37 published windings

Nothing was tuned on this scroll. The published windings cover slices 800 to 7,700. Of the points on them 88.1 % (55)
have one of our windings within 4 voxels. With one shift for the whole scroll, because the first number is a matter of
choice, it is their winding for 84.7 % (17) of these, and theirs or its neighbour for 97.8 % (51). Left out
are places where two of the published windings run on the same sheet, 16.3 % of their area.

But the published windings are no clean truth. [layerslip](https://github.com/cwklurks/layerslip) by cwklurks finds where a
surface slips to a neighbouring sheet, and on 25 December windings 40 to 49 were published [with that
undone](https://huggingface.co/datasets/connaaa/PHerc0139-windings-40-49-layerslip). So we asked again, by the same rule and
with these ten in place of the old ones:

| the number of ours is theirs | on windings 40 to 49 | on all 37 |
|---|---:|---:|
| as first published | 74.9 % (14) | 84.9 % (17) |
| with the ten corrected | 96.7 % (16) | 90.1 % (18) |

(Counted on every fourth point of the published grid, hence 84.9 and not 84.7.)

Windings 43 to 46 go from 56 to 59 % up to 96 to 98 %. What had counted against us there were slips of the published
windings. Two things to know: layerslip reads the same surface prediction as sheetwalk, so they are not independent in
everything; and its windings lie in another scan, from which the team's transform brings the published ones to within 0.45
voxels of themselves (95 % to within 1.5).

**Where others slip.** The same comparison tells where a published winding has left its sheet. On the ten, ours points to 30
places of half a square centimetre or more, and layerslip has moved more than half of every one of them, 91 % of their area. On
the other 27, of which we know no correction, there are 49 more, 56 cm² together: [slips_PHerc0139.csv](slips_PHerc0139.csv) has
their rows and columns in the published mesh and a point in the scan. A third witness are the patches of ATLAS-15k, each traced
on one sheet: 46 of them cross the edge of such a place, and in 42 ours stays on one winding, in 4 the published one (on the 27
windings in 11 and 2). Where the two part on less than half a square centimetre it is open who is right: on the 27 ours in 13
patches, the published one in 11. The numbers of ours are 24 higher: w047 is the published w023
([corrected.py](../bench/corrected.py)).

## Letters that were read there before

Seven First Letters prizes of autumn 2026 went to scrolls of our list. The [last four](https://scrollprize.substack.com/p/santa-brought-letters-first-letters),
of 28 December (PHerc. 125, 257, 1218 and 1545), came after this test. The other three are [PHerc.
343](https://github.com/Nieuwlaar/pherc343-first-letters) by Erwin Nieuwlaar, [PHerc.
211](https://scrollprize.substack.com/p/first-letters-emerge-from-pherc-211) by Priyank Aranke, and [PHerc.
358](https://github.com/l-pommeret/pherc0358-first-letters) by The Greek Library Team, Jules Deret, Thibault Wagret and
Luc Pommeret. Their surfaces were made for one place each: the first two began as a spiral fit on a GPU, the second was
then refined by hand, and scripts followed the third through a fold. sheetwalk knew nothing of this. On its windings one
detector that everybody can download sees the same letters in the same places:

![Three lines of PHerc. 211 on the winner's surface and on ours, with the control](three_lines.jpg)

*PHerc. 211, three lines on 5.6 cm. Top: the published surface, with the ink picture that was published along with it.
Middle: windings 19 and 18 of sheetwalk, cut out of its unrolling of the whole scroll just as they are and moved into the
frame of that surface, so that one can compare them. In the second line stands καὶ ... τῆι διαφ..., as the papyrology
team of the Vesuvius Challenge reads it. Bottom: the control, with the layers in reverse order. The correlation of our ink
with the published picture is 0.79, that of the control 0.03. Argus V3 made all three; it was not trained on this scroll.*

![Four lines of PHerc. 358 on the winners' surface and on ours, with the control](four_lines.jpg)

*PHerc. 358, 3.0 × 2.2 cm of the four lines in which the winners read λόγον οὐ, the second one here. Left their picture,
made with Reader V3. In the middle windings 35 and 36 of sheetwalk, read with Argus V3, on the right the control. The
correlation is 0.73, that of the control 0.00. This is the hardest of the three: the sheet is crumpled there, and ours has
holes and bad spots where theirs has none.*

![A line of PHerc. 343 on the winner's surface and on ours, with the control](known_line.jpg)

*PHerc. 343, πᾶν τὸ γινόμε\[νον, in the same order as PHerc. 211. The line runs across windings 21 and 20, and the seam
between the two goes through the first O. The correlation is 0.77, that of the control 0.11. Argus V3 was trained on
another piece of this scroll, not on this one. In all these pictures grey is where there is no surface, or where ours lies
more than 6 voxels beside the published one.*

Here we knew where to look. On [PHerc. 0125](pherc0125.md) we did not.

For the line of PHerc. 343 this is all it takes, on four processor cores in half an hour, and the ink in another quarter
of one (counted in this slice alone, the two windings are 23 and 22):

```sh
sheetwalk make   PHerc0343 p343 --z 9408 11136
sheetwalk unroll PHerc0343 p343 --z 9408 11136
sheetwalk read   PHerc0343 p343 --z 9408 11136 --windings 22 23 --ink --control --join
```

## Where to look first

One can ask the other way round: would our windings have led to these places? Take all papyrus of a scroll in the order of
how much of the 2 × 2 cm around it is sure. Nothing in that knows of ink. The published pieces then have their turn after
so much of the papyrus, where by chance it would be 50 % ([index.py](../bench/index.py) `--turn`):

| where letters were read | on winding | after | on winding | after |
|---|---:|---:|---:|---:|
| PHerc. 211 | 19 | 1.1 % | 18 | 1.3 % |
| PHerc. 343 | 21 | 14.6 % | 20 | 12.4 % |
| PHerc. 358 | 35 | 14.9 % | 36 | 29.5 % |

So [windings.csv](windings.csv), which names the surest place of every winding, is a good list to begin with.

## All scrolls, by the scan alone

Where nobody has traced anything, only the scan can be asked: how much of the windings lies on a predicted sheet, and how
many of the predicted sheets have a winding. These 21 scrolls were counted from end to end on GitHub's own machines, four
processor cores each, all their windings laid flat there ([PHerc.
0268](https://github.com/musicowololo-source/sheetwalk/actions/runs/51592228744), [all
others](https://github.com/musicowololo-source/sheetwalk/actions/runs/51578555073)), and the loose pieces of torn ones put
in place and everything judged by [one run](https://github.com/musicowololo-source/sheetwalk/actions/runs/51631105612) of
the code of the first release; PHerc. 0125 and PHerc. 1218 followed on 25 December
([here](https://github.com/musicowololo-source/sheetwalk/actions/runs/51755493718) and
[here](https://github.com/musicowololo-source/sheetwalk/actions/runs/51754903601); the logs of the counts are
[here](https://github.com/musicowololo-source/sheetwalk/actions/runs/51457015525),
[here](https://github.com/musicowololo-source/sheetwalk/actions/runs/51511118432),
[here](https://github.com/musicowololo-source/sheetwalk/actions/runs/51511342226),
[here](https://github.com/musicowololo-source/sheetwalk/actions/runs/51519660183) and
[here](https://github.com/musicowololo-source/sheetwalk/actions/runs/51521390023)). `sure` is the papyrus on which the
confidence is 80 % or more, and it tells best how far to trust a scroll. In brackets again what it is by chance:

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
| PHerc. 0125 | 104 | 1.51 m² | 0.32 m² | 75.4 % (46) | 90.4 % (53) | 5.8 % |  |
| PHerc. 1203 | 103 | 1.14 m² | 0.22 m² | 73.3 % (45) | 89.3 % (52) | 6.8 % |  |
| PHerc. 0211 | 94 | 1.12 m² | 0.20 m² | 71.9 % (46) | 87.9 % (53) | 6.7 % |  |
| PHerc. 0343 | 146 | 1.20 m² | 0.21 m² | 70.3 % (44) | 87.0 % (51) | 6.0 % |  |
| PHerc. 0814 | 80 | 0.74 m² | 0.10 m² | 72.3 % (47) | 80.5 % (49) | 6.6 % | pressed flat |
| PHerc. 1545 | 92 | 1.04 m² | 0.14 m² | 73.4 % (47) | 88.4 % (54) | 6.2 % |  |
| PHerc. 0191 | 111 | 1.58 m² | 0.20 m² | 65.3 % (43) | 83.3 % (52) | 6.2 % | core destroyed |
| PHerc. 1218 | 82 | 0.94 m² | 0.12 m² | 72.7 % (46) | 87.7 % (53) | 6.8 % |  |
| PHerc. 0358 | 145 | 1.23 m² | 0.15 m² | 68.0 % (45) | 90.7 % (58) | 11.3 % |  |
| PHerc. 0813 | 111 | 1.22 m² | 0.13 m² | 68.6 % (45) | 84.7 % (53) | 7.5 % |  |
| PHerc. 1299 | 51 | 0.13 m² | 0.01 m² | 80.6 % (48) | 75.1 % (39) | 2.3 % | pressed flat, one side broken away |
| PHerc. 0268 | 163 | 1.78 m² | 0.10 m² | 46.7 % (32) | 61.3 % (37) | 3.3 % | one dense block, only its rim is clear |
| PHerc. 0257 | 106 | 1.09 m² | 0.06 m² | 60.5 % (40) | 83.5 % (52) | 6.0 % | core destroyed |
| all | 2,278 | 23.3 m² | 5.4 m² | | | | |

Where the core of a scroll is destroyed or pressed flat, more windings are counted at some heights than at others. Winding
1 is then the innermost one that is found anywhere, and the numbers of the inner windings are a guess.
[heights.py](../bench/heights.py) shows how steady the numbers of a count are along the scroll.

## The programs that repeat these tests

The tables on this page come from the programs in [bench](../bench). They read the marks and the predictions from public
data and need a folder of unrolled windings, made here or unpacked from the release. The first lines of each say how to
call it. Three things have no program there: the comparison of the letters, the control of the certificate with every second
winding left out, and the share of its gain that comes from easy places.

| | |
|---|---|
| [rows.py](../bench/rows.py) | the number, by rows, strips and points that people counted, beside the fit and the team's rays |
| [surfaces.py](../bench/surfaces.py) | the surface, by patches, fibres, strips and published windings |
| [cover.py](../bench/cover.py) | how much of the windings lies on a predicted sheet, how many sheets and how much ink have a winding |
| [confidence.py](../bench/confidence.py) | the formula of the confidence |
| [certify.py](../bench/certify.py) | the certificate, by rows and by fibres, beside the team's rays |
| [atlas.py](../bench/atlas.py), [others.py](../bench/others.py) | the patches of ATLAS-15k, for ours and for windings of somebody else |
| [votes.py](../bench/votes.py) | how far a line stays on one winding, by the patches of sheetvote |
| [herculex.py](../bench/herculex.py) | ours beside the strips of HerculeX |
| [turncount.py](../bench/turncount.py) | the turns of turncount in the form of ours, for surfaces.py, certify.py and atlas.py |
| [agree.py](../bench/agree.py) | how right two programs are where they say the same |
| [counts.py](../bench/counts.py) | how many windings two programs and the rays of a model count between the same places |
| [ink_rows.py](../bench/ink_rows.py) | whether the ink on a winding stands in lines, without knowing any letter |
| [ink_halves.py](../bench/ink_halves.py) | whether the lines in one half of a winding foretell those of the other half, and where they end |
| [ink_labels.py](../bench/ink_labels.py) | makes labels to train with from what the ink detectors agree on at seven places of PHerc. 0125 |
| [ink_lines.py](../bench/ink_lines.py) | where the clearest single lines of ink stand, found by a rule, beside those of the control |
| [agreed_rows.py](../bench/agreed_rows.py) | rows for the spiral fit on which two programs agree |
| [heights.py](../bench/heights.py), [segments.py](../bench/segments.py) | whether the numbers stay the same along the scroll, and along published segments |
| [corrected.py](../bench/corrected.py) | the published windings of PHerc. 0139, before and after a correction, and [where others slip](slips_PHerc0139.csv) |
| [index.py](../bench/index.py) | [windings.csv](windings.csv), and where to look first |
| [flatten.py](../bench/flatten.py) | how true to scale the windings are |
| [vc3d.py](../bench/vc3d.py) | what VC3D's own renderer draws from a winding, beside the scan as sheetwalk reads it |
| [picture.py](../bench/picture.py), [one_place.py](../bench/one_place.py) | two of the pictures |
| [traced.py](../bench/traced.py), [renumber.py](../bench/renumber.py) | no tests: the first reads for the others what people marked, the second lets an old count begin at number 1 |
