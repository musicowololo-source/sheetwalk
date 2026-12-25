# Which scan the windings lie in

All points of a winding are voxels of one published scan. For the scans at 2.4 µm they are voxels of its level 2, which are
four times as long. In VC3D that is the box `L` beside the list of volumes; in an address it is `#vc-base-scale=2` behind
the name.

| scroll | the scan in VC3D | `L` | its voxels |
|---|---|---:|---:|
| PHerc. MAN B | 20260323091048-2.399um-0.2m-78keV-masked | 2 | 2.4 µm |
| PHerc. 0332 | 20251211183505-2.399um-0.2m-78keV-masked | 2 | 2.4 µm |
| PHerc. 0139 | 20260102150214-2.399um-0.2m-78keV-masked | 2 | 2.4 µm |
| PHerc. 1447 | 20250521151220-8.640um-1.2m-116keV-masked | 0 | 8.64 µm |
| PHerc. Paris 4 | 20260411134726-2.400um-0.2m-78keV-masked | 2 | 2.4 µm |
| PHerc. 1451 | 20260319101107-2.399um-0.2m-78keV-masked | 2 | 2.4 µm |
| PHerc. 0800 | 20250521135224-8.640um-1.2m-116keV-masked | 0 | 8.64 µm |
| PHerc. 0826 | 20250821151701-9.362um-1.2m-113keV-masked | 0 | 9.36 µm |
| PHerc. 1203 | 20250820131727-9.362um-1.2m-113keV-masked | 0 | 9.36 µm |
| PHerc. 0211 | 20250821151803-9.362um-1.2m-113keV-masked | 0 | 9.36 µm |
| PHerc. 0343 | 20250521140437-8.640um-1.2m-116keV-masked | 0 | 8.64 µm |
| PHerc. 0814 | 20260309142202-2.399um-0.2m-78keV-masked | 2 | 2.4 µm |
| PHerc. 1545 | 20250821151648-9.362um-1.2m-113keV-masked | 0 | 9.36 µm |
| PHerc. 0191 | 20250821151635-9.362um-1.2m-113keV-masked | 0 | 9.36 µm |
| PHerc. 0358 | 20250821151737-9.362um-1.2m-113keV-masked | 0 | 9.36 µm |
| PHerc. 0813 | 20250821151723-9.362um-1.2m-113keV-masked | 0 | 9.36 µm |
| PHerc. 1299 | 20260309130042-2.399um-0.2m-78keV-masked | 2 | 2.4 µm |
| PHerc. 0268 | 20251110183117-8.640um-1.2m-116keV-masked | 0 | 8.64 µm |
| PHerc. 0257 | 20250821151750-9.362um-1.2m-113keV-masked | 0 | 9.36 µm |

The addresses are those of the open data, `SCROLL/volumes/SCAN.zarr`, for example
`https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr`.

## What `meta.json` says

Since December 2026 VC3D takes a surface into a store only with a UUID, and it compares the scan that a surface names with the
one that is open. So `meta.json` of every winding that this version of sheetwalk writes holds, beside `format`, `scale` and the like:

| | |
|---|---|
| `uuid` | made from the names of the scroll and the winding, so that the same winding always has the same one |
| `name` | such as `PHerc0211_w019` |
| `volume_uuid` | the number of the scan, such as `20250821151803` |
| `scale_factor` | how many of our voxels one voxel of the scan is long: 1, or 0.25 for the scans at 2.4 µm |

The windings of the release scrolls-1.0.0 were written before and do not have it. For them VC3D makes the UUID itself from a
"UUID namespace", and "Bind to the active volume" with the scale 1 tells it the scan, see [the five
steps](../README.md#open-a-winding-in-vc3d).

## The scans of 23 December

The team is making its scans anew from the raw images, with a better model of the scanner and finer detail (`vctomo` in their
names). A place in such a volume is not where it was in the old one, in which all predictions, published segments and windings
lie: the slices begin up to 77 voxels earlier and are 0.3 % closer together. [new_scans.json](new_scans.json) tells for ten
scrolls where every point has gone, for half of the places to less than a voxel: for nine of the 19 and for PHerc. 0125. The
Grand Prize now names such a scan for ten of its scrolls; nine of them are in the map, PHerc. 1218 is not. Where the team has
published its own map, for the volume of PHerc. 0125 of 2 December, ours differs from it by a quarter of a voxel.
[newscan.py](../bench/newscan.py) has measured this, and takes any surface along, one of ours or of anybody else:

```sh
python bench/newscan.py move PHerc0813 PHerc0813/windings/w036 w036_new
```
