# With the spiral fit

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

All files count in the voxels of the volume that `spiral-inputs.json` names, so the scale is 1 for the scans at 2.4 µm
as well. The files that `sheetwalk certify` writes can be added: `certified_windings.json` has the format of
`relative_windings.json`. For PHerc. 0125 [agreed_PHerc0125.json.xz](agreed_PHerc0125.json.xz) holds those of these rows on
which [turncount](how_right.md#beside-turncount) says the same. Whether a fit gains from either has not been tried.

## A small test

We have no GPU, so we tried this on two processor cores with settings to match: 5,000 steps instead of the usual 30,000, a
flow field half as fine, fewer samples per step and a higher learning rate ([small_fit.json](../bench/small_fit.json)).
The fit knew nothing but the files of sheetwalk, the Lasagna volume and the published axis. This is how it did on slices
15,264 to 15,840 of PHerc. Paris 4, by the same judge as [here](how_right.md#is-the-surface-on-the-sheet):

| | patches: on it | right | nearest | fibres: on it | right | nearest |
|---|---:|---:|---:|---:|---:|---:|
| spiral fit with the files of sheetwalk alone, 5,000 steps | 66.5 % | 63.1 % | 73.4 % | 51.8 % | 40.8 % | 62.1 % |
| spiral fit with the rays of the team's winding inference model alone, 5,000 steps | 46.1 % | 20.6 % | 39.1 % | 50.6 % | 24.3 % | 41.4 % |
| published fit, 41,000 steps, with these patches and fibres among its inputs | 76.7 % | 75.3 % | 93.9 % | 56.1 % | 50.9 % | 85.4 % |
| the windings of sheetwalk themselves | 93.8 % | 88.4 % | 92.1 % | 65.9 % | 54.7 % | 74.7 % |

The first two rows differ in nothing but the files. It is the patches and their numbers that do it: with our rays alone the
same fit did no better than with the published ones.

Neither of the first two rows had the surface tracks that villa's fit can also read. With them and with rays of the team's
model [windcon](https://github.com/praysimanjuntak/windcon/tree/main/experiments/annotation_free) has fitted all of PHerc.
0332 without annotations. We have not run a fit of a whole scroll.
