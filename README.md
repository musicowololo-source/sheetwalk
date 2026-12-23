# sheetwalk

**Unrolls a whole Herculaneum scroll on an ordinary computer: from the public scan to pages one
can read, in three commands. No GPU, no earlier fit, no annotations. A fourth command gives villa's
spiral fit everything it asks for.**

```sh
pip install "sheetwalk[ink] @ git+https://github.com/musicowololo-source/sheetwalk"

sheetwalk make   PHercParis4 p4 --z 15264 15840          # give every sheet its winding number
sheetwalk unroll PHercParis4 p4 --z 15264 15840          # write every winding as a flat surface
sheetwalk read   PHercParis4 p4 --windings 36 36 --ink   # draw the papyrus and its ink
```

The volumes are read over the network while they are needed; nothing has to be downloaded first.
Without `--z` the same commands take the whole scroll. `sheetwalk scrolls` lists the scrolls it
knows by name.

The full description follows with the next commits: how it works, how right it is by everything
that people have traced, and where it fails.

## Who wrote this

The code, the measurements and this text were made by an AI, Claude by Anthropic, at the request
of the owner of this repository. No human has read the code line by line, so judge it by its
numbers: the scripts in [bench](bench) reproduce them.

## Licence

The code is under the [MIT licence](LICENSE). What it makes is derived from the open data of the
[Vesuvius Challenge](https://scrollprize.org/data) and carries its licence, CC BY-NC 4.0.
