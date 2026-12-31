# Heightmap2BRZ

Convert **images, heightmaps, audio, video and MIDI** into Brickadia save files.
One tool that is a heightmap2brz, img2brz, img2text, audio2brick, video2brick and
midi2brick - with a native, Brickadia-themed GUI and a WebAssembly build.

[Download from here](https://github.com/Meshiest/heightmap2brz/releases) or visit [heightmap.brickadia.dev](https://heightmap.brickadia.dev/)

<img src="screenshots/gui.png" alt="GUI" width="400">
<img src="screenshots/image2brick.png" alt="Image to Brick" width="400">

![Example output](https://i.imgur.com/QdPLN09.png)
![GTAV Map](https://i.imgur.com/J9XpmT3.png)

### Modes

The input file plus one mode flag decide what gets built. Everything else tunes
the chosen pipeline. 3D models have [a program of their own](#3d-models-to-terrain).

| Mode | Selected by | Builds |
| --- | --- | --- |
| **Heightmap to bricks** | *(default)* | terrain from one or more heightmap PNG/JPGs plus a colormap |
| **Image to bricks** | `-i` / `--img` | a flat picture, one brick per pixel |
| **Image to text** | `--text` | `Component_TextDisplay` glyph bricks |
| **Audio to speakers** | `--audio-mode bank\|voice` | a cluster of pitched speakers that play a song |
| **Video to display** | `--anim-mode brick\|text` | an animated display screen driven by an in-chip clock |
| **MIDI to speakers** | `--midi` | an event-based speaker world that plays a `.mid` |

### Compiling

You need [rust](https://www.rust-lang.org/). A
[`justfile`](https://just.systems/) wraps the common commands:

| Task | `just` | equivalent `cargo` |
| --- | --- | --- |
| Build the CLI | `just build` | `cargo build` |
| Run the GUI | `just gui` | `cargo run --bin heightmap_gui --features gui` |
| Type-check | `just check` | `cargo check` |
| Run the tests | `just test` | `cargo test` |
| Release build (CLI + GUI) | `just dist` | `cargo build --release --no-default-features --bin heightmap` and `--bin heightmap_gui --features gui` |
| Preview the next release notes | `just notes` | -- |
| Tag a release | `just tag [remote]`, `just tag-all` | -- |

To build the GUI binary without running it:
`cargo build --bin heightmap_gui --features gui`. `just sandbox` opens a live
gallery of the Brickadia egui theme.

There is also a WebAssembly build of the GUI (audio, video and MIDI modes run in
the browser); it is served with [trunk](https://trunkrs.dev/) from `index.html`.

The CLI release build drops the default `gui` feature, so it links none of
eframe/rfd/rodio and needs no GTK, ALSA or X11 packages to build on Linux.
Tagging and release notes are covered in
[`docs/RELEASING.md`](docs/RELEASING.md).

### Usage

```
heightmap <input files> [flags] -o out.brz
```

The default mode turns heightmap images into terrain; the **mode** flags below
pick a different pipeline. Run `heightmap --help` for the complete,
self-documenting list - there are many more options than shown here, especially
for audio and video.

```
Common:
  -o, --output <file>     Output save (.brz or .brdb; default ./out.brz)
  -c, --colormap <file>   Colormap image for a heightmap (PNG/JPG)
  -s, --size <n>          Brick stud size per pixel (default 1)
  -v, --vertical <n>      Vertical scale / height multiplier (default 1)
      --cull              Drop bottom-level and fully transparent bricks
      --stitch            Drop the same bricks, but keep the terrain under
                          them, so a masked render meets another one flush
      --glow              Emit at 0 glow intensity
      --nocollide         Disable brick collision
      --hdmap             RGB-encoded high-detail heightmap
      --lrgb              deprecated, ignored (colours are never converted now)

Heightmap surface:
      --tile/--smooth/--micro/--stud   flat-topped brick style
      --greedy                         greedy meshing
      --terrain                        smooth micro-wedge surface
      --rampify                        Wrapperup ramps over the columns
      --wedge                          terraced wedge terrain
      --prefab                         write a prefab bundle, not a world

Modes:
  -i, --img                       render a flat image instead of terrain
      --text                      render as TextDisplay glyph bricks
      --audio-mode <bank|voice>   build a speaker cluster that plays audio
      --anim-mode  <brick|text>   build an animated display from a video
      --midi                      build a speaker world that plays a .mid
```

### Heightmaps

```
heightmap heightmap.png -c colormap.png -s 4 -v 20 --tile -o map.brz
```

Provide several input files to stack heightmaps for extra vertical resolution
(see the `stacked_N.png` files in `example_maps`):

```
heightmap example_maps/stacked_1.png example_maps/stacked_2.png example_maps/stacked_3.png --tile
```

To make HD heightmaps for `--hdmap`, use
[Kmschr's GeoTIFF2Heightmap tool](https://github.com/Kmschr/GeoTIFF2Heightmap).

### Heightmaps as terrain

`heightmap2terrain` (Heightmap2Terrain in the GUI) makes a world out of
Brickadia's own terrain instead of bricks. It takes the same images:

```
heightmap2terrain heightmap.png -c colormap.png -o hills.brdb
heightmap2terrain heightmap.png --loop --water 200 -o endless.brdb
```

| Flag | Default | |
| --- | --- | --- |
| `-s`, `--size` | 160 | world units from one pixel to the next; 10 are a stud, and a voxel is 32 |
| `-v`, `--vertical` | 16 (1 with `--hdmap`) | world units for each step of a pixel's value |
| `-c`, `--colormap` | by height and slope | colors, in any size; the ground gets the closest of the game's 96 |
| `--loop` | off | repeat without end; otherwise the ground ends at the image's edge |
| `--edges` | `mirror` | how repeats join, see below |
| `--water` | none | height of the sea; black is at 0 |
| `--preview` | | also draw the world to a PNG |

- `mirror` turns every other repeat around. It fits any image without a seam,
  and repeats after twice its size.
- `blend` fades `--blend` percent of each side (12.5) into the opposite one.
- `plain` changes nothing. Use it for images that are made to tile: others get
  a cliff at the seam.

Terrain holds 256 by 256 squares, or as many in another shape, such as 512 by
128. A larger image is made smaller first: the ground keeps its size, with less
detail. Worlds are always `.brdb` and go in Brickadia's `Saved/Worlds` folder.
A loaded world can't be overwritten, so give each one a new name.

### Smooth surfaces

By default every pixel becomes a flat-topped prism, so a slope renders as a
staircase. Three flags replace that surface. They are alternatives to each
other and to `--tile`/`--smooth`/`--micro`/`--stud`, and they choose their own
bricks per cell, so the optimizer flags (`--greedy`, `--snap`) do not apply to
them. `--terrain` and `--rampify` approximate the slopes; `--wedge` instead
embraces the terraces and shapes their outlines.

`--terrain` builds the surface out of **micro wedges**. Heights are sampled on a
shared `(w+1) x (h+1)` vertex grid - each vertex is the mean of the pixels
touching it - and every cell picks the assembly from Brickadia's micro wedge
family (ramp, wedge corner, inner corner, or a stacked outer corner plus
triangle) that best matches its four corner heights. Neighbouring cells quote
the same vertices, so their surfaces meet rather than step. Every candidate is
fitted *from below*, so no cell can protrude through its neighbour and a clean
cliff comes out as one exact steep ramp instead of a shelf. Foundations are a
flat-topped field, so they are greedy-merged into boxes rather than left one per
pixel. Costs roughly 0.7 to 2.5 bricks per pixel, depending on how much of the
map is flat and uniformly coloured. Under `--terrain`, `--vertical` is the height
of one shade of grey in units, rounded up to an even number (a wedge's half
height has to be a whole unit).

```
heightmap heightmap.png -c colormap.png --terrain -v 4 -o terrain.brz
```

`--rampify` runs [Wrapperup's rampifier](https://github.com/Wrapperup/rampifier)
over the height columns instead: it fits full-size `PB_DefaultRamp`,
`PB_DefaultWedge` and ramp corner pieces onto the surface and fills the rest
with plain bricks. Coarser than `--terrain` - one plate of vertical resolution,
runs of at most 4 studs - but it builds from ordinary bricks rather than micro
pieces, and flat ground merges into large blocks. Under `--rampify`,
`--vertical` is rounded to a whole number of plates (4 units).

```
heightmap heightmap.png -c colormap.png --rampify -v 8 -o rampified.brz
```

`--wedge` builds **terraced wedge terrain**: tops stay flat everywhere, every
height is a whole terrace step, and the *outlines* of the terraces are cut at
45 degrees by vertical side wedges (`PB_DefaultSideWedge`). Convex plateau
corners are chamfered, concave corners get a matching filler, collinear
staircase steps merge into single large wedges, lone corners take seeded
shallow stretched cuts so long walls don't repeat one stamp, and the flat tops
greedy-merge into boxes whose bottoms follow the surface as a closed shell.
Configurations that cannot be built cleanly with wedges (diagonal crossings,
one-cell spikes) are eroded away first. Merges never cross a colormap edge - a
brick is one colour, so a piece that would span two colours falls through to a
smaller piece instead. Under `--wedge`,
`--vertical` is the height of one terrace step (one shade of grey) in units,
rounded to a whole number of plates. Costs roughly 0.6 to 1.0 bricks per
pixel on real maps.

```
heightmap heightmap.png -c colormap.png --wedge -v 4 -o wedged.brz
```

#### Building one map in several passes

`--cull` drops bottom-level and fully transparent pixels. `--wedge` and
`--rampify` read a dropped pixel as a **hole**, the outside of the build, and
close the outline around it by chamfering and sloping the terrain down toward
it.

That is wrong when the dropped pixels are ground that a second render covers,
such as a coarse distant map beside a fine near one. Both passes then chamfer
away from the shared seam and leave a gap. `--stitch` drops the same pixels as
a **mask** instead. The height field keeps the terrain under them, so erosion,
chamfering, ramp fitting and box merging all read continuous ground, and each
pass stops square at the seam. Nothing is built over a masked pixel and no
slope runs into one.

```
heightmap map.png -c near.png  --wedge -s 1  --stitch -o near.brz
heightmap map.png -c far.png   --wedge -s 8  --stitch -o far.brz
```

Only `--wedge` and `--rampify` shape outlines across cells; every other mode
builds the same save from either flag. Pass one or the other, never both. The
GUI shows the choice as a **Keep Shape** toggle under the Brick Type buttons,
once one of those two modes is selected.

Add `--prefab` to any of them (or to any heightmap/`--img` render) to write a
prefab bundle instead of a world, so the save can be dropped into Brickadia's
`Prefabs` folder and spawned from the prefab browser.

In the GUI they appear in the **Brick Type** row as *Smooth Terrain*,
*Rampify* and *Wedge Terrain*.

### Text rendering

`--text` renders an image (or, with `--img`, a flat picture) as
`Component_TextDisplay` glyph bricks. Pick a `--font` preset (`monaspace`,
`iosevka`, `orbitron`), the `--fill-char`/`--empty-char` glyphs,
`--char-repeat`, `--width-scale`, `--alpha-threshold` and `--material`
(`unlit`, `graffiti`, `plastic`, `metallic`, `glow`, `translucent`, `glass`).
The monospace presets draw a square pixel with ONE character stretched wide
rather than a doubled-up pair, so a render sends half the glyphs it used to
(`--width-scale` defaults to 2.05 for `monaspace`, 2 for `iosevka`; `orbitron`
is already square at 1, no stretch needed). Colours whose channels all repeat
a digit write the short `<color="F00">` tag opportunistically; `--short-hex`
forces it for every colour, quantizing each channel to the nearest of 16
levels (and merging adjacent runs that land on the same level), trading some
colour fidelity for up to 3 fewer characters per tag. `--braille` and
`--blocks` pack 8 or 4 pixels per character for dense monochrome output
(`--luma-threshold`, `--invert`). One `TextDisplay` holds up to 32,767
characters, so most tiles fit in a single component.

```
heightmap picture.png -i --text --font orbitron -o picture.brz
```

### Audio to speakers

`--audio-mode` turns an audio file (or the audio track of a video container)
into a cluster of wired, pitched speaker bricks driven by an in-chip clock.

- `bank` (**Pitch-Per-Speaker**): a fixed bank of ~79 speakers, each owning one
  pitch; only their volumes are written each frame. Best for speech and
  broadband material.
- `voice` (**Pitch Switching**): `--max-voices` speakers that track spectral
  peaks and re-pitch every frame - no band grid, so no tuning error. Best for
  tonal material such as piano.

Key knobs: `--synth` (sine/square/triangle/sawtooth), `--bands`/`--subdiv`
(tonal span and resolution - subdiv must be a multiple of 12), `--noise-bands`,
`--gain`, `--peak-gate`, `--attack`/`--release`, and the spatialization flags
`--inner-radius`, `--max-distance` and `--speakers-in-chip`. Some formats need
the ffmpeg backend (see *Video decoding* below).

By default (`--driver refs`) one loop sets every speaker's volume (and pitch)
through component references each frame, so more speakers cost no gates.
`--driver wires` gives each speaker its own array, gate and wire, as before.
Speakers placed in the chip, or a track longer than 65,535 frames, are built
wired.

```
heightmap song.mp3 --audio-mode bank --synth sine -o song.brz
```

### Video & animations

`--anim-mode` turns a video, GIF, WebP, APNG or numbered frame sequence into an
animated display driven by an in-chip clock.

- `brick`: one display brick per pixel.
- `text`: one animated `Component_TextDisplay` per band of image rows, at the
  cost of glyph-grid rendering. Text mode reuses the `--text` glyph flags and
  adds `--colors` (median-cut quantization) and `--hold N`: a pixel keeps its
  colour until the source moves more than N on some channel, which makes a
  noisy video's save much smaller (a 91-minute film at 64x32: 333 MB, 185 MB
  at `--hold 8`).

`--driver` picks how frames reach the screen:

- `refs` (default): the display bricks are bare. A fixed player loops over
  each frame's changed pixels and repaints them through brick references, so a
  192x108 screen is 61 gates rather than 41,487 and resolution no longer costs
  gates; the cost moves to loop iterations per frame change. Frames are stored
  as keyframes plus deltas: `--keyframe-interval` (default 60) sets how often a
  full frame is stored, and `--delta-threshold` skips colour changes below a
  per-channel amount (default 0, lossless). `--dense-keyframes` stores a hex
  keyframe as a colour per pixel without the pixel index, which is lossless
  and about a third smaller on real video. A dropped tick, a loop wrap or a
  restart catches up from the nearest keyframe. In text mode, one loop sets
  every band's text.
- `wires`: two gates per pixel (or per band) wired to each target, as before.
  A picture over 65,535 pixels, or a clip over 65,535 frames, is built wired.
  In the GUI this is the **Loop Gates** toggle turned off.

A loop is few gates but runs its body once per record inside one tick, so the
cost estimate also gives the gate runs in the tick a frame changes, and warns
past ~20,000, where frame drops started in game. A keyframe replays every
pixel: 9 gate runs a pixel in hex, 15 with `--dense-keyframes` and 4 in
colour-array, against 2 for a wired build.

Timing and size: `--fps`, `--start`, `--duration`, `--width`/`--height`,
`--fit` (`exact`/`contain`/`cover`), `--filter` (`lanczos`/`nearest`),
`--max-frames`, `--anim-encoding` (`hex`/`color-array`), `--brick-style` and
`--pixel-extent`. Playback: renders **loop** with pre-wired Pause/Restart/Resume
buttons by default; `--no-loop`, `--no-control-buttons` and `--external-clock`
change that (these apply to audio too).

```
heightmap clip.mp4 --anim-mode brick --fps 15 --width 192 -o clip.brz
```

**Subtitles.** With a video render, `--subtitles <file.srt|.ass>` (or
`--subtitle-track <n>` to pull a text track out of the container) overlays a
single wired `TextDisplay` at the bottom of the screen - two gates for the whole
track. Tune it with `--subtitle-scale` and `--subtitle-lift`.

**Video decoding.** `--backend auto|builtin|ffmpeg` picks the decoder. The
pure-Rust builtin backend handles common formats; others need ffmpeg, which the
tool can download on demand with `--yes` (or refuse with `--no-download`).

### MIDI to speakers

`--midi` reads the input as a Standard MIDI File and builds an **event-based**
speaker world: each track's notes are stored as spans and replayed by a runtime
playhead. `--midi-list` prints the discovered instruments (name, channel, note
count, polyphony) and the file's format/duration/tempo, then exits.

Each speaker's playhead is a call of one shared function: about 4 gates a
speaker, and every note that ends inside a tick is passed in that tick.
`--no-midi-functions` builds the older wired chain of ~16 gates per speaker
instead.

`--polyphony-cap` bounds the speakers per instrument (a busier instrument steals
its oldest sounding note); `--playback-rate` bakes a speed multiplier into the
clock. MIDI reuses the audio spatialization flags (`--inner-radius`,
`--max-distance`, `--speakers-in-chip`), `--gain`, `--no-loop`,
`--no-control-buttons` and one `--synth` tone (per-track tones are a GUI
feature).

```
heightmap song.mid --midi --synth triangle -o song.brz
```

### 3D models to terrain

`gltf2terrain` turns a glTF 2.0 model or scene into a world of terrain,
which can be dug and painted in the game. It reads a `.glb`, or a
`.gltf` with its files beside it, and writes a `.brdb` for Brickadia's
`Saved/Worlds` folder.

```
just gltf fox.glb fox.brdb
gltf2terrain fox.glb -o fox.brdb --fit 800 --preview fox.png
```

A voxel is 3.2 studs wide, so the model is made 400 studs (125 voxels) long by
default. `--fit <studs>` sets its longest side, `--height <studs>` its height,
and `--scale <studs>` the studs for each meter. A larger one keeps more detail.

- `--fill auto|solid|shell`: closed parts are solid and the others are thin
  walls. `solid` fills parts with gaps too, and `shell` fills nothing.
- `--thickness <voxels>`: the least thickness of a wall. The default is 1.1 up to
  400 studs and rises to 3 at 1600, because thin walls get holes when they are
  seen from far away.
- `--look smooth|steps|studs`: how the surface is built.
- `--ground <RRGGBB>|none`, `--no-spawn`, `--keep-position`: the world around
  the model. By default it stands on flat ground with a spawn point in front.
- `--check` reports how far the voxels are from the model.

Colors come from the base color, its texture, and the vertex colors. See-through
parts of a texture are left out, and glass becomes opaque. Skinned and morphed
models have the pose that the file stores, and animations are not used. Draco
and meshopt compression, KTX2 images, points, and lines are not supported: they
are left out with a message.

### GUI

`cargo build --bin heightmap_gui --features gui` builds the Brickadia-themed
desktop app, with a pane for each mode (Image/Heightmap, Image2Text,
Video2Brick, Audio2Brick, MIDI2Brick, glTF2Terrain) including a non-blocking, scrubbable
MIDI preview. The same app builds to WebAssembly and runs in the browser.
