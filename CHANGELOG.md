# Changelog

Release notes live here, newest first. `tools/release-notes.sh` reads this file
and `.github/workflows/release.yml` publishes the matching section as the GitHub
release body, so **the heading is the release title**: write it as
`## <version> - <theme>` before tagging, and `just tag` will refuse to tag a
version this file does not mention.


## 0.22.1 - Brick Savings Fix

- Fixed: the line that says how many bricks the optimizer saved compared
  against the pixel count, so tall maps showed a negative saving, as in
  "--6239347 bricks". It now compares against the bricks the map would have
  without optimizing.

## 0.22.0 - Terrain Worlds

Three new tools that make terrain worlds (`.brdb`), and the app is now called
**brtools**.

- **BLMap2Terrain:** converts Blockland map add-ons.
- **Heightmap2Terrain:** converts heightmaps, and can loop them.
- **glTF2Terrain:** converts 3D models.

## 0.21.1 - Prefab Thumbnails

- Image and heightmap saves embed the source image as the prefab thumbnail,
  so they show a picture in the game's prefab list.
- Fixed: on a system or browser set to a light theme, the app drew light
  gray buttons and cards with unreadable text.

## 0.21.0 - Loops and Brick Refs

Saves now use the current game's format (brdb 1.0), so they load only on the
updated game.

- **Loop Gates (default on, `--driver refs`):** video, text-mode video and
  audio are driven by a small looping player instead of gates per pixel,
  band or speaker. A 192x108 screen is 61 gates instead of 41,487. Frames
  are stored as keyframes plus deltas (`--keyframe-interval`,
  `--delta-threshold`, `--dense-keyframes`). Turn it off (`--driver wires`)
  for the previous wired builds.
- The cost readout shows the gates run in the tick a frame changes and
  warns past ~20,000. A looped keyframe runs more gates per pixel than a
  wired one, so large looped screens can hit the server's limit.
- When the server cuts a loop short, the video's microchip shows a warning
  with how to fix it. It clears once a keyframe plays in full.
- Text mode `--hold N` keeps a pixel's colour until the source moves more
  than N, which makes noisy video saves much smaller.
- MIDI playheads share one function: about 4 gates a speaker instead of ~16.
  `--no-midi-functions` restores the old chain.
- Text components hold up to 32,767 characters (was 10,000), so text-mode
  video needs far fewer bands.
- Fixed: loop and function boards failed to paste (a gate laid out at the
  wrong size overlapped its neighbours).
- Fixed: an opened microchip board floated over the screen instead of
  sitting on its chip.
- Fixed: `--prefab` heightmaps lost their lowest bricks when placed on flat
  ground.
- Text-mode video's control buttons sit next to the text instead of several
  studs in front of it.
- Variable-frame-rate video gets a progress bar instead of a "total
  unknown" spinner.

## 0.20.0 - Optimized the quad optimizer

- The quadtree optimizer uses about 6x less memory and runs about 10x faster. Output is unchanged.

## 0.19.0 - Stitched Seams

- `--stitch` removes the same pixels `--cull` does, but treats them as a MASK
  rather than a hole: the height field keeps the terrain under them, so
  `--wedge` and `--rampify` shape the surface the way a full render would and
  stop square at the seam. One map can then be built in several passes, a
  coarse distant render beside a fine near one, each masking out the other's
  ground. `--cull` cannot, because it chamfers and slopes both sides away from
  the seam and leaves a gap. Nothing is built over a masked pixel and no slope
  runs into one. In the GUI it is a **Keep Shape** toggle under the Brick Type
  buttons, shown once Wedge Terrain or Rampify is selected.
- The text pane's Pixel Size slider runs to 64 units per pixel row and no
  longer clamps a typed value, so the GUI can reach the sizes
  `--line-height-world` always accepted. A text render is vector glyphs on
  1x1x1 anchor cubes, so a large value only spreads the cubes apart, which is
  what an image meant to be read from a long way off needs.

## 0.18.0 - Shorter Color Tags

- `--short-hex` forces every text-mode color tag into the three-digit
  `<color="FFF">` form by quantizing each channel to the nearest of 16 levels.
  Tags drop from 16 characters to 13, and neighbouring pixels that quantize to
  the same color merge into one run, so it saves space twice over, at the
  cost of some color fidelity. Available for both image and video text modes,
  on the CLI and in both GUI panels.
- The Monaspace Argon preset now defaults to `--width-scale 2.05` rather than
  2, closing the seam between glyph cells.

## 0.16.2 - Write Performance

Expect slight improvements to brz write performance

## 0.16.0 - QoL and MIDI Percussion

Added experimental support for midi percussion and automatic wave-instrument selection.

Also from https://github.com/Meshiest/heightmap2brz/pull/17 (thanks @Kmschr):

- Get rid of SRGB option, no longer need to do color conversion and makes no sense to keep it
- Show size of what you are converting
- Expand limits for height
- Show brickcount in save description
- Attach the heightmap as screenshot, or colormap if used
- Error when the save has too many chunks for Brickadia to be able to load

## 0.15.0 - Wedge Terrain

@F1shar contributed a wedge terrain feature: https://github.com/Meshiest/heightmap2brz/pull/16

## 0.14.0 - Ramp and Smooth Terrain

Thanks @Kmschr for [PR#15](https://github.com/Meshiest/heightmap2brz/pull/15)

Implements wrap's rampifier and @Kmschr's smooth terrain features.

## 0.13.0 - Brickadia Themed UI

Also adds a few more things:

- Cleaner midi circuit output
- Fixes midi speaker placement for in-chip
- Allows seeking in midi preview

## 0.12.0 - Midi

- Add support for midi2brick
- Move navigation away from tabs to a main menu
- Fix browser support for audio2brick and video2brick

## 0.11.1

- fixes pausing audio not actually pausing the components
- adds support for putting the speakers in the microchip

## 0.11.0 - Video and Audio

Adds video and audio support. Having ffmpeg installed locally makes it much faster

## 0.10.2 - More Tiny Text Fixes

More tiny text fixes.... Also on https://heightmap.brickadia.dev/

## 0.10.1 - Tiny text fixes

Also updated on https://heightmap.brickadia.dev/

Fixes tiny text rendering

## 0.10.0 - More text modes, Web Build

- You can now use this tool entirely online at: https://heightmap.brickadia.dev/
- The text mode now has support for a braille and black/white block text for higher resolution per-character images
- The image scaling now properly handles very tiny sizes
- This update also upgrades the calibrator to use variables in-game to configure a checkerboard pattern interactively!

## 0.9.0 - Img2Text

This update allows automatically generating brz files with images using the Text Renderer component!

## 0.8.1 - Smooth tiles

Added support for smooth tiles and disabling the always-on-top option!

## 0.8.0 - JPG and Greedy Optimization

Heightmap2brz now supports a greedy optimization and support for loading JPG images. A linux binary is also now available without clipboard support.

## 0.7.0 - BRZ and Clipboard features!

BRS support is removed. Can now generate brz/brdb files and save them to your clipboard!

## 0.6.1 - Clear Images and Interrupt Generation

You can now stop the generation partway through as well as remove images instead of clicking "select image"

Also the colormap button is blue!

## 0.6.0 - GUI QoL

Added some nice new quality of life features to the GUI:

- Image previews
- Progress bar
- Logs inside the GUI
- Run the generation in its own thread

## 0.5.0 - Glow flag, new save writer

Now using @voximity's [brickadia-rs](https://github.com/brickadia-community/brickadia-rs) instead of brickadia's brs for writing saves.

## 0.4.2 - Gui Slider Fixes

Fixes swapped slider values in the heightmap gui (thanks @mraware)

## 0.4.1 - Gui Fixes

Minor fixes with the gui for img2brick mode

## 0.4.0 - Gui

The long awaited heightmap2brs/img2brick gui application

## 0.3.8 - Linear RGB

Adds a flag `--lrgb` for those who want to use linear rgb colors

## 0.3.7 - Microbricks and More!

Added microbrick support via `--micro`
Added studded bricks support via `--stud`
Added fake owner insertion and transparency support
`--cull` will remove perfectly transparent bricks

## 0.3.6 - HD Heightmaps

Adds support for HD heightmaps exceeding the previous PNG8/Stacked heightmap limitation. Special thanks to @Kmschr for the feature and the [GeoTIFF2Heightmap](https://github.com/Kmschr/GeoTIFF2Heightmap) tool!

## 0.3.5 - img2brick ability

adds a new flag (`-i` or `--img`) to use the program as an img2brick. simply run `heightmap image.png -i` and render images as flat heightmaps!

## 0.3.4 - Color Update

Colors will no longer be washed out. heightmap2brs now converts sRGB to linear RGB on the fly!

## 0.3.3 - Resolution Update

By providing multiple heightmap input files, the generator will now add the colors together. See `example_maps/stacked_1.png` for an example stacked heightmap image

## 0.3.2 - Linear Optimization Improvements

Added even better linear optimization for bricks that are the same width/height and next to each other.

Also runs linear-optimization until no more bricks can be removed

## 0.3.1 - Hole Fixes

Fixed an issue that was creating holes in the terrain. No bricks overlap now.

## 0.3.0 - Optimization Update

Added snap and tile feature, fixed cull feature, added new optimized generator

Changed some args around so they make more sense

## 0.2.0 - Output fixes

Added output argument

## 0.0.1 - First release

`heightmap` is for unix systems

`heightmap.exe` is for windows
