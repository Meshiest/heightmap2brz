//! Turns heightmap images into Brickadia's own terrain: scripts that say how
//! high the ground is, not bricks.
//!
//! A script can look a number up in a table of at most 256 entries, and one
//! biome's program is at most 32,768 instructions, of which each entry takes
//! one. So the squares between the pixels are split over up to 16 biomes with
//! 64 by 64 squares each, and the world's layout picks the biome by position.

pub mod grid;
pub mod palette;
pub mod scripts;
mod view;
pub mod world;

use std::{collections::HashMap, fmt, fmt::Write};

use brdb::{
    BrError, Brick, Collision, Position,
    assets::{LiteralComponent, bricks::B_SPAWN_POINT},
    pending::BrPendingFs,
};

use crate::{
    map::{Colormap, Heightmap},
    util::srgb_to_linear_f32_table,
};
use grid::{Axis, Join, Plan, resample};
use palette::{Palette, color, hex};
use scripts::{Scripts, VOID, level_biome};
use world::{Site, jpeg};

/// The squares along each side of what one biome covers.
const PART: usize = 64;
/// The most biomes with heights in them. Together with the one around the
/// ground, this is as many as the game was seen to load. It has a limit, but
/// doesn't say which.
const PARTS: usize = 16;
/// The most bytes of all scripts together, just under the largest set that
/// the game was seen to load. This limit isn't documented either.
const SCRIPT_BYTES: usize = 600_000;
/// The highest ground, and how far down it can go: where the game's chunks
/// of terrain end.
const HIGHEST: f64 = 1_000_000.0;
/// Half the height of the game's spawn point brick.
const SPAWN_HALF: f32 = 2.0;

#[derive(Debug)]
pub enum TerrainError {
    /// The size of an image without any squares between its pixels.
    TooThin(u32, u32),
    /// The highest ground, and the largest vertical scale that fits.
    TooHigh(f64, f32),
    World(BrError),
    Picture(image::ImageError),
    Write(String),
}

impl fmt::Display for TerrainError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::TooThin(w, h) => {
                write!(
                    f,
                    "the image is {w} by {h} pixels: terrain needs at least 2 each way"
                )
            }
            Self::TooHigh(top, scale) => write!(
                f,
                "the ground would be {top:.0} units high, and {HIGHEST} is the most: \
                 use a vertical scale of {scale} or less"
            ),
            Self::World(e) => write!(f, "the world can not be written: {e}"),
            Self::Picture(e) => write!(f, "the world's picture can not be made: {e}"),
            Self::Write(e) => write!(f, "the world can not be written: {e}"),
        }
    }
}

impl std::error::Error for TerrainError {}

impl From<BrError> for TerrainError {
    fn from(e: BrError) -> Self {
        Self::World(e)
    }
}

/// What is past the edge of the image.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Edges {
    /// Nothing.
    End,
    /// The image again. Unless it was made to tile, there is a cliff.
    Plain,
    /// The image mirrored, which always fits and repeats after twice its size.
    Mirror,
    /// The image again, with this share of each side faded into the opposite
    /// one, up to a half. It repeats after what is left of its size.
    Blend(f32),
}

/// The share of a side that is blended when nothing else is said.
pub const BLEND: f32 = 0.125;

#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    /// World units from one pixel to the next.
    pub size: f32,
    /// World units for each step of a pixel's value.
    pub vertical: f32,
    pub edges: Edges,
    /// The height of the sea, in world units.
    pub water: Option<f32>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            // a voxel is 32 units: finer pixels than that can't be seen
            size: 160.0,
            vertical: 16.0,
            edges: Edges::End,
            water: None,
        }
    }
}

/// A heightmap as terrain, in world units. The image's x is the world's, and
/// its middle is at the world's.
#[derive(Debug, Clone)]
pub struct Terrain {
    /// Along x and y.
    axes: [Axis; 2],
    /// By x fastest.
    heights: Vec<f32>,
    /// The look of the ground around each height, a place in `covers`.
    looks: Vec<u8>,
    /// The colors of each look, linear.
    covers: Vec<Vec<[f32; 3]>>,
    water: Option<f32>,
    pixels: [u32; 2],
    scripts: Scripts,
}

impl Terrain {
    pub fn new(
        heights: &dyn Heightmap,
        colors: Option<&dyn Colormap>,
        options: &Options,
    ) -> Result<Self, TerrainError> {
        let (width, height) = heights.size();
        if width < 2 || height < 2 {
            return Err(TerrainError::TooThin(width, height));
        }
        let pixels = [width, height];
        let mut shrink = fit(pixels.map(|p| Plan::squares(p as usize, options.edges)));
        loop {
            let mut terrain = Self::sampled(heights, colors, options, shrink)?;
            // whole units are much shorter to write than tenths
            for parts in [10.0, 1.0] {
                terrain
                    .heights
                    .iter_mut()
                    .for_each(|h| *h = (*h * parts).round() / parts);
                terrain.scripts = terrain.write_scripts();
                if terrain.scripts.iter().map(|s| s.1.len()).sum::<usize>() <= SCRIPT_BYTES {
                    return Ok(terrain);
                }
            }
            shrink *= 1.1;
        }
    }

    fn sampled(
        heights: &dyn Heightmap,
        colors: Option<&dyn Colormap>,
        options: &Options,
        shrink: f64,
    ) -> Result<Self, TerrainError> {
        let (width, height) = heights.size();
        let pixels = [width, height];
        let plans = pixels.map(|p| Plan::new(p as usize, options.edges, shrink));
        let taps = plans.each_ref().map(|p| p.taps(p.pixels));
        let values = resample(|x, y| [heights.at(x, y) as f64], &taps);
        let top = values.iter().map(|v| v[0]).fold(0.0, f64::max);
        let vertical = options.vertical as f64;
        if top * vertical.abs() > HIGHEST {
            // rounded down, to be typed in
            let digits = 10f64.powf((HIGHEST / top).log10().floor() - 2.0);
            let most = (HIGHEST / top / digits).floor() * digits;
            return Err(TerrainError::TooHigh(top * vertical.abs(), most as f32));
        }
        let mut terrain = Self {
            axes: plans.each_ref().map(|p| p.axis(options.size)),
            heights: values.iter().map(|v| (v[0] * vertical) as f32).collect(),
            looks: vec![],
            covers: vec![],
            water: options.water,
            pixels,
            scripts: vec![],
        };
        match colors {
            Some(colors) => {
                let (width, height) = colors.size();
                let taps = [
                    plans[0].taps(width as usize),
                    plans[1].taps(height as usize),
                ];
                let linear = srgb_to_linear_f32_table();
                let seen = resample(
                    |x, y| {
                        let [r, g, b, _] = colors.at(x, y);
                        [r, g, b].map(|v| linear[v as usize] as f64)
                    },
                    &taps,
                );
                terrain.paint(&seen);
            }
            None => terrain.color_by_shape(),
        }
        Ok(terrain)
    }

    /// Takes the closest colors of the game's palette.
    fn paint(&mut self, colors: &[[f64; 3]]) {
        let palette = Palette::default();
        let mut places: HashMap<u8, u8> = HashMap::new();
        for seen in colors {
            let paint = palette.nearest(seen.map(|v| v as f32));
            let look = *places.entry(paint).or_insert_with(|| {
                self.covers.push(vec![color(paint)]);
                self.covers.len() as u8 - 1
            });
            self.looks.push(look);
        }
    }

    /// Rock where it is steep, sand at the water, snow on high tops, and
    /// grass that gets darker with the height.
    fn color_by_shape(&mut self) {
        const SAND: usize = 0;
        const GRASS: usize = 1;
        const HIGH_GRASS: usize = 2;
        const ROCK: usize = 3;
        const SNOW: usize = 4;
        // paint values
        const COLORS: [&[u8]; 5] = [&[48, 30], &[62, 62, 32], &[62, 67], &[4, 5], &[1, 1, 2]];
        const STEEP: f32 = 0.9;
        const BEACH: f32 = 60.0;
        /// How high the ground has to go for its tops to have snow.
        const PEAKS: f32 = 1500.0;
        let (low, high) = self.range();
        let [across, along] = self.axes;
        self.looks = (0..self.heights.len() as i64)
            .map(|i| {
                let (x, y) = (i % across.samples as i64, i / across.samples as i64);
                let here = self.sample(x, y);
                let slope = [
                    (self.sample(x + 1, y) - self.sample(x - 1, y)) / across.square,
                    (self.sample(x, y + 1) - self.sample(x, y - 1)) / along.square,
                ];
                let share = (here - low) / (high - low).max(1.0);
                let look = if slope[0].hypot(slope[1]) / 2.0 > STEEP {
                    ROCK
                } else if self.water.is_some_and(|w| here < w + BEACH) {
                    SAND
                } else if share > 0.85 && high - low > PEAKS {
                    SNOW
                } else if share > 0.5 {
                    HIGH_GRASS
                } else {
                    GRASS
                };
                look as u8
            })
            .collect();
        self.covers = COLORS.map(|c| c.iter().map(|&c| color(c)).collect()).into();
    }

    /// The height of a pixel, counted on past the edge.
    fn sample(&self, x: i64, y: i64) -> f32 {
        let [across, along] = self.axes;
        self.heights[across.index(x) + along.index(y) * across.samples]
    }

    fn look(&self, x: i64, y: i64) -> u8 {
        let [across, along] = self.axes;
        self.looks[across.index(x) + along.index(y) * across.samples]
    }

    /// The height of the ground at a point, or `None` past its end.
    pub fn height(&self, x: f32, y: f32) -> Option<f32> {
        let (cx, fx) = self.axes[0].locate(x)?;
        let (cy, fy) = self.axes[1].locate(y)?;
        let (a, b) = (self.sample(cx, cy), self.sample(cx + 1, cy));
        let (c, d) = (self.sample(cx, cy + 1), self.sample(cx + 1, cy + 1));
        let (near, far) = (a + (b - a) * fx, c + (d - c) * fx);
        Some(near + (far - near) * fy)
    }

    /// The colors of the ground at a point: those of the closest pixel.
    pub fn colors(&self, x: f32, y: f32) -> Option<&[[f32; 3]]> {
        let (cx, fx) = self.axes[0].locate(x)?;
        let (cy, fy) = self.axes[1].locate(y)?;
        let look = self.look(cx + (fx >= 0.5) as i64, cy + (fy >= 0.5) as i64);
        Some(&self.covers[look as usize])
    }

    /// The lowest and the highest ground.
    pub fn range(&self) -> (f32, f32) {
        let start = (f32::MAX, f32::MIN);
        self.heights
            .iter()
            .fold(start, |(low, high), &h| (low.min(h), high.max(h)))
    }

    /// The size of the ground before it ends or repeats, along x and y.
    pub fn extent(&self) -> [f32; 2] {
        self.axes.map(|a| a.period() as f32 * a.square)
    }

    pub fn repeats(&self) -> bool {
        self.axes[0].join != Join::End
    }

    /// What to tell when the image had more pixels than terrain can hold.
    pub fn shrunk_note(&self) -> Option<String> {
        let [across, along] = self.axes;
        if across.step == 1.0 && along.step == 1.0 {
            return None;
        }
        let ([w, h], size) = (self.pixels, [across, along].map(|a| a.square.round()));
        Some(format!(
            "{w} by {h} pixels are more than terrain can hold: the ground has the same size, \
             with a height every {} by {} units ({} by {} in all)",
            size[0], size[1], across.samples, along.samples
        ))
    }

    /// The size of the ground.
    pub fn summary(&self) -> String {
        let studs = self.extent().map(|v| (v / 10.0).round());
        let (low, high) = self.range();
        format!(
            "{} by {} studs {}, from {low} to {high} units high, {} colors",
            studs[0],
            studs[1],
            if self.repeats() {
                "that repeat without end"
            } else {
                "that end at the edge"
            },
            self.covers.len(),
        )
    }

    pub fn scripts(&self) -> &Scripts {
        &self.scripts
    }

    /// How far the ground is from straight lines between samples `step`
    /// squares apart, at most. The game needs it to find the ground from far
    /// away, where it takes fewer samples.
    fn detail(&self, step: i64) -> f32 {
        let [across, along] = self.axes.map(|a| a.samples as i64);
        let half = step / 2;
        let off = |a: f32, middle: f32, b: f32| (middle - (a + b) / 2.0).abs();
        let mut most = 0f32;
        for y in 0..along {
            for x in 0..across {
                let here = self.sample(x, y);
                let (h, v) = (self.sample(x + half, y), self.sample(x, y + half));
                most = most.max(off(here, h, self.sample(x + step, y))).max(off(
                    here,
                    v,
                    self.sample(x, y + step),
                ));
            }
        }
        most
    }

    /// The biomes along x and y.
    fn parts(&self) -> [usize; 2] {
        self.axes.map(|a| a.cells.div_ceil(PART))
    }

    fn write_scripts(&self) -> Scripts {
        let [across, along] = self.parts();
        let count = across * along;
        let mut names: Vec<String> = (0..count).map(|i| format!("\"Part{i}\"")).collect();
        let ends = !self.repeats();
        if ends {
            names.push("\"Outside\"".into());
        }
        let [width, height] = self.pixels;
        let mut world = format!(
            "--!strict\n-- The ground of a heightmap of {width} by {height} pixels.\n\
             Terrain.registerWorld({{\n\tbiomes = {{ {} }},\n\tregionSize = 100000,\n\
             \tcovers = {{\n",
            names.join(", ")
        );
        for (i, colors) in self.covers.iter().enumerate() {
            let colors: Vec<String> = colors
                .iter()
                .map(|&c| format!("Color({{ 0x{:06X} }})", hex(c)))
                .collect();
            let _ = writeln!(world, "\t\tLook{i} = {{ {} }},", colors.join(", "));
        }
        let mut biome = format!("math.floor(cy / {PART}) * {across} + math.floor(cx / {PART})");
        if ends {
            for (name, axis) in ["y", "x"].into_iter().zip([self.axes[1], self.axes[0]]) {
                let end = axis.cells;
                biome = format!(
                    "(if {name} < 0 then {count} else (if {name} > {end} then {count} else {biome}))"
                );
            }
        }
        let _ = write!(
            world,
            "\t}},\n\tlayout = function(p: TerrainVec3)\n{}{}\
             \t\treturn {{ {{ biome = {biome}, weight = 1, region = p.xy }} }}\n\tend,\n}})\n",
            self.axes[0].script("x"),
            self.axes[1].script("y"),
        );

        let mut unresolved = String::new();
        let square = self.axes[0].square.max(self.axes[1].square);
        for step in [2, 4, 8, 16, 32] {
            let _ = write!(
                unresolved,
                " {{ {:.0}, {} }},",
                self.detail(step).ceil(),
                square * step as f32
            );
        }
        let mut out: Scripts = (0..count)
            .map(|i| {
                let from = [i % across, i / across].map(|p| (p * PART) as i64);
                (format!("biomes/part{i}"), self.part(i, from, &unresolved))
            })
            .collect();
        if ends {
            let outside = level_biome("Outside", "Look0", VOID, self.covers[0][0]);
            out.push(("biomes/outside".into(), outside));
        }
        out.push(("world".into(), world));
        out
    }

    /// The biome of the squares from `from` on.
    fn part(&self, part: usize, from: [i64; 2], unresolved: &str) -> String {
        let mut s = String::from("--!strict\n");
        table(&mut s, "HEIGHTS", |x, y| {
            self.sample(from[0] + x, from[1] + y)
        });
        let look = |x, y| self.look(from[0] + x, from[1] + y);
        let first = look(0, 0);
        let side = PART as i64 + 1;
        let one_look = (0..side * side).all(|i| look(i % side, i / side) == first);
        if !one_look {
            table(&mut s, "LOOKS", look);
        }
        let covers: Vec<String> = (0..self.covers.len())
            .map(|i| format!("Terrain.cover.Look{i}"))
            .collect();
        let _ = write!(
            s,
            "local COVERS = {{ {} }}\n\nTerrain.registerBiome({{\n\tname = \"Part{part}\",\n\
             \tcolor = Color({{ 0x{:06X} }}),\n\tkeepWaterOut = true,\n\
             \tunresolved = {{{unresolved} }},\n\
             \tbiome = function(p: TerrainVec3): TerrainBiomeOutput\n{}{}",
            covers.join(", "),
            hex(self.covers[first as usize][0]),
            self.axes[0].script("x"),
            self.axes[1].script("y"),
        );
        let _ = write!(
            s,
            "\t\tlocal fx, fy = x - cx, y - cy\n\
             \t\tlocal ix, iy = cx % {PART} + 1, cy % {PART} + 1\n\
             \t\tlocal left, right = {{}}, {{}}\n\
             \t\tfor row = 1, {PART} + 1 do\n\
             \t\t\tleft[row], right[row] = HEIGHTS[row][ix], HEIGHTS[row][ix + 1]\n\
             \t\tend\n\
             \t\tlocal near = left[iy] + (right[iy] - left[iy]) * fx\n\
             \t\tlocal far = left[iy + 1] + (right[iy + 1] - left[iy + 1]) * fx\n\
             \t\tlocal height = near + (far - near) * fy\n"
        );
        if one_look {
            let _ = writeln!(s, "\t\tlocal look = {first}");
        } else {
            let _ = write!(
                s,
                "\t\t-- the look of the closest pixel\n\
                 \t\tlocal lx = if fx < 0.5 then ix else ix + 1\n\
                 \t\tlocal ly = if fy < 0.5 then iy else iy + 1\n\
                 \t\tlocal column = {{}}\n\
                 \t\tfor row = 1, {PART} + 1 do\n\
                 \t\t\tcolumn[row] = LOOKS[row][lx]\n\
                 \t\tend\n\
                 \t\tlocal look = column[ly]\n"
            );
        }
        s += "\t\treturn {\n\
              \t\t\theight = height,\n\
              \t\t\tdistance = Terrain.crags(p, height, 0),\n\
              \t\t\tbricks = Terrain.coverOnly(COVERS[look + 1]),\n\
              \t\t}\n\tend,\n})\n";
        s
    }

    /// The whole world, ready to write, with a spawn point in the middle.
    pub fn world(&self, name: &str) -> Result<BrPendingFs, TerrainError> {
        let picture = jpeg(&self.picture(1280, 720)).map_err(TerrainError::Picture)?;
        let ground = self.height(0.0, 0.0).unwrap_or_default();
        let floor = ground.max(self.water.unwrap_or(ground));
        let mut spawn = Brick {
            asset: B_SPAWN_POINT,
            position: Position::new(0, 0, (floor + SPAWN_HALF).ceil() as i32),
            collision: Collision {
                player: false,
                weapon: false,
                interact: false,
                tool: false,
                physics: false,
                ..Default::default()
            },
            ..Default::default()
        };
        spawn.add_component(LiteralComponent::new("Component_SpawnPoint"));
        let site = Site {
            name: name.into(),
            description: format!("{name}, converted from a heightmap"),
            picture: Some(picture),
            water: self.water,
            bricks: vec![spawn],
            scripts: self.scripts.clone(),
        };
        Ok(site.pending()?)
    }
}

/// How much smaller an image has to be for its squares to fit.
fn fit(squares: [usize; 2]) -> f64 {
    let [across, along] = squares.map(|s| s as f64 / PART as f64);
    (1..=PARTS)
        .map(|n| (across / n as f64).max(along / (PARTS / n) as f64))
        .fold(f64::MAX, f64::min)
        .max(1.0)
}

/// Writes a table of a part's numbers, with the first ones of the next part.
fn table<T: fmt::Display>(out: &mut String, name: &str, at: impl Fn(i64, i64) -> T) {
    let _ = writeln!(out, "local {name} = {{");
    for y in 0..=PART as i64 {
        *out += "\t{";
        for x in 0..=PART as i64 {
            let _ = write!(out, "{},", at(x, y));
        }
        *out += "},\n";
    }
    *out += "}\n";
}

#[cfg(test)]
mod tests;
