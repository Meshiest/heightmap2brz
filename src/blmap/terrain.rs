//! A Torque terrain as Brickadia terrain scripts.
//!
//! A `.ter` is 256 by 256 heights that repeat without end. A script can look
//! a height up in a table of at most 256 entries, and one biome's program is
//! at most 32,768 instructions, of which each entry takes about one. So the
//! 256 by 256 squares are split over 16 biomes with the same shape, each with
//! the heights of 64 by 64 squares, and the world's layout picks the biome
//! by position. The remainder of the position makes it repeat.

use std::fmt::Write;

use torque_maps::ter;

use super::palette::hex;
use crate::terrain::scripts::{VOID, level_biome, level_scripts};
pub use crate::terrain::scripts::{Scripts, void_scripts};

/// The squares along each side of a terrain.
pub const SIDE: usize = ter::SIZE;
/// The squares along each side of what one biome covers.
const PART: usize = 64;
const PARTS: usize = SIDE / PART;

/// A terrain in Brickadia units. Torque's x is y here.
#[derive(Debug, Clone)]
pub struct Ground {
    /// By Torque's x fastest.
    heights: Vec<f32>,
    /// The look of each square, a place in `covers`.
    looks: Vec<u8>,
    /// The colors of each look, linear.
    pub covers: Vec<Vec<[f32; 3]>>,
    /// The side of a square.
    pub square: f32,
    /// The squares with no ground, by Torque's x fastest.
    holes: Vec<bool>,
    /// Whether the terrain goes on past its 256 by 256 squares.
    pub repeat: bool,
}

impl Ground {
    /// `units` is the length of a Torque unit. `covers` has the colors of
    /// each of the terrain's materials.
    pub fn new(
        terrain: &ter::Terrain,
        square_size: f32,
        units: f32,
        holes: Vec<bool>,
        covers: Vec<Vec<[f32; 3]>>,
    ) -> Self {
        Self {
            heights: (0..ter::SAMPLES)
                .map(|i| terrain.height(i % SIDE, i / SIDE) * units)
                .collect(),
            looks: (0..ter::SAMPLES).map(|i| terrain.dominant(i) as u8).collect(),
            covers,
            square: square_size * units,
            holes,
            repeat: true,
        }
    }

    /// Level ground of one color without end.
    pub fn flat(height: f32, color: [f32; 3]) -> Self {
        Self {
            heights: vec![height; ter::SAMPLES],
            looks: vec![0; ter::SAMPLES],
            covers: vec![vec![color]],
            square: 160.0,
            holes: vec![false; ter::SAMPLES],
            repeat: true,
        }
    }

    /// Fills everything below a level plate, such as the ice of a lake.
    pub fn raise(&mut self, height: f32, color: [f32; 3]) {
        let under: Vec<bool> = (0..ter::SAMPLES)
            .map(|i| {
                let (x, y) = (i % SIDE, i / SIDE);
                [(0, 0), (1, 0), (0, 1), (1, 1)]
                    .iter()
                    .all(|(dx, dy)| self.sample(x + dx, y + dy) <= height)
            })
            .collect();
        for (i, under) in under.into_iter().enumerate() {
            if under {
                self.looks[i] = self.covers.len() as u8;
                self.holes[i] = false;
            }
        }
        self.covers.push(vec![color]);
        for h in &mut self.heights {
            *h = h.max(height);
        }
    }

    /// The square at a point: its place in the terrain, and how far the
    /// point is through it, both by Torque's x and y.
    fn square_at(&self, x: f32, y: f32) -> ([usize; 2], [f32; 2], [i64; 2]) {
        let half = (SIDE / 2) as f32;
        let at = [y / self.square + half, x / self.square + half];
        let cell = at.map(|v| v.floor() as i64);
        (
            cell.map(|c| c.rem_euclid(SIDE as i64) as usize),
            [at[0] - cell[0] as f32, at[1] - cell[1] as f32],
            cell,
        )
    }

    fn sample(&self, tx: usize, ty: usize) -> f32 {
        self.heights[tx % SIDE + ty % SIDE * SIDE]
    }

    /// The height of the ground at a point, on the triangles that Torque
    /// draws.
    pub fn height(&self, x: f32, y: f32) -> f32 {
        let ([tx, ty], [fx, fy], cell) = self.square_at(x, y);
        if self.is_outside(cell) {
            return VOID;
        }
        let (a, b) = (self.sample(tx, ty), self.sample(tx + 1, ty));
        let (c, d) = (self.sample(tx, ty + 1), self.sample(tx + 1, ty + 1));
        if (cell[0] + cell[1]).rem_euclid(2) == 0 {
            if fx > fy {
                a + (b - a) * fx + (d - b) * fy
            } else {
                a + (d - c) * fx + (c - a) * fy
            }
        } else if fx + fy < 1.0 {
            a + (b - a) * fx + (c - a) * fy
        } else {
            d + (c - d) * (1.0 - fx) + (b - d) * (1.0 - fy)
        }
    }

    /// Whether a point is over a square with no ground. Torque leaves the
    /// hole in every repeat of the terrain.
    pub fn is_hole(&self, x: f32, y: f32) -> bool {
        let ([tx, ty], _, cell) = self.square_at(x, y);
        !self.is_outside(cell) && self.holes[tx + ty * SIDE]
    }

    /// Whether a square is past the end of a terrain that doesn't repeat.
    /// Level ground has no end.
    fn is_outside(&self, cell: [i64; 2]) -> bool {
        !self.repeat && !self.is_level() && cell.iter().any(|c| !(0..SIDE as i64).contains(c))
    }

    fn is_level(&self) -> bool {
        self.covers.len() == 1 && self.heights.iter().all(|&h| h == self.heights[0])
    }

    /// How much the ground rises along x and y at a point. The end of the
    /// terrain is not a slope.
    pub fn slope(&self, x: f32, y: f32, step: f32) -> [f32; 2] {
        let here = self.height(x, y);
        [self.height(x + step, y), self.height(x, y + step)]
            .map(|h| if h == VOID || here == VOID { 0.0 } else { (h - here) / step })
    }

    /// The colors of the ground at a point.
    pub fn colors(&self, x: f32, y: f32) -> &[[f32; 3]] {
        let ([tx, ty], ..) = self.square_at(x, y);
        &self.covers[self.looks[tx + ty * SIDE] as usize]
    }

    /// How far the ground is from straight lines between samples `step`
    /// squares apart, at most. The game needs it to find the ground from far
    /// away, where it takes fewer samples.
    fn detail(&self, step: usize) -> f32 {
        let mut most = 0f32;
        for ty in (0..SIDE).step_by(step / 2) {
            for tx in (0..SIDE).step_by(step) {
                let half = step / 2;
                let along = (self.sample(tx, ty) + self.sample(tx + step, ty)) / 2.0;
                let across = (self.sample(ty, tx) + self.sample(ty, tx + step)) / 2.0;
                most = most
                    .max((self.sample(tx + half, ty) - along).abs())
                    .max((self.sample(ty, tx + half) - across).abs());
            }
        }
        most
    }

    pub fn scripts(&self) -> Scripts {
        if self.is_level() {
            return level_scripts(self.heights[0], self.covers[0][0]);
        }
        let mut world = String::from("--!strict\n-- A Blockland terrain of 256 by 256 squares.\n");
        let _ = writeln!(world, "local PART = {}", self.square * PART as f32);
        world += "Terrain.registerWorld({\n\tbiomes = {";
        for i in 0..PARTS * PARTS {
            let _ = write!(world, " \"Part{i}\",");
        }
        if !self.repeat {
            world += " \"Outside\",";
        }
        let _ = write!(world, " }},\n\tregionSize = 100000,\n\tcovers = {{\n");
        for (i, colors) in self.covers.iter().enumerate() {
            let _ = write!(world, "\t\tLook{i} = {{");
            for &c in colors {
                let _ = write!(world, " Color({{ 0x{:06X} }}),", hex(c));
            }
            world += " },\n";
        }
        let biome = format!("y * {PARTS} + x");
        let biome = if self.repeat {
            biome
        } else {
            let (first, last) = (-(PARTS as i32) / 2, PARTS / 2 - 1);
            let inside = |v: &str, then: &str| {
                let none = PARTS * PARTS;
                format!("(if {v} < {first} then {none} else (if {v} > {last} then {none} else {then}))")
            };
            inside("across", &inside("along", &biome))
        };
        let _ = write!(
            world,
            "\t}},\n\tlayout = function(p: TerrainVec3)\n\
             \t\tlocal across, along = math.floor(p.y / PART), math.floor(p.x / PART)\n\
             \t\tlocal x, y = across % {PARTS}, along % {PARTS}\n\
             \t\treturn {{ {{ biome = {biome}, weight = 1, region = p.xy }} }}\n\
             \tend,\n}})\n"
        );
        let mut unresolved = String::new();
        for step in [2, 4, 8, 16, 32] {
            let _ = write!(
                unresolved,
                " {{ {:.0}, {} }},",
                self.detail(step).ceil(),
                self.square * step as f32
            );
        }
        let mut out = vec![];
        for part in 0..PARTS * PARTS {
            out.push((format!("biomes/part{part}"), self.part(part, &unresolved)));
        }
        if !self.repeat {
            out.push(("biomes/outside".into(), level_biome("Outside", "Look0", VOID, self.covers[0][0])));
        }
        out.push(("world".into(), world));
        out
    }

    /// One biome. Where a part starts is a multiple of its size, as the
    /// terrain's middle is, so the parts only trade places.
    fn part(&self, part: usize, unresolved: &str) -> String {
        let half = PARTS / 2;
        let from = [part % PARTS, part / PARTS].map(|p| (p + half) % PARTS * PART);
        let mut s = format!("--!strict\nlocal SQUARE = {}\nlocal HEIGHTS = {{\n", self.square);
        for y in 0..=PART {
            s += "\t{";
            for x in 0..=PART {
                let _ = write!(s, "{},", round(self.sample(from[0] + x, from[1] + y)));
            }
            s += "},\n";
        }
        s += "}\n";
        let look = |x: usize, y: usize| self.looks[from[0] + x + (from[1] + y) * SIDE];
        let first = look(0, 0);
        let one_look = (0..PART * PART).all(|i| look(i % PART, i / PART) == first);
        if !one_look {
            s += "local LOOKS = {\n";
            for y in 0..PART {
                s += "\t{";
                for x in 0..PART {
                    let _ = write!(s, "{},", look(x, y));
                }
                s += "},\n";
            }
            s += "}\n";
        }
        s += "local COVERS = {";
        for i in 0..self.covers.len() {
            let _ = write!(s, " Terrain.cover.Look{i},");
        }
        let _ = write!(
            s,
            " }}\n\nTerrain.registerBiome({{\n\tname = \"Part{part}\",\n\
             \tcolor = Color({{ 0x{:06X} }}),\n\tkeepWaterOut = true,\n\
             \tunresolved = {{{unresolved} }},\n",
            hex(self.covers[first as usize][0])
        );
        let _ = write!(
            s,
            "\tbiome = function(p: TerrainVec3): TerrainBiomeOutput\n\
             \t\t-- Torque's x is y here\n\
             \t\tlocal x, y = p.y / SQUARE, p.x / SQUARE\n\
             \t\tlocal cx, cy = math.floor(x), math.floor(y)\n\
             \t\tlocal fx, fy = x - cx, y - cy\n\
             \t\tlocal ix, iy = cx % {PART} + 1, cy % {PART} + 1\n\
             \t\tlocal left, right = {{}}, {{}}\n\
             \t\tfor row = 1, {PART} + 1 do\n\
             \t\t\tleft[row], right[row] = HEIGHTS[row][ix], HEIGHTS[row][ix + 1]\n\
             \t\tend\n\
             \t\tlocal a, b, c, d = left[iy], right[iy], left[iy + 1], right[iy + 1]\n\
             \t\t-- every other square is cut along the other diagonal\n\
             \t\tlocal height = if (cx + cy) % 2 < 0.5\n\
             \t\t\tthen (if fx > fy then a + (b - a) * fx + (d - b) * fy else a + (d - c) * fx + (c - a) * fy)\n\
             \t\t\telse (if fx + fy < 1 then a + (b - a) * fx + (c - a) * fy else d + (c - d) * (1 - fx) + (b - d) * (1 - fy))\n"
        );
        if one_look {
            let _ = writeln!(s, "\t\tlocal look = {first}");
        } else {
            let _ = write!(
                s,
                "\t\tlocal column = {{}}\n\
                 \t\tfor row = 1, {PART} do\n\
                 \t\t\tcolumn[row] = LOOKS[row][ix]\n\
                 \t\tend\n\
                 \t\tlocal look = column[iy]\n"
            );
        }
        s += "\t\treturn {\n\
              \t\t\theight = height,\n\
              \t\t\tdistance = Terrain.crags(p, height, 0),\n\
              \t\t\tbricks = Terrain.coverOnly(COVERS[look + 1]),\n\
              \t\t}\n\tend,\n})\n";
        s
    }
}

/// A height as short as it can be written without being off by more than a
/// twentieth of a unit.
fn round(v: f32) -> f32 {
    (v * 10.0).round() / 10.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ground() -> Ground {
        Ground {
            heights: (0..ter::SAMPLES)
                .map(|i| ((i % SIDE * 7919 + i / SIDE * 104729) % 500) as f32)
                .collect(),
            looks: (0..ter::SAMPLES).map(|i| (i / 300 % 3) as u8).collect(),
            covers: vec![vec![[0.1, 0.5, 0.1]], vec![[1.0; 3], [0.0; 3]], vec![[0.2; 3]]],
            square: 160.0,
            holes: (0..ter::SAMPLES).map(|i| i == 5 + 9 * SIDE).collect(),
            repeat: true,
        }
    }

    #[test]
    fn heights_are_the_samples_and_repeat() {
        let g = ground();
        let period = g.square * SIDE as f32;
        for (tx, ty) in [(0, 0), (5, 9), (255, 255), (128, 3)] {
            let at = |t: usize| (t as f32 - 128.0) * g.square;
            let want = g.heights[tx + ty * SIDE];
            assert_eq!(g.height(at(ty), at(tx)), want);
            assert_eq!(g.height(at(ty) - period, at(tx) + 2.0 * period), want);
        }
        // the hole is by Torque's x and y
        let middle = |t: usize| (t as f32 - 127.5) * g.square;
        assert!(g.is_hole(middle(9), middle(5)) && !g.is_hole(middle(5), middle(9)));
    }

    #[test]
    fn the_ground_has_no_steps_between_triangles() {
        let g = ground();
        for i in 0..2000 {
            let (x, y) = (i as f32 * 37.3 - 9000.0, i as f32 * -13.1);
            let near = g.height(x + 0.05, y + 0.05);
            assert!((g.height(x, y) - near).abs() < 1.0, "a step at {x}, {y}");
        }
    }

    #[test]
    fn a_terrain_that_does_not_repeat_ends() {
        let mut g = ground();
        g.repeat = false;
        let end = g.square * SIDE as f32 / 2.0;
        assert!(g.height(end - 1.0, 1.0 - end) > VOID && g.height(-end, 0.0) > VOID);
        assert_eq!((g.height(end + 1.0, 0.0), g.height(0.0, -end - 1.0)), (VOID, VOID));
        assert_eq!(g.slope(end - 1.0, 0.0, 32.0)[0], 0.0);
        let scripts = g.scripts();
        assert_eq!(scripts.len(), PARTS * PARTS + 2);
        assert!(scripts[17].1.contains("\"Outside\"") && scripts[17].1.contains("then 16 else"));
        // level ground has nothing to repeat
        let mut level = Ground::flat(70.0, [0.5; 3]);
        level.repeat = false;
        assert_eq!((level.height(1e7, 0.0), level.scripts().len()), (70.0, 2));
    }

    #[test]
    fn scripts_have_a_part_for_each_biome_and_fit_the_limits() {
        let scripts = ground().scripts();
        assert_eq!(scripts.len(), PARTS * PARTS + 1);
        // the lookups of a part: two for each row of heights, and one for each of looks
        assert!((PART + 1) * (PART + 1) * 2 + PART * PART < 20_000);
        assert!(scripts[16].0 == "world" && scripts[16].1.contains("\"Part15\""));
        assert!(void_scripts().iter().any(|(name, _)| name == "world"));
    }
}
