//! Writes solids into the game's terrain.
//!
//! The terrain is a field of distances to the nearest surface, one each 32
//! units, negative inside. Only the voxels that differ from what the
//! terrain's scripts make are stored.

use std::{
    collections::{BTreeMap, HashMap, VecDeque},
};

use brdb::{
    BrError, TerrainChunk, TerrainChunkCoord, TerrainChunkIndex, TerrainCubePos, VoxelExtra,
    VoxelSample,
};
use rayon::prelude::*;

use super::{
    interior::{Face, Rooms, Solid, depth},
    math::{V3, add, dot, normalize},
    palette::Palette,
    terrain::Ground,
};

/// The units between two voxels.
pub const VOXEL: f32 = 32.0;
/// The voxels along a cube, and the cubes along a chunk.
pub const CUBE: i32 = 32;
pub const CHUNK: i32 = 16;
/// The game keeps the terrain's edits within these chunks.
pub const CHUNK_LIMIT: i32 = 64;
/// The voxels around a cube that are looked at too.
const EDGE: usize = 2;
const WIDE: usize = CUBE as usize + 2 * EDGE;
/// The voxels along a block, which is worked on with the few solids and faces
/// that are closest to it.
const BLOCK: usize = 4;
/// The voxels along a group of blocks that share a first look at the faces.
const PART: usize = 12;
/// The bytes before the first cube of a chunk file.
const CHUNK_HEADER: usize = 12;

/// The style bits of a painted voxel: every one is set, so none is left to
/// the ground's own style. Bit 9 is the paint.
const STYLE_ALL: u16 = 0x3ff;
const STYLE_NO_RAMPS: u8 = 0x04;
const STYLE_TILES: u8 = 0x08;

/// How the surface of a painted voxel is built.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Look {
    /// Smooth bricks, with ramps on the slopes.
    #[default]
    Smooth,
    /// Smooth bricks in steps.
    Steps,
    /// Bricks with studs, and ramps on the slopes.
    Studs,
}

impl Look {
    fn extra(self, paint: u8) -> VoxelExtra {
        let c = match self {
            Look::Smooth => STYLE_TILES,
            Look::Steps => STYLE_TILES | STYLE_NO_RAMPS,
            Look::Studs => 0,
        };
        VoxelExtra {
            mask: STYLE_ALL,
            a: paint,
            b: 0,
            c,
        }
    }
}

/// A shape that is not made of convex solids, such as a mesh with hollows.
pub trait Body: Sync {
    /// The cubes that it fills or comes within `reach` of.
    fn cubes(&self, reach: f32) -> Vec<[i32; 3]>;
    /// Lowers `out` to the distance to its surface, negative inside, at the
    /// `side` points along each axis that are a voxel apart from `origin` on,
    /// with z fastest. Those farther out than `reach` can stay as they are.
    fn distances(&self, origin: V3, side: usize, reach: f32, out: &mut [f32]);
    /// The linear color of the surface closest to a point. `out` is the way
    /// out of the solids there.
    fn color(&self, p: V3, out: V3) -> Option<[f32; 3]>;
}

pub struct Scene<'a> {
    pub solids: &'a [Solid],
    /// Thin plates that no room is made of, such as the leaves of a tree.
    pub shells: &'a [Solid],
    pub faces: &'a [Face],
    pub rooms: &'a [Rooms],
    pub ground: Option<&'a Ground>,
    pub body: Option<&'a dyn Body>,
    /// How far from a surface voxels are stored. The game needs those around
    /// a surface to draw it from far away.
    pub band: f32,
    pub look: Look,
}

/// A cube of voxels as it is in a chunk file.
type Cube = Vec<u8>;

/// How much farther a face counts as that looks away.
const BEHIND: f32 = 1.5 * VOXEL;
/// Voxels up to this far from a surface get the color of its closest point.
const PAINT_EXACT: f32 = 2.0 * VOXEL;

/// The files below `Terrain/`, each with its path.
pub type ChunkFiles = Vec<(String, Vec<u8>)>;

#[derive(Default)]
struct Near {
    solids: Vec<u32>,
    shells: Vec<u32>,
    faces: Vec<u32>,
    body: bool,
}

/// The cubes that a scene needs, and those that are made.
pub struct Plan {
    near: Vec<([i32; 3], Near)>,
    columns: Columns,
    made: usize,
    cubes: Vec<([i32; 3], Cube)>,
}

impl Plan {
    /// The number of cubes that are made, and of all.
    pub fn progress(&self) -> (usize, usize) {
        (self.made, self.near.len())
    }

    /// Every chunk file and the index of them.
    pub fn files(self) -> ChunkFiles {
        chunk_files(self.cubes)
    }
}

/// The cubes to make between two reports of the progress.
const STEP: usize = 512;

impl Scene<'_> {
    /// Every chunk file and the index of them. `done` is called with the
    /// number of cubes made so far and of all of them.
    pub fn files(&self, done: impl Fn(usize, usize)) -> Result<ChunkFiles, BrError> {
        let mut plan = self.plan();
        loop {
            let (made, all) = plan.progress();
            done(made, all);
            if made == all {
                return Ok(plan.files());
            }
            self.step(&mut plan, STEP)?;
        }
    }

    pub fn plan(&self) -> Plan {
        Plan {
            near: self.near(),
            columns: Columns::new(self),
            made: 0,
            cubes: vec![],
        }
    }

    /// Makes the next `count` cubes.
    pub fn step(&self, plan: &mut Plan, count: usize) -> Result<(), BrError> {
        let to = (plan.made + count).min(plan.near.len());
        let cubes = plan.near[plan.made..to]
            .par_iter()
            .map_init(Work::default, |work, (at, near)| {
                let cube = self.cube(*at, near, &plan.columns, work)?;
                Ok(cube.map(|bytes| (*at, bytes)))
            })
            .filter_map(Result::transpose)
            .collect::<Result<Vec<_>, BrError>>()?;
        plan.cubes.extend(cubes);
        plan.made = to;
        Ok(())
    }

    /// The solids and faces that matter to each cube.
    fn near(&self) -> Vec<([i32; 3], Near)> {
        let mut out: HashMap<[i32; 3], Near> = HashMap::new();
        for (i, s) in self.solids.iter().enumerate() {
            for at in cubes_in(s.min, s.max, self.band) {
                out.entry(at).or_default().solids.push(i as u32);
            }
        }
        for (i, s) in self.shells.iter().enumerate() {
            for at in cubes_in(s.min, s.max, self.band) {
                out.entry(at).or_default().shells.push(i as u32);
            }
        }
        for at in self.body.map_or(vec![], |b| b.cubes(self.band)) {
            out.entry(at).or_default().body = true;
        }
        for (i, f) in self.faces.iter().enumerate() {
            let edge = |pick: fn(f32, f32) -> f32| {
                [0, 1, 2].map(|k| pick(pick(f.points[0][k], f.points[1][k]), f.points[2][k]))
            };
            for at in cubes_in(edge(f32::min), edge(f32::max), self.band) {
                if let Some(near) = out.get_mut(&at) {
                    near.faces.push(i as u32);
                }
            }
        }
        let mut out: Vec<_> = out.into_iter().collect();
        out.sort_unstable_by_key(|(at, _)| *at);
        out
    }

    /// One cube, or `None` when nothing in it differs from the ground.
    fn cube(
        &self,
        at: [i32; 3],
        near: &Near,
        columns: &Columns,
        work: &mut Work,
    ) -> Result<Option<Cube>, BrError> {
        let origin = at.map(|c| (c * CUBE - EDGE as i32) as f32 * VOXEL);
        let point = |x: usize, y: usize, z: usize| -> V3 {
            [
                origin[0] + x as f32 * VOXEL,
                origin[1] + y as f32 * VOXEL,
                origin[2] + z as f32 * VOXEL,
            ]
        };
        self.distances(near, origin, &mut work.solid);
        let body = self.body.filter(|_| near.body);
        if let Some(body) = body {
            body.distances(origin, WIDE, self.band, &mut work.solid);
        }
        self.carve(origin, columns, work);

        let mut chunk = TerrainChunk::new();
        let local = at.map(|c| c.rem_euclid(CHUNK) as u8);
        let pos = TerrainCubePos::new(local[0], local[1], local[2]);
        let voxels = chunk.add_cube(pos)?.voxels_mut()?;
        let mut stored: Vec<(usize, usize, usize, f32)> = vec![];
        for x in EDGE..WIDE - EDGE {
            for y in EDGE..WIDE - EDGE {
                for z in EDGE..WIDE - EDGE {
                    let i = index(x, y, z);
                    let (solid, ground) = (work.solid[i], work.ground[i]);
                    let keep = if work.carved[i] {
                        true
                    } else if solid < 0.0 && work.beside_carved(x, y, z) {
                        // the wall of a cellar, which the ground is behind
                        true
                    } else {
                        solid < ground && solid <= self.band
                    };
                    if !keep {
                        continue;
                    }
                    let value = if work.carved[i] {
                        solid.clamp(1.0, self.band.max(1.0))
                    } else {
                        solid
                    };
                    voxels.set_sample(
                        [x, y, z].map(|v| (v - EDGE) as u8),
                        Some(VoxelSample::from_distance(value.round() as i64)),
                    )?;
                    stored.push((x, y, z, value));
                }
            }
        }
        if voxels.is_empty() {
            return Ok(None);
        }
        if !near.faces.is_empty() || body.is_some() {
            work.paint.clear();
            work.paint.resize(WIDE * WIDE * WIDE, None);
            let mut exact: Vec<_> = stored.iter().copied().filter(|v| v.3 <= PAINT_EXACT).collect();
            let part = |v: &(usize, usize, usize, f32), side| [v.0 / side, v.1 / side, v.2 / side];
            exact.sort_unstable_by_key(|v| (part(v, PART), part(v, BLOCK)));
            let faces: Vec<&Face> = near.faces.iter().map(|&i| &self.faces[i as usize]).collect();
            let solids: Vec<&Solid> =
                near.solids.iter().map(|&i| &self.solids[i as usize]).collect();
            if let Some(body) = body {
                for &(x, y, z, _) in &exact {
                    let color = body.color(point(x, y, z), work.way_out(x, y, z));
                    work.paint[index(x, y, z)] = color.map(|c| work.palette.nearest(c));
                }
            }
            for whole in exact.chunk_by(|a, b| part(a, PART) == part(b, PART)) {
                let faces = close_faces(&faces, origin, part(&whole[0], PART), PART);
                for block in whole.chunk_by(|a, b| part(a, BLOCK) == part(b, BLOCK)) {
                    let close = close_faces(&faces, origin, part(&block[0], BLOCK), BLOCK);
                    for &(x, y, z, _) in block {
                        let color = nearest_color(&close, &solids, point(x, y, z), work.way_out(x, y, z));
                        let paint = color.map(|c| work.palette.nearest(c));
                        let slot = &mut work.paint[index(x, y, z)];
                        *slot = paint.or(*slot);
                    }
                }
            }
            // From far away the game takes the colors of only a few voxels,
            // so the ones that are far from a surface need a color too.
            if exact.is_empty() {
                let middle = point(WIDE / 2, WIDE / 2, WIDE / 2);
                let color = nearest_color(&faces, &solids, middle, [0.0; 3])
                    .or_else(|| body?.color(middle, [0.0; 3]));
                let paint = color.map(|c| work.palette.nearest(c));
                for &(x, y, z, _) in &stored {
                    work.paint[index(x, y, z)] = paint;
                }
            } else {
                work.spread_paint(&stored);
            }
            for &(x, y, z, _) in &stored {
                if let Some(paint) = work.paint[index(x, y, z)] {
                    voxels.set_extra([x, y, z].map(|v| (v - EDGE) as u8), self.look.extra(paint))?;
                }
            }
        }
        let mut bytes = chunk.to_bytes()?;
        bytes.drain(..CHUNK_HEADER);
        Ok(Some(bytes))
    }

    /// The distance to the closest solid of every voxel, or `f32::MAX` where
    /// it is past the band.
    fn distances(&self, near: &Near, origin: V3, out: &mut Vec<f32>) {
        out.clear();
        out.resize(WIDE * WIDE * WIDE, f32::MAX);
        let solids: Vec<&Solid> = near.solids.iter().map(|&i| &self.solids[i as usize]).collect();
        let shells: Vec<&Solid> = near.shells.iter().map(|&i| &self.shells[i as usize]).collect();
        self.region(&solids, &shells, origin, [0; 3], WIDE.next_power_of_two(), out);
    }

    /// `distances` for a part of the cube that is `side` voxels wide. Only the
    /// solids that can be the closest one somewhere in it go on to its eighths.
    fn region(
        &self,
        solids: &[&Solid],
        shells: &[&Solid],
        origin: V3,
        from: [usize; 3],
        side: usize,
        out: &mut [f32],
    ) {
        if from.iter().any(|&v| v >= WIDE) {
            return;
        }
        let half = (side - 1) as f32 / 2.0 * VOXEL;
        let radius = half * SQRT_3;
        let middle: V3 = [0, 1, 2].map(|k| origin[k] + from[k] as f32 * VOXEL + half);
        // inside, the solids after the closest one matter too
        let reach = |best: f32| best.max(0.0) + 2.0 * radius + 2.0 * VOXEL;
        let mut best = f32::MAX;
        let mut measure = |list: &[&'_ Solid]| -> Vec<f32> {
            let to = |s: &&Solid| {
                let d = s.distance_within(middle, reach(best));
                best = best.min(d);
                d
            };
            list.iter().map(to).collect()
        };
        let (to_solids, to_shells) = (measure(solids), measure(shells));
        if best > self.band + radius {
            return;
        }
        let within = |list: &[&'_ Solid], to: &[f32], reach: f32| -> Vec<usize> {
            (0..list.len()).filter(|&i| to[i] <= reach).collect()
        };
        let solids: Vec<&Solid> =
            within(solids, &to_solids, reach(best)).into_iter().map(|i| solids[i]).collect();
        let shells: Vec<&Solid> = within(shells, &to_shells, best + 2.0 * radius)
            .into_iter()
            .map(|i| shells[i])
            .collect();
        if side > BLOCK {
            let half = side / 2;
            for i in 0..8 {
                let next = [0, 1, 2].map(|k| from[k] + (i >> k & 1) * half);
                self.region(&solids, &shells, origin, next, half, out);
            }
            return;
        }
        // the closest one is often that of the voxel before too
        let least = |list: &[&Solid], last: &mut usize, p: V3| {
            let mut best = list.get(*last).map_or(f32::MAX, |s| s.distance(p));
            for (i, s) in list.iter().enumerate() {
                let d = s.distance_within(p, best);
                if d < best {
                    (best, *last) = (d, i);
                }
            }
            best
        };
        let (mut last_solid, mut last_shell) = (0, 0);
        let close: Vec<(f32, &Solid)> = solids.iter().map(|&s| (0.0, s)).collect();
        for x in from[0]..from[0] + BLOCK {
            for y in from[1]..from[1] + BLOCK {
                for z in from[2]..from[2] + BLOCK {
                    let p = [x, y, z];
                    let p = [0, 1, 2].map(|k| origin[k] + p[k] as f32 * VOXEL);
                    let d = least(&solids, &mut last_solid, p);
                    let d = if d < 0.0 { -depth(&close, p) } else { d };
                    out[index(x, y, z)] = d.min(least(&shells, &mut last_shell, p));
                }
            }
        }
    }

    /// The ground's distance at every voxel, and the voxels that are ground
    /// here but air in Torque: rooms below the ground, and what is under the
    /// terrain's holes. Torque's ground is a sheet with nothing below it, so
    /// only what a solid is under counts.
    fn carve(&self, origin: V3, columns: &Columns, work: &mut Work) {
        work.ground.clear();
        work.ground.resize(WIDE * WIDE * WIDE, f32::MAX);
        work.carved.clear();
        work.carved.resize(WIDE * WIDE * WIDE, false);
        let Some(ground) = self.ground else {
            return;
        };
        let mut spans = vec![];
        for x in 0..WIDE {
            for y in 0..WIDE {
                let (px, py) = (origin[0] + x as f32 * VOXEL, origin[1] + y as f32 * VOXEL);
                let top = ground.height(px, py);
                let slope = ground.slope(px, py, VOXEL);
                let across = 1.0 / (1.0 + slope[0] * slope[0] + slope[1] * slope[1]).sqrt();
                for z in 0..WIDE {
                    let pz = origin[2] + z as f32 * VOXEL;
                    work.ground[index(x, y, z)] = (pz - top) * across;
                }
                if origin[2] >= top {
                    continue;
                }
                columns.spans(self.solids, px, py, &mut spans);
                if spans.is_empty() {
                    continue;
                }
                let hole = ground.is_hole(px, py);
                let lowest = spans.iter().map(|s| s.1).fold(f32::MAX, f32::min);
                for z in 0..WIDE {
                    let i = index(x, y, z);
                    let pz = origin[2] + z as f32 * VOXEL;
                    if pz >= top || pz < lowest || work.solid[i] < 0.0 {
                        continue;
                    }
                    let roofed = || spans.iter().any(|s| s.0 >= pz && s.0 < top);
                    let inside = || self.rooms.iter().any(|r| r.contain([px, py, pz]));
                    work.carved[i] = hole || roofed() || inside();
                }
            }
        }
    }
}

/// The solids over each part of the map, to find what is above and below a
/// point.
struct Columns(HashMap<[i32; 2], Vec<u32>>);

impl Columns {
    const SIDE: f32 = 8.0 * VOXEL;

    fn new(scene: &Scene) -> Self {
        let mut out: HashMap<[i32; 2], Vec<u32>> = HashMap::new();
        if scene.ground.is_some() {
            for (i, s) in scene.solids.iter().enumerate() {
                let cell = |v: f32| (v / Self::SIDE).floor() as i32;
                for x in cell(s.min[0])..=cell(s.max[0]) {
                    for y in cell(s.min[1])..=cell(s.max[1]) {
                        out.entry([x, y]).or_default().push(i as u32);
                    }
                }
            }
        }
        Self(out)
    }

    fn spans(&self, solids: &[Solid], x: f32, y: f32, out: &mut Vec<(f32, f32)>) {
        out.clear();
        let cell = [x, y].map(|v| (v / Self::SIDE).floor() as i32);
        if let Some(here) = self.0.get(&cell) {
            out.extend(here.iter().filter_map(|&i| solids[i as usize].column(x, y)));
        }
    }
}

#[derive(Default)]
struct Work {
    solid: Vec<f32>,
    ground: Vec<f32>,
    carved: Vec<bool>,
    paint: Vec<Option<u8>>,
    palette: Palette,
}

impl Work {
    /// Gives each stored voxel without a paint that of the closest one with.
    fn spread_paint(&mut self, stored: &[(usize, usize, usize, f32)]) {
        let mut bare = vec![false; self.paint.len()];
        let mut queue = VecDeque::new();
        for &(x, y, z, _) in stored {
            let i = index(x, y, z);
            match self.paint[i] {
                Some(_) => queue.push_back(i),
                None => bare[i] = true,
            }
        }
        while let Some(i) = queue.pop_front() {
            for step in [WIDE * WIDE, WIDE, 1] {
                // the margin around the cube is never bare
                for next in [i - step, i + step] {
                    if std::mem::take(&mut bare[next]) {
                        self.paint[next] = self.paint[i];
                        queue.push_back(next);
                    }
                }
            }
        }
        // parts that no painted voxel touches
        let any = stored.iter().find_map(|&(x, y, z, _)| self.paint[index(x, y, z)]);
        for &(x, y, z, _) in stored {
            let paint = &mut self.paint[index(x, y, z)];
            *paint = paint.or(any);
        }
    }

    /// Which way the distance grows, so away from the closest solid.
    fn way_out(&self, x: usize, y: usize, z: usize) -> V3 {
        let i = index(x, y, z);
        [WIDE * WIDE, WIDE, 1].map(|step| {
            let (before, after) = (self.solid[i - step], self.solid[i + step]);
            if before == f32::MAX || after == f32::MAX { 0.0 } else { after - before }
        })
    }

    fn beside_carved(&self, x: usize, y: usize, z: usize) -> bool {
        (x - 1..=x + 1).any(|x| {
            (y - 1..=y + 1).any(|y| (z - 1..=z + 1).any(|z| self.carved[index(x, y, z)]))
        })
    }
}

/// The faces that can be the closest one to a voxel of a part of a cube, the
/// one numbered `at` of those that are `side` voxels wide.
fn close_faces<'a>(faces: &[&'a Face], origin: V3, at: [usize; 3], side: usize) -> Vec<&'a Face> {
    let half = (side - 1) as f32 / 2.0 * VOXEL;
    let middle = [0, 1, 2].map(|k| origin[k] + (at[k] * side) as f32 * VOXEL + half);
    let to: Vec<f32> = faces.iter().map(|f| f.closest(middle).0).collect();
    let best = to.iter().copied().fold(f32::MAX, f32::min);
    let reach = best + 2.0 * half * SQRT_3 + BEHIND;
    faces.iter().zip(to).filter(|(_, d)| *d <= reach).map(|(f, _)| *f).collect()
}

/// The color of the closest face. `out` is the way out of the solids: a face
/// that looks another way is around a corner or on the far side of a thin
/// part, and counts as farther. The game
/// mixes the colors of the voxels on both sides of a surface, so one that is
/// hidden in a solid only counts when there is no other.
fn nearest_color(faces: &[&Face], solids: &[&Solid], p: V3, out: V3) -> Option<[f32; 3]> {
    let way = normalize(out);
    let mut seen: Option<(f32, &Face, V3)> = None;
    let mut hidden: Option<(f32, &Face, V3)> = None;
    for face in faces {
        let (d, on) = face.closest(p);
        let away = way.map_or(0.0, |way| (1.0 - dot(face.normal, way)) / 2.0);
        let far = d + away * BEHIND;
        if seen.is_some_and(|s| s.0 <= far) {
            continue;
        }
        let front = add(on, face.normal);
        if !solids.iter().any(|s| s.hides(front)) {
            seen = Some((far, face, on));
        } else if hidden.is_none_or(|h| far < h.0) {
            hidden = Some((far, face, on));
        }
    }
    let (_, face, on) = seen.or(hidden)?;
    Some(face.color(on))
}

/// The square root of 3, rounded up.
const SQRT_3: f32 = 1.7321;

fn index(x: usize, y: usize, z: usize) -> usize {
    (x * WIDE + y) * WIDE + z
}

/// The cubes within `reach` of a box, inside the game's limits.
fn cubes_in(min: V3, max: V3, reach: f32) -> impl Iterator<Item = [i32; 3]> {
    const LAST: i32 = CHUNK_LIMIT * CHUNK - 1;
    let cube = |v: f32| (v / VOXEL / CUBE as f32).floor() as i32;
    let from = min.map(|v| cube(v - reach).max(-LAST - 1));
    let to = max.map(|v| cube(v + reach).min(LAST));
    (from[0]..=to[0]).flat_map(move |x| {
        (from[1]..=to[1]).flat_map(move |y| (from[2]..=to[2]).map(move |z| [x, y, z]))
    })
}

fn chunk_files(cubes: Vec<([i32; 3], Cube)>) -> ChunkFiles {
    let mut chunks: BTreeMap<[i32; 3], Vec<(u16, Cube)>> = BTreeMap::new();
    for (at, bytes) in cubes {
        let local = at.map(|c| c.rem_euclid(CHUNK) as u8);
        let order = TerrainCubePos::new(local[0], local[1], local[2]).morton();
        let chunk = at.map(|c| c.div_euclid(CHUNK));
        chunks.entry(chunk).or_default().push((order, bytes));
    }
    let mut index = TerrainChunkIndex {
        version: TerrainChunkIndex::VERSION,
        chunks: vec![],
    };
    let mut out = vec![];
    for (at, mut cubes) in chunks {
        cubes.sort_unstable_by_key(|c| c.0);
        let coord = TerrainChunkCoord::new(at[0], at[1], at[2]);
        let size: usize = cubes.iter().map(|c| c.1.len()).sum();
        let mut file = Vec::with_capacity(CHUNK_HEADER + size);
        file.extend(b"BRTC");
        file.extend(TerrainChunk::VERSION.to_le_bytes());
        file.extend((cubes.len() as u32).to_le_bytes());
        for (_, bytes) in cubes {
            file.extend(bytes);
        }
        index.chunks.push(coord);
        out.push((format!("Chunks/{}", coord.file_name()), file));
    }
    out.push(("ChunkIndex.bin".into(), index.to_bytes()));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blmap::interior::tests::block;

    fn read(files: &ChunkFiles, v: [i32; 3]) -> Option<i64> {
        let v = brdb::VoxelCoord::new(v[0], v[1], v[2]);
        let name = format!("Chunks/{}", v.chunk().file_name());
        let (_, bytes) = files.iter().find(|(n, _)| *n == name)?;
        let chunk = TerrainChunk::from_bytes(bytes).unwrap();
        let sample = chunk.cube(v.cube())?.voxels().unwrap().sample(v.local())?;
        Some(sample.distance())
    }

    fn scene<'a>(solids: &'a [Solid], ground: Option<&'a Ground>) -> Scene<'a> {
        Scene {
            solids,
            shells: &[],
            faces: &[],
            rooms: &[],
            ground,
            body: None,
            band: 128.0,
            look: Look::Smooth,
        }
    }

    #[test]
    fn a_block_is_stored_as_distances() {
        // over the corner of eight chunks
        let solids = [block([-320.0; 3], [320.0; 3], 1.1)];
        let files = scene(&solids, None).files(|_, _| {}).unwrap();
        assert_eq!(files.iter().filter(|(n, _)| n.starts_with("Chunks/")).count(), 8);
        assert_eq!(read(&files, [0, 0, 10]), Some(0));
        assert_eq!(read(&files, [0, 0, 9]), Some(-32));
        assert_eq!(read(&files, [0, 0, 12]), Some(64));
        assert_eq!(read(&files, [-12, 3, 0]), Some(63));
        assert_eq!(read(&files, [0, 0, 0]), Some(-320));
        assert_eq!(read(&files, [0, 0, 20]), None);
    }

    #[test]
    fn solids_that_touch_have_no_gap() {
        let solids = [
            block([0.0; 3], [320.0; 3], 1.1),
            block([320.0, 0.0, 0.0], [640.0, 320.0, 320.0], 1.1),
        ];
        let files = scene(&solids, None).files(|_, _| {}).unwrap();
        assert_eq!(read(&files, [10, 5, 8]), Some(-64));
    }

    #[test]
    fn a_cellar_is_cut_out_of_the_ground() {
        let ground = Ground::flat(1000.0, [0.5; 3]);
        // a floor and a ceiling with a room between them, below the ground
        let solids = [
            block([-320.0, -320.0, 0.0], [320.0, 320.0, 96.0], 1.1),
            block([-320.0, -320.0, 480.0], [320.0, 320.0, 576.0], 1.1),
        ];
        let files = scene(&solids, Some(&ground)).files(|_, _| {}).unwrap();
        assert!(read(&files, [0, 0, 9]).unwrap() > 0, "the room");
        assert!(read(&files, [0, 0, 2]).unwrap() < 0, "its floor");
        assert_eq!(read(&files, [0, 0, 25]), None, "the ground above it");
        assert_eq!(read(&files, [0, 0, -4]), None, "the ground below it");
        assert_eq!(read(&files, [14, 0, 9]), None, "the ground beside it");
    }

    #[test]
    fn each_side_of_a_thin_part_keeps_its_color() {
        let points = [[0.0; 3], [640.0, 0.0, 0.0], [0.0, 0.0, 640.0]];
        let (red, blue) = ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        let face = |y: f32, color| {
            let points = points.map(|p: V3| [p[0], y, p[2]]);
            let texture = std::sync::Arc::new(crate::blmap::textures::Texture::solid(color));
            Face::new(points, [[0.0; 2]; 3], [0.0, y.signum(), 0.0], &texture).unwrap()
        };
        let (left, right) = (face(-4.0, red), face(4.0, blue));
        // both are closer to the right side
        let at = |out: f32| nearest_color(&[&left, &right], &[], [100.0, 2.0, 100.0], [0.0, out, 0.0]);
        assert_eq!((at(-1.0), at(1.0)), (Some(red), Some(blue)));
    }

    #[test]
    fn a_hidden_face_gives_no_color() {
        let (red, blue) = ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        let face = |x: f32, color| {
            let points = [[x, 0.0, 0.0], [x, 200.0, 0.0], [x, 0.0, 200.0]];
            Face::new(points, [[0.0; 2]; 3], [-1.0, 0.0, 0.0], &std::sync::Arc::new(crate::blmap::Texture::solid(color)))
                .unwrap()
        };
        // a frame that stands 32 out from a wall
        let (frame, wall) = (face(0.0, red), face(32.0, blue));
        let solids = [
            block([0.0; 3], [40.0, 200.0, 200.0], 1.1),
            block([32.0, -500.0, -500.0], [200.0, 500.0, 500.0], 1.1),
        ];
        let solids: Vec<&Solid> = solids.iter().collect();
        let at = |solids, x: f32| {
            nearest_color(&[&frame, &wall], solids, [x, 50.0, 50.0], [1.0, 0.0, 0.0])
        };
        assert_eq!(at(&[], 24.0), Some(blue));
        assert_eq!(at(&solids, 24.0), Some(red), "the wall is behind the frame");
        assert_eq!(at(&solids, -24.0), Some(red));
    }
}
