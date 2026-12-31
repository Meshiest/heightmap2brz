//! Turns a glTF 2.0 model into a Brickadia world: the model becomes
//! terrain, and stands on flat ground with a spawn point in front of it.

pub mod read;
pub mod shape;
pub mod tree;

use std::{collections::BTreeMap, fmt};

use brdb::{
    BrError, Brick, BrickSize, BrickType, Collision, Color, Position,
    assets::{
        LiteralComponent,
        bricks::{B_SPAWN_POINT, PB_DEFAULT_MICRO_BRICK},
    },
    pending::BrPendingFs,
};
use image::RgbImage;

use crate::blmap::{
    MapError, jpeg,
    math::{V3, add, length, mul, normalize, sub},
    preview::{Camera, Field},
    terrain::{Ground, Scripts, void_scripts},
    voxel::{CHUNK, CHUNK_LIMIT, CUBE, ChunkFiles, Look, Plan, Scene, VOXEL},
    voxel_world,
};
use crate::terrain::world::Site;
pub use read::{Input, Model, read};
use shape::Shape;
pub use shape::{Counts, Fill, Material, Triangle, Wrap};

/// The units along a stud.
pub const STUD: f32 = 10.0;
/// The longest side that a model can have, in units: 2,000 voxels.
const LONGEST: f32 = 2000.0 * VOXEL;
/// The most cubes of 32 by 32 by 32 voxels. Each takes up to about 20 KB.
const MAX_CUBES: usize = 60_000;
/// The name that a world is written under.
pub const MADE_BY: &str = "gltf2terrain";

#[derive(Debug)]
pub enum Failure {
    Read(String),
    NotGltf(String),
    /// What was left out of a model with nothing else in it.
    Empty(String),
    TooBig(String),
    World(MapError),
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::Read(why) => write!(f, "the model can not be read: {why}"),
            Self::NotGltf(why) => write!(f, "this is not a glTF 2.0 model: {why}"),
            Self::Empty(why) if why.is_empty() => write!(f, "the model has no triangles"),
            Self::Empty(why) => write!(f, "nothing in the model can be used: {why}"),
            Self::TooBig(why) => write!(f, "the model is too large: {why}"),
            Self::World(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Failure {}

impl From<MapError> for Failure {
    fn from(e: MapError) -> Self {
        Self::World(e)
    }
}

impl From<BrError> for Failure {
    fn from(e: BrError) -> Self {
        Self::World(e.into())
    }
}

/// How large a model gets.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Size {
    /// Its longest side has this many studs.
    Longest(f32),
    /// It is this many studs high.
    Height(f32),
    /// Each of its meters has this many studs.
    Scale(f32),
}

#[derive(Debug, Clone)]
pub struct Options {
    pub size: Size,
    pub fill: Fill,
    /// The least thickness of anything, in voxels. Without one the model's
    /// size decides, see [`thickness_for`].
    pub thickness: Option<f32>,
    /// How far from a surface voxels are stored, in voxels.
    pub band: f32,
    pub look: Look,
    /// Whether the model is moved to the middle of the world and to height 0.
    /// Otherwise it stays where its file has it.
    pub center: bool,
    /// The linear color of flat ground at height 0.
    pub ground: Option<[f32; 3]>,
    pub spawn: bool,
}

/// A dull green, linear.
pub const GRASS: [f32; 3] = [0.08, 0.16, 0.05];

impl Default for Options {
    fn default() -> Self {
        Self {
            // 125 voxels. At its real size a person would be 2 voxels high
            size: Size::Longest(400.0),
            fill: Fill::Auto,
            thickness: None,
            band: 16.0,
            look: Look::Smooth,
            center: true,
            ground: Some(GRASS),
            spawn: true,
        }
    }
}

/// The thickness in voxels for a model whose longest side has this many studs.
///
/// From far away the game draws terrain with larger voxels, and a sheet that
/// is thinner than those gets holes. A larger model is seen from farther away.
pub fn thickness_for(studs: f32) -> f32 {
    /// Studs and voxels of the largest model with the thinnest sheets, and of
    /// the smallest with the thickest.
    const THIN: (f32, f32) = (400.0, 1.1);
    const THICK: (f32, f32) = (1600.0, 3.0);
    let part = ((studs - THIN.0) / (THICK.0 - THIN.0)).clamp(0.0, 1.0);
    THIN.1 + part * (THICK.1 - THIN.1)
}

/// glTF's axes (right-handed, y up, the front to z) to Brickadia's
/// (left-handed, z up). The front of the model faces -x, so a player who
/// spawns there and looks along x sees it.
fn turn([x, y, z]: V3) -> V3 {
    [-z, x, y]
}

/// A model in the world.
pub struct Placed {
    pub name: String,
    pub shape: Shape,
    /// The lowest and highest corner.
    pub min: V3,
    pub max: V3,
    ground: Option<Ground>,
    bricks: Vec<Brick>,
    band: f32,
    look: Look,
    /// What was left out, each with how often.
    pub skipped: BTreeMap<String, usize>,
}

impl Placed {
    pub fn new(model: Model, options: &Options) -> Result<Self, Failure> {
        let Model {
            name,
            mut triangles,
            materials,
            skipped,
        } = model;
        let points = || triangles.iter().flat_map(|t| t.points);
        let mut min = points().fold([f32::MAX; 3], |m, p| {
            [0, 1, 2].map(|k| m[k].min(turn(p)[k]))
        });
        let mut max = points().fold([f32::MIN; 3], |m, p| {
            [0, 1, 2].map(|k| m[k].max(turn(p)[k]))
        });
        let size = sub(max, min);
        let longest = size.into_iter().fold(0.0, f32::max);
        let units = match options.size {
            Size::Longest(studs) => studs * STUD / longest,
            Size::Height(studs) => studs * STUD / size[2],
            Size::Scale(studs) => studs * STUD,
        };
        // the product can be rounded up
        let is_right = longest * units <= LONGEST * (1.0 + 1e-5);
        // also when it is not a number
        if !is_right {
            return Err(Failure::TooBig(format!(
                "its longest side would be {:.0} studs, and {:.0} is the most",
                longest * units / STUD,
                LONGEST / STUD,
            )));
        }
        let middle = mul(add(min, max), 0.5);
        let from = if options.center {
            [middle[0], middle[1], min[2]]
        } else {
            [0.0; 3]
        };
        let place = |p: V3| mul(sub(p, from), units);
        (min, max) = (place(min), place(max));
        let edge = ((CHUNK_LIMIT - 1) * CHUNK * CUBE) as f32 * VOXEL;
        if min.iter().chain(&max).any(|v| v.abs() > edge) {
            return Err(Failure::TooBig(
                "it is outside of the world: move it to the middle".into(),
            ));
        }
        for t in &mut triangles {
            t.points = t.points.map(|p| place(turn(p)));
            // the other handedness turns the corners the other way round
            t.flip();
        }
        let thickness = options
            .thickness
            .unwrap_or_else(|| thickness_for(longest * units / STUD));
        let shape = Shape::new(triangles, materials, options.fill, thickness * VOXEL);
        if shape.bounds().is_none() {
            return Err(Failure::Empty(
                "all of it is see-through or has no area".into(),
            ));
        }
        let ground = options.ground.map(|color| Ground::flat(0.0, color));
        let mut placed = Self {
            name,
            shape,
            min,
            max,
            ground,
            bricks: vec![],
            band: options.band * VOXEL,
            look: options.look,
            skipped,
        };
        if options.spawn {
            placed.bricks = placed.spawn();
        }
        Ok(placed)
    }

    /// A spawn point in front of the model, far enough away to see it, and
    /// something to stand on when there is no ground.
    fn spawn(&self) -> Vec<Brick> {
        /// Half the size of the spawn point and of the floor below it.
        const SPAWN_HALF: i32 = 2;
        const FLOOR: [u16; 3] = [80, 80, 6];
        let away =
            (0.7 * (self.max[1] - self.min[1]).max(self.max[2] - self.min[2])).clamp(200.0, 4000.0);
        let x = (self.min[0] - away).round() as i32;
        let y = ((self.min[1] + self.max[1]) / 2.0).round() as i32;
        let top = if self.ground.is_some() {
            0
        } else {
            self.min[2].round() as i32
        };
        let mut spawn = Brick {
            asset: B_SPAWN_POINT,
            position: Position::new(x, y, top + SPAWN_HALF),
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
        let mut out = vec![spawn];
        if self.ground.is_none() {
            out.push(Brick {
                asset: BrickType::Procedural {
                    asset: PB_DEFAULT_MICRO_BRICK,
                    size: BrickSize::new(FLOOR[0], FLOOR[1], FLOOR[2]),
                },
                position: Position::new(x, y, top - i32::from(FLOOR[2])),
                color: Color {
                    r: 120,
                    g: 120,
                    b: 120,
                },
                ..Default::default()
            });
        }
        out
    }

    pub fn summary(&self) -> String {
        let size = sub(self.max, self.min);
        let Counts {
            solid,
            sheet,
            buried,
        } = self.shape.counts;
        let [d, w, h] = size.map(|v| (v / STUD).round());
        let [vd, vw, vh] = size.map(|v| (v / VOXEL).ceil());
        format!(
            "{}: {w} x {d} studs and {h} high ({vw} x {vd} x {vh} voxels), {solid} triangles of \
             solid parts ({buried} of them inside of others) and {sheet} of thin ones",
            self.name,
        )
    }

    fn scene(&self) -> Scene<'_> {
        Scene {
            solids: &[],
            shells: &[],
            faces: &[],
            rooms: &[],
            ground: self.ground.as_ref(),
            body: Some(&self.shape),
            band: self.band,
            look: self.look,
        }
    }

    fn plan(&self) -> Result<Plan, Failure> {
        let plan = self.scene().plan();
        let (_, cubes) = plan.progress();
        if cubes > MAX_CUBES {
            return Err(Failure::TooBig(format!(
                "it needs {cubes} cubes of voxels, and {MAX_CUBES} is the most: make it smaller"
            )));
        }
        Ok(plan)
    }

    pub fn chunks(&self, done: impl Fn(usize, usize)) -> Result<ChunkFiles, Failure> {
        let mut plan = self.plan()?;
        loop {
            let (made, all) = plan.progress();
            done(made, all);
            if made == all {
                return Ok(plan.files());
            }
            self.scene().step(&mut plan, 256)?;
        }
    }

    pub fn field(&self, chunks: &ChunkFiles) -> Result<Field<'_>, Failure> {
        Ok(Field::new(chunks, self.ground.as_ref(), None)?)
    }

    /// A camera that sees the front of the model, its right side, and its top.
    pub fn overview(&self) -> Camera {
        Camera::over((self.min, self.max))
    }

    fn scripts(&self) -> Scripts {
        self.ground
            .as_ref()
            .map_or_else(void_scripts, Ground::scripts)
    }

    /// The whole world, ready to write.
    pub fn world(
        self,
        chunks: ChunkFiles,
        picture: Option<Vec<u8>>,
    ) -> Result<BrPendingFs, Failure> {
        let site = Site {
            description: format!("{}, converted from a glTF model", self.name),
            scripts: self.scripts(),
            name: self.name,
            picture,
            water: None,
            bricks: self.bricks,
        };
        Ok(voxel_world(site, chunks)?)
    }

    /// Looks at the model from many sides, once in the voxels and once in its
    /// own triangles, along the same `count` rays.
    pub fn compare(&self, field: &Field, count: usize) -> Comparison {
        let middle = mul(add(self.min, self.max), 0.5);
        let radius = length(sub(self.max, self.min)) / 2.0 + 4.0 * VOXEL;
        let mut out = Comparison::default();
        // a sequence that covers all four numbers of a ray evenly
        let mut at = [0.5f64; 5];
        for _ in 0..count {
            for (k, v) in at.iter_mut().enumerate() {
                *v = (*v + 0.854_f64.powi(k as i32 + 1)).fract();
            }
            let [a, b, x, y, z] = at.map(|v| v as f32);
            let (turn, up) = (a * std::f32::consts::TAU, 2.0 * b - 1.0);
            let flat = (1.0 - up * up).max(0.0).sqrt();
            let side = [flat * turn.cos(), flat * turn.sin(), up];
            let to = [x, y, z];
            let to = [0, 1, 2].map(|k| self.min[k] + (self.max[k] - self.min[k]) * to[k]);
            let start = add(middle, mul(side, radius));
            let Some(along) = normalize(sub(to, start)) else {
                continue;
            };
            // the ground hides what is below it
            let ground = if self.ground.is_some() && along[2] < 0.0 {
                -start[2] / along[2]
            } else {
                f32::MAX
            };
            if start[2] <= 0.0 && self.ground.is_some() {
                continue;
            }
            let far = (2.5 * radius).min(ground);
            let own = self.shape.hit(start, along, far);
            let voxels = field.hit(start, along).filter(|(_, t)| *t < far - VOXEL);
            match (own.filter(|t| *t < far - VOXEL), voxels) {
                (Some(_), Some((p, _))) => out.off.push(self.shape.away(p, f32::MAX)),
                (Some(t), None) => {
                    let near = (-16..=16).map(|i| add(start, mul(along, t + i as f32 * 4.0)));
                    let past = near.map(|p| field.distance(p)).fold(f32::MAX, f32::min);
                    out.missed.push(past.max(0.0));
                }
                (None, Some((p, _))) => out.extra.push(self.shape.away(p, f32::MAX)),
                (None, None) => {}
            }
        }
        out.off.sort_unstable_by(f32::total_cmp);
        out.missed.sort_unstable_by(f32::total_cmp);
        out.extra.sort_unstable_by(f32::total_cmp);
        out
    }
}

/// How the voxels differ from the model, in units.
#[derive(Debug, Default)]
pub struct Comparison {
    /// For each ray that meets both: how far the voxels' surface is there
    /// from the closest one of the model, from the least to the most.
    pub off: Vec<f32>,
    /// For each ray that meets only the model: how far it is from the voxels
    /// where it goes by. At an edge it is only a little, in a hole more.
    pub missed: Vec<f32>,
    /// The same as `off` for the rays that meet only the voxels.
    pub extra: Vec<f32>,
}

impl fmt::Display for Comparison {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let at = |list: &[f32], share: usize| {
            list.get((list.len() * share / 100).min(list.len().max(1) - 1))
                .copied()
                .unwrap_or(0.0)
        };
        let off = &self.off;
        write!(
            f,
            "of {} rays that meet both, half are within {:.1} units of the model, 95% within \
             {:.1}, 99% within {:.1}, and all within {:.1} (a voxel is 32). {} rays meet only the \
             model ({:.1} from the voxels at most), and {} only the voxels ({:.1} from it at most)",
            off.len(),
            at(off, 50),
            at(off, 95),
            at(off, 99),
            at(off, 100),
            self.missed.len(),
            at(&self.missed, 100),
            self.extra.len(),
            at(&self.extra, 100),
        )
    }
}

/// A conversion that is done in small steps, for where nothing else can happen
/// while it works.
pub struct Conversion {
    placed: Placed,
    plan: Plan,
}

/// A finished conversion.
pub struct Converted {
    pub world: BrPendingFs,
    pub picture: RgbImage,
}

impl Conversion {
    pub fn new(placed: Placed) -> Result<Self, Failure> {
        let plan = placed.plan()?;
        Ok(Self { placed, plan })
    }

    /// The parts that are done, and how many there are.
    pub fn progress(&self) -> (usize, usize) {
        self.plan.progress()
    }

    /// Does up to `count` parts. Says whether there are any left.
    pub fn step(&mut self, count: usize) -> Result<bool, Failure> {
        self.placed.scene().step(&mut self.plan, count)?;
        let (done, all) = self.progress();
        Ok(done < all)
    }

    pub fn finish(self) -> Result<Converted, Failure> {
        let chunks = self.plan.files();
        let picture = self
            .placed
            .field(&chunks)?
            .draw(self.placed.overview(), 1280, 720);
        let small = jpeg(&picture).map_err(|e| MapError::Write(e.to_string()))?;
        Ok(Converted {
            world: self.placed.world(chunks, Some(small))?,
            picture,
        })
    }
}

#[cfg(test)]
pub mod tests;
