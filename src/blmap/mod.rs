//! Turns a Blockland map into a Brickadia world: the terrain becomes terrain
//! scripts, the interiors terrain, and the lights and spawn
//! points bricks.

pub mod bricks;
pub mod files;
pub mod gloom;
pub mod interior;
pub mod math;
pub mod mission;
pub mod preview;
pub mod scatter;
pub mod shapes;
pub mod terrain;
pub mod textures;
pub mod voxel;

pub use crate::terrain::{palette, world::{file_name, jpeg}};

use std::{
    collections::BTreeMap,
    fmt,
    path::{Path, PathBuf},
    sync::Arc,
};

use brdb::{BrError, Brick, pending::BrPendingFs};
use image::RgbImage;
use rayon::prelude::*;
use torque_maps::{dif, legacy, ter};

use files::{Files, expand, folder_of};
use interior::{Face, Rooms, Solid};
use crate::{terrain::world::Site, util::srgb_to_linear_f32};
use math::{Placement, V3, swap_axes};
use mission::Object;
use preview::{Camera, Field};
use terrain::{Ground, Scripts};
use textures::{Texture, Textures};
use voxel::{ChunkFiles, Look, Plan, Scene};

/// Brickadia units in a Torque unit at scale 1. A Blockland stud is half a
/// Torque unit, and a Brickadia stud 10 units.
pub const UNITS: f32 = 20.0;

/// A level slab at least this wide is a part of the ground.
const PLATE: f32 = 40_000.0;
/// How far below a floor's top a spawn point can be.
const PLATE_ROOM: f32 = 100.0;

/// The shorter side of a water that is a sea and not a pond, in Torque units.
const SEA: f32 = 512.0;

/// The colors a terrain material or an interior texture gets when its file
/// is missing.
const MISSING: [f32; 3] = [0.25; 3];

#[derive(Debug)]
pub enum MapError {
    NotAnAddOn(String),
    NoMission(String),
    /// The add-on, and its missions.
    ManyMissions(String, String),
    Empty,
    World(BrError),
    Write(String),
}

impl fmt::Display for MapError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::NotAnAddOn(path) => {
                write!(f, "{path} is not a map add-on: give a Map_*.zip or its folder")
            }
            Self::NoMission(path) => write!(f, "{path} has no mission (.mis)"),
            Self::ManyMissions(path, all) => {
                write!(f, "choose one of the missions in {path} with --mission: {all}")
            }
            Self::Empty => write!(f, "the mission has no terrain and no interiors"),
            Self::World(e) => write!(f, "the world can not be written: {e}"),
            Self::Write(e) => write!(f, "the world can not be written: {e}"),
        }
    }
}

impl std::error::Error for MapError {}

impl From<BrError> for MapError {
    fn from(e: BrError) -> Self {
        Self::World(e)
    }
}

/// The height of the sea.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Sea {
    /// The map's own.
    Map,
    /// In Torque units.
    At(f32),
    None,
}

#[derive(Debug, Clone)]
pub struct Options {
    /// The size of the world next to Blockland's.
    pub scale: f32,
    /// The least thickness of a wall or floor, in voxels.
    pub thickness: f32,
    /// How far from a surface voxels are stored, in voxels.
    pub band: f32,
    pub look: Look,
    /// The most colors for each material of the ground.
    pub swatches: usize,
    pub lights: bool,
    /// Whether dark rooms get lights that the map doesn't have.
    pub room_lights: bool,
    pub spawns: bool,
    pub interiors: bool,
    pub shapes: bool,
    /// Whether the shapes that a map scatters are there too, such as forests.
    pub scatter: bool,
    pub water: Sea,
    /// Whether the terrain goes on past its edge, as it does in Blockland.
    pub repeat: bool,
    /// A multiplier of the lights' brightness.
    pub brightness: f32,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            scale: 1.0,
            thickness: 1.1,
            band: 16.0,
            look: Look::default(),
            swatches: 4,
            lights: true,
            room_lights: true,
            spawns: true,
            interiors: true,
            shapes: true,
            scatter: true,
            water: Sea::Map,
            repeat: true,
            brightness: 1.0,
        }
    }
}

/// What a map is made of, in Brickadia units.
pub struct Map {
    pub name: String,
    pub ground: Option<Ground>,
    pub solids: Vec<Solid>,
    /// The plates of the shapes.
    pub shells: Vec<Solid>,
    /// The drawn faces of the interiors and then those of the shapes.
    pub faces: Vec<Face>,
    pub interior_faces: usize,
    pub rooms: Vec<Rooms>,
    pub bricks: Vec<Brick>,
    pub spawns: Vec<V3>,
    /// How many lights were added for dark rooms.
    pub room_lights: usize,
    /// The height of the sea.
    pub water: Option<f32>,
    pub interiors: usize,
    pub shapes: usize,
    /// What could not be brought over, each with how often.
    pub skipped: BTreeMap<String, usize>,
    units: f32,
}

/// Writes a world to a new file.
#[cfg(not(target_arch = "wasm32"))]
pub fn write(out: &Path, world: BrPendingFs) -> Result<(), MapError> {
    write_as(MADE_BY, out, world)
}

/// `write` for the tool with this name.
#[cfg(not(target_arch = "wasm32"))]
pub fn write_as(tool: &str, out: &Path, world: BrPendingFs) -> Result<(), MapError> {
    crate::terrain::world::write(out, tool, world).map_err(MapError::Write)
}

/// The bytes of a world's file, for where there are no files.
#[cfg(target_arch = "wasm32")]
pub fn to_bytes(world: BrPendingFs) -> Result<Vec<u8>, MapError> {
    to_bytes_as(MADE_BY, world)
}

/// `to_bytes` for the tool with this name.
#[cfg(target_arch = "wasm32")]
pub fn to_bytes_as(tool: &str, world: BrPendingFs) -> Result<Vec<u8>, MapError> {
    crate::terrain::world::to_bytes(tool, world).map_err(MapError::Write)
}

/// A conversion that is done in small steps, for where nothing else can happen
/// while it works.
pub struct Conversion {
    map: Map,
    options: Options,
    plan: Plan,
}

/// A finished conversion.
pub struct Converted {
    pub world: BrPendingFs,
    pub picture: RgbImage,
    pub skipped: BTreeMap<String, usize>,
}

impl Conversion {
    pub fn new(map: Map, options: Options) -> Self {
        let plan = map.scene(&options).plan();
        Self { map, options, plan }
    }

    /// The parts that are done, and how many there are.
    pub fn progress(&self) -> (usize, usize) {
        self.plan.progress()
    }

    /// Does up to `count` parts. Says whether there are any left.
    pub fn step(&mut self, count: usize) -> Result<bool, MapError> {
        self.map.scene(&self.options).step(&mut self.plan, count)?;
        let (done, all) = self.progress();
        Ok(done < all)
    }

    pub fn finish(self) -> Result<Converted, MapError> {
        let chunks = self.plan.files();
        let field = Field::new(&chunks, self.map.ground.as_ref(), self.map.water)?;
        let picture = field.draw(self.map.overview(), 1280, 720);
        let small = jpeg(&picture).map_err(|e| MapError::Write(e.to_string()))?;
        let skipped = self.map.skipped.clone();
        let world = self.map.world(chunks, Some(small))?;
        Ok(Converted { world, picture, skipped })
    }
}

const MADE_BY: &str = "blmap2terrain";

/// Where a map's add-on is.
#[derive(Clone)]
pub enum Input {
    /// A zip or a folder. The add-ons beside it are used too.
    Path(PathBuf),
    /// The names and bytes of zips: the map's own, and any that it uses.
    Zips(Vec<(String, Arc<[u8]>)>),
}

impl Input {
    /// The files, and the name of the add-on with the map in it.
    fn open(&self, games: &[PathBuf]) -> Result<(Files, String), MapError> {
        let not = |name: String| MapError::NotAnAddOn(name);
        match self {
            Self::Path(path) => {
                let shown = path.display().to_string();
                let stem = if path.is_dir() { path.file_name() } else { path.file_stem() };
                let stem = stem.and_then(|s| s.to_str()).filter(|_| path.exists());
                let stem = stem.ok_or_else(|| not(shown))?.to_owned();
                let parent = match path.parent() {
                    Some(p) if p != Path::new("") => p,
                    _ => Path::new("."),
                };
                let mut files = Files::new(Some(parent.into()), games.to_vec());
                // the map's files name the add-on without what a browser added
                let own = zip_stem(&format!("{stem}.zip")).to_owned();
                if path.is_dir() || own == stem {
                    return Ok((files, stem));
                }
                let bytes = std::fs::read(path).map_err(|_| not(path.display().to_string()))?;
                if !files.add_zip(&own, bytes.into()) {
                    return Err(not(path.display().to_string()));
                }
                Ok((files, own))
            }
            Self::Zips(zips) => {
                let mut files = Files::new(None, games.to_vec());
                let mut map = None;
                for (name, bytes) in zips {
                    let stem = zip_stem(name);
                    if !files.add_zip(stem, Arc::clone(bytes)) {
                        return Err(not(name.clone()));
                    }
                    if map.is_none() && !files.list(stem, ".mis").is_empty() {
                        map = Some(stem.to_owned());
                    }
                }
                let names = || zips.iter().map(|z| z.0.as_str()).collect::<Vec<_>>().join(", ");
                Ok((files, map.ok_or_else(|| MapError::NoMission(names()))?))
            }
        }
    }

    /// The missions in the map's add-on.
    pub fn missions(&self) -> Result<Vec<String>, MapError> {
        let (mut files, stem) = self.open(&[])?;
        let missions = files.list(&stem, ".mis");
        if missions.is_empty() { Err(MapError::NoMission(stem)) } else { Ok(missions) }
    }
}

/// An add-on's name from that of its zip. A browser that downloads one twice
/// adds a number, as in `Map_Slate (1).zip`.
fn zip_stem(name: &str) -> &str {
    let stem = name.rsplit_once('.').map_or(name, |(stem, _)| stem);
    stem.split_once(" (").map_or(stem, |(stem, _)| stem).trim()
}

/// The map of an add-on, with the files it uses from the others.
pub fn load(
    input: &Input,
    mission: Option<&str>,
    games: &[PathBuf],
    options: &Options,
) -> Result<Map, MapError> {
    let (mut files, shown) = input.open(games)?;
    let missions = files.list(&shown, ".mis");
    let path = match (mission, &missions[..]) {
        (_, []) => return Err(MapError::NoMission(shown)),
        (None, [one]) => one.clone(),
        (Some(name), all) => all
            .iter()
            .find(|m| m.contains(&name.to_ascii_lowercase()))
            .cloned()
            .ok_or_else(|| MapError::ManyMissions(shown.clone(), all.join(", ")))?,
        (None, all) => return Err(MapError::ManyMissions(shown, all.join(", "))),
    };
    let source = files.read(&path).ok_or_else(|| MapError::NoMission(shown.clone()))?;
    build(&mut files, &path, &source, options)
}

fn build(
    files: &mut Files,
    path: &str,
    source: &[u8],
    options: &Options,
) -> Result<Map, MapError> {
    let folder = folder_of(path).to_owned();
    let units = UNITS * options.scale;
    let objects = mission::objects(source);
    let mut map = Map {
        name: mission_name(&objects, path),
        ground: None,
        solids: vec![],
        shells: vec![],
        faces: vec![],
        interior_faces: 0,
        rooms: vec![],
        bricks: vec![],
        spawns: vec![],
        room_lights: 0,
        water: None,
        interiors: 0,
        shapes: 0,
        skipped: BTreeMap::new(),
        units,
    };
    let mut textures = Textures::default();
    if let Some(block) = objects.iter().find(|o| o.is("TerrainBlock")) {
        let file = expand(block.text("terrainfile"), &folder);
        match read_terrain(files, &file, block, &mut textures, units, options) {
            Ok(ground) => map.ground = Some(ground),
            Err(why) => map.skip(format!("terrain {file}: {why}")),
        }
    }
    let mut plates = vec![];
    let mut models: BTreeMap<String, Option<Arc<Model>>> = BTreeMap::new();
    for object in &objects {
        match object.class.to_ascii_lowercase().as_str() {
            "interiorinstance" if options.interiors => {
                let file = expand(object.text("interiorfile"), &folder).to_ascii_lowercase();
                let model = models
                    .entry(file.clone())
                    .or_insert_with(|| read_model(files, &file).map(Arc::new))
                    .clone();
                let Some(placement) = placement(object, units) else {
                    map.skip(format!("interior {file}: no size"));
                    continue;
                };
                let Some(model) = model else {
                    map.skip(format!("interior {file}: missing or not readable"));
                    continue;
                };
                let model_folder = folder_of(&file);
                let faces = interior::faces(&model.surfaces, &placement, |name| {
                    textures
                        .find(files, name, model_folder, &[&folder])
                        .unwrap_or_else(|| Arc::new(Texture::solid(MISSING)))
                });
                let solids =
                    interior::solids(&model.convexes, &faces, &placement, options.thickness);
                for (solid, drawn) in solids {
                    if let Some(top) = solid.plate(PLATE) {
                        let color = faces.first().map(|f| f.color(f.center()));
                        plates.push((top, color));
                    } else if drawn {
                        map.solids.push(solid);
                    } else {
                        map.skip(format!("solid of {file}: never drawn"));
                    }
                }
                map.interiors += 1;
                map.faces.extend(faces);
                map.rooms.extend(Rooms::new(&model.interior, placement));
            }
            _ => {}
        }
    }
    map.interior_faces = map.faces.len();
    if options.shapes {
        map.add_shapes(files, &mut textures, &objects, &folder, options);
    }
    let mut waters = water_blocks(&objects);
    let sheet = |top: f32, waters: &[Water]| {
        waters.iter().find(|w| (w.top * units - top).abs() < units).map(|w| w.texture.clone())
    };
    let plates = plates
        .into_iter()
        .map(|(top, color)| {
            // a sheet of water on an invisible slab is how it looks
            let color = color.or_else(|| {
                let name = expand(&sheet(top, &waters)?, &folder);
                Some(textures.find(files, &name, &folder, &[])?.average())
            });
            (top, color)
        })
        .collect();
    if let Some(top) = map.add_plates(plates, &objects) {
        waters.retain(|w| w.top * units > top + units);
    }
    map.add_water(&waters, options);
    for name in &textures.missing {
        map.skip(format!("texture {name}: missing"));
    }
    let datablocks = mission_datablocks(files, &folder, source);
    bricks::add(&mut map, &objects, &datablocks, options);
    if map.ground.is_none() && map.solids.is_empty() {
        return Err(MapError::Empty);
    }
    Ok(map)
}

struct Water {
    /// The height of its surface, and its shorter side, in Torque units.
    top: f32,
    side: f32,
    texture: String,
}

fn water_blocks(objects: &[Object]) -> Vec<Water> {
    let of = |o: &Object| {
        let [_, _, z] = o.numbers("position", [0.0; 3]);
        let [w, d, h] = o.numbers("scale", [1.0; 3]);
        Water {
            top: z + h,
            side: w.min(d),
            texture: o.text("surfacetexture").into(),
        }
    };
    objects.iter().filter(|o| o.is("WaterBlock")).map(of).collect()
}

struct Model {
    interior: dif::Interior,
    surfaces: torque_mapcore::geometry::Surfaces,
    convexes: torque_mapcore::collision::ConvexSet,
}

fn read_model(files: &mut Files, path: &str) -> Option<Model> {
    let bytes = files.read(path)?;
    let mut dif = dif::parse_with_border_pad(&bytes)
        .inspect_err(|e| log::warn!("{path}: {e}"))
        .ok()?;
    let surfaces = legacy::surfaces(&dif);
    let interior = (!dif.details.is_empty()).then(|| dif.details.swap_remove(0))?;
    Some(Model {
        convexes: legacy::convexes(&interior),
        surfaces,
        interior,
    })
}

fn read_terrain(
    files: &mut Files,
    file: &str,
    block: &Object,
    textures: &mut Textures,
    units: f32,
    options: &Options,
) -> Result<Ground, String> {
    let bytes = files.read(file).ok_or("missing")?;
    let terrain = ter::parse(&bytes).map_err(|e| e.to_string())?;
    let mut covers = vec![vec![MISSING]; ter::SLOTS];
    for material in &terrain.materials {
        let found = textures.find(files, &material.name, folder_of(file), &[]);
        if let (Some(texture), Some(cover)) = (found, covers.get_mut(material.slot as usize)) {
            *cover = texture.swatches(options.swatches.clamp(1, 8));
        }
    }
    let runs: Vec<u32> = block
        .text("emptysquares")
        .split_whitespace()
        .filter_map(|n| n.parse().ok())
        .collect();
    let square = block.number("squaresize", 8.0).clamp(1.0, 64.0);
    let holes = ter::empty_squares(&runs);
    let mut ground = Ground::new(&terrain, square, units, holes, covers);
    ground.repeat = options.repeat;
    Ok(ground)
}

fn placement(object: &Object, units: f32) -> Option<Placement> {
    Placement::new(
        object.numbers("position", [0.0; 3]),
        object.numbers("rotation", [1.0, 0.0, 0.0, 0.0]),
        object.numbers("scale", [1.0; 3]),
        units,
    )
}

/// The datablocks of the mission and of the scripts that it runs.
fn mission_datablocks(files: &mut Files, folder: &str, source: &[u8]) -> Vec<Object> {
    let mut out = mission::objects(source);
    for name in mission::executed(source) {
        if let Some(script) = files.read(&expand(&name, folder)) {
            out.extend(mission::objects(&script));
        }
    }
    out
}

fn mission_name(objects: &[Object], path: &str) -> String {
    let named = objects.iter().find(|o| o.is("ScriptObject") && o.name.eq_ignore_ascii_case("MissionInfo"));
    let name = named.map_or("", |o| o.text("name")).trim();
    if !name.is_empty() {
        return name.into();
    }
    let file = path.rsplit('/').next().unwrap_or(path);
    file.trim_end_matches(".mis").into()
}

impl Map {
    fn skip(&mut self, what: String) {
        *self.skipped.entry(what).or_default() += 1;
    }

    fn add_shapes(
        &mut self,
        files: &mut Files,
        textures: &mut Textures,
        objects: &[Object],
        folder: &str,
        options: &Options,
    ) {
        let mut models: BTreeMap<String, Option<shapes::Model>> = BTreeMap::new();
        let waters: Vec<(V3, V3)> = objects
            .iter()
            .filter(|o| o.is("WaterBlock"))
            .map(|o| {
                let low = o.numbers("position", [0.0; 3]);
                (low, math::add(low, o.numbers("scale", [1.0; 3])))
            })
            .collect();
        for object in objects {
            let file = match object.class.to_ascii_lowercase().as_str() {
                "tsstatic" => expand(object.text("shapename"), folder),
                // the game's own ones are named after their files
                "staticshape" => {
                    if object.text("datablock").to_ascii_lowercase().starts_with("lcd") {
                        self.skip("LCD digit: a script says which parts are lit".into());
                        continue;
                    }
                    format!("base/data/shapes/environment/{}.dts", object.text("datablock"))
                }
                "fxshapereplicator" if options.scatter => expand(object.text("shapefile"), folder),
                "fxfoliagereplicator" => {
                    self.skip("fxFoliageReplicator: grass that is only drawn near the player".into());
                    continue;
                }
                _ => continue,
            }
            .to_ascii_lowercase();
            let model = models
                .entry(file.clone())
                .or_insert_with(|| shapes::read(files, textures, &file, MISSING));
            let Some(model) = model else {
                self.skip(format!("shape {file}: missing or not readable"));
                continue;
            };
            let placements = if object.is("fxShapeReplicator") {
                self.scattered(object, &waters)
            } else {
                placement(object, self.units).into_iter().collect()
            };
            let all: Vec<_> =
                placements.par_iter().map(|p| model.place(p, options.thickness)).collect();
            for placed in all {
                self.shapes += 1;
                self.shells.extend(placed.shells);
                self.faces.extend(placed.faces);
                for pane in placed.bricks {
                    self.bricks.extend(shapes::beside(pane, &self.bricks));
                }
                for _ in 0..placed.tilted {
                    self.skip(format!("glass of {file}: at an angle that bricks can't have"));
                }
            }
        }
    }

    /// Where a replicator's shapes are. Torque's ground has no end for them,
    /// so they are chosen on it as such and then left out past ours.
    fn scattered(&mut self, object: &Object, waters: &[(V3, V3)]) -> Vec<Placement> {
        let repeat = self.ground.as_mut().map(|g| std::mem::replace(&mut g.repeat, true));
        let land = scatter::Land {
            ground: self.ground.as_ref(),
            solids: &self.solids,
            waters,
            units: self.units,
        };
        let mut places = scatter::places(object, &land);
        if let (Some(ground), Some(repeat)) = (&mut self.ground, repeat) {
            ground.repeat = repeat;
            places.retain(|p| {
                let [x, y, _] = p.point([0.0; 3]);
                ground.height(x, y) != crate::terrain::scripts::VOID
            });
        }
        places
    }

    /// Makes level slabs that are too wide for voxels a part of the ground.
    /// Many maps have one as their floor, and it can be invisible: then the
    /// sky shows through it, so it takes the color of the fog.
    fn add_plates(&mut self, plates: Vec<(f32, Option<V3>)>, objects: &[Object]) -> Option<f32> {
        let spawn = objects.iter().find(|o| o.is("SpawnSphere"));
        let spawn = spawn.map_or(f32::MAX, |o| {
            o.numbers("position", [0.0; 3])[2] * self.units + PLATE_ROOM
        });
        let fog = objects
            .iter()
            .find(|o| o.is("Sky"))
            .map_or(MISSING, |o| o.numbers("fogcolor", MISSING))
            .map(|v| srgb_to_linear_f32((v.clamp(0.0, 1.0) * 255.0) as u8));
        // one over the players is a lid that keeps them in
        let floor = plates
            .into_iter()
            .filter(|p| p.0 <= spawn)
            .max_by(|a, b| a.0.total_cmp(&b.0));
        let (top, color) = floor?;
        let color = color.unwrap_or(fog);
        match &mut self.ground {
            Some(ground) => ground.raise(top, color),
            None => self.ground = Some(Ground::flat(top, color)),
        }
        Some(top)
    }

    /// The game has one sea with one height. It takes the highest of the
    /// map's seas: the lower ones are the ground below it.
    fn add_water(&mut self, waters: &[Water], options: &Options) {
        let highest = waters
            .iter()
            .filter(|w| w.side >= SEA)
            .map(|w| w.top)
            .reduce(f32::max);
        self.water = match options.water {
            Sea::Map => highest.map(|top| top * self.units),
            Sea::At(top) => Some(top * self.units),
            Sea::None => None,
        };
        for _ in waters.iter().filter(|w| w.side < SEA) {
            self.skip("water: a pond, which the game's one sea can't be".into());
        }
    }

    /// A Torque position in Brickadia units.
    pub fn point(&self, p: V3) -> V3 {
        swap_axes(p).map(|v| v * self.units)
    }

    pub fn scripts(&self) -> Scripts {
        self.ground.as_ref().map_or_else(terrain::void_scripts, Ground::scripts)
    }

    pub fn chunks(
        &self,
        options: &Options,
        done: impl Fn(usize, usize) + Sync,
    ) -> Result<ChunkFiles, MapError> {
        Ok(self.scene(options).files(done)?)
    }

    fn scene(&self, options: &Options) -> Scene<'_> {
        Scene {
            solids: &self.solids,
            shells: &self.shells,
            faces: &self.faces,
            rooms: &self.rooms,
            ground: self.ground.as_ref(),
            body: None,
            band: options.band * voxel::VOXEL,
            look: options.look,
        }
    }

    pub fn summary(&self) -> String {
        format!(
            "{}: {} interiors with {} solids and {} faces, {} shapes with {} plates, {}, {} bricks, {} of them lights for dark rooms",
            self.name,
            self.interiors,
            self.solids.len(),
            self.interior_faces,
            self.shapes,
            self.shells.len(),
            if self.ground.is_some() { "a terrain" } else { "no terrain" },
            self.bricks.len(),
            self.room_lights,
        )
    }

    /// A camera that sees all of the map's interiors.
    pub fn overview(&self) -> Camera {
        if let Some(bounds) = self.bounds() {
            let mut camera = Camera::over(bounds);
            if let Some(ground) = &self.ground {
                let [x, y, z] = camera.from;
                camera.from[2] = z.max(ground.height(x, y) + 400.0);
            }
            return camera;
        }
        let at = self.spawns.first().copied().unwrap_or_default();
        Camera {
            from: [at[0], at[1], at[2] + 2000.0],
            to: [at[0] + 4000.0, at[1] + 4000.0, at[2]],
        }
    }

    /// The whole world, ready to write. `picture` is the JPEG that the list
    /// of worlds shows.
    pub fn world(
        self,
        chunks: ChunkFiles,
        picture: Option<Vec<u8>>,
    ) -> Result<BrPendingFs, MapError> {
        let site = Site {
            description: format!("{}, converted from Blockland", self.name),
            scripts: self.scripts(),
            name: self.name,
            picture,
            water: self.water,
            bricks: self.bricks,
        };
        voxel_world(site, chunks)
    }
}

/// The files of a world with voxels.
pub fn voxel_world(site: Site, chunks: ChunkFiles) -> Result<BrPendingFs, MapError> {
    let mut fs = site.pending()?;
    for (path, bytes) in chunks {
        fs.set(format!("World/0/Terrain/{path}"), BrPendingFs::File(Some(bytes)))
            .map_err(BrError::from)?;
    }
    Ok(fs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_zip_that_was_downloaded_twice_keeps_its_name() {
        assert_eq!(zip_stem("Map_Slate (1).zip"), "Map_Slate");
        assert_eq!(zip_stem("Map_Slate.zip"), "Map_Slate");
    }
}
