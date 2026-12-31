//! A world with terrain, ready to write.

use std::io::Cursor;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use brdb::{BrError, Brdb, Brick, PresetValue, TerrainSettings, World, pending::BrPendingFs};
use image::{ImageFormat, RgbImage};

use super::scripts::Scripts;

/// Where the sea is put when a world has no water: out of reach.
const NO_WATER: f32 = -1_000_000.0;

/// What a world of terrain is made of.
pub struct Site {
    pub name: String,
    pub description: String,
    /// The JPEG that the list of worlds shows.
    pub picture: Option<Vec<u8>>,
    /// The height of the sea.
    pub water: Option<f32>,
    pub bricks: Vec<Brick>,
    pub scripts: Scripts,
}

impl Site {
    /// The files of the world.
    pub fn pending(self) -> Result<BrPendingFs, BrError> {
        let mut world = World::new();
        world.register_all_components();
        world.meta.bundle.name = self.name;
        world.meta.bundle.description = self.description;
        world.meta.screenshot = self.picture;
        world.use_voxel_terrain(&TerrainSettings {
            caves: false,
            ..Default::default()
        })?;
        if let Some(environment) = &mut world.environment {
            environment.set_group("water", water(self.water.unwrap_or(NO_WATER)))?;
        }
        world.bricks = self.bricks;
        let mut fs = world.to_unsaved()?.to_pending()?;
        let mut put = |name: &str, text: String| {
            let path = format!("World/0/Terrain/Scripts/{name}");
            fs.set(path, BrPendingFs::File(Some(text.into_bytes())))
        };
        let names: Vec<String> = self
            .scripts
            .iter()
            .map(|(name, _)| format!("\"{name}\""))
            .collect();
        put(
            "Index.json",
            format!("{{\"Modules\":[{}]}}", names.join(",")),
        )?;
        for (name, source) in self.scripts {
            put(&format!("{name}.luau"), source)?;
        }
        Ok(fs)
    }
}

/// Writes a world to a file. One that is there is only replaced when the new
/// one is complete. `made_by` is the tool that did.
#[cfg(not(target_arch = "wasm32"))]
pub fn write(out: &Path, made_by: &str, world: BrPendingFs) -> Result<(), String> {
    let mut part = out.as_os_str().to_owned();
    part.push(".part");
    let part = Path::new(&part);
    // writing to one that is there would add to it
    if part.exists() {
        std::fs::remove_file(part).map_err(|e| e.to_string())?;
    }
    let done = Brdb::new(part)
        .map_err(|e| e.to_string())
        .and_then(|db| db.write_pending(made_by, world).map_err(|e| e.to_string()))
        .and_then(|()| std::fs::rename(part, out).map_err(|e| e.to_string()));
    if done.is_err() {
        // what matters is why it failed
        let _ = std::fs::remove_file(part);
    }
    done
}

/// The bytes of a world's file, for where there are no files.
#[cfg(target_arch = "wasm32")]
pub fn to_bytes(made_by: &str, world: BrPendingFs) -> Result<Vec<u8>, String> {
    let db = Brdb::new_memory().map_err(|e| e.to_string())?;
    db.write_pending(made_by, world)
        .map_err(|e| e.to_string())?;
    Ok(db
        .conn
        .serialize("main")
        .map_err(|e| e.to_string())?
        .to_vec())
}

pub fn jpeg(image: &RgbImage) -> Result<Vec<u8>, image::ImageError> {
    let mut out = Cursor::new(vec![]);
    image.write_to(&mut out, ImageFormat::Jpeg)?;
    Ok(out.into_inner())
}

/// A map's name as a file name.
pub fn file_name(name: &str) -> String {
    let kept: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || "-_".contains(c) {
                c
            } else {
                '_'
            }
        })
        .collect();
    if kept.is_empty() { "map".into() } else { kept }
}

/// The game's own water with another height.
fn water(height: f32) -> PresetValue {
    use PresetValue::{Number, Object};
    let vector = |names: [&str; 3], v: [f64; 3]| -> Vec<(String, PresetValue)> {
        names
            .iter()
            .zip(v)
            .map(|(n, v)| (n.to_string(), Number(v)))
            .collect()
    };
    let xyz = |v| Object(vector(["X", "Y", "Z"], v));
    let color = |v| {
        let mut out = vector(["R", "G", "B"], v);
        out.push(("A".into(), Number(1.0)));
        Object(out)
    };
    Object(
        [
            ("WaterHeight", Number(height.round() as f64)),
            ("WaterAbsorption", xyz([0.0065, 0.000708, 0.000196])),
            ("WaterScattering", xyz([0.000007, 0.000018, 0.000031])),
            ("WaterFogIntensity", Number(0.0002)),
            ("WaterFogAmbientColor", color([0.1, 0.409524, 0.75])),
            ("WaterFogAmbientScale", Number(0.25)),
            ("WaterFogScatteringColor", color([0.5, 1.0, 0.75])),
            ("WaterFogScatteringScale", Number(3.0)),
        ]
        .map(|(name, value)| (name.to_string(), value))
        .into(),
    )
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn a_world_is_only_replaced_by_a_whole_one() {
        let folder = std::env::temp_dir().join(format!("h2b_world_{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let out = folder.join("a.brdb");
        std::fs::write(&out, b"old").unwrap();
        // what can't be made leaves the old one
        let part = folder.join("a.brdb.part");
        std::fs::create_dir(&part).unwrap();
        assert!(write(&out, "test", BrPendingFs::Root(vec![])).is_err());
        assert_eq!(std::fs::read(&out).unwrap(), b"old");
        std::fs::remove_dir(&part).unwrap();
        write(&out, "test", BrPendingFs::Root(vec![])).unwrap();
        assert!(std::fs::read(&out).unwrap().starts_with(b"SQLite format 3"));
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 1);
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
