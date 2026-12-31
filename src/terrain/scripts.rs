//! Terrain scripts that don't depend on where the ground comes from.

use super::palette::hex;

/// The scripts of a world, each with its path below `Scripts/` without
/// `.luau`.
pub type Scripts = Vec<(String, String)>;

/// The height of the ground where there is none: far below anything that a
/// player reaches.
pub const VOID: f32 = -1_000_000.0;

/// The scripts of a world without any ground.
pub fn void_scripts() -> Scripts {
    level_scripts(VOID, [0.2; 3])
}

pub(crate) fn level_scripts(height: f32, color: [f32; 3]) -> Scripts {
    let biome = level_biome("Level", "Level", height, color);
    let color = hex(color);
    let world = format!(
        "--!strict\nTerrain.registerWorld({{\n\tbiomes = {{ \"Level\" }},\n\tregionSize = 100000,\n\
         \tcovers = {{ Level = {{ Color({{ 0x{color:06X} }}) }} }},\n\
         \tlayout = function(p: TerrainVec3)\n\
         \t\treturn {{ {{ biome = 0, weight = 1, region = p.xy }} }}\n\tend,\n}})\n"
    );
    vec![("biomes/level".into(), biome), ("world".into(), world)]
}

/// Level ground. All of it is smooth: without `uniformTops` the game puts
/// studs on some of it here and there.
pub(crate) fn level_biome(name: &str, cover: &str, height: f32, color: [f32; 3]) -> String {
    let color = hex(color);
    format!(
        "--!strict\nTerrain.registerBiome({{\n\tname = \"{name}\",\n\
         \tcolor = Color({{ 0x{color:06X} }}),\n\tkeepWaterOut = true,\n\tunresolved = {{}},\n\
         \tbiome = function(p: TerrainVec3): TerrainBiomeOutput\n\
         \t\tlocal height = {height} + 0 * p.x\n\
         \t\treturn {{\n\t\t\theight = height,\n\
         \t\t\tdistance = Terrain.crags(p, height, 0),\n\
         \t\t\tbricks = Terrain.bricks({{ cover = Terrain.cover.{cover}, tiles = true, uniformTops = true }}),\n\
         \t\t}}\n\tend,\n}})\n"
    )
}
