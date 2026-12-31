//! The bricks of a map: its lights and the points where players appear.

use brdb::{
    AsBrdbValue, Brick, BrickSize, BrickType, Collision, Color, Position, Rotation,
    SavedBrickColor,
    assets::{LiteralComponent, bricks::{B_SPAWN_POINT, PB_DEFAULT_MICRO_BRICK}},
};

use super::{Map, Options, gloom::{self, Lamp}, math::{V3, length, sub}, mission::Object, palette::srgb, shapes::corners, voxel::VOXEL};

/// Half the size of the game's spawn point brick, and of a light's.
const SPAWN_SIZE: [i32; 3] = [20, 20, 2];
const LIGHT_SIZE: [i32; 3] = [1; 3];
/// The longest fall from a spawn point, and how far above it a floor can be,
/// in Torque units.
const FALL: f32 = 5.0;
const RISE: f32 = 15.0;
/// The brightness of a light for each unit of its radius.
const BRIGHTNESS: f32 = 0.5;

/// The same for the lights of dark rooms, which reach less far.
const ROOM_BRIGHTNESS: f32 = 0.65;

/// A light of a datablock: its radius in Torque units and its linear color.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Light {
    radius: f32,
    color: [f32; 3],
}

/// What the game's own lights look like, by a part of their names. Their
/// datablocks are not in the maps.
const KNOWN: [(&str, [f32; 3]); 6] = [
    ("red", [1.0, 0.1, 0.05]),
    ("purple", [0.6, 0.1, 1.0]),
    ("green", [0.1, 1.0, 0.1]),
    ("blue", [0.1, 0.2, 1.0]),
    ("orange", [1.0, 0.4, 0.05]),
    ("yellow", [1.0, 0.85, 0.1]),
];
const WARM: [f32; 3] = [1.0, 0.95, 0.85];
const DEFAULT_RADIUS: f32 = 15.0;

pub fn add(map: &mut Map, objects: &[Object], datablocks: &[Object], options: &Options) {
    let mut taken: Vec<Corners> = map.bricks.iter().filter_map(corners).collect();
    let mut spawns = vec![];
    let mut lamps = vec![];
    // shadows cost a lot where lights overlap, so only one of those has them
    let mut shaded = vec![];
    for object in objects {
        let at = map.point(object.numbers("position", [0.0; 3]));
        let [.., axis, degrees] = object.numbers("rotation", [0.0, 0.0, 1.0, 0.0]);
        let light = match object.class.to_ascii_lowercase().as_str() {
            "fxlight" => Some(light_of(object.text("datablock"), datablocks)),
            "staticshape" if is_lamp(object.text("datablock")) => Some(Light {
                radius: DEFAULT_RADIUS,
                color: WARM,
            }),
            "spawnsphere" => {
                spawns.push((at, if axis < 0.0 { -degrees } else { degrees }));
                None
            }
            _ => None,
        };
        let Some(light) = light else {
            continue;
        };
        let radius = light.radius * map.units;
        let lamp = Lamp { at, radius };
        // a room with a light of the map is no dark one, also without the light
        lamps.push(lamp);
        if options.lights
            && let Some(position) = free(at, LIGHT_SIZE, &mut taken)
        {
            let shadows = !shaded.iter().any(|l: &Lamp| distance(l.at, at) < l.radius + radius);
            if shadows {
                shaded.push(lamp);
            }
            let brightness = radius * BRIGHTNESS * options.brightness;
            map.bricks.push(light_brick(position, lamp, light.color, brightness, shadows));
        }
    }
    if spawns.is_empty() {
        spawns.push((map.middle(), 0.0));
    }
    for (at, degrees) in spawns {
        let at = [at[0], at[1], map.floor(at)];
        map.spawns.push(at);
        if options.spawns
            && let Some(position) = free([at[0], at[1], at[2] + SPAWN_SIZE[2] as f32], SPAWN_SIZE, &mut taken)
        {
            map.bricks.push(spawn_brick(position, degrees));
        }
    }
    let Some(bounds) = map.bounds().filter(|_| options.room_lights) else {
        return;
    };
    let ground = map.ground.as_ref();
    for lamp in gloom::lamps(&map.solids, ground, bounds, &map.spawns, &lamps, map.units) {
        if let Some(position) = free(lamp.at, LIGHT_SIZE, &mut taken) {
            let brightness = lamp.radius * ROOM_BRIGHTNESS * options.brightness;
            map.bricks.push(light_brick(position, lamp, WARM, brightness, false));
            map.room_lights += 1;
        }
    }
}

fn distance(a: V3, b: V3) -> f32 {
    length(sub(a, b))
}

/// A spawn point that players can't see or bump into.
fn spawn_brick(position: Position, degrees: f32) -> Brick {
    let mut brick = Brick {
        asset: B_SPAWN_POINT,
        position,
        rotation: quarter(degrees),
        collision: no_collision(),
        visible: false,
        ..Default::default()
    };
    brick.add_component(LiteralComponent::new("Component_SpawnPoint"));
    brick
}

fn is_lamp(datablock: &str) -> bool {
    let name = datablock.to_ascii_lowercase();
    name.contains("light") && !name.contains("switch")
}

fn light_of(name: &str, datablocks: &[Object]) -> Light {
    let known = KNOWN
        .iter()
        .find(|(part, _)| name.to_ascii_lowercase().contains(part))
        .map_or(WARM, |(_, color)| *color);
    let mut light = Light {
        radius: DEFAULT_RADIUS,
        color: known,
    };
    // a datablock copies what it does not set from its parent
    let mut name = name.to_owned();
    let mut chain = vec![];
    while let Some(found) = datablocks
        .iter()
        .find(|d| !name.is_empty() && d.is("fxLightData") && d.name.eq_ignore_ascii_case(&name))
    {
        if chain.len() > 16 {
            break;
        }
        chain.push(found);
        name.clone_from(&found.parent);
    }
    for block in chain.into_iter().rev() {
        light.radius = block.number("radius", light.radius).clamp(1.0, 500.0);
        light.color = block.numbers("color", light.color).map(|v| v.clamp(0.0, 1.0));
    }
    light
}

fn light_brick(
    position: Position,
    lamp: Lamp,
    color: V3,
    brightness: f32,
    shadows: bool,
) -> Brick {
    let [r, g, b] = srgb(color);
    let mut brick = Brick {
        asset: BrickType::Procedural {
            asset: PB_DEFAULT_MICRO_BRICK,
            size: BrickSize::new(1, 1, 1),
        },
        position,
        color: Color { r, g, b },
        collision: no_collision(),
        visible: false,
        ..Default::default()
    };
    brick.add_component(LiteralComponent::new("Component_PointLight").with_data([
        ("bMatchBrickShape", Box::new(false) as Box<dyn AsBrdbValue>),
        ("bEnabled", Box::new(true)),
        ("Brightness", Box::new(brightness)),
        ("Radius", Box::new(lamp.radius)),
        ("Color", Box::new(SavedBrickColor { r, g, b, a: 255 })),
        ("bUseBrickColor", Box::new(false)),
        ("bCastShadows", Box::new(shadows)),
    ]));
    brick
}

fn no_collision() -> Collision {
    Collision {
        player: false,
        weapon: false,
        interact: false,
        tool: false,
        physics: false,
        ..Default::default()
    }
}

/// The lowest and highest corner of a brick.
type Corners = ([i32; 3], [i32; 3]);

/// The first place at a point or above it where a brick with half this size
/// overlaps no other: the game drops both of two that do.
fn free(at: V3, half: [i32; 3], taken: &mut Vec<Corners>) -> Option<Position> {
    const HIGHEST: i32 = 800;
    if !at.iter().all(|v| v.abs() < 1e8) {
        return None;
    }
    let [x, y, z] = at.map(|v| v.round() as i32);
    let step = 2 * half[2] + 2;
    (0..HIGHEST / step).find_map(|k| {
        let at = [x, y, z + k * step];
        let own = ([0, 1, 2].map(|k| at[k] - half[k]), [0, 1, 2].map(|k| at[k] + half[k]));
        let hits = |other: &Corners| (0..3).all(|k| own.0[k] < other.1[k] && other.0[k] < own.1[k]);
        if taken.iter().any(hits) {
            return None;
        }
        taken.push(own);
        Some(Position::new(at[0], at[1], at[2]))
    })
}

/// Torque's heading, clockwise from +y, is counted from +x to +y here.
fn quarter(degrees: f32) -> Rotation {
    match (degrees / 90.0).round().rem_euclid(4.0) as u8 {
        1 => Rotation::Deg90,
        2 => Rotation::Deg180,
        3 => Rotation::Deg270,
        _ => Rotation::Deg0,
    }
}

impl Map {
    /// The surface that a player who appears at a point stands on: the first
    /// one below it, or one just above when that is a long fall. Some maps
    /// have their spawn points a little under the streets.
    pub fn floor(&self, [x, y, z]: V3) -> f32 {
        let ground = self
            .ground
            .as_ref()
            .filter(|g| !g.is_hole(x, y))
            .map(|g| g.height(x, y));
        let solids = self.solids.iter().filter_map(|s| Some(s.column(x, y)?.1));
        let tops: Vec<f32> = solids.chain(ground).collect();
        let under = |limit: f32| tops.iter().copied().filter(|&t| t <= limit).reduce(f32::max);
        under(z + VOXEL)
            .filter(|top| z - top <= FALL * self.units)
            .or_else(|| under(z + RISE * self.units))
            .unwrap_or(z)
    }

    /// The box around the interiors.
    pub fn bounds(&self) -> Option<(V3, V3)> {
        let first = self.solids.first()?;
        Some(self.solids.iter().fold((first.min, first.max), |(min, max), s| {
            (
                [0, 1, 2].map(|k| min[k].min(s.min[k])),
                [0, 1, 2].map(|k| max[k].max(s.max[k])),
            )
        }))
    }

    /// Above the middle of the map.
    fn middle(&self) -> V3 {
        match (self.bounds(), &self.ground) {
            (Some((min, max)), _) => [(min[0] + max[0]) / 2.0, (min[1] + max[1]) / 2.0, max[2]],
            (None, Some(ground)) => [0.0, 0.0, ground.height(0.0, 0.0)],
            (None, None) => [0.0; 3],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blmap::mission::objects;

    #[test]
    fn lights_take_their_datablocks_values_and_their_parents() {
        let blocks = objects(
            b"datablock fxLightData(Base) { radius = 8; color = \"1 0 0\"; };
              datablock fxLightData(Lamp : Base) { Radius = 20; };
              datablock fxLightData(Loop : Loop) { radius = 3; };",
        );
        let lamp = light_of("lamp", &blocks);
        assert_eq!(lamp, Light { radius: 20.0, color: [1.0, 0.0, 0.0] });
        assert_eq!(light_of("Loop", &blocks).radius, 3.0);
        assert_eq!(light_of("GSFBlueLight", &blocks).color, [0.1, 0.2, 1.0]);
    }

    #[test]
    fn no_two_bricks_share_a_place() {
        let pane = ([-50, -1, 0], [50, 1, 100]);
        let mut taken = vec![pane];
        // spawn points that are closer than they are wide, and a light in glass
        for x in [30.0, 60.0, 75.0] {
            free([x, 40.0, 0.0], SPAWN_SIZE, &mut taken).unwrap();
        }
        let light = free([0.0, 0.0, 50.0], LIGHT_SIZE, &mut taken).unwrap();
        assert!((101..110).contains(&light.z), "{}", light.z);
        assert_eq!(taken.len(), 5);
        for (i, a) in taken.iter().enumerate() {
            for b in &taken[i + 1..] {
                assert!((0..3).any(|k| a.1[k] <= b.0[k] || b.1[k] <= a.0[k]), "{a:?} {b:?}");
            }
        }
        assert!(free([f32::NAN; 3], LIGHT_SIZE, &mut taken).is_none());
    }

    #[test]
    fn spawn_points_are_invisible() {
        let brick = spawn_brick(Position::new(0, 0, 0), 90.0);
        assert!(!brick.visible);
        assert_eq!(brick.components.len(), 1);
    }

    #[test]
    fn headings_round_to_quarter_turns() {
        assert!(matches!(quarter(130.0), Rotation::Deg90));
        assert!(matches!(quarter(-90.0), Rotation::Deg270));
        assert!(matches!(quarter(359.0), Rotation::Deg0));
    }
}
