//! Where a map's `fxShapeReplicator` puts its shapes. Torque picks the places
//! by chance when a map starts, but always from the same seed, so taking the
//! same steps in the same order gives the same forest.

use super::{
    interior::Solid,
    math::{Placement, V3, normalize, swap_axes},
    mission::Object,
    terrain::Ground,
};

/// The most shapes of one replicator, and the most places tried for each.
const MOST: usize = 5000;
const TRIES: usize = 1000;
/// The height that Torque looks down from, and how far, in Torque units.
const HIGH: f32 = 2000.0;

/// Torque's random numbers, the "minimal standard" of Park and Miller.
struct Chance(i32);

impl Chance {
    fn next(&mut self) -> f32 {
        let next = i64::from(self.0) * 16807 % i64::from(i32::MAX);
        self.0 = next as i32;
        if self.0 < 0 {
            self.0 += i32::MAX;
        }
        self.0 as f32 / i32::MAX as f32
    }

    fn between(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.next()
    }

    /// The compiler that the game was made with fills in arguments from the
    /// last one to the first.
    fn point(&mut self, low: V3, high: V3) -> V3 {
        let z = self.between(low[2], high[2]);
        let y = self.between(low[1], high[1]);
        [self.between(low[0], high[0]), y, z]
    }
}

/// What the shapes can stand on, in Brickadia units.
pub struct Land<'a> {
    pub ground: Option<&'a Ground>,
    pub solids: &'a [Solid],
    /// The low and high corners of the blocks of water, in Torque units.
    pub waters: &'a [(V3, V3)],
    pub units: f32,
}

#[derive(Clone, Copy, PartialEq)]
enum On {
    Ground,
    Interior,
    Water,
}

/// The first thing below a point: its height and its normal's z.
struct Hit {
    on: On,
    top: f32,
    level: f32,
}

impl Land<'_> {
    fn below(&self, x: f32, y: f32, water: bool) -> Option<Hit> {
        let [bx, by, _] = swap_axes([x, y, 0.0]).map(|v| v * self.units);
        let ground = self.ground.filter(|g| !g.is_hole(bx, by)).map(|g| {
            let [sx, sy] = g.slope(bx, by, 1.0);
            let level = 1.0 / (1.0 + sx * sx + sy * sy).sqrt();
            Hit { on: On::Ground, top: g.height(bx, by) / self.units, level }
        });
        let solids = self.solids.iter().filter_map(|s| Some(s.column(bx, by)?.1 / self.units));
        let roof = solids.reduce(f32::max).map(|top| Hit { on: On::Interior, top, level: 1.0 });
        let over = |(low, high): &&(V3, V3)| {
            (low[0]..=high[0]).contains(&x) && (low[1]..=high[1]).contains(&y)
        };
        let sea = self.waters.iter().filter(over).map(|w| w.1[2]).reduce(f32::max);
        let sea = sea.filter(|_| water).map(|top| Hit { on: On::Water, top, level: 1.0 });
        [ground, roof, sea]
            .into_iter()
            .flatten()
            .filter(|hit| hit.top.abs() < HIGH)
            .max_by(|a, b| a.top.total_cmp(&b.top))
    }
}

/// A replicator's own place, by Torque's axes.
struct Around(Placement);

impl Around {
    fn new(position: V3, rotation: [f32; 4]) -> Option<Self> {
        Placement::new(position, rotation, [1.0; 3], 1.0).map(Self)
    }

    fn point(&self, p: V3) -> V3 {
        swap_axes(self.0.point(p))
    }
}

/// Where the shapes of a replicator stand.
pub fn places(object: &Object, land: &Land) -> Vec<Placement> {
    let flag = |name: &str, default: f32| object.number(name, default) != 0.0;
    if flag("hidereplications", 0.0) {
        return vec![];
    }
    let count = object.number("shapecount", 10.0).clamp(0.0, MOST as f32) as usize;
    let tries = object.number("shaperetries", 100.0).clamp(1.0, TRIES as f32) as usize;
    let radius = |name: &str, default: f32| object.number(name, default).trunc();
    let inner = [radius("innerradiusx", 0.0), radius("innerradiusy", 0.0)];
    let outer = [radius("outerradiusx", 100.0), radius("outerradiusy", 100.0)];
    let steepest = object.number("allowedterrainslope", 90.0);
    let level = (90.0 - steepest).to_radians().sin();
    let allowed = |on: On| match on {
        On::Ground => flag("allowonterrain", 1.0),
        On::Interior => flag("allowoninteriors", 1.0),
        On::Water => flag("allowonwater", 0.0),
    };
    let surface = flag("allowwatersurface", 0.0);
    let middle = object.numbers("position", [0.0; 3]);
    let turn = object.numbers("rotation", [1.0, 0.0, 0.0, 0.0]);
    let Some(around) = Around::new(middle, turn) else {
        return vec![];
    };
    let pair = |low: &str, high: &str, default: f32| {
        (object.numbers(low, [default; 3]), object.numbers(high, [default; 3]))
    };
    let turns = pair("shaperotatemin", "shaperotatemax", 0.0);
    let sizes = pair("shapescalemin", "shapescalemax", 1.0);
    let raised = object.number("offsetz", 0.0).trunc();
    let fixed = flag("fixshapeaspect", 0.0);
    let aligned = flag("aligntoterrain", 0.0);
    let mut chance = Chance(object.integer("seed").unwrap_or(1_376_312_589));

    let mut out = vec![];
    for _ in 0..count {
        let found = (0..tries).find_map(|_| {
            let across = chance.between(inner[0], outer[0]);
            let along = chance.between(inner[1], outer[1]);
            let angle = chance.between(0.0, std::f32::consts::TAU);
            let [x, y, _] = around.point([across * angle.cos(), along * angle.sin(), 0.0]);
            let mut hit = land.below(x, y, true).filter(|hit| allowed(hit.on))?;
            if hit.on == On::Water && !surface {
                hit = land.below(x, y, false)?;
            }
            (hit.level >= level).then_some([x, y, hit.top + raised])
        });
        let Some(at) = found else { continue };
        // one that leans with the ground takes no numbers for its turn
        let turn = if aligned { [0.0; 3] } else { chance.point(turns.0, turns.1) };
        let mut size = |k: usize| chance.between(sizes.0[k], sizes.1[k]);
        let wide = size(0);
        let size = if fixed { [wide; 3] } else { [wide, size(1), size(2)] };
        out.extend(Placement::new(at, axis_of(turn), size, land.units));
    }
    out
}

/// Turns about x, y and z, in degrees, as one turn about an axis.
fn axis_of(turns: V3) -> [f32; 4] {
    let [(sx, cx), (sy, cy), (sz, cz)] = turns.map(|t| (t.to_radians() / 2.0).sin_cos());
    let w = cy * cz * cx + sy * sz * sx;
    let axis = [
        cy * cz * sx + sy * sz * cx,
        sy * cz * cx + cy * sz * sx,
        cy * sz * cx - sy * cz * sx,
    ];
    let [x, y, z] = normalize(axis).unwrap_or([0.0, 0.0, 1.0]);
    [x, y, z, 2.0 * w.clamp(-1.0, 1.0).acos().to_degrees()]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blmap::{interior::tests::block, mission};

    fn grove(more: &str) -> Object {
        let source = format!(
            "new fxShapeReplicator(a) {{ position = \"0 0 0\"; Seed = \"137\"; ShapeCount = \"40\";
             OuterRadiusX = \"50\"; OuterRadiusY = \"50\"; {more} }};"
        );
        mission::objects(source.as_bytes()).remove(0)
    }

    fn stand(object: &Object, ground: &Ground, solids: &[Solid], waters: &[(V3, V3)]) -> Vec<V3> {
        let land = Land { ground: Some(ground), solids, waters, units: 20.0 };
        places(object, &land).iter().map(|p| p.point([0.0; 3])).collect()
    }

    #[test]
    fn chance_gives_the_numbers_of_the_minimal_standard() {
        let mut chance = Chance(1);
        for _ in 0..10_000 {
            chance.next();
        }
        assert_eq!(chance.0, 1_043_618_065);
    }

    #[test]
    fn shapes_stand_on_the_ground_within_the_radius() {
        let ground = Ground::flat(100.0, [0.5; 3]);
        let all = stand(&grove(""), &ground, &[], &[]);
        assert_eq!(all.len(), 40);
        assert!(all.iter().all(|p| p[2] == 100.0 && p[0].hypot(p[1]) <= 1000.5));
        assert_eq!(all, stand(&grove(""), &ground, &[], &[]), "the seed decides");
        let seeds = ["1376312589", "1376312576"].map(|s| grove(&format!("Seed = \"{s}\";")));
        assert_eq!(seeds[0].integer("seed"), Some(1_376_312_589));
        let [own, near] = seeds.map(|object| stand(&object, &ground, &[], &[]));
        assert_ne!(own, near, "an f32 can't tell them apart");
        let low = stand(&grove("OffsetZ = \"-3\";"), &ground, &[], &[]);
        assert!((low[0][2] - 40.0).abs() < 0.01);
    }

    #[test]
    fn shapes_keep_off_water_and_roofs() {
        let ground = Ground::flat(0.0, [0.5; 3]);
        let lake = [([-100.0, 0.0, -5.0], [100.0, 100.0, 1.0])];
        let dry = stand(&grove(""), &ground, &[], &lake);
        assert!(dry.len() == 40 && dry.iter().all(|p| p[0] < 0.0), "x is Torque's y");
        let roof = [block([-2000.0, -2000.0, 0.0], [2000.0, 0.0, 200.0], 0.0)];
        let open = stand(&grove("AllowOnInteriors = \"0\";"), &ground, &roof, &[]);
        assert!(open.len() == 40 && open.iter().all(|p| p[1] >= 0.0 && p[2] == 0.0));
    }

    #[test]
    fn turns_about_one_axis_stay_what_they_are() {
        let [x, y, z, degrees] = axis_of([0.0, 0.0, 75.0]);
        assert!(x.abs() < 1e-6 && y.abs() < 1e-6 && z > 0.999 && (degrees - 75.0).abs() < 0.01);
        assert!(axis_of([0.0; 3])[3].abs() < 0.1);
    }
}
