//! Finds the dark rooms of a map. Blockland lights every surface a little,
//! and Brickadia doesn't, so a room without lights would be black.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use rayon::prelude::*;

use super::{interior::Solid, math::{V3, length, sub}, terrain::Ground};

/// The side of a cell in Torque units: small enough for a doorway.
const CELL: f32 = 1.0;
/// The most cells. A larger map has larger ones.
const MOST_CELLS: f32 = 48e6;
/// One of this many cells along each axis is looked at.
const STEP: i32 = 2;
/// How far away the walls of a room can be, in cells, and how many of the 8
/// ways to look have to end at one.
const WALLS: i32 = 64;
const CLOSED: usize = 6;
/// How far a light is enough for, in cells: in a small room, and at most.
const LIT: i32 = 14;
const LIT_WIDE: i32 = 64;
/// The fewest looked-at cells that are worth a light.
const WORTH: usize = 24;
/// How high in a room its light is.
const HEIGHT: f32 = 0.7;
/// The most lights for a map.
const MOST: usize = 120;
/// The part of a light's radius that is bright, and that no other one is put
/// in. The lights have no shadows, so walls don't matter.
const BRIGHT: f32 = 0.6;
/// The most lights that may reach the place of a new one.
const OVERLAP: usize = 2;

const ROCK: u8 = 0;
const SEALED: u8 = 1;
const AIR: u8 = 2;

type Cell = [i32; 3];

/// A place for a light, and how far it has to reach.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lamp {
    pub at: V3,
    pub radius: f32,
}

/// The space in and around the interiors in cells.
struct Grid {
    from: V3,
    side: f32,
    size: Cell,
    cells: Vec<u8>,
}

impl Grid {
    fn new(solids: &[Solid], ground: Option<&Ground>, (min, max): (V3, V3), units: f32) -> Self {
        let room = [0, 1, 2].map(|k| max[k] - min[k] + 4.0 * units);
        let side = (CELL * units).max((room.iter().product::<f32>() / MOST_CELLS).cbrt());
        let size = room.map(|v| (v / side).ceil() as i32 + 1);
        let from = min.map(|v| v - 2.0 * units);
        let count = size.iter().map(|&v| v as usize).product();
        let mut grid = Self { from, side, size, cells: vec![] };
        let cells: Vec<AtomicU8> = (0..count).map(|_| AtomicU8::new(SEALED)).collect();
        solids.par_iter().for_each(|solid| {
            let low = grid.cell(solid.min.map(|v| v - side));
            let high = grid.cell(solid.max.map(|v| v + side));
            for z in low[2]..=high[2] {
                for y in low[1]..=high[1] {
                    for x in low[0]..=high[0] {
                        let cell = [x, y, z];
                        if let Some(i) = grid.index(cell)
                            && solid.distance(grid.middle(cell)) <= side / 2.0
                        {
                            cells[i].store(ROCK, Relaxed);
                        }
                    }
                }
            }
        });
        if let Some(ground) = ground {
            (0..size[1]).into_par_iter().for_each(|y| {
                for x in 0..size[0] {
                    let [px, py, _] = grid.middle([x, y, 0]);
                    if ground.is_hole(px, py) {
                        continue;
                    }
                    let top = grid.cell([px, py, ground.height(px, py)])[2];
                    for z in 0..top.min(size[2]) {
                        cells[grid.at([x, y, z])].store(ROCK, Relaxed);
                    }
                }
            });
        }
        grid.cells = cells.into_iter().map(AtomicU8::into_inner).collect();
        grid
    }

    fn cell(&self, p: V3) -> Cell {
        [0, 1, 2].map(|k| ((p[k] - self.from[k]) / self.side).floor() as i32)
    }

    fn middle(&self, cell: Cell) -> V3 {
        [0, 1, 2].map(|k| self.from[k] + (cell[k] as f32 + 0.5) * self.side)
    }

    fn at(&self, [x, y, z]: Cell) -> usize {
        x as usize + self.size[0] as usize * (y as usize + self.size[1] as usize * z as usize)
    }

    fn index(&self, cell: Cell) -> Option<usize> {
        (0..3).all(|k| (0..self.size[k]).contains(&cell[k])).then(|| self.at(cell))
    }

    fn is_rock(&self, cell: Cell) -> bool {
        self.index(cell).is_some_and(|i| self.cells[i] == ROCK)
    }

    /// Lets air in from the sky and from where players appear.
    fn open(&mut self, spawns: &[V3]) {
        let top = self.size[2] - 1;
        let sky = (0..self.size[1]).flat_map(|y| (0..self.size[0]).map(move |x| [x, y, top]));
        let mut next: Vec<Cell> = sky.collect();
        for &[x, y, z] in spawns {
            let body = [0.75, 1.5, 2.25].map(|up| self.cell([x, y, z + up * self.side]));
            next.extend(body);
        }
        next.retain(|&cell| self.fill(cell));
        // one layer after the other, which never holds many cells at once
        while !next.is_empty() {
            for [x, y, z] in std::mem::take(&mut next) {
                let around = [
                    [x - 1, y, z],
                    [x + 1, y, z],
                    [x, y - 1, z],
                    [x, y + 1, z],
                    [x, y, z - 1],
                    [x, y, z + 1],
                ];
                next.extend(around.into_iter().filter(|&cell| self.fill(cell)));
            }
        }
    }

    /// Lets air into a cell, unless it has some or is solid.
    fn fill(&mut self, cell: Cell) -> bool {
        let sealed = self.index(cell).filter(|&i| self.cells[i] == SEALED);
        if let Some(i) = sealed {
            self.cells[i] = AIR;
        }
        sealed.is_some()
    }

    /// How many cells are free from one on, up to `most`, if it ends there.
    fn wall(&self, from: Cell, way: Cell, most: i32) -> Option<i32> {
        (1..=most).find(|&n| self.is_rock([0, 1, 2].map(|k| from[k] + way[k] * n)))
    }

    /// Whether nothing is between two cells.
    fn sees(&self, a: Cell, b: Cell) -> bool {
        let steps = (0..3).map(|k| (b[k] - a[k]).abs()).max().unwrap_or(0);
        (1..steps).all(|n| {
            let t = n as f32 / steps as f32;
            !self.is_rock([0, 1, 2].map(|k| a[k] + ((b[k] - a[k]) as f32 * t).round() as i32))
        })
    }
}

/// A cell of a room.
struct Spot {
    cell: Cell,
    /// The distance to the closest wall.
    space: i32,
    /// Whether a light could hang here.
    high: bool,
}

fn spot(grid: &Grid, cell: Cell) -> Option<Spot> {
    if grid.cells[grid.at(cell)] != AIR {
        return None;
    }
    let up = grid.wall(cell, [0, 0, 1], 2 * WALLS)?;
    let ways = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]];
    let walls: Vec<i32> =
        ways.iter().filter_map(|&[x, y]| grid.wall(cell, [x, y, 0], WALLS)).collect();
    if walls.len() < CLOSED {
        return None;
    }
    let down = grid.wall(cell, [0, 0, -1], 2 * WALLS).unwrap_or(2 * WALLS);
    let share = down as f32 / (up + down) as f32;
    let near = STEP as f32 / (up + down) as f32;
    Some(Spot {
        cell,
        space: walls.into_iter().min().unwrap_or(0),
        high: up > 1 && (share - HEIGHT).abs() <= near,
    })
}

/// Where lights are missing. `lights` are those that the map has, and `units`
/// is the size of a Torque unit.
pub fn lamps(
    solids: &[Solid],
    ground: Option<&Ground>,
    bounds: (V3, V3),
    spawns: &[V3],
    lights: &[Lamp],
    units: f32,
) -> Vec<Lamp> {
    let mut grid = Grid::new(solids, ground, bounds, units);
    grid.open(spawns);
    let [w, d, h] = grid.size;
    let mut spots: Vec<Spot> = (0..h / STEP)
        .into_par_iter()
        .flat_map_iter(|z| {
            let grid = &grid;
            (0..d / STEP).flat_map(move |y| {
                (0..w / STEP).filter_map(move |x| spot(grid, [x * STEP, y * STEP, z * STEP]))
            })
        })
        .collect();
    // the widest places first, which are the middles of the rooms
    spots.sort_by_key(|s| std::cmp::Reverse(s.space));
    let mut near: std::collections::HashMap<Cell, Vec<usize>> = std::collections::HashMap::new();
    let block = |cell: Cell, by: i32| cell.map(|v| v.div_euclid(by));
    for (i, spot) in spots.iter().enumerate() {
        near.entry(block(spot.cell, LIT)).or_default().push(i);
    }
    let mut dark = vec![true; spots.len()];
    let reached = |from: Cell, far: i32, dark: &[bool]| -> Vec<(usize, i32)> {
        let around = far / LIT + 1;
        let [bx, by, bz] = block(from, LIT);
        let blocks = (-around..=around).flat_map(|z| {
            (-around..=around).flat_map(move |y| {
                (-around..=around).map(move |x| [bx + x, by + y, bz + z])
            })
        });
        let all: Vec<usize> = blocks.filter_map(|b| near.get(&b)).flatten().copied().collect();
        all.into_par_iter()
            .filter(|&i| dark[i])
            .filter_map(|i| {
                let to = spots[i].cell;
                let far2 = (0..3).map(|k| (to[k] - from[k]).pow(2)).sum::<i32>();
                (far2 <= far * far && grid.sees(from, to)).then_some((i, far2))
            })
            .collect()
    };
    for light in lights {
        let far = ((light.radius / grid.side) as i32).clamp(1, LIT_WIDE);
        for (i, _) in reached(grid.cell(light.at), far, &dark) {
            dark[i] = false;
        }
    }
    let mut out = vec![];
    for i in 0..spots.len() {
        if !dark[i] || !spots[i].high {
            continue;
        }
        let at = grid.middle(spots[i].cell);
        let away = |lamp: &Lamp| length(sub(lamp.at, at)) / lamp.radius;
        if out.iter().any(|l| away(l) < BRIGHT)
            || out.iter().filter(|l| away(l) < 1.0).count() >= OVERLAP
        {
            continue;
        }
        let reach = (2 * spots[i].space).clamp(LIT, LIT_WIDE);
        let seen = reached(spots[i].cell, reach, &dark);
        if seen.len() < WORTH {
            continue;
        }
        let far = seen.iter().map(|s| s.1).max().unwrap_or(0) as f32;
        seen.iter().for_each(|&(i, _)| dark[i] = false);
        out.push(Lamp {
            at,
            radius: (far.sqrt() * 1.2).max(8.0) * grid.side,
        });
        if out.len() == MOST {
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blmap::interior::tests::block;

    /// A room of 20 by 16 by 10 Torque units, with walls 1 thick.
    fn house(door: bool, roof: bool) -> Vec<Solid> {
        let wall = |min: V3, max: V3| block(min.map(|v| v * 20.0), max.map(|v| v * 20.0), 0.0);
        let mut out = vec![
            wall([-11.0, -9.0, -1.0], [11.0, 9.0, 0.0]),
            wall([-11.0, -9.0, 0.0], [-10.0, 9.0, 10.0]),
            wall([-10.0, -9.0, 0.0], [10.0, -8.0, 10.0]),
            wall([-10.0, 8.0, 0.0], [10.0, 9.0, 10.0]),
            wall([10.0, -9.0, 0.0], [11.0, if door { -2.0 } else { 9.0 }, 10.0]),
        ];
        if door {
            out.push(wall([10.0, 2.0, 0.0], [11.0, 9.0, 10.0]));
            out.push(wall([10.0, -2.0, 6.0], [11.0, 2.0, 10.0]));
        }
        if roof {
            out.push(wall([-11.0, -9.0, 10.0], [11.0, 9.0, 11.0]));
        }
        out
    }

    fn found(solids: &[Solid], spawns: &[V3], lights: &[Lamp]) -> Vec<Lamp> {
        let bounds = ([-220.0, -180.0, -20.0], [220.0, 180.0, 220.0]);
        lamps(solids, None, bounds, spawns, lights, 20.0)
    }

    #[test]
    fn a_dark_room_gets_a_light_in_its_middle() {
        let lamps = found(&house(true, true), &[], &[]);
        assert_eq!(lamps.len(), 1, "{lamps:?}");
        let [x, y, z] = lamps[0].at;
        assert!(x.abs() < 100.0 && y.abs() < 80.0 && (100.0..180.0).contains(&z), "{lamps:?}");
        assert!(lamps[0].radius >= 200.0);
    }

    #[test]
    fn open_sealed_and_lit_rooms_get_none() {
        assert!(found(&house(true, false), &[], &[]).is_empty(), "the sky is open");
        assert!(found(&house(false, true), &[], &[]).is_empty(), "nobody can get in");
        assert_eq!(found(&house(false, true), &[[0.0, 0.0, 0.0]], &[]).len(), 1, "a player is in");
        let lit = Lamp { at: [0.0, 0.0, 140.0], radius: 400.0 };
        assert!(found(&house(true, true), &[], &[lit]).is_empty());
    }
}
