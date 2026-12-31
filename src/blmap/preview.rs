//! Draws a converted map without the game, from the files that the game
//! would read. It shows shapes and colors, not the game's lighting.

use std::{
    collections::HashMap,
    sync::{Mutex, OnceLock},
};

use brdb::{BrError, TerrainChunk, TerrainChunkCoord, TerrainCube, VoxelCoord};
use image::RgbImage;
use rayon::prelude::*;

use super::{
    interior::Face,
    math::{V3, add, cross, dot, length, mul, normalize, sub},
    palette::{color, srgb},
    terrain::Ground,
    voxel::{ChunkFiles, VOXEL},
};

const CUBE: i32 = 32;
const FAR: f32 = 250_000.0;
/// The distance of a voxel that nothing is stored for, with no ground.
const EMPTY: f32 = 256.0;
const SKY: V3 = [0.45, 0.65, 0.95];
const SUN: V3 = [0.45, 0.3, 0.84];

/// Voxels this far from every surface are only good for skipping them.
const AWAY: i16 = 2 * VOXEL as i16;
/// The distance of a voxel, or of a whole block, that nothing is stored for.
const NONE: i16 = i16::MIN;
/// A block that is well inside of a solid.
const DEEP: i16 = NONE + 1;

/// A cube's distances and paints, in blocks of 4 by 4 by 4 voxels. Most are
/// away from every surface, and keep one distance for all of their voxels.
struct Voxels {
    /// The least distance of a block that is away, or the place of its voxels
    /// below zero: `!index`.
    blocks: Box<[i16; 512]>,
    near: Box<[([i16; 64], [u8; 64])]>,
}

impl Voxels {
    /// The distance and paint of a voxel, or `None` when nothing is stored.
    fn get(&self, [x, y, z]: [usize; 3]) -> Option<(f32, u8)> {
        let block = self.blocks[(x / 4 * 8 + y / 4) * 8 + z / 4];
        let (distances, paints) = match block {
            NONE => return None,
            DEEP => return Some((-AWAY as f32, 0)),
            0.. => return Some((block as f32, 0)),
            _ => &self.near[!block as usize],
        };
        let i = (x % 4 * 4 + y % 4) * 4 + z % 4;
        (distances[i] != NONE).then(|| (distances[i] as f32, paints[i]))
    }
}

/// A cube of a file, which is dropped for its voxels when one is needed.
struct Stored {
    packed: Mutex<Option<TerrainCube>>,
    voxels: OnceLock<Voxels>,
}

impl Stored {
    fn voxels(&self) -> &Voxels {
        self.voxels.get_or_init(|| decode(self.packed.lock().ok().and_then(|mut c| c.take())))
    }
}

/// The voxels of a map's files over its ground.
pub struct Field<'a> {
    cubes: HashMap<[i32; 3], Stored>,
    ground: Option<&'a Ground>,
    water: Option<f32>,
}

#[derive(Debug, Clone, Copy)]
pub struct Camera {
    pub from: V3,
    pub to: V3,
}

impl Camera {
    /// A look at a box from above one of its corners.
    pub fn over((min, max): (V3, V3)) -> Self {
        let middle = mul(add(min, max), 0.5);
        let size = (0..3).map(|k| max[k] - min[k]).fold(0.0, f32::max);
        Self {
            from: add(middle, mul([-0.62, -0.75, 0.55], size)),
            to: middle,
        }
    }
}

impl<'a> Field<'a> {
    pub fn new(
        files: &ChunkFiles,
        ground: Option<&'a Ground>,
        water: Option<f32>,
    ) -> Result<Self, BrError> {
        let mut cubes = HashMap::new();
        for (name, bytes) in files {
            let Some(at) = name.strip_prefix("Chunks/").and_then(chunk_of) else {
                continue;
            };
            for cube in TerrainChunk::from_bytes(bytes)?.cubes() {
                let v = VoxelCoord::from_parts(at, cube.pos(), [0; 3]);
                let key = [v.x, v.y, v.z].map(|v| v.div_euclid(CUBE));
                let packed = Mutex::new(Some(cube.clone()));
                cubes.insert(key, Stored { packed, voxels: OnceLock::new() });
            }
        }
        Ok(Self { cubes, ground, water })
    }

    /// The stored distance and paint of a voxel.
    pub fn voxel(&self, v: [i32; 3]) -> Option<(f32, u8)> {
        let cube = self.cubes.get(&v.map(|v| v.div_euclid(CUBE)))?;
        cube.voxels().get(v.map(|v| v.rem_euclid(CUBE) as usize))
    }

    fn at_voxel(&self, v: [i32; 3]) -> f32 {
        if let Some((distance, _)) = self.voxel(v) {
            return distance;
        }
        let [x, y, z] = v.map(|v| v as f32 * VOXEL);
        // half, as the ground can be steep, and no more than the stored
        // distances around it, or a ray would jump over what they show
        self.ground.map_or(EMPTY, |g| ((z - g.height(x, y)) * 0.5).min(EMPTY))
    }

    /// The distance at any point, between those of the voxels around it.
    pub fn distance(&self, p: V3) -> f32 {
        let at = p.map(|v| v / VOXEL);
        let from = at.map(|v| v.floor() as i32);
        let t = [0, 1, 2].map(|k| at[k] - from[k] as f32);
        (0..8)
            .map(|i| {
                let corner = [i & 1, i >> 1 & 1, i >> 2 & 1];
                let weight: f32 = (0..3)
                    .map(|k| if corner[k] == 1 { t[k] } else { 1.0 - t[k] })
                    .product();
                let v = [0, 1, 2].map(|k| from[k] + corner[k]);
                if weight > 0.0 { weight * self.at_voxel(v) } else { 0.0 }
            })
            .sum()
    }

    /// How far a ray can go from a point without missing a surface, or 0 at
    /// one.
    fn stride(&self, p: V3, along: V3) -> f32 {
        let at = p.map(|v| (v / VOXEL / CUBE as f32).floor());
        if self.cubes.contains_key(&at.map(|v| v as i32)) {
            let d = self.distance(p);
            return if d <= 0.0 { 0.0 } else { (d * 0.8).max(4.0) };
        }
        // nothing is stored before the end of this cube
        let end = (0..3)
            .map(|k| {
                let side = (at[k] + if along[k] > 0.0 { 1.0 } else { 0.0 }) * VOXEL * CUBE as f32;
                if along[k] == 0.0 { f32::MAX } else { (side - p[k]) / along[k] }
            })
            .fold(f32::MAX, f32::min);
        match self.ground.map(|g| (p[2] - g.height(p[0], p[1])) * 0.5) {
            Some(d) if d <= 0.0 => 0.0,
            Some(d) => end.max(0.0).min(d) + 4.0,
            None => end.max(0.0) + 4.0,
        }
    }

    /// The first surface that a ray meets, and how far it is.
    pub fn hit(&self, from: V3, along: V3) -> Option<(V3, f32)> {
        let mut t = 0.0;
        let mut last = 0.0;
        while t < FAR {
            let d = self.stride(add(from, mul(along, t)), along);
            if d == 0.0 {
                let (mut low, mut high) = (last, t);
                for _ in 0..8 {
                    let middle = (low + high) / 2.0;
                    if self.distance(add(from, mul(along, middle))) <= 0.0 {
                        high = middle;
                    } else {
                        low = middle;
                    }
                }
                return Some((add(from, mul(along, high)), high));
            }
            last = t;
            t += d;
        }
        None
    }

    /// How far the drawn faces are from the surface, in units: the median and
    /// the distance that 95 of 100 are within. Each is measured from the front
    /// of its middle. A face with a solid in front of it has no surface.
    pub fn error(&self, faces: &[Face]) -> Option<(f32, f32)> {
        const REACH: f32 = 1.5 * VOXEL;
        let mut all: Vec<f32> = faces
            .par_iter()
            .filter_map(|f| {
                let from = add(f.center(), mul(f.normal, REACH));
                if self.distance(from) <= 0.0 {
                    return None;
                }
                let steps = 2 * REACH as i32;
                let met = (0..steps).find(|&t| {
                    self.distance(sub(from, mul(f.normal, t as f32))) <= 0.0
                });
                Some((met.unwrap_or(steps) as f32 - REACH).abs())
            })
            .collect();
        all.sort_unstable_by(f32::total_cmp);
        Some((*all.get(all.len() / 2)?, *all.get(all.len() * 95 / 100)?))
    }

    fn surface(&self, p: V3) -> V3 {
        let near = p.map(|v| (v / VOXEL).floor() as i32);
        let painted = (0..8)
            .filter_map(|i| {
                let v = [near[0] + (i & 1), near[1] + (i >> 1 & 1), near[2] + (i >> 2 & 1)];
                let (_, paint) = self.voxel(v).filter(|v| v.1 > 0)?;
                let away = sub(p, v.map(|v| v as f32 * VOXEL));
                Some((dot(away, away), paint))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0));
        if let Some((_, paint)) = painted {
            return color(paint);
        }
        let Some(ground) = self.ground else {
            return [0.3; 3];
        };
        let colors = ground.colors(p[0], p[1]);
        let spot = [p[0], p[1]].map(|v| (v / 40.0).floor() as i32);
        let pick = spot[0].wrapping_mul(73_856_093) ^ spot[1].wrapping_mul(19_349_663);
        colors[(pick >> 7).rem_euclid(colors.len() as i32) as usize]
    }

    pub fn draw(&self, camera: Camera, width: u32, height: u32) -> RgbImage {
        let forward = normalize(sub(camera.to, camera.from)).unwrap_or([1.0, 0.0, 0.0]);
        // the game's axes are left-handed, so this is the right side
        let right = normalize(cross([0.0, 0.0, 1.0], forward)).unwrap_or([0.0, 1.0, 0.0]);
        let up = cross(forward, right);
        // what the camera looks at stays clear
        let haze = 6.0 * length(sub(camera.to, camera.from)).max(8000.0);
        let mut out = RgbImage::new(width, height);
        out.par_chunks_mut(3).enumerate().for_each(|(i, pixel)| {
            let (x, y) = (i as u32 % width, i as u32 / width);
            let sx = (x as f32 + 0.5 - width as f32 / 2.0) / height as f32 * 1.3;
            let sy = (height as f32 / 2.0 - y as f32 - 0.5) / height as f32 * 1.3;
            let ray = add(forward, add(mul(right, sx), mul(up, sy)));
            let seen = self.look(camera.from, normalize(ray).unwrap_or(forward), haze);
            pixel.copy_from_slice(&srgb(seen));
        });
        out
    }

    fn look(&self, from: V3, along: V3, haze: f32) -> V3 {
        let hit = self.hit(from, along);
        let mut seen = SKY;
        if let Some((p, t)) = hit {
            let slope = [0, 1, 2].map(|k| {
                let mut step = [0.0; 3];
                step[k] = 8.0;
                self.distance(add(p, step)) - self.distance(sub(p, step))
            });
            let n = normalize(slope).unwrap_or([0.0, 0.0, 1.0]);
            let start = add(p, mul(n, 24.0));
            let sun = dot(n, SUN).max(0.0);
            let lit = sun > 0.0 && self.shadow(start);
            let light = 0.35 + 0.15 * n[2] + if lit { 0.8 * sun } else { 0.0 };
            seen = mul(self.surface(p), light);
            let fog = 1.0 - (-t / haze).exp();
            seen = add(mul(seen, 1.0 - fog), mul(SKY, fog));
        }
        if let Some(water) = self.water {
            let t = (water - from[2]) / along[2];
            if t > 0.0 && t < FAR && hit.is_none_or(|h| h.1 > t) {
                seen = add(mul(seen, 0.4), mul([0.02, 0.12, 0.2], 0.6));
            }
        }
        seen
    }

    fn shadow(&self, from: V3) -> bool {
        let mut t = 0.0;
        while t < 8000.0 {
            let d = self.stride(add(from, mul(SUN, t)), SUN);
            if d == 0.0 {
                return false;
            }
            t += d.max(16.0);
        }
        true
    }
}

fn decode(cube: Option<TerrainCube>) -> Voxels {
    let mut blocks = Box::new([0; 512]);
    let mut near = vec![];
    let voxels = cube.as_ref().and_then(|c| c.voxels().ok());
    for (b, block) in blocks.iter_mut().enumerate() {
        let from = [b / 64, b / 8 % 8, b % 8].map(|v| v * 4);
        let at = |i: usize| {
            let offset = [i / 16, i / 4 % 4, i % 4];
            [0, 1, 2].map(|k| (from[k] + offset[k]) as u8)
        };
        let distances: [i16; 64] = std::array::from_fn(|i| {
            voxels.and_then(|v| v.sample(at(i))).map_or(NONE, |s| s.distance() as i16)
        });
        let least = distances.into_iter().min().unwrap_or(NONE);
        *block = if least >= AWAY {
            least
        } else if distances.iter().all(|&d| d == NONE) {
            NONE
        } else if distances.iter().all(|&d| d != NONE && d <= -AWAY) {
            DEEP
        } else {
            near.push((distances, std::array::from_fn(|i| voxels.map_or(0, |v| v.extra(at(i)).a))));
            !(near.len() as i16 - 1)
        };
    }
    Voxels { blocks, near: near.into() }
}

/// The chunk of a file name such as `1_-2_0.bin`.
fn chunk_of(name: &str) -> Option<TerrainChunkCoord> {
    let mut parts = name.trim_end_matches(".bin").split('_').map(|p| p.parse().ok());
    let coord = TerrainChunkCoord::new(parts.next()??, parts.next()??, parts.next()??);
    (coord.file_name() == name).then_some(coord)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blmap::{
        interior::tests::block,
        voxel::{Look, Scene},
    };

    #[test]
    fn rays_meet_a_block_where_it_is() {
        let solids = [block([-300.0, -200.0, 40.0], [313.0, 200.0, 477.0], 1.1)];
        let scene = Scene {
            solids: &solids,
            shells: &[],
            faces: &[],
            rooms: &[],
            ground: None,
            body: None,
            band: 512.0,
            look: Look::Smooth,
        };
        let files = scene.files(|_, _| {}).unwrap();
        let field = Field::new(&files, None, None).unwrap();
        let (top, _) = field.hit([17.0, 5.0, 3000.0], [0.0, 0.0, -1.0]).unwrap();
        assert!((top[2] - 477.0).abs() < 1.0, "{top:?}");
        let (side, _) = field.hit([3000.0, 5.0, 200.0], [-1.0, 0.0, 0.0]).unwrap();
        assert!((side[0] - 314.0).abs() < 1.0, "{side:?}");
        assert!(field.hit([3000.0, 5.0, 900.0], [-1.0, 0.0, 0.0]).is_none());
    }
}
