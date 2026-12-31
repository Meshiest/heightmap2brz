//! Torque's shapes (`.dts`), such as trees and window panes: glass becomes
//! glass bricks, and everything else thin plates of voxels.

use std::{collections::HashMap, sync::Arc};

use brdb::{
    BString, Brick, BrickSize, BrickType, Collision, Color, Position,
    assets::{
        bricks::PB_DEFAULT_MICRO_BRICK,
        materials::{GLASS, PLASTIC},
    },
};
use torque_shapes::{dts, instance::ShapeInstance, shape::Shape};

use super::{
    files::{Files, folder_of},
    interior::{Face, Solid},
    math::{Placement, V3, cross, normalize, sub},
    palette::srgb,
    textures::{Texture, Textures},
    voxel::VOXEL,
};

/// The longest side of a piece of a leaf that is there or not as a whole.
const LEAF: f32 = 1.5 * VOXEL;
/// How often a triangle is cut in two for that.
const CUTS: u32 = 12;
/// How opaque a piece of a leaf has to be.
const OPAQUE: f32 = 0.4;
/// How far a plate reaches past its triangle, so that narrow ones meet.
const EDGE: f32 = 8.0;
/// The most work for one shape, to end with one that is broken.
const BUDGET: u64 = 1 << 30;
/// The height of the rows in which a blind's slats are looked for.
const ROW: f32 = 2.0;
/// Half the longest side of a glass brick.
const GLASS_HALF: f32 = 400.0;
/// `TSMaterialList::Translucent`
const TRANSLUCENT: u32 = 4;

/// The triangles of one material at rest, in the shape's own space.
struct Part {
    texture: Arc<Texture>,
    leaf: bool,
    glass: bool,
    triangles: Vec<([V3; 3], [[f32; 2]; 3])>,
}

/// A shape's most detailed look.
pub struct Model(Vec<Part>);

/// What placing a shape makes.
#[derive(Default)]
pub struct Placed {
    pub shells: Vec<Solid>,
    pub faces: Vec<Face>,
    pub bricks: Vec<Brick>,
    /// Panes of glass that stand at an angle that bricks can't have.
    pub tilted: usize,
}

pub fn read(
    files: &mut Files,
    textures: &mut Textures,
    path: &str,
    missing: [f32; 3],
) -> Option<Model> {
    let bytes = files.read(path)?;
    let spent = std::cell::Cell::new(0u64);
    let mut charge = |n: u64| {
        spent.set(spent.get().saturating_add(n));
        spent.get() <= BUDGET
    };
    let model = dts::parse(&bytes, &mut charge)
        .inspect_err(|e| log::warn!("{path}: {e:?}"))
        .ok()?;
    let pose = ShapeInstance::new(&model.shape, &mut charge).ok()?;
    let mut parts: HashMap<usize, Part> = HashMap::new();
    for (object, mesh) in meshes(&model.shape) {
        let (Some(Some(mesh)), Some(Some(render))) =
            (model.shape.meshes.get(mesh), model.render.get(mesh))
        else {
            continue;
        };
        let node = usize::try_from(model.shape.objects[object].node).ok();
        let node = node.and_then(|n| pose.node_transform(n));
        let place = |p: V3| {
            node.map_or(p, |m| {
                [0, 4, 8].map(|r| m[r] * p[0] + m[r + 1] * p[1] + m[r + 2] * p[2] + m[r + 3])
            })
        };
        for primitive in &mesh.primitives {
            // the top bits say how the triangles are listed
            let material = (primitive.material & 0x0fff_ffff) as usize;
            if primitive.material & 0x1000_0000 != 0 {
                continue;
            }
            let start = primitive.start as usize;
            let Some(list) = mesh.indices.get(start..start + primitive.num_elements as usize)
            else {
                continue;
            };
            let triangles = triangles(list, primitive.material >> 30).filter_map(|t| {
                let corner = |i: u16| Some(place(*mesh.verts().get(i as usize)?));
                let uv = |i: u16| Some(*render.tverts.get(i as usize).unwrap_or(&[0.0; 2]));
                Some((
                    [corner(t[0])?, corner(t[1])?, corner(t[2])?],
                    [uv(t[0])?, uv(t[1])?, uv(t[2])?],
                ))
            });
            let part = parts.entry(material).or_insert_with(|| {
                let named = model.shape.materials.get(material);
                let name = named.and_then(|m| m.name.as_deref()).unwrap_or_default();
                let name = String::from_utf8_lossy(name);
                let texture = textures.find(files, &name, folder_of(path), &[]);
                let see_through = named.is_some_and(|m| m.flags & TRANSLUCENT != 0);
                let glass = see_through && texture.as_ref().is_some_and(|t| t.is_glass());
                Part {
                    glass,
                    leaf: see_through && texture.is_some(),
                    texture: texture.unwrap_or_else(|| Arc::new(Texture::solid(missing))),
                    triangles: vec![],
                }
            });
            part.triangles.extend(triangles);
        }
    }
    let mut parts: Vec<_> = parts.into_iter().collect();
    parts.sort_unstable_by_key(|(material, _)| *material);
    Some(Model(parts.into_iter().map(|(_, part)| part).collect()))
}

/// The objects of the shape's most detailed level, each with its mesh.
fn meshes(shape: &Shape) -> Vec<(usize, usize)> {
    let best = shape
        .details
        .iter()
        .filter(|d| d.sub_shape >= 0 && d.size >= 0.0)
        .max_by(|a, b| a.size.total_cmp(&b.size));
    let Some(detail) = best else {
        return vec![];
    };
    let Some(part) = shape.sub_shapes.get(detail.sub_shape as usize) else {
        return vec![];
    };
    let from = part.first_object.max(0) as usize;
    let to = from.saturating_add(part.num_objects.max(0) as usize).min(shape.objects.len());
    (from..to)
        .filter_map(|i| {
            let object = &shape.objects[i];
            let level = detail.object_detail;
            let has = level >= 0 && level < object.num_meshes;
            let mesh = usize::try_from(object.start_mesh_index.checked_add(level)?).ok()?;
            has.then_some((i, mesh))
        })
        .collect()
}

/// The triangles of an index list: separate ones, or a strip or a fan.
fn triangles(list: &[u16], kind: u32) -> impl Iterator<Item = [u16; 3]> {
    let count = if kind == 0 { list.len() / 3 } else { list.len().saturating_sub(2) };
    (0..count).map(move |i| match kind {
        0 => [list[i * 3], list[i * 3 + 1], list[i * 3 + 2]],
        1 if i % 2 == 1 => [list[i + 1], list[i], list[i + 2]],
        1 => [list[i], list[i + 1], list[i + 2]],
        _ => [list[0], list[i + 1], list[i + 2]],
    })
    .filter(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2])
}

impl Model {
    pub fn place(&self, placement: &Placement, thickness: f32) -> Placed {
        let mut out = Placed::default();
        for part in &self.0 {
            let mut faces = vec![];
            for (points, uv) in &part.triangles {
                let points = points.map(|p| placement.point(p));
                // the change of axes turns the corners the other way round
                let across = cross(sub(points[2], points[0]), sub(points[1], points[0]));
                let Some(normal) = normalize(across) else {
                    continue;
                };
                faces.extend(Face::new(points, *uv, normal, &part.texture));
            }
            if part.leaf && !part.glass {
                if let Some(blinds) = pane(&faces).and_then(|(min, max)| slats(&faces, min, max)) {
                    out.bricks.extend(blinds);
                    continue;
                }
            }
            if part.glass {
                let panes = panes(&faces);
                out.tilted += usize::from(panes.is_empty());
                for (min, max) in panes {
                    glass(min, max, part.texture.average(), &mut out.bricks);
                }
                continue;
            }
            for face in faces {
                let mut pieces = vec![];
                if part.leaf {
                    face.cut(LEAF, CUTS, OPAQUE, &mut pieces);
                } else {
                    pieces.push(face);
                }
                out.shells.extend(pieces.iter().filter_map(|p| p.shell(EDGE, thickness)));
                out.faces.extend(pieces);
            }
        }
        out
    }
}

/// The box of some faces that all lie along the axes.
fn pane(faces: &[Face]) -> Option<(V3, V3)> {
    let level = |f: &Face| f.normal.iter().any(|v| v.abs() > 0.999);
    let points = || faces.iter().flat_map(|f| f.points);
    let first = points().next()?;
    faces.iter().all(level).then(|| {
        points().fold((first, first), |(min, max), p| {
            ([0, 1, 2].map(|k| min[k].min(p[k])), [0, 1, 2].map(|k| max[k].max(p[k])))
        })
    })
}

/// The boxes of the panes that some faces are, or none when they don't all lie
/// along the axes. What is between two panes stays empty.
fn panes(faces: &[Face]) -> Vec<(V3, V3)> {
    let Some((min, max)) = pane(faces) else {
        return vec![];
    };
    if (0..3).any(|k| max[k] - min[k] <= VOXEL) {
        return vec![(min, max)];
    }
    let mut out = vec![];
    for k in 0..3 {
        let mut level: Vec<&Face> = faces.iter().filter(|f| f.normal[k].abs() > 0.999).collect();
        level.sort_by(|a, b| a.points[0][k].total_cmp(&b.points[0][k]));
        // the two sides of one pane are close together
        for sides in level.chunk_by(|a, b| b.points[0][k] - a.points[0][k] <= VOXEL) {
            let points = || sides.iter().flat_map(|f| f.points);
            out.push((
                points().fold([f32::MAX; 3], |m, p| [0, 1, 2].map(|k| m[k].min(p[k]))),
                points().fold([f32::MIN; 3], |m, p| [0, 1, 2].map(|k| m[k].max(p[k]))),
            ));
        }
    }
    out
}

/// The bricks of a blind: an upright sheet with level slats and gaps between
/// them, which are too thin for voxels. `None` when the sheet is no blind.
fn slats(faces: &[Face], min: V3, max: V3) -> Option<Vec<Brick>> {
    let along = if max[0] - min[0] > max[1] - min[1] { 0 } else { 1 };
    // leaves that cross each other are no sheet
    if max[1 - along] - min[1 - along] > VOXEL {
        return None;
    }
    let face_at = |p: V3| faces.iter().min_by(|a, b| a.closest(p).0.total_cmp(&b.closest(p).0));
    let rows = (max[2] - min[2]).floor();
    if !(ROW * 8.0..=8000.0).contains(&rows) {
        return None;
    }
    let point = |z: f32, across: f32| {
        let mut p = [min[0], min[1], z];
        p[along] += (max[along] - min[along]) * across;
        p
    };
    let mut opaque = vec![];
    let mut z = min[2];
    while z < max[2] {
        let each = [0.13, 0.31, 0.47, 0.68, 0.89].map(|across| {
            let p = point(z + ROW / 2.0, across);
            face_at(p).map_or(0.0, |f| f.opacity_at(p))
        });
        opaque.push(each.iter().sum::<f32>() / each.len() as f32);
        z += ROW;
    }
    let mean = opaque.iter().sum::<f32>() / opaque.len() as f32;
    let mut out = vec![];
    let mut from = 0;
    for row in opaque.chunk_by(|a, b| (*a > mean) == (*b > mean)) {
        let to = from + row.len();
        if row[0] > mean {
            let mut low = point(min[2] + from as f32 * ROW, 0.0);
            let mut high = point((min[2] + to as f32 * ROW).min(max[2]), 1.0);
            let middle = point((low[2] + high[2]) / 2.0, 0.5);
            low[1 - along] = min[1 - along];
            high[1 - along] = max[1 - along];
            let color = face_at(middle)?.color(middle);
            fill(low, high, color, PLASTIC, &mut out);
        }
        from = to;
    }
    let spread = opaque.iter().map(|v| (v - mean).abs()).sum::<f32>() / opaque.len() as f32;
    (spread > 0.08 && (4..=600).contains(&out.len())).then_some(out)
}

fn glass(min: V3, max: V3, color: [f32; 3], out: &mut Vec<Brick>) {
    fill(min, max, color, GLASS, out);
}

/// Fills a box with bricks, none longer than a brick can be.
fn fill(min: V3, max: V3, color: [f32; 3], material: BString, out: &mut Vec<Brick>) {
    let [r, g, b] = srgb(color);
    let count = [0, 1, 2].map(|k| ((max[k] - min[k]) / (2.0 * GLASS_HALF)).ceil().max(1.0) as i32);
    // a pane larger than this is a broken placement
    if count.iter().product::<i32>() > 4096 {
        return;
    }
    let half = [0, 1, 2].map(|k| ((max[k] - min[k]) / count[k] as f32 / 2.0).max(1.0));
    for x in 0..count[0] {
        for y in 0..count[1] {
            for z in 0..count[2] {
                let at = [x, y, z];
                let middle = [0, 1, 2].map(|k| {
                    let all = half[k] * 2.0 * count[k] as f32;
                    let from = (min[k] + max[k]) / 2.0 - all / 2.0;
                    (from + half[k] * (2 * at[k] + 1) as f32).round() as i32
                });
                // rounded up, a brick would reach into the next one
                let half = half.map(|h| h as u16);
                out.push(Brick {
                    asset: BrickType::Procedural {
                        asset: PB_DEFAULT_MICRO_BRICK,
                        size: BrickSize::new(half[0], half[1], half[2]),
                    },
                    position: Position::new(middle[0], middle[1], middle[2]),
                    color: Color { r, g, b },
                    material: material.clone(),
                    collision: Collision::default(),
                    ..Default::default()
                });
            }
        }
    }
}

/// The lowest and highest corner of a brick that can have any size.
pub fn corners(brick: &Brick) -> Option<([i32; 3], [i32; 3])> {
    let BrickType::Procedural { size, .. } = &brick.asset else {
        return None;
    };
    let at = [brick.position.x, brick.position.y, brick.position.z];
    let half = [size.x, size.y, size.z].map(i32::from);
    Some(([0, 1, 2].map(|k| at[k] - half[k]), [0, 1, 2].map(|k| at[k] + half[k])))
}

/// What is left of a brick next to the others, or `None` when nothing is. The
/// game drops both of two bricks that overlap.
pub fn beside(mut brick: Brick, others: &[Brick]) -> Option<Brick> {
    let (mut min, mut max) = corners(&brick)?;
    for (low, high) in others.iter().filter_map(corners) {
        if (0..3).any(|k| min[k] >= high[k] || max[k] <= low[k]) {
            continue;
        }
        // cut it along one axis, on the side that leaves the most
        let share = |k: usize, left: i32| left as f32 / (max[k] - min[k]) as f32;
        let (_, k, below) = (0..3)
            .flat_map(|k| [(share(k, low[k] - min[k]), k, true), (share(k, max[k] - high[k]), k, false)])
            .max_by(|a, b| a.0.total_cmp(&b.0))?;
        if below {
            max[k] = low[k];
        } else {
            min[k] = high[k];
        }
        if max[k] - min[k] < 2 {
            return None;
        }
    }
    let half = [0, 1, 2].map(|k| (max[k] - min[k]) / 2);
    brick.position = Position::new(min[0] + half[0], min[1] + half[1], min[2] + half[2]);
    if let BrickType::Procedural { size, .. } = &mut brick.asset {
        *size = BrickSize::new(half[0] as u16, half[1] as u16, half[2] as u16);
    }
    Some(brick)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_lists_give_triangles_that_face_one_way() {
        let of = |kind| triangles(&[0, 1, 2, 3, 4, 5], kind).collect::<Vec<_>>();
        assert_eq!(of(0), [[0, 1, 2], [3, 4, 5]]);
        assert_eq!(of(1), [[0, 1, 2], [2, 1, 3], [2, 3, 4], [4, 3, 5]]);
        assert_eq!(of(2), [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]]);
        assert_eq!(triangles(&[0, 0], 1).count(), 0);
    }

    #[test]
    fn panes_that_cross_are_cut() {
        let pane = |min: V3, max: V3| {
            let mut out = vec![];
            glass(min, max, [1.0; 3], &mut out);
            out.remove(0)
        };
        let wall = pane([-10.0, -1.0, 0.0], [300.0, 1.0, 100.0]);
        let across = pane([-1.0, -20.0, 0.0], [1.0, 400.0, 100.0]);
        let walls = [wall];
        let cut = beside(across.clone(), &walls).unwrap();
        assert_eq!(corners(&cut), Some(([-1, 1, 0], [1, 399, 100])));
        assert!(beside(walls[0].clone(), &walls).is_none());
        assert_eq!(corners(&beside(across.clone(), &[]).unwrap()), corners(&across));
    }

    #[test]
    fn a_blind_becomes_slats() {
        // upright, 400 wide and 320 high, with a slat every 40
        let rows = [1.0, 1.0, 0.3, 0.3].map(|a| [0.2, 0.0, 0.0, a]);
        let texture = Arc::new(Texture::from_texels(1, 32, rows.repeat(8)));
        let corner = |x: f32, z: f32| ([x, 7.0, z], [x / 400.0, z / 320.0]);
        let [a, b, c, d] =
            [corner(0.0, 0.0), corner(400.0, 0.0), corner(400.0, 320.0), corner(0.0, 320.0)];
        let face = |t: [(V3, [f32; 2]); 3]| {
            Face::new(t.map(|c| c.0), t.map(|c| c.1), [0.0, 1.0, 0.0], &texture).unwrap()
        };
        let faces = [face([a, b, c]), face([a, c, d])];
        let (min, max) = pane(&faces).unwrap();
        let blind = slats(&faces, min, max).unwrap();
        assert_eq!(blind.len(), 8);
        let (low, high) = corners(&blind[0]).unwrap();
        assert!((15..=25).contains(&(high[2] - low[2])) && high[0] - low[0] == 400);
        // and neither are leaves that cross
        assert!(slats(&faces, min, [max[0], max[1] + 300.0, max[2]]).is_none());
        // an even sheet is none
        let even = Arc::new(Texture::solid([0.2; 3]));
        let faces = faces.map(|f| Face::new(f.points, [[0.0; 2]; 3], f.normal, &even).unwrap());
        assert!(slats(&faces, min, max).is_none());
    }

    #[test]
    fn a_glass_case_is_empty() {
        let texture = Arc::new(Texture::solid([0.5; 3]));
        let wall = |y: f32| {
            let points = [[0.0, y, 0.0], [200.0, y, 0.0], [0.0, y, 100.0]];
            Face::new(points, [[0.0; 2]; 3], [0.0, 1.0, 0.0], &texture).unwrap()
        };
        assert_eq!(panes(&[wall(0.0), wall(4.0)]).len(), 1, "two sides of one pane");
        let apart = panes(&[wall(0.0), wall(150.0)]);
        assert_eq!(apart.len(), 2);
        assert!(apart.iter().all(|(min, max)| max[1] == min[1] && max[0] == 200.0));
    }

    fn sheet(leaf: bool, glass: bool) -> Model {
        let corners: [V3; 3] = [[0.0; 3], [10.0, 0.0, 0.0], [0.0, 0.0, 10.0]];
        Model(vec![Part {
            texture: Arc::new(Texture::solid([0.1, 0.5, 0.1])),
            leaf,
            glass,
            triangles: vec![(corners, [[0.0; 2], [1.0, 0.0], [0.0, 1.0]])],
        }])
    }

    #[test]
    fn leaves_are_cut_up_and_glass_becomes_bricks() {
        let level = Placement::new([0.0; 3], [1.0, 0.0, 0.0, 0.0], [1.0; 3], 20.0).unwrap();
        let tilted = Placement::new([0.0; 3], [0.0, 0.0, 1.0, 30.0], [1.0; 3], 20.0).unwrap();
        let whole = sheet(true, false).place(&level, 1.1);
        assert_eq!((whole.faces.len(), whole.shells.len()), (1, 1));
        let mut torn = sheet(true, false);
        let half = vec![[0.1, 0.5, 0.1, 1.0], [0.1, 0.5, 0.1, 0.0]];
        torn.0[0].texture = Arc::new(Texture::from_texels(2, 1, half));
        let torn = torn.place(&level, 1.1);
        assert!(torn.faces.len() > 1);
        assert!(torn.faces.iter().all(|f| f.opacity() >= OPAQUE));
        assert_eq!(sheet(false, false).place(&level, 1.1).faces.len(), 1);
        let pane = sheet(true, true).place(&level, 1.1);
        assert_eq!((pane.bricks.len(), pane.faces.len(), pane.tilted), (1, 0, 0));
        let at = &pane.bricks[0].position;
        assert_eq!((at.x, at.y, at.z), (0, 100, 100));
        assert_eq!(sheet(true, true).place(&tilted, 1.1).tilted, 1);
    }
}
