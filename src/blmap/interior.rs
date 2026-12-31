//! A Torque interior (`.dif`) as solids and painted faces in the world.

use std::sync::Arc;

use rayon::prelude::*;
use torque_mapcore::{
    collision::{ConvexSet, HullRange},
    geometry::Surfaces,
};
use torque_maps::dif::{BspChild, BspNode, Interior, PLANE_FLIPPED};

use super::{
    math::{V3, add, cross, dot, length, mul, normalize, sub},
    math::{Placement, closest_on_triangle},
    textures::Texture,
    voxel::VOXEL,
};

/// How far every solid is grown, so that two that touch leave no gap.
const GROW: f32 = 1.0;
/// Two sides that meet are sharp when the cosine between them is below this:
/// the solid's angle there is less than 60 degrees.
const SHARP: f32 = -0.5;

/// A plane that a solid is behind: the points with `normal . p <= at`.
#[derive(Debug, Clone, Copy)]
pub struct Side {
    pub normal: V3,
    pub at: f32,
}

/// A convex solid in Brickadia units.
#[derive(Debug, Clone)]
pub struct Solid {
    pub sides: Vec<Side>,
    pub min: V3,
    pub max: V3,
    /// How far the first sides moved out to make it thick enough.
    grown: Vec<f32>,
}

/// Planes that cut the sharp edges off, for a solid that has any. Moving the
/// two sides of a thin wedge out moves the edge between them much farther.
fn bevels(points: &[V3], planes: &[Side], margin: f32) -> Vec<Side> {
    let reach = |n: V3| points.iter().map(|&p| dot(p, n)).fold(f32::MIN, f32::max);
    let on: Vec<Vec<bool>> = planes
        .iter()
        .map(|s| {
            let top = reach(s.normal);
            points.iter().map(|&p| dot(p, s.normal) > top - 0.5).collect()
        })
        .collect();
    let mut normals = vec![];
    for (a, first) in planes.iter().enumerate() {
        for (b, second) in planes.iter().enumerate().skip(a + 1) {
            let sharp = dot(first.normal, second.normal) < SHARP;
            if sharp && on[a].iter().zip(&on[b]).any(|(a, b)| *a && *b) {
                normals.extend(normalize(add(first.normal, second.normal)));
            }
        }
    }
    if normals.is_empty() {
        return vec![];
    }
    for k in 0..3 {
        for way in [1.0, -1.0] {
            let mut normal = [0.0; 3];
            normal[k] = way;
            normals.push(normal);
        }
    }
    let side = |normal| Side { normal, at: reach(normal) + margin };
    normals.into_iter().map(side).collect()
}

impl Solid {
    /// The solid around `points` with these outward planes. It is grown to at
    /// least `thickness` voxels where two of its sides face away from each
    /// other, because a thinner one would fall between the voxels.
    pub fn new(points: &[V3], planes: &[Side], thickness: f32) -> Option<Self> {
        let first = *points.first()?;
        let mut sides: Vec<Side> = planes.to_vec();
        let mut grown = vec![0.0; planes.len()];
        for (k, side) in planes.iter().enumerate() {
            let n = side.normal;
            let opposite = planes.iter().any(|o| dot(o.normal, n) < -0.99);
            let along = |p: &V3| dot(*p, n);
            let far = points.iter().map(along).fold(f32::MAX, f32::min);
            let width = side.at - far;
            // enough that the field between its voxels stays inside: a side
            // that faces no axis needs almost as much as one that does
            let need = thickness * VOXEL * n.iter().fold(0.87f32, |m, v| m.max(v.abs()));
            let grow = if opposite && width < need {
                // floors keep their tops, and walls grow on both sides
                match n[2] {
                    z if z > 0.7 => 0.0,
                    z if z < -0.7 => need - width,
                    _ => (need - width) / 2.0,
                }
            } else {
                0.0
            };
            grown[k] = grow + if n[2] > 0.7 { 0.0 } else { GROW };
            sides[k].at += grown[k];
        }
        let margin = thickness * VOXEL / 2.0 + GROW;
        sides.extend(bevels(points, planes, margin));
        let (mut min, mut max) = (first, first);
        for p in points {
            for k in 0..3 {
                min[k] = min[k].min(p[k]);
                max[k] = max[k].max(p[k]);
            }
        }
        let margin = thickness * VOXEL + GROW;
        let solid = Self {
            sides,
            min: min.map(|v| v - margin),
            max: max.map(|v| v + margin),
            grown,
        };
        let finite = solid.min.iter().chain(&solid.max).all(|v| v.is_finite());
        (solid.sides.len() >= 4 && finite).then_some(solid)
    }

    /// The distance from a point to the farthest side, negative inside. It
    /// changes by at most 1 for each unit.
    pub fn distance(&self, p: V3) -> f32 {
        self.sides
            .iter()
            .map(|s| dot(s.normal, p) - s.at)
            .fold(f32::MIN, f32::max)
    }

    /// `distance`, or any distance past `most` when it is more than that.
    pub fn distance_within(&self, p: V3, most: f32) -> f32 {
        let mut far = f32::MIN;
        for s in &self.sides {
            far = far.max(dot(s.normal, p) - s.at);
            if far > most {
                break;
            }
        }
        far
    }

    /// Whether a point is inside of it as it was before it grew.
    pub fn hides(&self, p: V3) -> bool {
        (0..3).all(|k| self.min[k] < p[k] && p[k] < self.max[k])
            && self.sides.iter().zip(&self.grown).all(|(s, grown)| dot(s.normal, p) < s.at - grown)
    }

    /// How far a point inside can move along `way` before it is outside.
    fn exit(&self, p: V3, way: V3) -> f32 {
        self.sides
            .iter()
            .filter_map(|s| {
                let speed = dot(s.normal, way);
                (speed > 1e-4).then(|| (s.at - dot(s.normal, p)) / speed)
            })
            .fold(f32::MAX, f32::min)
    }

    /// The solid's top when it is a level slab that is at least `side` wide.
    pub fn plate(&self, side: f32) -> Option<f32> {
        let wide = (0..2).all(|k| self.max[k] - self.min[k] >= side);
        let level = |s: &Side| s.normal.iter().any(|v| v.abs() > 0.9999);
        let top = self.sides.iter().find(|s| s.normal[2] > 0.9999)?;
        (wide && self.sides.iter().all(level)).then_some(top.at)
    }

    /// Where the vertical line at x and y is inside.
    pub fn column(&self, x: f32, y: f32) -> Option<(f32, f32)> {
        if x < self.min[0] || x > self.max[0] || y < self.min[1] || y > self.max[1] {
            return None;
        }
        let (mut low, mut high) = (self.min[2], self.max[2]);
        for s in &self.sides {
            let left = s.at - s.normal[0] * x - s.normal[1] * y;
            let nz = s.normal[2];
            if nz > 1e-6 {
                high = high.min(left / nz);
            } else if nz < -1e-6 {
                low = low.max(left / nz);
            } else if left < 0.0 {
                return None;
            }
        }
        (low < high).then_some((low, high))
    }
}

/// How far a point inside is from the outside of all the solids together.
/// Where two of them touch neither's side is a surface, so this looks for the
/// way out along each side's normal, through any solids that follow.
pub fn depth(solids: &[(f32, &Solid)], p: V3) -> f32 {
    let mut least = f32::MAX;
    for (_, solid) in solids {
        if solid.distance(p) > 0.0 {
            continue;
        }
        for side in &solid.sides {
            let way = side.normal;
            let mut gone = side.at - dot(way, p);
            while gone < least {
                let q = add(p, mul(way, gone));
                let further = solids
                    .iter()
                    .filter(|(_, s)| s.distance(q) <= 0.01)
                    .map(|(_, s)| s.exit(q, way))
                    .fold(0.0, f32::max);
                if further < 0.5 {
                    least = gone;
                    break;
                }
                gone += further;
            }
        }
    }
    least
}

/// A drawn triangle in Brickadia units.
#[derive(Clone)]
pub struct Face {
    pub points: [V3; 3],
    pub normal: V3,
    uv: [[f32; 2]; 3],
    texture: Arc<Texture>,
    /// The texels along one voxel.
    texels: f32,
}

impl Face {
    pub fn new(
        points: [V3; 3],
        uv: [[f32; 2]; 3],
        normal: V3,
        texture: &Arc<Texture>,
    ) -> Option<Self> {
        let area = length(cross(sub(points[1], points[0]), sub(points[2], points[0])));
        if !area.is_finite() || area < 1e-3 {
            return None;
        }
        let (w, h) = texture.size();
        let [a, b, c] = uv;
        let covered = ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs()
            * (w * h) as f32;
        Some(Self {
            points,
            normal,
            uv,
            texture: Arc::clone(texture),
            texels: (covered / area).sqrt() * VOXEL,
        })
    }

    /// The closest point of the triangle, and how far it is.
    pub fn closest(&self, p: V3) -> (f32, V3) {
        let q = closest_on_triangle(p, self.points);
        (length(sub(p, q)), q)
    }

    /// The linear color around a point of the triangle.
    pub fn color(&self, p: V3) -> [f32; 3] {
        self.texture.sample(self.uv_at(p), self.texels)
    }

    /// How opaque the texture is at a point of the triangle.
    pub fn opacity_at(&self, p: V3) -> f32 {
        self.texture.opacity(self.uv_at(p), 1.0)
    }

    fn uv_at(&self, p: V3) -> [f32; 2] {
        let [a, b, c] = self.points;
        let whole = cross(sub(b, a), sub(c, a));
        let area = dot(whole, whole);
        let v = dot(cross(sub(p, a), sub(c, a)), whole) / area;
        let w = dot(cross(sub(b, a), sub(p, a)), whole) / area;
        let u = 1.0 - v - w;
        let at = |k: usize| u * self.uv[0][k] + v * self.uv[1][k] + w * self.uv[2][k];
        [at(0), at(1)]
    }

    /// How opaque the texture is in the middle of the triangle.
    pub fn opacity(&self) -> f32 {
        let [a, b, c] = self.uv;
        let middle = [0, 1].map(|k| (a[k] + b[k] + c[k]) / 3.0);
        self.texture.opacity(middle, self.texels)
    }

    /// The triangle cut in two across its longest side while that is longer
    /// than `side`, at most `times` times, without the pieces that are less
    /// than `opaque`. Two halves that are both whole stay one piece. Says
    /// whether nothing was left out.
    pub fn cut(self, side: f32, times: u32, opaque: f32, out: &mut Vec<Face>) -> bool {
        let edge = |k: usize| length(sub(self.points[(k + 1) % 3], self.points[k]));
        let longest = (0..3).max_by(|&a, &b| edge(a).total_cmp(&edge(b))).unwrap_or(0);
        if times == 0 || edge(longest) <= side {
            let keep = self.opacity() >= opaque;
            if keep {
                out.push(self);
            }
            return keep;
        }
        let next = (longest + 1) % 3;
        let (before, mut whole) = (out.len(), true);
        let middle = mul(add(self.points[longest], self.points[next]), 0.5);
        let uv = [0, 1].map(|k| (self.uv[longest][k] + self.uv[next][k]) / 2.0);
        for moved in [longest, next] {
            let mut half = self.clone();
            half.points[moved] = middle;
            half.uv[moved] = uv;
            whole &= half.cut(side, times - 1, opaque, out);
        }
        if whole {
            out.truncate(before);
            out.push(self);
        }
        whole
    }

    /// A plate around the triangle. It reaches `edge` past its sides.
    pub fn shell(&self, edge: f32, thickness: f32) -> Option<Solid> {
        let n = self.normal;
        let at = dot(n, self.points[0]);
        let mut sides = vec![
            Side { normal: n, at },
            Side { normal: mul(n, -1.0), at: -at },
        ];
        for k in 0..3 {
            let (a, b, c) = (self.points[k], self.points[(k + 1) % 3], self.points[(k + 2) % 3]);
            let mut out = normalize(cross(sub(b, a), n))?;
            if dot(out, sub(c, a)) > 0.0 {
                out = mul(out, -1.0);
            }
            sides.push(Side { normal: out, at: dot(out, a) + edge });
        }
        Solid::new(&self.points, &sides, thickness)
    }

    pub fn center(&self) -> V3 {
        let [a, b, c] = self.points;
        mul(add(add(a, b), c), 1.0 / 3.0)
    }
}

/// The parts of an interior that are cut off from the outside.
pub struct Rooms {
    placement: Placement,
    nodes: Vec<BspNode>,
    planes: Vec<Side>,
}

impl Rooms {
    pub fn new(interior: &Interior, placement: Placement) -> Option<Self> {
        // zone 0 is the outside
        (interior.zones.len() > 1).then(|| Self {
            placement,
            nodes: interior.bsp_nodes.clone(),
            planes: interior
                .planes
                .iter()
                .map(|p| Side { normal: p.normal, at: -p.d })
                .collect(),
        })
    }

    pub fn contain(&self, p: V3) -> bool {
        let p = self.placement.local(p);
        let mut at = 0;
        // a broken file could go round in circles
        for _ in 0..self.nodes.len() {
            let Some(node) = self.nodes.get(at as usize) else {
                return false;
            };
            let Some(plane) = self.planes.get((node.plane & !PLANE_FLIPPED) as usize) else {
                return false;
            };
            let front = (dot(plane.normal, p) >= plane.at) != (node.plane & PLANE_FLIPPED != 0);
            match if front { node.front } else { node.back } {
                BspChild::Node(next) => at = next,
                BspChild::Solid(_) => return false,
                BspChild::Empty(zone) => return zone > 0,
            }
        }
        false
    }
}

/// The hulls of an interior, placed, with whether each has a drawn face. One
/// whose numbers point outside the file's lists is left out.
pub fn solids(
    set: &ConvexSet,
    faces: &[Face],
    placement: &Placement,
    thickness: f32,
) -> Vec<(Solid, bool)> {
    let hull_solid = |hull: &HullRange| {
        let from = hull.point_start as usize;
        let refs = set
            .point_refs
            .get(from..from.checked_add(hull.point_count as usize)?)?;
        let points: Vec<V3> = refs
            .iter()
            .map(|&i| set.points.get(i as usize).map(|&p| placement.point(p)))
            .collect::<Option<_>>()?;
        let middle = mul(
            points.iter().fold([0.0; 3], |sum, &p| add(sum, p)),
            1.0 / points.len().max(1) as f32,
        );
        let mut planes: Vec<Side> = vec![];
        for plane in set.plane_refs.get(hull.plane_start as usize..hull.plane_end as usize)? {
            let plane = set.planes.get(plane.index as usize)?;
            let mut normal = placement.normal(plane.normal)?;
            // the file does not always say which way a hull's plane faces
            let on_plane = placement.point(mul(plane.normal, -plane.d));
            if dot(normal, sub(middle, on_plane)) > 0.0 {
                normal = normal.map(|v| -v);
            }
            // a plane that is not on the hull's edge would cut a part of it off
            let at = points.iter().map(|&p| dot(normal, p)).fold(f32::MIN, f32::max);
            planes.push(Side { normal, at });
        }
        let bare = Solid::new(&points, &planes, 0.0)?;
        let drawn = faces.iter().any(|f| bare.distance(f.center()).abs() < 2.0 * GROW);
        Some((Solid::new(&points, &planes, thickness)?, drawn))
    };
    set.hulls.par_iter().filter_map(hull_solid).collect()
}

/// The drawn triangles of an interior, placed. `texture` finds a material's.
pub fn faces(
    surfaces: &Surfaces,
    placement: &Placement,
    mut texture: impl FnMut(&str) -> Arc<Texture>,
) -> Vec<Face> {
    let mut out = vec![];
    for (material, corners) in &surfaces.by_material {
        let texture = texture(material);
        for t in corners.chunks_exact(3) {
            let points = [0, 1, 2].map(|k| placement.point(t[k].0));
            let uv = [0, 1, 2].map(|k| t[k].2);
            let Some(normal) = placement.normal(t[0].1) else {
                continue;
            };
            out.extend(Face::new(points, uv, normal, &texture));
        }
    }
    out
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A box from `min` to `max`.
    pub fn block(min: V3, max: V3, thickness: f32) -> Solid {
        let points: Vec<V3> = (0..8)
            .map(|i| [0, 1, 2].map(|k| if i >> k & 1 == 0 { min[k] } else { max[k] }))
            .collect();
        let sides: Vec<Side> = (0..6)
            .map(|i| {
                let (k, up) = (i / 2, i % 2 == 0);
                let mut normal = [0.0; 3];
                normal[k] = if up { 1.0 } else { -1.0 };
                Side { normal, at: if up { max[k] } else { -min[k] } }
            })
            .collect();
        Solid::new(&points, &sides, thickness).unwrap()
    }

    #[test]
    fn thin_solids_grow_to_a_voxel() {
        let floor = block([0.0; 3], [900.0, 900.0, 4.0], 1.1);
        let (low, high) = floor.column(50.0, 50.0).unwrap();
        assert_eq!(high, 4.0);
        assert!(high - low >= 1.1 * VOXEL);
        let wall = block([100.0, 0.0, 0.0], [110.0, 900.0, 900.0], 1.1);
        let middle = [105.0, 400.0, 400.0];
        assert!(wall.distance(middle) <= -0.55 * VOXEL);
        // it grows by the same on each side
        let at = |x: f32| wall.distance([x, 400.0, 400.0]);
        assert!((at(105.0 - 30.0) - at(105.0 + 30.0)).abs() < 1e-3);
        // thick ones keep their size
        let thick = block([0.0; 3], [100.0; 3], 1.1);
        assert_eq!(thick.distance([50.0, 50.0, 100.0]), 0.0);
    }

    #[test]
    fn thin_wedges_get_no_spikes() {
        // 400 wide, 100 high, and from 8 thick to nothing at the top
        let points: Vec<V3> = [[0.0, 0.0], [8.0, 0.0], [0.0, 100.0]]
            .iter()
            .flat_map(|&[y, z]| [[0.0, y, z], [400.0, y, z]])
            .collect();
        let slope = normalize([0.0, 100.0, 8.0]).unwrap();
        let sides = [
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            slope,
        ]
        .map(|normal| {
            let at = points.iter().map(|&p| dot(p, normal)).fold(f32::MIN, f32::max);
            Side { normal, at }
        });
        let wedge = Solid::new(&points, &sides, 1.1).unwrap();
        let top = (0..400)
            .flat_map(|z| (-100..100).map(move |y| [200.0, y as f32, z as f32]))
            .filter(|&p| wedge.distance(p) < 0.0)
            .map(|p| p[2])
            .fold(0.0, f32::max);
        assert!((100.0..=100.0 + VOXEL).contains(&top), "{top}");
    }

    #[test]
    fn depth_goes_through_solids_that_touch() {
        let halves = [
            block([0.0; 3], [320.0; 3], 0.0),
            block([320.0, 0.0, 0.0], [640.0, 320.0, 320.0], 0.0),
        ];
        let both: Vec<_> = halves.iter().map(|s| (0.0, s)).collect();
        for x in [300.0, 319.5, 320.0, 340.0] {
            let deep = depth(&both, [x, 160.0, 280.0]);
            assert!((deep - 40.0).abs() < 0.01, "{deep} at {x}");
        }
        assert_eq!(depth(&both[..1], [300.0, 160.0, 280.0]), 21.0);
    }

    #[test]
    fn a_distance_is_exact_up_to_the_limit() {
        let b = block([0.0; 3], [100.0; 3], 0.0);
        for p in [[50.0, 50.0, 50.0], [150.0, 50.0, 180.0], [-40.0, 120.0, 0.0]] {
            let d = b.distance(p);
            assert_eq!(b.distance_within(p, d), d);
            assert!(b.distance_within(p, d - 5.0) > d - 5.0);
        }
    }

    #[test]
    fn only_wide_level_slabs_are_plates() {
        let slab = block([-9000.0, -9000.0, -50.0], [9000.0, 9000.0, 70.0], 0.0);
        assert_eq!(slab.plate(10_000.0), Some(70.0));
        assert_eq!(slab.plate(20_000.0), None);
    }

    #[test]
    fn a_column_is_where_the_solid_is() {
        let b = block([0.0; 3], [100.0; 3], 0.0);
        assert_eq!(b.column(50.0, 50.0), Some((-1.0, 100.0)));
        assert_eq!(b.column(150.0, 50.0), None);
    }

    #[test]
    fn a_face_gives_the_color_under_a_point() {
        let texture = Arc::new(Texture::solid([0.25, 0.5, 1.0]));
        let points = [[0.0; 3], [64.0, 0.0, 0.0], [0.0, 64.0, 0.0]];
        let uv = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let f = Face::new(points, uv, [0.0, 0.0, 1.0], &texture).unwrap();
        assert_eq!(f.color(f.center()), [0.25, 0.5, 1.0]);
        assert_eq!(f.closest([10.0, 10.0, 8.0]), (8.0, [10.0, 10.0, 0.0]));
    }
}
