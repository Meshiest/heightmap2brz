//! A placed model as a shape with an inside: closed parts are solid, and the
//! others are sheets with a thickness.

use std::{
    collections::HashMap,
    sync::{
        Arc,
        atomic::{AtomicU32, Ordering::Relaxed},
    },
};

use rayon::prelude::*;

use super::tree::{Closest, Tree};
use crate::blmap::{
    math::{V3, add, cross, dot, length, mul, normalize, sub},
    textures::Texture,
    voxel::{Body, CUBE, VOXEL},
};

/// The numbers of a triangle's corners.
type Corners<T> = [T; 3];

/// A drawn triangle. Its corners go round so that `cross` gives a normal that
/// faces out.
#[derive(Clone)]
pub struct Triangle {
    pub points: Corners<V3>,
    pub uv: Corners<[f32; 2]>,
    /// The linear color and opacity that each corner multiplies.
    pub tint: Corners<[f32; 4]>,
    pub material: u32,
    /// The object that it is a part of.
    pub object: u32,
}

/// What a texture does past its edges.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Wrap {
    #[default]
    Repeat,
    Mirror,
    Clamp,
}

impl Wrap {
    /// The same place in a texture that repeats.
    fn at(self, v: f32) -> f32 {
        const LAST: f32 = 1.0 - 1e-6;
        match self {
            Wrap::Repeat => v,
            Wrap::Mirror => {
                let v = v.rem_euclid(2.0);
                (if v > 1.0 { 2.0 - v } else { v }).min(LAST)
            }
            Wrap::Clamp => v.clamp(0.0, LAST),
        }
    }
}

#[derive(Clone)]
pub struct Material {
    /// The linear color and opacity.
    pub color: [f32; 4],
    pub texture: Option<Arc<Texture>>,
    /// The linear color below the texture when that one is light, which is
    /// added and says nothing about the opacity.
    pub below: Option<[f32; 3]>,
    pub wrap: [Wrap; 2],
    /// How opaque a part has to be to be there, when it can be see-through.
    pub cut: Option<f32>,
    pub double_sided: bool,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            color: [1.0; 4],
            texture: None,
            below: None,
            wrap: [Wrap::Repeat; 2],
            cut: None,
            double_sided: false,
        }
    }
}

impl Material {
    /// The texture that says how opaque it is.
    pub fn cover(&self) -> Option<&Arc<Texture>> {
        self.texture.as_ref().filter(|_| self.below.is_none())
    }
}

impl Triangle {
    pub fn across(&self) -> V3 {
        let [a, b, c] = self.points;
        cross(sub(b, a), sub(c, a))
    }

    pub fn center(&self) -> V3 {
        let [a, b, c] = self.points;
        mul(add(add(a, b), c), 1.0 / 3.0)
    }

    /// Turns it to face the other way.
    pub fn flip(&mut self) {
        self.points.swap(1, 2);
        self.uv.swap(1, 2);
        self.tint.swap(1, 2);
    }

    /// The same point, or one a little away from the edges that it is on: a
    /// ray from there could go along the side of the next triangle.
    fn off_its_edges(&self, mut p: V3, normal: V3) -> V3 {
        let sides = [0, 1, 2].map(|k| sub(self.points[(k + 1) % 3], self.points[k]));
        // half the way to the middle is far enough in a small one
        let around: f32 = sides.iter().map(|&s| length(s)).sum();
        let gap = (length(self.across()) / around / 2.0).min(0.1);
        for (side, from) in sides.into_iter().zip(self.points) {
            if let Some(inward) = normalize(cross(normal, side)) {
                let away = dot(sub(p, from), inward);
                p = add(p, mul(inward, (gap - away).max(0.0)));
            }
        }
        p
    }

    /// How much each corner counts at a point of the triangle.
    fn weights(&self, p: V3) -> [f32; 3] {
        let [a, b, c] = self.points;
        let whole = self.across();
        let area = dot(whole, whole);
        if area <= 0.0 {
            return [1.0, 0.0, 0.0];
        }
        let v = dot(cross(sub(p, a), sub(c, a)), whole) / area;
        let w = dot(cross(sub(b, a), sub(p, a)), whole) / area;
        [1.0 - v - w, v, w]
    }

    /// The texels of a texture along one unit.
    fn texels(&self, texture: &Texture) -> f32 {
        let [a, b, c] = self.uv;
        let (w, h) = texture.size();
        let covered = ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs();
        let texels = (covered * (w * h) as f32 / length(self.across())).sqrt();
        if texels.is_finite() { texels } else { 1.0 }
    }

    /// The linear color around a point, over about `width` units.
    fn color(&self, material: &Material, p: V3, width: f32) -> [f32; 3] {
        let weights = self.weights(p);
        let tint = [0, 1, 2].map(|k| mix(weights, self.tint, k));
        let own = |k: usize| material.color[k] * if material.below.is_some() { 1.0 } else { tint[k] };
        let mut color = [0, 1, 2].map(own);
        if let Some(texture) = &material.texture {
            let uv = [0, 1].map(|k| material.wrap[k].at(mix(weights, self.uv, k)));
            let texel = texture.sample(uv, self.texels(texture) * width);
            color = [0, 1, 2].map(|k| color[k] * texel[k]);
        }
        match material.below {
            Some(below) => [0, 1, 2].map(|k| (color[k] + below[k] * tint[k]).min(1.0)),
            None => color,
        }
    }

    fn opacity(&self, material: &Material, p: V3, width: f32) -> f32 {
        let weights = self.weights(p);
        let own = material.color[3] * mix(weights, self.tint, 3);
        material.cover().map_or(own, |texture| {
            let uv = [0, 1].map(|k| material.wrap[k].at(mix(weights, self.uv, k)));
            own * texture.opacity(uv, self.texels(texture) * width)
        })
    }

    /// The pieces that are opaque enough, none longer than a voxel and a half
    /// unless `times` cuts are not enough. Two halves that are both whole
    /// stay one piece. Says whether nothing was left out.
    fn cut(self, material: &Material, opaque: f32, times: u32, out: &mut Vec<Triangle>) -> bool {
        const LONGEST: f32 = 1.5 * VOXEL;
        let edge = |k: usize| length(sub(self.points[(k + 1) % 3], self.points[k]));
        let longest = (0..3)
            .max_by(|&a, &b| edge(a).total_cmp(&edge(b)))
            .unwrap_or(0);
        if times == 0 || edge(longest) <= LONGEST {
            let keep = self.opacity(material, self.center(), VOXEL) >= opaque;
            if keep {
                out.push(self);
            }
            return keep;
        }
        let next = (longest + 1) % 3;
        let (before, mut whole) = (out.len(), true);
        for moved in [longest, next] {
            let mut half = self.clone();
            half.points[moved] = mul(add(self.points[longest], self.points[next]), 0.5);
            half.uv[moved] = [0, 1].map(|k| (self.uv[longest][k] + self.uv[next][k]) / 2.0);
            half.tint[moved] =
                [0, 1, 2, 3].map(|k| (self.tint[longest][k] + self.tint[next][k]) / 2.0);
            whole &= half.cut(material, opaque, times - 1, out);
        }
        if whole {
            out.truncate(before);
            out.push(self);
        }
        whole
    }
}

fn mix<const N: usize>(weights: [f32; 3], corners: Corners<[f32; N]>, k: usize) -> f32 {
    (0..3).map(|c| weights[c] * corners[c][k]).sum()
}

/// Which parts of a model are solid.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Fill {
    /// Those that are closed.
    #[default]
    Auto,
    /// All of them: gaps are filled in.
    Solid,
    /// None: every surface is a sheet, with nothing behind it.
    Shell,
}

/// What a triangle is a part of. One can be both when a mesh with gaps has to
/// be solid.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Role {
    /// The outside of something solid.
    hull: bool,
    /// Whether that has no gaps.
    closed: bool,
    sheet: bool,
}

/// How often a see-through triangle is cut in two, at most.
const CUTS: u32 = 13;
/// The most pieces of all of them.
const PIECES: usize = 3_000_000;
/// How much farther a triangle counts as that faces away.
const BEHIND: f32 = 1.5 * VOXEL;
/// Deeper than this all voxels are stored the same.
const DEEP: f32 = 512.0;
/// The voxels along a block that shares a first look at the triangles.
const BLOCK: usize = 4;
/// How much a hull goes around a point that is inside it.
const INSIDE: f32 = 0.5;
/// A closed part that is thinner than this many units is two sides of a sheet.
const FLAT: f32 = 1.0;
/// Moves a voxel off the planes that a model's sides are often on, where it is
/// neither inside nor outside.
const ASIDE: V3 = [0.037, 0.053, 0.041];

/// The solid parts.
struct Hull {
    all: Tree,
    /// Those without any gaps.
    closed: Tree,
    /// The others.
    gaps: Tree,
}

/// How often the parts of each kind go around every point of a region, when
/// they have no side in it.
#[derive(Clone, Copy, Default)]
struct Around {
    closed: Option<f32>,
    gaps: Option<f32>,
}

impl Around {
    fn is_inside(self) -> Option<bool> {
        Some(self.closed? + self.gaps? > INSIDE)
    }
}

impl Hull {
    fn contains(&self, p: V3, known: Around) -> bool {
        let closed = known.closed.unwrap_or_else(|| {
            self.closed
                .layers(p)
                .map_or_else(|| self.closed.winding(p), |n| n as f32)
        });
        closed + known.gaps.unwrap_or_else(|| self.gaps.winding(p)) > INSIDE
    }

    /// What is known of all points that are `radius` around `p`.
    fn around(&self, p: V3, radius: f32, mut known: Around) -> Around {
        let clear = |tree: &Tree| tree.closest(p, radius).is_none();
        if known.closed.is_none() && clear(&self.closed) {
            known.closed = Some(self.closed.winding(p).round());
        }
        if known.gaps.is_none() && clear(&self.gaps) {
            // next to a gap it can still change
            let around = self.gaps.winding(p);
            known.gaps = Some(around).filter(|v| (v - v.round()).abs() < 0.25);
        }
        known
    }
}

pub struct Shape {
    triangles: Vec<Triangle>,
    materials: Vec<Material>,
    hull: Hull,
    /// The triangles of the solid parts that are not inside of another one,
    /// or `None` when that is all of them.
    skin: Option<Tree>,
    sheets: Tree,
    /// How much the solid parts grow at each small triangle, or NaN while
    /// that is not known.
    grown: Vec<AtomicU32>,
    /// The least thickness, in units.
    thickness: f32,
    pub counts: Counts,
}

/// The number of triangles of each kind.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Counts {
    pub solid: usize,
    pub sheet: usize,
    /// Those of the solid ones that are inside of others.
    pub buried: usize,
}

impl Shape {
    /// `thickness` is the least one, in units.
    pub fn new(
        triangles: Vec<Triangle>,
        materials: Vec<Material>,
        fill: Fill,
        thickness: f32,
    ) -> Self {
        let (mut triangles, torn) = cut_out(triangles, &materials);
        let roles = roles(&mut triangles, &materials, &torn, fill);
        let tree = |of: &dyn Fn(usize) -> bool| {
            let kept = triangles.iter().enumerate().filter(|(i, _)| of(*i));
            Tree::new(kept.map(|(i, t)| (i as u32, t.points)))
        };
        let hull = Hull {
            all: tree(&|i| roles[i].hull),
            closed: tree(&|i| roles[i].hull && roles[i].closed),
            gaps: tree(&|i| roles[i].hull && !roles[i].closed),
        };
        let buried: Vec<bool> = triangles
            .par_iter()
            .zip(&roles)
            .map(|(t, role)| role.hull && is_buried(t, &hull))
            .collect();
        let count = |of: &dyn Fn(usize) -> bool| (0..triangles.len()).filter(|&i| of(i)).count();
        let counts = Counts {
            solid: count(&|i| roles[i].hull),
            sheet: count(&|i| roles[i].sheet),
            buried: count(&|i| buried[i]),
        };
        let skin = (counts.buried > 0).then(|| tree(&|i| roles[i].hull && !buried[i]));
        let sheets = tree(&|i| roles[i].sheet);
        let grown = triangles
            .iter()
            .map(|_| AtomicU32::new(f32::NAN.to_bits()))
            .collect();
        Self {
            hull,
            skin,
            sheets,
            grown,
            triangles,
            materials,
            thickness,
            counts,
        }
    }

    fn skin(&self) -> &Tree {
        self.skin.as_ref().unwrap_or(&self.hull.all)
    }

    /// The box around everything.
    pub fn bounds(&self) -> Option<(V3, V3)> {
        let all = [self.hull.all.bounds(), self.sheets.bounds()]
            .into_iter()
            .flatten();
        all.reduce(|(a, b), (c, d)| {
            (
                [0, 1, 2].map(|k| a[k].min(c[k])),
                [0, 1, 2].map(|k| b[k].max(d[k])),
            )
        })
    }

    /// The distance to the closest surface that can be seen.
    pub fn away(&self, p: V3, limit: f32) -> f32 {
        let skin = self.skin().closest(p, limit).map_or(limit, |c| c.distance);
        self.sheets.closest(p, skin).map_or(skin, |c| c.distance)
    }

    /// The first surface that a ray meets, how far along.
    pub fn hit(&self, start: V3, along: V3, far: f32) -> Option<f32> {
        let skin = self
            .skin()
            .hit(start, along, (0.0, far), |_, _| true)
            .map(|h| h.1);
        let far = skin.unwrap_or(far);
        self.sheets
            .hit(start, along, (0.0, far), |_, _| true)
            .map(|h| h.1)
            .or(skin)
    }

    pub fn is_inside(&self, p: V3) -> bool {
        self.hull.contains(p, Around::default())
    }

    /// How far it is through the solid parts from a point inside, up to `far`.
    fn chord(&self, start: V3, along: V3, far: f32) -> f32 {
        let mut gone = -0.01;
        // solids that overlap have sides inside of each other
        for _ in 0..8 {
            let out = self
                .hull
                .all
                .hit(start, along, (gone, far), |_, facing| facing > 1e-4);
            let Some((_, t)) = out else {
                return far;
            };
            if !self.is_inside(add(start, mul(along, t + 0.5))) {
                return t.max(0.0);
            }
            gone = t + 0.01;
        }
        far
    }

    /// How much a solid has to grow at a point of its side. A part that is
    /// thinner than a voxel would fall between them.
    fn growth(&self, near: &Closest) -> f32 {
        let t = &self.triangles[near.id as usize];
        let [a, b, c] = t.points;
        // it is about the same all over a small triangle
        let small = [sub(b, a), sub(c, b), sub(a, c)]
            .iter()
            .all(|&e| length(e) < VOXEL / 2.0);
        if !small {
            return self.growth_at(near.on, near.normal, t);
        }
        let slot = &self.grown[near.id as usize];
        let known = f32::from_bits(slot.load(Relaxed));
        if !known.is_nan() {
            return known;
        }
        let growth = self.growth_at(t.center(), near.normal, t);
        slot.store(growth.to_bits(), Relaxed);
        growth
    }

    fn growth_at(&self, on: V3, normal: V3, t: &Triangle) -> f32 {
        let far = self.thickness * SQRT_3;
        let on = t.off_its_edges(on, normal);
        let deep = self.chord(on, mul(normal, -1.0), far);
        if deep >= far {
            return 0.0;
        }
        // a rod needs more than a plate, and a ball even more. The longest
        // side of a rod's triangles goes along it
        let sides = [0, 1, 2].map(|k| sub(t.points[(k + 1) % 3], t.points[k]));
        let longest = sides
            .into_iter()
            .max_by(|a, b| dot(*a, *a).total_cmp(&dot(*b, *b)));
        let Some(one) = longest.and_then(normalize) else {
            return 0.0;
        };
        let middle = sub(on, mul(normal, deep / 2.0));
        let thin = [one, cross(normal, one)].into_iter().filter(|&way| {
            let ahead = self.chord(middle, way, far);
            ahead < far && ahead + self.chord(middle, mul(way, -1.0), far) < far
        });
        let need = self.thickness * (1.0 + thin.count() as f32).sqrt();
        ((need - deep) / 2.0).max(0.0)
    }

    /// The distance to the solid parts, negative inside, and that to their
    /// closest side as it is in the model.
    fn to_solids(&self, p: V3, known: Around, limit: f32) -> Option<(f32, f32)> {
        let near = self.skin().closest(p, limit)?;
        let inside = self.hull.contains(add(p, ASIDE), known);
        let mut d = if inside {
            -near.distance
        } else {
            near.distance
        };
        if near.distance < self.thickness * SQRT_3 / 2.0 + VOXEL {
            d -= self.growth(&near);
        }
        // a side that goes on inside of another solid is no surface there
        const HIDDEN: f32 = VOXEL / 2.0;
        if inside && near.distance < HIDDEN && self.is_inside(add(near.on, near.normal)) {
            d = d.min(-HIDDEN);
        }
        Some((d, near.distance))
    }

    /// Whether a triangle can be seen from both sides.
    fn is_double(&self, triangle: u32) -> bool {
        self.materials[self.triangles[triangle as usize].material as usize].double_sided
    }

    /// The outermost surface that is a little over a point: the coat of paint
    /// or the clothes on what the point is in.
    fn top(&self, p: V3, out: V3) -> V3 {
        const REACH: f32 = 1.25 * VOXEL;
        let Some(along) = normalize(out) else {
            return p;
        };
        let mut gone = 0.0;
        for _ in 0..4 {
            let skin = self
                .skin()
                .hit(p, along, (gone, REACH), |_, facing| facing > 0.1);
            let sheet = self.sheets.hit(p, along, (gone, REACH), |i, facing| {
                facing > 0.1 || (facing < -0.1 && self.is_double(i))
            });
            let next = [skin, sheet]
                .into_iter()
                .flatten()
                .map(|h| h.1)
                .reduce(f32::min);
            let Some(next) = next else {
                break;
            };
            gone = next + 0.01;
        }
        add(p, mul(along, gone))
    }

    fn region(&self, work: &mut Region, from: [usize; 3], side: usize, known: Around) {
        if from.iter().any(|&v| v >= work.side) {
            return;
        }
        let half = (side - 1) as f32 / 2.0 * VOXEL;
        let radius = half * SQRT_3;
        let middle: V3 = [0, 1, 2].map(|k| work.origin[k] + from[k] as f32 * VOXEL + half);
        let most = work.reach.max(DEEP) + radius + self.thickness;
        let skin = self
            .skin()
            .closest(middle, most)
            .map_or(most, |c| c.distance);
        let sheet = self
            .sheets
            .closest(middle, most)
            .map_or(most, |c| c.distance);
        let known = self.hull.around(middle, radius + 1.0, known);
        // nothing changes at a side that is inside of another part
        let inside = known.is_inside().filter(|_| skin > radius);
        let reach = work.reach + radius + self.thickness;
        if inside == Some(false) && skin >= reach && sheet >= reach {
            return;
        }
        if inside == Some(true) && skin >= DEEP + radius {
            for i in 0..side * side * side {
                work.lower(
                    [
                        from[0] + i / side / side,
                        from[1] + i / side % side,
                        from[2] + i % side,
                    ],
                    -DEEP,
                );
            }
            return;
        }
        if side > BLOCK {
            for i in 0..8 {
                let next = [0, 1, 2].map(|k| from[k] + (i >> k & 1) * side / 2);
                self.region(work, next, side / 2, known);
            }
            return;
        }
        let sheets = sheet < reach;
        for x in from[0]..from[0] + BLOCK {
            for y in from[1]..from[1] + BLOCK {
                // the next voxel can be only one voxel farther away
                let (mut skin, mut sheet) = (skin + radius + 1.0, sheet + radius + 1.0);
                for z in from[2]..from[2] + BLOCK {
                    let p = [x, y, z];
                    let p = [0, 1, 2].map(|k| work.origin[k] + p[k] as f32 * VOXEL);
                    if let Some((d, away)) = self.to_solids(p, known, skin) {
                        work.lower([x, y, z], d);
                        skin = away + VOXEL + 1.0;
                    } else if self.hull.contains(add(p, ASIDE), known) {
                        // in the middle of a wide opening that is filled
                        work.lower([x, y, z], -DEEP);
                    }
                    if sheets && let Some(near) = self.sheets.closest(p, sheet.min(most)) {
                        work.lower([x, y, z], near.distance - self.thickness / 2.0);
                        sheet = near.distance + VOXEL + 1.0;
                    }
                }
            }
        }
    }

    fn find_cubes(&self, from: [i32; 3], side: i32, reach: f32, out: &mut Vec<[i32; 3]>) {
        let length = (side * CUBE) as f32 * VOXEL;
        let middle: V3 = from.map(|c| (c * CUBE) as f32 * VOXEL + length / 2.0);
        let limit = reach + self.thickness + length / 2.0 * SQRT_3;
        let is_near = self.away(middle, limit) < limit;
        if !is_near && !self.is_inside(middle) {
            return;
        }
        if side == 1 {
            out.push(from);
            return;
        }
        for i in 0..8 {
            self.find_cubes(
                [0, 1, 2].map(|k| from[k] + (i >> k & 1) * side / 2),
                side / 2,
                reach,
                out,
            );
        }
    }
}

struct Region<'a> {
    origin: V3,
    side: usize,
    reach: f32,
    out: &'a mut [f32],
}

impl Region<'_> {
    fn lower(&mut self, [x, y, z]: [usize; 3], d: f32) {
        if x < self.side && y < self.side && z < self.side {
            let slot = &mut self.out[(x * self.side + y) * self.side + z];
            *slot = slot.min(d);
        }
    }
}

/// The square root of 3, rounded up.
const SQRT_3: f32 = 1.7321;

impl Body for Shape {
    fn cubes(&self, reach: f32) -> Vec<[i32; 3]> {
        let Some((min, max)) = self.bounds() else {
            return vec![];
        };
        let cube = |v: f32| (v / VOXEL / CUBE as f32).floor() as i32;
        let from = min.map(|v| cube(v - reach - self.thickness));
        let to = max.map(|v| cube(v + reach + self.thickness));
        let most = (0..3).map(|k| to[k] - from[k] + 1).max().unwrap_or(1);
        // parts of 8 cubes, so that there is something to share between threads
        const PART: i32 = 8;
        let count = [0, 1, 2].map(|k| (to[k] - from[k]) / PART + 1);
        let side = PART.min((most as u32).next_power_of_two() as i32);
        let parts: Vec<_> = (0..count[0])
            .flat_map(|x| (0..count[1]).flat_map(move |y| (0..count[2]).map(move |z| [x, y, z])))
            .collect();
        parts
            .into_par_iter()
            .flat_map_iter(|part| {
                let mut out = vec![];
                self.find_cubes(
                    [0, 1, 2].map(|k| from[k] + part[k] * PART),
                    side,
                    reach,
                    &mut out,
                );
                out
            })
            .collect()
    }

    fn distances(&self, origin: V3, side: usize, reach: f32, out: &mut [f32]) {
        let mut work = Region {
            origin,
            side,
            reach,
            out,
        };
        self.region(
            &mut work,
            [0; 3],
            side.next_power_of_two(),
            Around::default(),
        );
    }

    fn color(&self, p: V3, out: V3) -> Option<[f32; 3]> {
        let p = self.top(p, out);
        // one that faces away is on the far side of a thin part
        let behind = |normal| if dot(normal, out) < 0.0 { BEHIND } else { 0.0 };
        let skin = self
            .skin()
            .closest_by(p, f32::MAX, |_, normal| behind(normal));
        let far = skin.map_or(f32::MAX, |c| c.counted);
        let sheet = self.sheets.closest_by(p, far, |i, normal| {
            if self.is_double(i) {
                0.0
            } else {
                behind(normal)
            }
        });
        let near = sheet.or(skin)?;
        let triangle = &self.triangles[near.id as usize];
        Some(triangle.color(&self.materials[triangle.material as usize], near.on, VOXEL))
    }
}

/// Cuts the see-through parts out of the triangles. Says of each one that is
/// left whether it is a piece of a triangle that had some.
fn cut_out(triangles: Vec<Triangle>, materials: &[Material]) -> (Vec<Triangle>, Vec<bool>) {
    let (mut out, mut torn) = (Vec::with_capacity(triangles.len()), vec![]);
    for triangle in triangles {
        let material = &materials[triangle.material as usize];
        let whole = match material.cut {
            Some(opaque) if torn.len() < PIECES => triangle.cut(material, opaque, CUTS, &mut out),
            _ => {
                out.push(triangle);
                true
            }
        };
        torn.resize(out.len(), !whole);
    }
    (out, torn)
}

/// Whether a triangle is inside of the solids that it is not a side of.
fn is_buried(t: &Triangle, hull: &Hull) -> bool {
    let Some(normal) = normalize(t.across()) else {
        return true;
    };
    let center = t.center();
    let out = |p: V3| hull.contains(add(p, normal), Around::default());
    out(center)
        && t.points
            .iter()
            .all(|&p| out(add(mul(p, 0.9), mul(center, 0.1))))
}

/// Joins what belongs together.
struct Groups(Vec<u32>);

impl Groups {
    fn new(count: usize) -> Self {
        Self((0..count as u32).collect())
    }

    fn find(&mut self, mut at: u32) -> u32 {
        while self.0[at as usize] != at {
            let up = self.0[self.0[at as usize] as usize];
            self.0[at as usize] = up;
            at = up;
        }
        at
    }

    fn join(&mut self, a: u32, b: u32) {
        let (a, b) = (self.find(a), self.find(b));
        self.0[a.max(b) as usize] = a.min(b);
    }
}

/// The corners of each object. Those that are closer together than
/// `Places::HAIR` units become one, so that no gap is left between them.
#[derive(Default)]
struct Places {
    /// Each with the one before it in the same cell.
    points: Vec<(V3, Option<u32>)>,
    cells: HashMap<(u32, [i32; 3]), u32>,
}

impl Places {
    const HAIR: f32 = 0.25;

    /// Moves a corner to the one that it is the same as, and numbers it.
    fn join(&mut self, object: u32, p: &mut V3) -> u32 {
        // half a cell to each side, there are 8 cells that it can be in
        let cell = |way: f32| p.map(|v| (v / (2.0 * Self::HAIR) + way).floor() as i32);
        let (low, high) = (cell(-0.5), cell(0.5));
        for i in 0..8 {
            let at = [0, 1, 2].map(|k| if i >> k & 1 == 0 { low[k] } else { high[k] });
            let mut next = self.cells.get(&(object, at)).copied();
            while let Some(known) = next {
                let (there, before) = self.points[known as usize];
                if length(sub(there, *p)) <= Self::HAIR {
                    *p = there;
                    return known;
                }
                next = before;
            }
        }
        let new = self.points.len() as u32;
        let before = self.cells.insert((object, cell(0.0)), new);
        self.points.push((*p, before));
        new
    }
}

/// The triangles that hang together at their corners.
struct Part {
    triangles: Vec<u32>,
    /// Whether every edge has as many sides one way as the other, as those of
    /// a closed mesh do.
    closed: bool,
}

fn parts(triangles: &mut [Triangle], torn: &[bool]) -> Vec<Part> {
    let mut places = Places::default();
    let corners: Vec<Corners<u32>> = triangles
        .iter_mut()
        .zip(torn)
        .map(|(t, torn)| {
            if *torn {
                [0; 3]
            } else {
                [0, 1, 2].map(|k| places.join(t.object, &mut t.points[k]))
            }
        })
        .collect();
    let mut groups = Groups::new(places.points.len());
    drop(places);
    let whole = |i: &usize| !torn[*i];
    for i in (0..corners.len()).filter(whole) {
        groups.join(corners[i][0], corners[i][1]);
        groups.join(corners[i][0], corners[i][2]);
    }
    let mut by_group: HashMap<u32, usize> = HashMap::new();
    let mut out: Vec<Part> = vec![];
    let mut part_of = vec![usize::MAX; corners.len()];
    for i in (0..corners.len()).filter(whole) {
        let at = *by_group
            .entry(groups.find(corners[i][0]))
            .or_insert_with(|| {
                out.push(Part {
                    triangles: vec![],
                    closed: true,
                });
                out.len() - 1
            });
        out[at].triangles.push(i as u32);
        part_of[i] = at;
    }
    // each edge from its lower corner on, with the triangles that have it
    let mut edges: Vec<(u32, u32, bool, u32)> = (0..corners.len())
        .filter(whole)
        .flat_map(|i| {
            let c = corners[i];
            [(c[0], c[1]), (c[1], c[2]), (c[2], c[0])]
                .into_iter()
                .filter(|(a, b)| a != b)
                .map(move |(a, b)| (a.min(b), a.max(b), a < b, i as u32))
        })
        .collect();
    edges.par_sort_unstable();
    let uses = || edges.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1));
    let balanced =
        |uses: &[(u32, u32, bool, u32)]| uses.iter().filter(|e| e.2).count() * 2 == uses.len();
    // a part with two triangles at every edge that don't all face one way
    // only needs some of them turned
    let mut mixed = vec![false; out.len()];
    for uses in uses().filter(|u| !balanced(u)) {
        mixed[part_of[uses[0].3 as usize]] = true;
    }
    for uses in uses().filter(|u| u.len() != 2) {
        mixed[part_of[uses[0].3 as usize]] = false;
    }
    if mixed.contains(&true) {
        let mut beside: HashMap<u32, Vec<(u32, bool)>> = HashMap::new();
        for uses in uses().filter(|u| mixed[part_of[u[0].3 as usize]]) {
            let (a, b) = (uses[0], uses[1]);
            beside.entry(a.3).or_default().push((b.3, a.2 == b.2));
            beside.entry(b.3).or_default().push((a.3, a.2 == b.2));
        }
        let mut turned: HashMap<u32, bool> = HashMap::new();
        for part in out
            .iter()
            .zip(&mixed)
            .filter(|(_, mixed)| **mixed)
            .map(|(p, _)| p)
        {
            // pieces that touch at a corner only don't share an edge to follow
            for &first in &part.triangles {
                if turned.contains_key(&first) {
                    continue;
                }
                turned.insert(first, false);
                let mut piece = vec![first];
                let mut done = 0;
                while let Some(&at) = piece.get(done) {
                    done += 1;
                    let own = turned[&at];
                    for &(next, same) in beside.get(&at).into_iter().flatten() {
                        turned.entry(next).or_insert_with(|| {
                            piece.push(next);
                            own != same
                        });
                    }
                }
                // the first one can be the wrong one
                if piece.iter().filter(|i| turned[*i]).count() * 2 > piece.len() {
                    for i in piece {
                        turned.entry(i).and_modify(|t| *t = !*t);
                    }
                }
            }
        }
        for uses in uses().filter(|u| !balanced(u)) {
            let part = part_of[uses[0].3 as usize];
            let turned = |e: &(u32, u32, bool, u32)| turned.get(&e.3).copied().unwrap_or(false);
            // one that can't be turned right, such as a Klein bottle, is open
            let right = mixed[part] && turned(&uses[0]) != turned(&uses[1]);
            out[part].closed &= right;
        }
        for (i, _) in turned.into_iter().filter(|(_, turned)| *turned) {
            triangles[i as usize].flip();
        }
    } else {
        for uses in uses().filter(|u| !balanced(u)) {
            out[part_of[uses[0].3 as usize]].closed = false;
        }
    }
    out
}

/// The area of some triangles, and the volume that they are around, which is
/// negative when they face in.
fn size_of(triangles: &[Triangle], list: &[u32]) -> (f64, f64) {
    let wide = |p: V3| p.map(f64::from);
    let from = list
        .first()
        .map_or([0.0; 3], |&i| wide(triangles[i as usize].points[0]));
    list.iter().fold((0.0, 0.0), |(area, volume), &i| {
        let [a, b, c] = triangles[i as usize].points.map(|p| {
            let p = wide(p);
            [p[0] - from[0], p[1] - from[1], p[2] - from[2]]
        });
        let of = |a: [f64; 3], b: [f64; 3]| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        let along = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let minus = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let own = of(minus(b, a), minus(c, a));
        (
            area + along(own, own).sqrt() / 2.0,
            volume + along(a, of(b, c)) / 6.0,
        )
    })
}

/// Whether triangles that don't meet at every edge still have an inside: on
/// most of them the winding number is close to a whole one on both sides.
fn has_inside(triangles: &[Triangle], list: &[u32]) -> bool {
    const SAMPLES: usize = 128;
    /// How far from a whole number.
    const OFF: f32 = 0.1;
    const SHARE: f32 = 0.9;
    if list.len() < 4 {
        return false;
    }
    let tree = Tree::new(list.iter().map(|&i| (i, triangles[i as usize].points)));
    // evenly over the area
    let area = |i: u32| length(triangles[i as usize].across());
    let step = list.iter().map(|&i| area(i)).sum::<f32>() / SAMPLES as f32;
    let (mut gone, mut next, mut samples) = (0.0, step / 2.0, vec![]);
    for &i in list {
        gone += area(i);
        while gone > next && samples.len() < SAMPLES {
            // and over each triangle, with the plastic number's sequence
            let at = [0.754_877_7, 0.569_840_3].map(|v| (samples.len() as f32 * v).fract());
            samples.push((i, at));
            next += step;
        }
    }
    let good = samples.iter().filter(|(i, [u, v])| {
        let t = &triangles[*i as usize];
        let Some(normal) = normalize(t.across()) else {
            return false;
        };
        let (u, v) = if u + v > 1.0 {
            (1.0 - u, 1.0 - v)
        } else {
            (*u, *v)
        };
        let [a, b, c] = t.points;
        let p = add(a, add(mul(sub(b, a), u), mul(sub(c, a), v)));
        [0.5, -0.5].iter().all(|side| {
            let around = tree.winding(add(p, mul(normal, *side)));
            (around - around.round()).abs() < OFF
        })
    });
    !samples.is_empty() && good.count() as f32 >= SHARE * samples.len() as f32
}

/// Sorts the triangles, and turns those of solid parts that face in.
fn roles(
    triangles: &mut [Triangle],
    materials: &[Material],
    torn: &[bool],
    fill: Fill,
) -> Vec<Role> {
    let sheet = Role {
        hull: false,
        closed: false,
        sheet: true,
    };
    let mut out = vec![sheet; triangles.len()];
    if fill == Fill::Shell {
        return out;
    }
    let parts = parts(triangles, torn);
    let look = &*triangles;
    let is_solid = |list: &[u32], closed: bool| {
        let (area, volume) = size_of(look, list);
        (closed || has_inside(look, list)) && volume.abs() * 2.0 > area * f64::from(FLAT)
    };
    let known: Vec<bool> = parts
        .par_iter()
        .map(|p| is_solid(&p.triangles, p.closed))
        .collect();
    let (mut solid, mut open): (Vec<Vec<u32>>, Vec<Vec<u32>>) = (vec![], vec![]);
    let mut closed = vec![];
    for (part, known) in parts.into_iter().zip(known) {
        // a closed one that is no solid is a sheet with two sides
        if known {
            solid.push(part.triangles);
            closed.push(part.closed);
        } else {
            open.push(part.triangles);
        }
    }
    // walls that don't share corners can still be a closed room together:
    // those of one object, and then all that are left
    for by_object in [true, false] {
        let mut together: HashMap<u32, Vec<Vec<u32>>> = HashMap::new();
        for list in open.drain(..) {
            let object = if by_object {
                look[list[0] as usize].object
            } else {
                0
            };
            together.entry(object).or_default().push(list);
        }
        let mut together: Vec<_> = together.into_iter().collect();
        together.sort_unstable_by_key(|t| t.0);
        for (_, lists) in together {
            let all = lists.concat();
            if lists.len() > 1 && is_solid(&all, false) {
                solid.push(all);
            } else {
                open.extend(lists);
            }
        }
    }
    let gaps_from = solid.len();
    if fill == Fill::Solid {
        solid.append(&mut open);
    }
    let volumes: Vec<f64> = solid
        .iter()
        .map(|list| size_of(triangles, list).1)
        .collect();
    let outer = solid
        .iter()
        .zip(&volumes)
        .filter(|(_, v)| **v > 0.0)
        .flat_map(|(list, _)| list);
    let outer = if volumes.iter().any(|v| *v < 0.0) {
        Tree::new(outer.map(|&i| (i, triangles[i as usize].points)))
    } else {
        Tree::default()
    };
    for (k, (list, volume)) in solid.iter().zip(volumes).enumerate() {
        let closed = closed.get(k).is_some_and(|c| *c);
        let mut role = Role {
            hull: true,
            closed,
            sheet: k >= gaps_from,
        };
        // one that faces in is a hollow in what it is inside of
        if volume < 0.0 && outer.winding(triangles[list[0] as usize].center()) <= INSIDE {
            let twosided =
                |&&i: &&u32| materials[triangles[i as usize].material as usize].double_sided;
            if fill == Fill::Solid || list.iter().filter(twosided).count() * 2 >= list.len() {
                for &i in list {
                    triangles[i as usize].flip();
                }
            } else {
                // it can only be seen from inside, as a room can
                role = sheet;
            }
        }
        for &i in list {
            out[i as usize] = role;
        }
    }
    out
}
