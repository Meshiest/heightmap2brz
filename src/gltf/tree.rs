//! A tree of boxes around triangles. It finds the closest one, the ones that
//! a ray meets, and how often they go around a point.

use std::f32::consts::PI;

use crate::blmap::math::{V3, add, closest_on_triangle, cross, dot, length, mul, normalize, sub};

/// The most triangles of a node without children.
const LEAF: usize = 4;
/// A node this many times farther away than it is large counts as one flat
/// piece for `winding`. (Barill et al., "Fast Winding Numbers for Soups and
/// Clouds", 2018, use 2.)
const FAR: f32 = 2.0;

/// From this deep on the triangles are halved, so that no tree is deeper than
/// `Stack` has room for.
const CUT_DEPTH: usize = 28;

struct Node {
    min: V3,
    max: V3,
    /// The first triangle, or the first of two child nodes.
    first: u32,
    /// The number of triangles, or 0 when there are child nodes.
    count: u32,
    /// The sum of the triangles' areas along their normals.
    area: V3,
    center: V3,
    /// The distance from the center that all of the triangles are within.
    radius: f32,
}

struct Item {
    points: [V3; 3],
    normal: V3,
    /// The number that the triangle was given with.
    id: u32,
}

#[derive(Default)]
pub struct Tree {
    nodes: Vec<Node>,
    items: Vec<Item>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Closest {
    pub distance: f32,
    /// The distance with what was added to it.
    pub counted: f32,
    /// The point of the triangle.
    pub on: V3,
    pub normal: V3,
    pub id: u32,
}

impl Tree {
    /// A tree of triangles, each with its number. One without an area is
    /// left out.
    pub fn new(triangles: impl Iterator<Item = (u32, [V3; 3])>) -> Self {
        let items = triangles.filter_map(|(id, points)| {
            let [a, b, c] = points;
            let normal = normalize(cross(sub(b, a), sub(c, a)))?;
            Some(Item { points, normal, id })
        });
        let mut tree = Self {
            nodes: vec![],
            items: items.collect(),
        };
        if tree.items.is_empty() {
            return tree;
        }
        tree.nodes.push(Node::over(&tree.items));
        let mut open = vec![(0, 0, tree.items.len(), 0)];
        while let Some((at, from, to, depth)) = open.pop() {
            let node = &mut tree.nodes[at];
            if to - from <= LEAF {
                (node.first, node.count) = (from as u32, (to - from) as u32);
                continue;
            }
            let half = split(&mut tree.items[from..to], depth);
            let child = tree.nodes.len();
            tree.nodes[at].first = child as u32;
            for (k, (from, to)) in [(from, from + half), (from + half, to)]
                .into_iter()
                .enumerate()
            {
                tree.nodes.push(Node::over(&tree.items[from..to]));
                open.push((child + k, from, to, depth + 1));
            }
        }
        tree
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn bounds(&self) -> Option<(V3, V3)> {
        self.nodes.first().map(|n| (n.min, n.max))
    }

    /// The closest triangle that is less than `limit` away.
    pub fn closest(&self, p: V3, limit: f32) -> Option<Closest> {
        self.closest_by(p, limit, |_, _| 0.0)
    }

    /// `closest` when each triangle counts as `more` farther away, which is
    /// by its number and normal and never negative.
    pub fn closest_by(&self, p: V3, limit: f32, more: impl Fn(u32, V3) -> f32) -> Option<Closest> {
        let mut best = None;
        let mut least = limit;
        let mut open = Stack::new();
        if let Some(root) = self.nodes.first() {
            open.push(0, root.distance(p));
        }
        while let Some((at, distance)) = open.pop() {
            if distance >= least {
                continue;
            }
            let node = &self.nodes[at as usize];
            if node.count == 0 {
                let each =
                    [node.first, node.first + 1].map(|i| (i, self.nodes[i as usize].distance(p)));
                let (near, far) = if each[0].1 <= each[1].1 {
                    (0, 1)
                } else {
                    (1, 0)
                };
                open.push(each[far].0, each[far].1);
                open.push(each[near].0, each[near].1);
                continue;
            }
            for item in self.items_of(node) {
                let on = closest_on_triangle(p, item.points);
                let distance = length(sub(p, on));
                if distance >= least {
                    continue;
                }
                let counted = distance + more(item.id, item.normal);
                if counted < least {
                    least = counted;
                    best = Some(Closest {
                        distance,
                        counted,
                        on,
                        normal: item.normal,
                        id: item.id,
                    });
                }
            }
        }
        best
    }

    /// How often the triangles go around a point: about 1 inside a closed
    /// mesh that faces out, 0 outside, and in between where it has gaps.
    pub fn winding(&self, p: V3) -> f32 {
        let mut sum = 0.0;
        let mut open = Stack::new();
        if !self.nodes.is_empty() {
            open.push(0, 0.0);
        }
        while let Some((at, _)) = open.pop() {
            let node = &self.nodes[at as usize];
            let to = sub(node.center, p);
            let away = dot(to, to);
            let reach = FAR * node.radius;
            if away > reach * reach {
                sum += dot(node.area, to) / (away * away.sqrt());
            } else if node.count == 0 {
                open.push(node.first, 0.0);
                open.push(node.first + 1, 0.0);
            } else {
                sum += self
                    .items_of(node)
                    .iter()
                    .map(|i| solid_angle(i.points, p))
                    .sum::<f32>();
            }
        }
        sum / (4.0 * PI)
    }

    /// The first triangle that a ray meets after `from` and before `to`, and
    /// how far along. `counts` gets how much each faces along the ray.
    pub fn hit(
        &self,
        start: V3,
        along: V3,
        (from, to): (f32, f32),
        counts: impl Fn(u32, f32) -> bool,
    ) -> Option<(u32, f32)> {
        let inverse = along.map(|v| 1.0 / v);
        let mut best = None;
        let mut least = to;
        let mut open = Stack::new();
        if let Some(root) = self.nodes.first() {
            open.push(0, root.enter(start, inverse));
        }
        while let Some((at, enter)) = open.pop() {
            if enter > least {
                continue;
            }
            let node = &self.nodes[at as usize];
            if node.count == 0 {
                let each = [node.first, node.first + 1]
                    .map(|i| (i, self.nodes[i as usize].enter(start, inverse)));
                let (near, far) = if each[0].1 <= each[1].1 {
                    (0, 1)
                } else {
                    (1, 0)
                };
                open.push(each[far].0, each[far].1);
                open.push(each[near].0, each[near].1);
                continue;
            }
            for item in self.items_of(node) {
                if let Some(t) = item.meets(start, along)
                    && t > from
                    && t < least
                    && counts(item.id, dot(item.normal, along))
                {
                    least = t;
                    best = Some((item.id, t));
                }
            }
        }
        best
    }

    /// `winding` for triangles that are closed together, where it is a whole
    /// number: a ray that goes out of them one time more than it goes in
    /// starts inside. `None` when it comes too close to an edge to tell.
    pub fn layers(&self, p: V3) -> Option<i32> {
        /// Along no axis and no slope that models often have.
        const ALONG: V3 = [0.5377, 0.3169, 0.7813];
        const HAIR: f32 = 1e-4;
        let inverse = ALONG.map(|v| 1.0 / v);
        let mut sum = 0;
        let mut open = Stack::new();
        if !self.nodes.is_empty() {
            open.push(0, 0.0);
        }
        while let Some((at, _)) = open.pop() {
            let node = &self.nodes[at as usize];
            if node.enter(p, inverse) == f32::MAX {
                continue;
            }
            if node.count == 0 {
                open.push(node.first, 0.0);
                open.push(node.first + 1, 0.0);
                continue;
            }
            for item in self.items_of(node) {
                let facing = dot(item.normal, ALONG);
                let [u, v, t] = item.crossing(p, ALONG)?;
                let least = u.min(v).min(1.0 - u - v);
                if least < -HAIR || t < -HAIR {
                    continue;
                }
                if least < HAIR || facing.abs() < 1e-3 || t < HAIR {
                    return None;
                }
                sum += if facing > 0.0 { 1 } else { -1 };
            }
        }
        Some(sum)
    }

    fn items_of(&self, node: &Node) -> &[Item] {
        &self.items[node.first as usize..(node.first + node.count) as usize]
    }
}

/// Sorts the triangles of a node into those of its two children, and gives
/// the number of the first ones. It takes the cheapest of some places to cut:
/// a child costs the area of its box for each of its triangles.
fn split(items: &mut [Item], depth: usize) -> usize {
    const BINS: usize = 12;
    let middle = |i: &Item| {
        let [a, b, c] = i.points;
        add(add(a, b), c)
    };
    let (mut min, mut max) = ([f32::MAX; 3], [f32::MIN; 3]);
    for p in items.iter().map(middle) {
        min = [0, 1, 2].map(|k| min[k].min(p[k]));
        max = [0, 1, 2].map(|k| max[k].max(p[k]));
    }
    let size = sub(max, min);
    let axis = (0..3)
        .max_by(|&a, &b| size[a].total_cmp(&size[b]))
        .unwrap_or(0);
    let half = items.len() / 2;
    if size[axis] > 0.0 && depth < CUT_DEPTH {
        let bin = |i: &Item| {
            let at = (middle(i)[axis] - min[axis]) / size[axis] * BINS as f32;
            (at as usize).min(BINS - 1)
        };
        const NONE: (usize, V3, V3) = (0, [f32::MAX; 3], [f32::MIN; 3]);
        let mut bins = [NONE; BINS];
        for item in items.iter() {
            let (count, min, max) = &mut bins[bin(item)];
            *count += 1;
            for p in item.points {
                *min = [0, 1, 2].map(|k| min[k].min(p[k]));
                *max = [0, 1, 2].map(|k| max[k].max(p[k]));
            }
        }
        let cost = |bins: &[(usize, V3, V3)]| {
            let (count, min, max) = bins.iter().fold(NONE, |a, b| {
                (
                    a.0 + b.0,
                    [0, 1, 2].map(|k| a.1[k].min(b.1[k])),
                    [0, 1, 2].map(|k| a.2[k].max(b.2[k])),
                )
            });
            let [x, y, z] = sub(max, min);
            if count == 0 {
                f32::MAX
            } else {
                count as f32 * (x * y + y * z + z * x)
            }
        };
        let cut = (1..BINS).min_by(|&a, &b| {
            let [a, b] = [a, b].map(|at| cost(&bins[..at]) + cost(&bins[at..]));
            a.total_cmp(&b)
        });
        let cut = cut.unwrap_or(BINS / 2);
        let count = bins[..cut].iter().map(|b| b.0).sum();
        if count > 0 && count < items.len() {
            items.select_nth_unstable_by_key(count, bin);
            return count;
        }
    }
    let along = |i: &Item| middle(i)[axis];
    items.select_nth_unstable_by(half, |a, b| along(a).total_cmp(&along(b)));
    half
}

impl Item {
    /// How far along a ray it meets the triangle.
    fn meets(&self, start: V3, along: V3) -> Option<f32> {
        let [u, v, t] = self.crossing(start, along)?;
        // a hair over the edges, so that no ray slips between two triangles
        const OVER: f32 = 1e-5;
        (u >= -OVER && v >= -OVER && u + v <= 1.0 + OVER).then_some(t)
    }

    /// Where a ray meets the triangle's plane: how much the second and third
    /// corner count there, and how far along. `None` when it never does.
    fn crossing(&self, start: V3, along: V3) -> Option<[f32; 3]> {
        let [a, b, c] = self.points;
        let (ab, ac) = (sub(b, a), sub(c, a));
        let across = cross(along, ac);
        let det = dot(ab, across);
        if det.abs() < 1e-12 {
            return None;
        }
        let from = sub(start, a);
        let u = dot(from, across) / det;
        let other = cross(from, ab);
        let v = dot(along, other) / det;
        Some([u, v, dot(ac, other) / det])
    }
}

impl Node {
    fn over(items: &[Item]) -> Self {
        let mut min = [f32::MAX; 3];
        let mut max = [f32::MIN; 3];
        let (mut area, mut center, mut whole) = ([0.0; 3], [0.0; 3], 0.0);
        for item in items {
            let [a, b, c] = item.points;
            for p in item.points {
                for k in 0..3 {
                    min[k] = min[k].min(p[k]);
                    max[k] = max[k].max(p[k]);
                }
            }
            let own = mul(cross(sub(b, a), sub(c, a)), 0.5);
            let size = length(own);
            area = add(area, own);
            whole += size;
            center = add(center, mul(add(add(a, b), c), size / 3.0));
        }
        let center = if whole > 0.0 {
            mul(center, 1.0 / whole)
        } else {
            min
        };
        let corners = items.iter().flat_map(|i| i.points);
        let radius = corners.map(|p| length(sub(p, center))).fold(0.0, f32::max);
        Self {
            min,
            max,
            first: 0,
            count: 0,
            area,
            center,
            radius,
        }
    }

    fn distance(&self, p: V3) -> f32 {
        length([0, 1, 2].map(|k| (self.min[k] - p[k]).max(p[k] - self.max[k]).max(0.0)))
    }

    /// How far along a ray it enters the box, or `f32::MAX` when it doesn't.
    fn enter(&self, start: V3, inverse: V3) -> f32 {
        let (mut from, mut to) = (0f32, f32::MAX);
        for k in 0..3 {
            let a = (self.min[k] - start[k]) * inverse[k];
            let b = (self.max[k] - start[k]) * inverse[k];
            // a ray inside a side's plane gives NaN, which min and max skip
            from = from.max(a.min(b));
            to = to.min(a.max(b));
        }
        if from <= to * (1.0 + 1e-5) {
            from
        } else {
            f32::MAX
        }
    }
}

/// The angle that a triangle covers when it is looked at from a point,
/// positive from behind. (Van Oosterom and Strackee, 1983.)
fn solid_angle(points: [V3; 3], p: V3) -> f32 {
    let [a, b, c] = points.map(|q| sub(q, p));
    let [la, lb, lc] = [a, b, c].map(length);
    let under = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb;
    2.0 * dot(a, cross(b, c)).atan2(under)
}

/// The nodes that are still to visit: one for each level of the tree. Below
/// `CUT_DEPTH` a tree of 2^32 triangles has 32 more.
struct Stack {
    slots: [(u32, f32); 64],
    len: usize,
}

impl Stack {
    fn new() -> Self {
        Self {
            slots: [(0, 0.0); 64],
            len: 0,
        }
    }

    fn push(&mut self, node: u32, at: f32) {
        self.slots[self.len] = (node, at);
        self.len += 1;
    }

    fn pop(&mut self) -> Option<(u32, f32)> {
        self.len = self.len.checked_sub(1)?;
        Some(self.slots[self.len])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gltf::tests::{ball, noise};

    #[test]
    fn the_tree_gives_what_every_triangle_gives() {
        let triangles = ball([10.0, 20.0, -5.0], 100.0, 24);
        let tree = Tree::new(triangles.iter().enumerate().map(|(i, t)| (i as u32, *t)));
        for i in 0..300 {
            let p = [0, 1, 2].map(|k| noise(i * 3 + k) * 300.0 - 150.0);
            let to = |t: &[V3; 3]| length(sub(p, closest_on_triangle(p, *t)));
            let want = triangles.iter().map(to).fold(f32::MAX, f32::min);
            let got = tree.closest(p, f32::MAX).unwrap();
            assert!((got.distance - want).abs() < 1e-3);
            assert_eq!(tree.closest(p, want * 0.99), None);

            let exact: f32 = triangles.iter().map(|&t| solid_angle(t, p)).sum::<f32>() / (4.0 * PI);
            assert!(
                (tree.winding(p) - exact).abs() < 0.05,
                "{} {exact}",
                tree.winding(p)
            );
            assert!(tree.layers(p).is_none_or(|n| n == exact.round() as i32));

            let along = normalize(sub([10.0, 20.0, -5.0], p)).unwrap();
            let (_, t) = tree.hit(p, along, (0.0, 1e4), |_, _| true).unwrap();
            let on = add(p, mul(along, t));
            assert!((length(sub(on, [10.0, 20.0, -5.0])) - 100.0).abs() < 2.0);
        }
    }

    #[test]
    fn nothing_is_in_an_empty_tree() {
        let flat = [[1.0; 3], [2.0; 3], [3.0; 3]];
        let tree = Tree::new([(0, flat)].into_iter());
        assert!(tree.is_empty() && tree.bounds().is_none());
        assert_eq!(tree.closest([0.0; 3], f32::MAX), None);
        assert_eq!(tree.winding([0.0; 3]), 0.0);
        assert_eq!(
            tree.hit([0.0; 3], [1.0, 0.0, 0.0], (0.0, 9.0), |_, _| true),
            None
        );
    }
}
