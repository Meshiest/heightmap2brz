//! The little linear algebra the converter needs, and the change of axes
//! from Torque (right-handed, z up) to Brickadia (left-handed, z up).

pub type V3 = [f32; 3];

pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn mul(a: V3, s: f32) -> V3 {
    a.map(|v| v * s)
}
pub fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
pub fn length(a: V3) -> f32 {
    dot(a, a).sqrt()
}
/// `a` at length 1, or `None` when it has no direction.
pub fn normalize(a: V3) -> Option<V3> {
    let l = length(a);
    (l.is_finite() && l > 1e-12).then(|| mul(a, 1.0 / l))
}

/// Torque's axes to Brickadia's. Swapping x and y also flips the handedness,
/// so nothing comes out mirrored.
pub fn swap_axes([x, y, z]: V3) -> V3 {
    [y, x, z]
}

/// A Torque object's placement: `rotation * (scale * p) + position`, then the
/// change of axes and the scale to Brickadia units.
#[derive(Debug, Clone, Copy)]
pub struct Placement {
    /// Rows of the linear part, in Brickadia units.
    rows: [V3; 3],
    /// Rows of the inverse of the linear part.
    inverse: [V3; 3],
    offset: V3,
}

impl Placement {
    /// `rotation` is a mission's `ax ay az degrees`. `None` when the object
    /// has no volume (a zero scale) or a number that is not finite.
    pub fn new(position: V3, rotation: [f32; 4], scale: V3, units: f32) -> Option<Self> {
        let r = rotation_rows(rotation);
        let linear = swap_axes_rows(r).map(|row| {
            [
                row[0] * scale[0] * units,
                row[1] * scale[1] * units,
                row[2] * scale[2] * units,
            ]
        });
        let offset = mul(swap_axes(position), units);
        let inverse = invert(linear)?;
        offset.iter().all(|v| v.is_finite()).then_some(Self {
            rows: linear,
            inverse,
            offset,
        })
    }

    pub fn point(&self, p: V3) -> V3 {
        add(self.rows.map(|r| dot(r, p)), self.offset)
    }

    /// A direction in the world, not scaled to length 1.
    pub fn direction(&self, v: V3) -> V3 {
        self.rows.map(|r| dot(r, v))
    }

    /// The world point `p` in the object's own space.
    pub fn local(&self, p: V3) -> V3 {
        let q = sub(p, self.offset);
        self.inverse.map(|r| dot(r, q))
    }

    /// The world direction of a plane normal of the object, at length 1.
    pub fn normal(&self, n: V3) -> Option<V3> {
        // the transposed inverse
        normalize([0, 1, 2].map(|c| (0..3).map(|r| self.inverse[r][c] * n[r]).sum()))
    }
}

/// `AngAxisF` through `QuatF::setMatrix`: Torque turns by the negative angle.
fn rotation_rows([ax, ay, az, degrees]: [f32; 4]) -> [V3; 3] {
    let Some([x, y, z]) = normalize([ax, ay, az]) else {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    };
    let (s, c) = (-degrees.to_radians()).sin_cos();
    let t = 1.0 - c;
    [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ]
}

fn swap_axes_rows([x, y, z]: [V3; 3]) -> [V3; 3] {
    [y, x, z]
}

fn invert(m: [V3; 3]) -> Option<[V3; 3]> {
    let columns = [cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1])];
    let det = dot(m[0], columns[0]);
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    Some([0, 1, 2].map(|r| [0, 1, 2].map(|c| columns[c][r] / det)))
}

/// The point of triangle `t` that is closest to `p`.
pub fn closest_on_triangle(p: V3, [a, b, c]: [V3; 3]) -> V3 {
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = sub(p, b);
    let (d3, d4) = (dot(ab, bp), dot(ac, bp));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return add(a, mul(ab, d1 / (d1 - d3)));
    }
    let cp = sub(p, c);
    let (d5, d6) = (dot(ab, cp), dot(ac, cp));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return add(a, mul(ac, d2 / (d2 - d6)));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        return add(b, mul(sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6))));
    }
    let k = 1.0 / (va + vb + vc);
    add(a, add(mul(ab, vb * k), mul(ac, vc * k)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: V3, b: V3) -> bool {
        length(sub(a, b)) < 1e-3
    }

    #[test]
    fn a_placement_scales_turns_moves_and_swaps_axes() {
        let still = Placement::new([1.0, 2.0, 3.0], [1.0, 0.0, 0.0, 0.0], [1.0; 3], 20.0).unwrap();
        assert!(close(still.point([0.0; 3]), [40.0, 20.0, 60.0]));
        assert!(close(still.point([1.0, 0.0, 0.0]), [40.0, 40.0, 60.0]));
        // "0 0 1 90" takes Torque's +x to -y
        let turned = Placement::new([0.0; 3], [0.0, 0.0, 1.0, 90.0], [2.0, 1.0, 1.0], 1.0).unwrap();
        assert!(close(turned.point([1.0, 0.0, 0.0]), [-2.0, 0.0, 0.0]));
        let p = [3.0, -4.0, 5.0];
        assert!(close(turned.local(turned.point(p)), p));
    }

    #[test]
    fn a_normal_stays_square_to_a_stretched_surface() {
        let at = Placement::new([0.0; 3], [0.3, 0.2, 1.0, 40.0], [3.0, 1.0, 0.5], 2.0).unwrap();
        let n = at.normal([1.0, 1.0, 0.0]).unwrap();
        assert!(dot(n, at.direction([1.0, -1.0, 0.0])).abs() < 1e-4);
        assert!(dot(n, at.direction([0.0, 0.0, 1.0])).abs() < 1e-4);
    }

    #[test]
    fn an_object_with_no_volume_has_no_placement() {
        assert!(Placement::new([0.0; 3], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 1.0], 1.0).is_none());
        assert!(Placement::new([f32::NAN; 3], [1.0, 0.0, 0.0, 0.0], [1.0; 3], 1.0).is_none());
    }

    #[test]
    fn the_closest_point_of_a_triangle() {
        let t = [[0.0; 3], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]];
        assert!(close(closest_on_triangle([2.0, 2.0, 5.0], t), [2.0, 2.0, 0.0]));
        assert!(close(closest_on_triangle([-3.0, -3.0, 1.0], t), [0.0; 3]));
        assert!(close(closest_on_triangle([5.0, -3.0, 0.0], t), [5.0, 0.0, 0.0]));
        assert!(close(closest_on_triangle([10.0, 10.0, 0.0], t), [5.0, 5.0, 0.0]));
    }
}
