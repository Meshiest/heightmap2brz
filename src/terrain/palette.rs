//! The game's default color palette, which painted terrain takes its colors
//! from. A painted voxel stores a color's place in it, counted from 1.

/// The colors, linear.
#[rustfmt::skip]
pub const COLORS: [[u8; 3]; 96] = [
    [255, 255, 255], [184, 184, 184], [136, 136, 136], [114, 114, 114],
    [90, 90, 90], [57, 57, 57], [35, 35, 35], [24, 24, 24],
    [17, 17, 17], [6, 6, 6], [2, 2, 2], [0, 0, 0],
    [87, 5, 9], [235, 6, 6], [255, 29, 3], [246, 73, 6],
    [235, 157, 6], [61, 164, 4], [9, 139, 5], [3, 16, 255],
    [12, 244, 255], [163, 35, 85], [48, 8, 72], [14, 6, 49],
    [41, 25, 25], [96, 71, 73], [181, 131, 134], [45, 44, 27],
    [114, 109, 65], [144, 139, 100], [27, 45, 28], [65, 114, 68],
    [100, 144, 103], [30, 39, 41], [71, 92, 96], [131, 171, 181],
    [23, 5, 2], [90, 16, 5], [77, 20, 1], [77, 30, 7],
    [144, 60, 18], [166, 104, 62], [255, 159, 78], [255, 121, 78],
    [50, 20, 13], [21, 12, 3], [51, 33, 13], [194, 163, 58],
    [19, 2, 1], [73, 4, 1], [190, 23, 18], [190, 59, 53],
    [255, 149, 156], [255, 79, 38], [255, 41, 2], [171, 54, 27],
    [109, 64, 5], [171, 99, 8], [255, 146, 11], [255, 175, 47],
    [22, 37, 1], [67, 80, 12], [122, 144, 30], [101, 255, 81],
    [13, 204, 47], [0, 77, 0], [11, 54, 11], [5, 30, 3],
    [5, 18, 5], [8, 43, 27], [9, 96, 53], [8, 146, 66],
    [5, 13, 17], [11, 30, 44], [1, 34, 64], [0, 65, 122],
    [8, 118, 200], [5, 152, 171], [80, 147, 163], [134, 250, 255],
    [86, 119, 242], [37, 55, 235], [12, 25, 156], [1, 4, 44],
    [8, 0, 30], [18, 0, 57], [56, 19, 100], [141, 45, 255],
    [255, 93, 255], [253, 149, 255], [255, 58, 116], [91, 18, 55],
    [255, 24, 255], [255, 0, 55], [127, 0, 29], [55, 0, 55],
];

/// A linear color in OKLab, where distances are close to how different two
/// colors look.
pub fn oklab([r, g, b]: [f32; 3]) -> [f32; 3] {
    let l = (0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b).cbrt();
    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    ]
}

pub struct Palette([[f32; 3]; 96]);

impl Default for Palette {
    fn default() -> Self {
        Self(COLORS.map(|c| oklab(c.map(|v| v as f32 / 255.0))))
    }
}

impl Palette {
    /// The paint value of the color closest to a linear one.
    pub fn nearest(&self, linear: [f32; 3]) -> u8 {
        let want = oklab(linear);
        let distance = |c: &[f32; 3]| -> f32 { (0..3).map(|k| (c[k] - want[k]).powi(2)).sum() };
        let best = (0..self.0.len()).min_by(|&a, &b| distance(&self.0[a]).total_cmp(&distance(&self.0[b])));
        best.unwrap_or(0) as u8 + 1
    }
}

/// The linear color of a paint value.
pub fn color(paint: u8) -> [f32; 3] {
    COLORS[(paint.max(1) as usize - 1).min(COLORS.len() - 1)].map(|v| v as f32 / 255.0)
}

/// A linear color as the terrain scripts write it: 0xRRGGBB in sRGB.
pub fn hex(linear: [f32; 3]) -> u32 {
    srgb(linear).iter().fold(0, |out, &v| out << 8 | v as u32)
}

/// A linear color in sRGB.
pub fn srgb(linear: [f32; 3]) -> [u8; 3] {
    linear.map(|v| {
        let v = v.clamp(0.0, 1.0);
        let s = if v <= 0.003_130_8 {
            v * 12.92
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0).round() as u8
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::srgb_to_linear_f32;

    #[test]
    fn the_paint_values_are_the_games() {
        // read back from a world that the game painted with these colors
        for (srgb, paint) in [
            ([255, 0, 0], 14),
            ([0, 255, 0], 65),
            ([0, 0, 255], 20),
            ([128, 128, 128], 6),
            ([0, 255, 255], 21),
            ([58, 127, 58], 67),
        ] {
            assert_eq!(Palette::default().nearest(srgb.map(srgb_to_linear_f32)), paint, "{srgb:?}");
        }
    }

    #[test]
    fn every_color_is_its_own_nearest() {
        let palette = Palette::default();
        for paint in 1..=96 {
            assert_eq!(color(palette.nearest(color(paint))), color(paint));
        }
    }

    #[test]
    fn hex_is_srgb() {
        assert_eq!(hex([1.0, 0.0, srgb_to_linear_f32(128)]), 0xff0080);
    }
}
