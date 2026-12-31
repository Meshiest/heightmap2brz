//! Draws the ground without the game. It shows shapes and colors, not the
//! game's lighting.

use image::{Rgb, RgbImage};
use rayon::prelude::*;

use super::{Terrain, palette::srgb};

const SKY: [f32; 3] = [0.45, 0.65, 0.95];
const SEA: [f32; 3] = [0.02, 0.12, 0.2];
const SUN: [f32; 3] = [0.45, 0.3, 0.84];
/// Half the picture's height, a step from the camera.
const ZOOM: f32 = 0.55;

fn mix(a: [f32; 3], b: [f32; 3], share: f32) -> [f32; 3] {
    [0, 1, 2].map(|k| a[k] + (b[k] - a[k]) * share)
}

impl Terrain {
    /// The ground from above one of its corners. Ground that repeats goes on
    /// to the horizon.
    pub fn picture(&self, width: u32, height: u32) -> RgbImage {
        let square = self.axes[0].square.max(self.axes[1].square);
        let span = self
            .axes
            .iter()
            .map(|a| a.cells as f32 * a.square)
            .fold(0.0, f32::max);
        let (low, high) = self.range();
        // straight at the middle of the ground
        let ahead = [0.64f32, 0.768];
        let far = span * 0.95;
        let from = [
            -ahead[0] * far,
            -ahead[1] * far,
            (low + high) / 2.0 + span * 0.6,
        ];
        let from = [from[0], from[1], from[2].max(high + span * 0.2)];
        let tilt = (from[2] - (low + high) / 2.0) / far;
        let scale = height as f32 / 2.0 / ZOOM;
        let end = if self.repeats() {
            span * 12.0
        } else {
            span * 3.0
        };
        let columns: Vec<Vec<[f32; 3]>> = (0..width)
            .into_par_iter()
            .map(|column| {
                let aside = (column as f32 + 0.5 - width as f32 / 2.0) / scale;
                let along = [ahead[0] - ahead[1] * aside, ahead[1] + ahead[0] * aside];
                let mut pixels = vec![SKY; height as usize];
                // the rows from here on are drawn
                let mut drawn = height as usize;
                let mut beyond = true;
                let mut t = span * 0.05;
                while t < end && drawn > 0 {
                    let at = [from[0] + along[0] * t, from[1] + along[1] * t];
                    if let Some((z, mut color)) = self.seen(at, square) {
                        let row = height as f32 / 2.0 + ((from[2] - z) / t - tilt) * scale;
                        let row = row.clamp(0.0, drawn as f32) as usize;
                        if beyond {
                            // the cliff that the ground ends with
                            color = color.map(|v| v * 0.35);
                        }
                        let haze = 1.0 - (-t / (span * 6.0)).exp();
                        pixels[row..drawn].fill(mix(color, SKY, haze));
                        drawn = row;
                        beyond = false;
                    } else {
                        beyond = true;
                    }
                    t += (t * 0.002).max(square * 0.25);
                }
                pixels
            })
            .collect();
        RgbImage::from_fn(width, height, |x, y| {
            Rgb(srgb(columns[x as usize][y as usize]))
        })
    }

    /// The height and the lit color of what is seen from above a point.
    fn seen(&self, [x, y]: [f32; 2], step: f32) -> Option<(f32, [f32; 3])> {
        let ground = self.height(x, y);
        let z = ground.or(self.water)?;
        let mut color = SEA;
        if let (Some(z), Some(colors)) = (ground, self.colors(x, y)) {
            let rise = |dx, dy| self.height(x + dx, y + dy).map_or(0.0, |h| (h - z) / step);
            let normal = [-rise(step, 0.0), -rise(0.0, step), 1.0];
            let long = normal.iter().map(|v| v * v).sum::<f32>().sqrt();
            let sun: f32 = (0..3).map(|k| normal[k] / long * SUN[k]).sum();
            let light = 0.35 + 0.15 / long + 0.8 * sun.max(0.0);
            // the colors of a look are spread over the ground by chance
            let [a, b] = [x, y].map(|v| (v / 40.0).floor() as i32);
            let spot = a.wrapping_mul(73_856_093) ^ b.wrapping_mul(19_349_663);
            let pick = (spot >> 7).rem_euclid(colors.len() as i32);
            color = colors[pick as usize].map(|v| v * light);
        }
        match self.water {
            Some(water) if water > z => Some((water, mix(color, SEA, 0.6))),
            _ => Some((z, color)),
        }
    }
}
