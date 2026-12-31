//! Finds a map's textures and samples them at the size of a voxel.

use std::{collections::HashMap, sync::Arc};

use super::{
    files::{Files, folder_of},
    palette::oklab,
};
use crate::util::srgb_to_linear_f32_table;

/// Images larger than this are not decoded.
const MAX_SIDE: u32 = 8192;

/// A linear color and how opaque it is.
type Texel = [f32; 4];

/// A texture as linear colors, with every smaller size down to one texel.
pub struct Texture {
    levels: Vec<(usize, usize, Vec<Texel>)>,
}

fn rgb([r, g, b, _]: Texel) -> [f32; 3] {
    [r, g, b]
}

/// The average of some texels. A see-through one counts for less.
fn mean(texels: &[Texel]) -> Texel {
    let n = texels.len().max(1) as f32;
    let opaque: f32 = texels.iter().map(|t| t[3]).sum();
    let color = |k: usize| {
        if opaque > 0.0 {
            texels.iter().map(|t| t[k] * t[3]).sum::<f32>() / opaque
        } else {
            texels.iter().map(|t| t[k]).sum::<f32>() / n
        }
    };
    [color(0), color(1), color(2), opaque / n]
}

impl Texture {
    pub fn solid(color: [f32; 3]) -> Self {
        Self {
            levels: vec![(1, 1, vec![[color[0], color[1], color[2], 1.0]])],
        }
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes))
            .with_guessed_format()
            .ok()?;
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(MAX_SIDE);
        limits.max_image_height = Some(MAX_SIDE);
        reader.limits(limits);
        let image = reader.decode().ok()?.to_rgba8();
        let table = srgb_to_linear_f32_table();
        let texels = image
            .pixels()
            .map(|p| {
                let [r, g, b, a] = p.0;
                [table[r as usize], table[g as usize], table[b as usize], a as f32 / 255.0]
            })
            .collect();
        let (w, h) = (image.width() as usize, image.height() as usize);
        (w > 0 && h > 0).then(|| Self::from_texels(w, h, texels))
    }

    pub fn from_texels(w: usize, h: usize, texels: Vec<Texel>) -> Self {
        let mut levels = vec![(w, h, texels)];
        while let Some((w, h, from)) = levels.last()
            && (*w > 1 || *h > 1)
        {
            let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
            let mut to = Vec::with_capacity(nw * nh);
            for y in 0..nh {
                for x in 0..nw {
                    let at = |dx: usize, dy: usize| {
                        from[(y * h / nh + dy).min(h - 1) * w + (x * w / nw + dx).min(w - 1)]
                    };
                    let four = [at(0, 0), at(1, 0), at(0, 1), at(1, 1)];
                    to.push(mean(&four));
                }
            }
            levels.push((nw, nh, to));
        }
        Self { levels }
    }

    pub fn size(&self) -> (usize, usize) {
        (self.levels[0].0, self.levels[0].1)
    }

    pub fn average(&self) -> [f32; 3] {
        rgb(self.levels[self.levels.len() - 1].2[0])
    }

    /// The color around a point of the repeating texture, averaged over about
    /// `texels` of its texels in each direction.
    pub fn sample(&self, uv: [f32; 2], texels: f32) -> [f32; 3] {
        rgb(self.texel(uv, texels))
    }

    /// How opaque the texture is around a point, from 0 to 1.
    pub fn opacity(&self, uv: [f32; 2], texels: f32) -> f32 {
        self.texel(uv, texels)[3]
    }

    /// Whether the texture is see-through all over by about the same, as glass
    /// is. That of leaves or blinds has gaps.
    pub fn is_glass(&self) -> bool {
        let (_, _, texels) = &self.levels[0];
        let mut opacity: Vec<f32> = texels.iter().map(|t| t[3]).collect();
        opacity.sort_unstable_by(f32::total_cmp);
        let at = |tenths: usize| opacity[(opacity.len() * tenths / 10).min(opacity.len() - 1)];
        (0.05..0.95).contains(&at(5)) && at(9) - at(1) < 0.35
    }

    fn texel(&self, uv: [f32; 2], texels: f32) -> Texel {
        let level = texels.max(1.0).log2().round() as usize;
        let (w, h, colors) = &self.levels[level.min(self.levels.len() - 1)];
        let at = |v: f32, n: usize| ((v.rem_euclid(1.0) * n as f32) as usize).min(n - 1);
        colors[at(uv[1], *h) * w + at(uv[0], *w)]
    }

    /// Up to `count` colors that stand for the texture, most common first.
    /// They keep the light and dark parts that its average would lose.
    pub fn swatches(&self, count: usize) -> Vec<[f32; 3]> {
        let (_, _, texels) = self
            .levels
            .iter()
            .find(|(w, h, _)| w * h <= 64 * 64)
            .unwrap_or(&self.levels[self.levels.len() - 1]);
        let mut by_light: Vec<([f32; 3], f32)> =
            texels.iter().map(|&t| (rgb(t), oklab(rgb(t))[0])).collect();
        by_light.sort_by(|a, b| a.1.total_cmp(&b.1));
        // one color for each equal share of the texels, from dark to light
        let n = count.min(by_light.len()).max(1);
        (0..n)
            .map(|i| {
                let part = &by_light[i * by_light.len() / n..(i + 1) * by_light.len() / n];
                [0, 1, 2].map(|k| part.iter().map(|(c, _)| c[k]).sum::<f32>() / part.len() as f32)
            })
            .collect()
    }
}

/// The textures of one map, each read once.
#[derive(Default)]
pub struct Textures {
    read: HashMap<String, Option<Arc<Texture>>>,
    /// The names that no file was found for.
    pub missing: Vec<String>,
}

impl Textures {
    /// The texture that a file in `folder` calls `name`, with no extension or
    /// any. The folders above it are searched too, as Torque does, and then
    /// each of `others`.
    pub fn find(
        &mut self,
        files: &mut Files,
        name: &str,
        folder: &str,
        others: &[&str],
    ) -> Option<Arc<Texture>> {
        let key = format!("{folder}|{name}").to_ascii_lowercase();
        if let Some(known) = self.read.get(&key) {
            return known.clone();
        }
        let file = name.rsplit(['/', '\\']).next().unwrap_or(name);
        let mut places = vec![];
        if file != name {
            places.push(name.to_owned());
        }
        let mut dir = folder;
        while !dir.is_empty() {
            places.push(format!("{dir}/{file}"));
            dir = folder_of(dir);
        }
        places.extend(others.iter().map(|o| format!("{o}/{file}")));
        let found = places.iter().find_map(|place| {
            let base = match place.rsplit_once('.') {
                Some((base, "png" | "jpg" | "jpeg" | "PNG" | "JPG" | "bmp" | "gif")) => base,
                _ => place,
            };
            ["png", "jpg", "jpeg"]
                .iter()
                .find_map(|ext| Texture::decode(&files.read(&format!("{base}.{ext}"))?))
        });
        if found.is_none() {
            self.missing.push(name.into());
        }
        let found = found.map(Arc::new);
        self.read.insert(key, found.clone());
        found
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_repeat_and_blur() {
        let (black, white) = ([0.0; 3], [1.0; 3]);
        let opaque = |c: [f32; 3]| [c[0], c[1], c[2], 1.0];
        let t = Texture::from_texels(2, 2, [white, black, black, white].map(opaque).into());
        assert_eq!(t.sample([0.1, 0.1], 1.0), white);
        assert_eq!(t.sample([-0.4, 5.1], 1.0), black);
        assert_eq!(t.sample([0.1, 0.1], 99.0), [0.5; 3]);
        assert_eq!(t.average(), [0.5; 3]);
        assert_eq!(t.swatches(2), [black, white]);
        assert_eq!(Texture::solid(white).swatches(8), [white]);
    }

    #[test]
    fn what_is_see_through_has_no_color() {
        let leaf = [0.0, 1.0, 0.0, 1.0];
        let t = Texture::from_texels(2, 1, vec![leaf, [1.0, 1.0, 1.0, 0.0]]);
        assert_eq!((t.average(), t.opacity([0.0; 2], 9.0)), ([0.0, 1.0, 0.0], 0.5));
        assert!(!t.is_glass());
        let glass = |a: f32, b: f32| {
            Texture::from_texels(2, 1, vec![[1.0, 1.0, 1.0, a], [1.0, 1.0, 1.0, b]]).is_glass()
        };
        assert!(glass(0.4, 0.5) && !glass(0.35, 0.86) && !glass(1.0, 1.0));
    }
}
