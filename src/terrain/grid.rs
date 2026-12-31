//! Where the pixels of an image are on the ground, and how an image is made
//! smaller and its edges joined.

use super::Edges;

/// How one repeat of the pixels goes over into the next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Join {
    /// There is no next one.
    End,
    /// The last pixel is beside the first.
    Wrap,
    /// The first and the last pixel are where it turns around.
    Mirror,
}

/// The pixels along one side of the ground.
#[derive(Debug, Clone, Copy)]
pub struct Axis {
    /// The pixels.
    pub samples: usize,
    /// The squares between them.
    pub cells: usize,
    /// The length of a square, in world units.
    pub square: f32,
    /// The pixels of the image from one of these to the next.
    pub step: f64,
    pub join: Join,
}

impl Axis {
    /// The pixel in the middle of the world.
    fn middle(&self) -> usize {
        self.samples / 2
    }

    /// The squares before the ground repeats.
    pub fn period(&self) -> usize {
        if self.join == Join::Mirror {
            2 * self.cells
        } else {
            self.cells
        }
    }

    /// The pixel that is the `i`th from the first one on.
    pub fn index(&self, i: i64) -> usize {
        let last = self.samples as i64 - 1;
        let at = match self.join {
            Join::End => i.clamp(0, last),
            Join::Wrap => i.rem_euclid(self.samples as i64),
            Join::Mirror => last - (i.rem_euclid(2 * last) - last).abs(),
        };
        at as usize
    }

    /// The world's coordinate of the `i`th pixel.
    pub fn place(&self, i: i64) -> f32 {
        (i - self.middle() as i64) as f32 * self.square
    }

    /// The square at a coordinate, and how far the point is through it. The
    /// same steps as in [`Axis::script`].
    pub fn locate(&self, at: f32) -> Option<(i64, f32)> {
        let end = self.cells as f32;
        let at = at / self.square + self.middle() as f32;
        let at = match self.join {
            Join::End if at < 0.0 || at > end => return None,
            Join::End => at,
            Join::Wrap => at.rem_euclid(end),
            Join::Mirror => end - (at.rem_euclid(2.0 * end) - end).abs(),
        };
        let cell = at.floor().min(end - 1.0);
        Some((cell as i64, at - cell))
    }

    /// Luau that sets `name` to a point's distance from the first pixel, in
    /// squares, and `c` and the name to its square.
    pub fn script(&self, name: &str) -> String {
        let (square, middle, cells) = (self.square, self.middle(), self.cells);
        let at = format!("p.{name} / {square} + {middle}");
        let (at, turn) = match self.join {
            Join::End => (at, String::new()),
            Join::Wrap => (format!("({at}) % {cells}"), String::new()),
            Join::Mirror => (
                format!("({at}) % {}", 2 * cells),
                format!(
                    "\t\t{name} = if {name} > {cells} then {} - {name} else {name}\n",
                    2 * cells
                ),
            ),
        };
        format!(
            "\t\tlocal {name} = {at}\n{turn}\
             \t\tlocal c{name} = math.min(math.floor({name}), {})\n",
            cells - 1
        )
    }
}

/// How the pixels along one side of an image become an [`Axis`].
#[derive(Debug, Clone)]
pub struct Plan {
    /// The pixels of the image.
    pub pixels: usize,
    /// How many of them are faded into those at the other end.
    blend: usize,
    cells: usize,
    /// The pixels from one sample to the next.
    step: f64,
    join: Join,
}

/// The pixels that a sample is made of, each with its share.
pub type Taps = Vec<(usize, f64)>;

fn blended(pixels: usize, edges: Edges) -> usize {
    match edges {
        Edges::Blend(share) => {
            ((pixels as f64 * share as f64).round() as usize).clamp(1, (pixels / 2).max(1))
        }
        _ => 0,
    }
}

impl Plan {
    /// The squares that an image has along one side.
    pub fn squares(pixels: usize, edges: Edges) -> usize {
        match edges {
            Edges::End | Edges::Mirror => pixels - 1,
            Edges::Plain | Edges::Blend(_) => pixels - blended(pixels, edges),
        }
    }

    /// `shrink` is how many times fewer pixels there should be.
    pub fn new(pixels: usize, edges: Edges, shrink: f64) -> Self {
        let squares = Self::squares(pixels, edges);
        // a bit more, as the shrink is a rounded fraction of the squares
        let cells = ((squares as f64 / shrink + 1e-6) as usize).clamp(1, squares);
        Self {
            pixels,
            blend: blended(pixels, edges),
            cells,
            step: squares as f64 / cells as f64,
            join: match edges {
                Edges::End => Join::End,
                Edges::Mirror => Join::Mirror,
                Edges::Plain | Edges::Blend(_) => Join::Wrap,
            },
        }
    }

    pub fn axis(&self, size: f32) -> Axis {
        Axis {
            samples: self.samples(),
            cells: self.cells,
            square: (size as f64 * self.step) as f32,
            step: self.step,
            join: self.join,
        }
    }

    fn samples(&self) -> usize {
        self.cells + (self.join != Join::Wrap) as usize
    }

    /// What each sample is made of in an image that has `pixels` along this
    /// side: the heightmap itself, or its colors in another size.
    pub fn taps(&self, pixels: usize) -> Vec<Taps> {
        let scale = pixels as f64 / self.pixels as f64;
        let wraps = self.join == Join::Wrap && self.blend == 0;
        let around = |at: f64| -> Taps {
            let at = (at + 0.5) * scale - 0.5;
            let reach = (self.step * scale).max(1.0);
            let (from, to) = ((at - reach).ceil() as i64, (at + reach).floor() as i64);
            let near = |i: i64| 1.0 - (i as f64 - at).abs() / reach;
            let mut taps: Taps = (from..=to)
                .filter(|&i| near(i) > 1e-9)
                .filter(|i| wraps || (0..pixels as i64).contains(i))
                .map(|i| (i.rem_euclid(pixels as i64) as usize, near(i)))
                .collect();
            let all: f64 = taps.iter().map(|t| t.1).sum();
            taps.iter_mut().for_each(|t| t.1 /= all);
            taps
        };
        // those past the period are what the first ones start as
        let faded = if self.blend == 0 {
            0
        } else {
            ((self.blend - 1) as f64 / self.step) as usize + 1
        };
        (0..self.samples())
            .map(|i| {
                let mut taps = around(i as f64 * self.step);
                if i < faded {
                    let t = i as f64 / faded as f64;
                    let share = t * t * (3.0 - 2.0 * t);
                    taps.iter_mut().for_each(|t| t.1 *= share);
                    let past = around((i + self.cells) as f64 * self.step);
                    taps.extend(past.into_iter().map(|(p, s)| (p, s * (1.0 - share))));
                }
                taps
            })
            .collect()
    }
}

/// An image at the samples along x and y, by x fastest.
pub fn resample<const N: usize>(
    pixel: impl Fn(u32, u32) -> [f64; N],
    [across, along]: &[Vec<Taps>; 2],
) -> Vec<[f64; N]> {
    let add = |sum: &mut [f64; N], v: &[f64; N], share: f64| {
        for (sum, v) in sum.iter_mut().zip(v) {
            *sum += v * share;
        }
    };
    let rows = along.iter().flatten().map(|t| t.0 + 1).max().unwrap_or(0);
    let narrow: Vec<[f64; N]> = (0..rows as u32)
        .flat_map(|y| across.iter().map(move |taps| (y, taps)))
        .map(|(y, taps)| {
            let mut sum = [0.0; N];
            taps.iter()
                .for_each(|&(x, share)| add(&mut sum, &pixel(x as u32, y), share));
            sum
        })
        .collect();
    let width = across.len();
    let mut out = vec![[0.0; N]; width * along.len()];
    for (row, taps) in out.chunks_mut(width).zip(along) {
        for &(y, share) in taps {
            for (sum, v) in row.iter_mut().zip(&narrow[y * width..]) {
                add(sum, v, share);
            }
        }
    }
    out
}
