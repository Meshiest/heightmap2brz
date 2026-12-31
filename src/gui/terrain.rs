//! The heightmap to terrain pane: pick images, set how they become ground, and
//! write a world. The work is in [`crate::terrain`].
//!
//! The preview is made from the finished terrain whenever something changes,
//! so what it shows is what is written.

use std::sync::Arc;

use egui::{Color32, TextureHandle, Ui};
use image::RgbImage;
use log::{error, info};
use poll_promise::Promise;

use crate::gui::{
    blockland::{out_file_problem, take_ready},
    theme::{icons, widgets},
    util::{PickedImage, bound_pane_width, note, out_file_warning_row, pick_images, thumb},
};
use crate::map::{Colormap, ColormapPNG, HeightmapPNG};
use crate::terrain::{BLEND, Edges, Options, Terrain, world::file_name};

/// How the repeats of the ground join.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Join {
    Mirror,
    Blend,
    Plain,
}

/// Which of the picked images a pick is for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Target {
    Heights,
    Colors,
}

/// All that the ground is made from.
#[derive(Clone)]
struct Input {
    heights: Vec<PickedImage>,
    colors: Option<PickedImage>,
    high_detail: bool,
    options: Options,
}

impl PartialEq for Input {
    fn eq(&self, other: &Self) -> bool {
        let images = |i: &Self| -> Vec<*const image::RgbaImage> {
            i.heights
                .iter()
                .chain(&i.colors)
                .map(|p| Arc::as_ptr(&p.image))
                .collect()
        };
        images(self) == images(other)
            && self.colors.is_some() == other.colors.is_some()
            && self.high_detail == other.high_detail
            && self.options == other.options
    }
}

impl Input {
    fn build(&self) -> Result<(Terrain, RgbImage), String> {
        let images = self.heights.iter().map(|p| (*p.image).clone()).collect();
        let heights = HeightmapPNG::from_images(images, self.high_detail)?;
        let colors = self
            .colors
            .as_ref()
            .map(|p| ColormapPNG::from_image((*p.image).clone()));
        let colors = colors.as_ref().map(|c| c as &dyn Colormap);
        let terrain = Terrain::new(&heights, colors, &self.options).map_err(|e| e.to_string())?;
        let picture = terrain.picture(960, 540);
        Ok((terrain, picture))
    }
}

/// The ground of an input, or why there is none.
type Built = Result<(Arc<Terrain>, TextureHandle), String>;
type Building = Promise<Result<(Terrain, RgbImage), String>>;

pub struct TerrainApp {
    heights: Vec<PickedImage>,
    colors: Option<PickedImage>,
    pending_pick: Option<(Target, Promise<Vec<PickedImage>>)>,
    high_detail: bool,
    options: Options,
    repeat: bool,
    join: Join,
    /// The share of each side that is blended, in percent.
    blend: f32,
    sea: bool,
    sea_height: f32,
    out_file: String,
    building: Option<(Input, Building)>,
    built: Option<(Input, Built)>,
    writing: Option<Promise<Result<String, String>>>,
}

impl Default for TerrainApp {
    fn default() -> Self {
        Self {
            heights: vec![],
            colors: None,
            pending_pick: None,
            high_detail: false,
            options: Options::default(),
            repeat: false,
            join: Join::Mirror,
            blend: BLEND * 100.0,
            sea: false,
            sea_height: 200.0,
            out_file: "terrain.brdb".into(),
            building: None,
            built: None,
            writing: None,
        }
    }
}

/// Does work on a thread, or right now in the browser, which has none.
fn work<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> Promise<T> {
    #[cfg(not(target_arch = "wasm32"))]
    return Promise::spawn_thread("terrain", work);
    #[cfg(target_arch = "wasm32")]
    Promise::from_ready(work())
}

fn write(terrain: &Terrain, out_file: &str) -> Result<String, String> {
    const MADE_BY: &str = "heightmap2terrain";
    let name = out_file.rsplit(['/', '\\']).next().unwrap_or(out_file);
    let name = name.rsplit_once('.').map_or(name, |(stem, _)| stem);
    let world = terrain.world(name).map_err(|e| e.to_string())?;
    #[cfg(not(target_arch = "wasm32"))]
    crate::terrain::world::write(out_file.as_ref(), MADE_BY, world)?;
    #[cfg(target_arch = "wasm32")]
    crate::gui::util::download_bytes(out_file, &crate::terrain::world::to_bytes(MADE_BY, world)?)?;
    Ok(format!(
        "Wrote {out_file}. It goes in Brickadia's Saved/Worlds folder."
    ))
}

impl TerrainApp {
    fn input(&self) -> Input {
        let edges = match (self.repeat, self.join) {
            (false, _) => Edges::End,
            (_, Join::Mirror) => Edges::Mirror,
            (_, Join::Blend) => Edges::Blend(self.blend / 100.0),
            (_, Join::Plain) => Edges::Plain,
        };
        Input {
            heights: self.heights.clone(),
            colors: self.colors.clone(),
            high_detail: self.high_detail,
            options: Options {
                edges,
                water: self.sea.then_some(self.sea_height),
                ..self.options
            },
        }
    }

    fn poll(&mut self, ui: &Ui) {
        if let Some((target, promise)) = self.pending_pick.take() {
            match promise.try_take() {
                Ok(images) => self.pick(target, images),
                Err(promise) => self.pending_pick = Some((target, promise)),
            }
        }
        if let Some((input, promise)) = self.building.take() {
            match promise.try_take() {
                Ok(result) => {
                    let built = result.map(|(terrain, picture)| {
                        let size = [picture.width() as usize, picture.height() as usize];
                        let image = egui::ColorImage::from_rgb(size, &picture);
                        let picture = ui.ctx().load_texture("terrain", image, Default::default());
                        (Arc::new(terrain), picture)
                    });
                    self.built = Some((input, built));
                }
                Err(promise) => self.building = Some((input, promise)),
            }
        }
        match take_ready(&mut self.writing) {
            Some(Ok(done)) => info!("{done}"),
            Some(Err(e)) => error!("{e}"),
            None => {}
        }
        // a slider that is still held would start this again and again
        let held = ui.input(|i| i.pointer.any_down());
        if !self.heights.is_empty() && self.building.is_none() && !held {
            let input = self.input();
            if self.built.as_ref().is_none_or(|b| b.0 != input) {
                let job = input.clone();
                self.building = Some((input, work(move || job.build())));
            }
        }
        if self.pending_pick.is_some() || self.building.is_some() || self.writing.is_some() {
            ui.ctx().request_repaint();
        }
    }

    fn pick(&mut self, target: Target, images: Vec<PickedImage>) {
        let Some(first) = images.first() else {
            return;
        };
        match target {
            Target::Heights => {
                let stem = first
                    .name
                    .rsplit_once('.')
                    .map_or(&*first.name, |(stem, _)| stem);
                self.out_file = format!("{}.brdb", file_name(stem));
                self.heights = images;
            }
            Target::Colors => self.colors = images.into_iter().next(),
        }
    }

    /// The ground of what is set now, once it is there.
    fn current(&self) -> Option<&Built> {
        let (input, built) = self.built.as_ref()?;
        (!self.heights.is_empty() && *input == self.input()).then_some(built)
    }

    fn draw_images(&mut self, ui: &mut Ui, target: Target) {
        let (label, text) = match target {
            Target::Heights => (
                "Select heightmaps",
                "Brighter is higher. The values of several images of one size are added up.",
            ),
            Target::Colors => (
                "Select colormap",
                "Optional, in any size. Without one, the ground is colored by height and slope.",
            ),
        };
        ui.label(text);
        if widgets::info(ui, format!("{}  {label}", icons::IMAGE)).clicked()
            && self.pending_pick.is_none()
        {
            self.pending_pick = Some((target, pick_images(target == Target::Heights)));
        }
        let mut removed = None;
        let images = match target {
            Target::Heights => &self.heights[..],
            Target::Colors => self.colors.as_slice(),
        };
        if !images.is_empty() {
            egui::Grid::new(label)
                .striped(true)
                .spacing([8.0, 4.0])
                .min_col_width(4.0)
                .show(ui, |ui| {
                    for (i, image) in images.iter().enumerate() {
                        if widgets::danger_icon(ui, icons::XMARK).clicked() {
                            removed = Some(i);
                        }
                        thumb(ui, image);
                        ui.add(egui::Label::new(&image.name).truncate());
                        ui.end_row();
                    }
                });
        }
        match (removed, target) {
            (Some(i), Target::Heights) => drop(self.heights.remove(i)),
            (Some(_), Target::Colors) => self.colors = None,
            (None, _) => {}
        }
    }

    fn draw_settings(&mut self, ui: &mut Ui) {
        widgets::settings_table(ui, |ui, t| {
            let place = if cfg!(target_arch = "wasm32") {
                "Put the downloaded world in Brickadia's Saved/Worlds folder"
            } else {
                "Relative to the exe. Brickadia finds worlds in its Saved/Worlds folder"
            };
            t.row_hover(ui, "Save Destination", Some(place), |ui| {
                widgets::text_field(ui, &mut self.out_file, "File Name");
            });
            if let Some(problem) = out_file_problem(&self.out_file) {
                t.row(ui, "Warning", |ui| {
                    ui.colored_label(Color32::RED, problem);
                });
            } else {
                out_file_warning_row(t, ui, &self.out_file);
            }

            let hover = "The distance from one pixel to the next. 10 units are a stud, and a \
                         voxel of terrain is 32 units, so less than that loses detail";
            t.row_hover(ui, "Horizontal Scale", Some(hover), |ui| {
                let size = egui::Slider::new(&mut self.options.size, 10.0..=1000.0);
                widgets::slider(ui, size.logarithmic(true).max_decimals(0).text("units"));
            });
            let hover = "The height of one step of a pixel's value: a shade of gray, or a step \
                         of a high detail map";
            t.row_hover(ui, "Vertical Scale", Some(hover), |ui| {
                let vertical = egui::Slider::new(&mut self.options.vertical, 0.0..=1000.0);
                let vertical = vertical.logarithmic(true).smallest_positive(0.0001);
                widgets::slider(ui, vertical.max_decimals(6).text("units"));
            });

            t.row_hover(
                ui,
                "Edges",
                Some("What is past the edge of the image"),
                |ui| {
                    ui.vertical(|ui| {
                        widgets::toggle(ui, &mut self.repeat, "Repeat without end")
                            .on_hover_text("Off ends the ground at the edge of the image");
                        if self.repeat {
                            self.draw_join(ui);
                        }
                    });
                },
            );

            t.row_hover(
                ui,
                "Water",
                Some("Brickadia has one sea with one height"),
                |ui| {
                    ui.horizontal(|ui| {
                        widgets::toggle(ui, &mut self.sea, "Sea");
                        if self.sea {
                            ui.add(
                                egui::DragValue::new(&mut self.sea_height)
                                    .speed(5.0)
                                    .suffix(" units"),
                            )
                            .on_hover_text("Black in the heightmap is at 0");
                        }
                    });
                },
            );

            t.row_hover(ui, "Options", Some("How the images are read"), |ui| {
                let hd = widgets::toggle(ui, &mut self.high_detail, "HD Map")
                    .on_hover_text("Using a high detail rgb color encoded heightmap");
                if hd.changed() {
                    let default = Options::default().vertical;
                    self.options.vertical = if self.high_detail { 1.0 } else { default };
                }
            });

            let size = match self.current() {
                Some(Ok((terrain, _))) => terrain.summary(),
                _ => "Select a heightmap to see the size of the ground".into(),
            };
            t.row_hover(ui, "Size", Some("10 units are a stud"), |ui| {
                ui.label(size);
            });
        });
    }

    fn draw_join(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            for (join, name, hover) in [
                (
                    Join::Mirror,
                    "Mirror",
                    "Every other repeat is turned around, so the edges always fit",
                ),
                (
                    Join::Blend,
                    "Blend",
                    "The edges fade into each other. Hills there get flatter, and the ground \
                     repeats a little sooner",
                ),
                (
                    Join::Plain,
                    "Plain",
                    "The image as it is, for one that is made to tile. Others get a cliff",
                ),
            ] {
                widgets::radio(ui, &mut self.join, join, name).on_hover_text(hover);
            }
        });
        if self.join == Join::Blend {
            let blend = egui::Slider::new(&mut self.blend, 1.0..=50.0);
            widgets::slider(ui, blend.max_decimals(1).suffix("%").text("of each side"));
        }
    }

    pub fn draw(&mut self, ui: &mut Ui) {
        bound_pane_width(ui);
        ui.add_enabled_ui(self.writing.is_none(), |ui| {
            widgets::section(ui, "Heightmap Images", |ui| {
                self.draw_images(ui, Target::Heights)
            });
            ui.add_space(10.0);
            widgets::section(ui, "Colormap Image", |ui| {
                self.draw_images(ui, Target::Colors)
            });
            ui.add_space(10.0);
            widgets::section(ui, "Settings", |ui| self.draw_settings(ui));
        });
        // the last one stays while the next is made
        if let Some((_, Ok((terrain, picture)))) = &self.built
            && !self.heights.is_empty()
        {
            ui.add_space(10.0);
            widgets::section(ui, "Preview", |ui| {
                if let Some(shrunk) = terrain.shrunk_note() {
                    ui.colored_label(Color32::from_rgb(255, 200, 100), format!("Note: {shrunk}"));
                }
                let width = ui.available_width().min(720.0);
                ui.add(egui::Image::new(picture).max_width(width));
            });
        }
    }

    pub fn draw_footer(&mut self, ui: &mut Ui) {
        bound_pane_width(ui);
        self.poll(ui);
        if self.heights.is_empty() {
            note(ui, "Select a heightmap to convert");
            return;
        }
        if self.writing.is_some() {
            return widgets::loading(ui, "Writing the world");
        }
        let terrain = match self.current() {
            None => return widgets::loading(ui, "Making the ground"),
            Some(Err(e)) => {
                ui.colored_label(Color32::RED, e);
                return;
            }
            Some(Ok((terrain, _))) => Arc::clone(terrain),
        };
        if let Some(problem) = out_file_problem(&self.out_file) {
            ui.colored_label(Color32::RED, problem);
        } else if widgets::primary(ui, format!("{}  Convert to terrain", icons::DOWNLOAD)).clicked()
        {
            let out_file = self.out_file.trim().to_owned();
            self.writing = Some(work(move || write(&terrain, &out_file)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgba, RgbaImage};

    fn painted(app: &mut TerrainApp) -> Vec<String> {
        let ctx = egui::Context::default();
        crate::gui::theme::install(&ctx);
        egui_extras::install_image_loaders(&ctx);
        let size = egui::vec2(900.0, 1600.0);
        let mut texts = vec![];
        for frame in 0..3000 {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)),
                ..Default::default()
            };
            let waited = app.building.is_some();
            let out = ctx.run(input, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    app.draw(ui);
                    app.draw_footer(ui);
                });
            });
            texts = out
                .shapes
                .iter()
                .filter_map(|c| match &c.shape {
                    egui::epaint::Shape::Text(t) => Some(t.galley.text().to_string()),
                    _ => None,
                })
                .collect();
            if frame > 2 && !waited && app.building.is_none() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        texts
    }

    fn picked(name: &str, width: u32) -> PickedImage {
        let image = RgbaImage::from_fn(width, 30, |x, _| Rgba([x as u8, 0, 0, 255]));
        PickedImage {
            name: name.into(),
            image: Arc::new(image),
        }
    }

    #[test]
    fn the_pane_converts_what_is_picked() {
        let mut app = TerrainApp::default();
        let has = |texts: &[String], part: &str| texts.iter().any(|t| t.contains(part));
        let texts = painted(&mut app);
        assert!(
            has(&texts, "SELECT HEIGHTMAPS") && !has(&texts, "CONVERT"),
            "{texts:?}"
        );

        app.pick(Target::Heights, vec![picked("My hills.png", 40)]);
        assert_eq!(app.out_file, "My_hills.brdb");
        let texts = painted(&mut app);
        assert!(
            has(&texts, "CONVERT TO TERRAIN") && has(&texts, "end at the edge"),
            "{texts:?}"
        );
        assert!(!has(&texts, "Mirror"));

        app.repeat = true;
        let texts = painted(&mut app);
        assert!(
            has(&texts, "Mirror") && has(&texts, "repeat without end"),
            "{texts:?}"
        );

        app.out_file = "hills.brz".into();
        assert!(!has(&painted(&mut app), "CONVERT TO TERRAIN"));
    }

    #[test]
    fn images_that_can_not_be_ground_are_refused_in_the_pane() {
        let mut app = TerrainApp::default();
        app.pick(Target::Heights, vec![picked("a.png", 1)]);
        let texts = painted(&mut app);
        assert!(
            texts.iter().any(|t| t.contains("at least 2 each way")),
            "{texts:?}"
        );
        app.pick(
            Target::Heights,
            vec![picked("a.png", 40), picked("b.png", 41)],
        );
        let texts = painted(&mut app);
        assert!(texts.iter().any(|t| t.contains("Mismatched")), "{texts:?}");
        assert!(
            !texts.iter().any(|t| t.contains("CONVERT TO TERRAIN")),
            "{texts:?}"
        );
    }
}
