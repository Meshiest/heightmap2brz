//! The 3D model pane: pick a glTF model, set how large it gets, and write a
//! world. The work is in [`crate::gltf`].
//!
//! Native converts on a background thread. The browser has no threads, so it
//! does a small part of the work in each frame and stays usable.

#[cfg(not(target_arch = "wasm32"))]
use std::sync::mpsc::{Receiver, Sender, channel};

use egui::{TextureHandle, Ui};
use image::RgbImage;
use log::{error, info, warn};
use poll_promise::Promise;

use crate::{
    blmap::{MapError, file_name, voxel::Look},
    gltf::{
        Conversion, Failure, Fill, GRASS, Input, MADE_BY, Options, Placed, Size, read,
        thickness_for,
    },
    gui::{
        blockland::{out_file_problem, take_ready},
        theme::{icons, widgets},
        util::{bound_pane_width, draw_progress_bar, note, out_file_warning_row},
    },
};

/// The cubes of voxels to make between two reports of the progress.
#[cfg(not(target_arch = "wasm32"))]
const STEP: usize = 256;
/// The milliseconds of work in one frame of the browser.
#[cfg(target_arch = "wasm32")]
const FRAME_MS: f64 = 40.0;

/// Which side of the model has the size that was set.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Fit {
    Longest,
    Height,
    Scale,
}

impl Fit {
    const ALL: [(Self, &'static str); 3] = [
        (Self::Longest, "Longest side"),
        (Self::Height, "Height"),
        (Self::Scale, "Each meter"),
    ];

    fn name(self) -> &'static str {
        Self::ALL.iter().find(|f| f.0 == self).map_or("", |f| f.1)
    }
}

/// Everything that a conversion needs, on its own.
struct Job {
    input: Input,
    options: Options,
    out_file: String,
}

impl Job {
    fn read(&self) -> Result<Conversion, Failure> {
        let placed = Placed::new(read(&self.input)?, &self.options)?;
        info!("{}", placed.summary());
        for (what, count) in &placed.skipped {
            warn!("left out {count} x {what}");
        }
        Conversion::new(placed)
    }

    /// Writes the world and gives its picture.
    fn write(&self, conversion: Conversion) -> Result<RgbImage, Failure> {
        let done = conversion.finish()?;
        #[cfg(not(target_arch = "wasm32"))]
        crate::blmap::write_as(MADE_BY, self.out_file.trim().as_ref(), done.world)?;
        #[cfg(target_arch = "wasm32")]
        crate::gui::util::download_bytes(
            self.out_file.trim(),
            &crate::blmap::to_bytes_as(MADE_BY, done.world)?,
        )
        .map_err(MapError::Write)?;
        info!(
            "Wrote {}. It goes in Brickadia's Saved/Worlds folder.",
            self.out_file
        );
        Ok(done.picture)
    }
}

#[cfg(not(target_arch = "wasm32"))]
enum Report {
    Progress(usize, usize),
    Done(Result<RgbImage, Failure>),
}

#[cfg(not(target_arch = "wasm32"))]
type Running = Receiver<Report>;

/// The job, and its conversion once the model is read.
#[cfg(target_arch = "wasm32")]
type Running = (Job, Option<Conversion>);

pub struct GltfApp {
    picked: Option<Input>,
    pending_pick: Option<Promise<Option<Input>>>,
    fit: Fit,
    studs: f32,
    has_ground: bool,
    ground: [f32; 3],
    options: Options,
    out_file: String,
    running: Option<Running>,
    progress: (usize, usize),
    picture: Option<TextureHandle>,
}

impl Default for GltfApp {
    fn default() -> Self {
        Self {
            picked: None,
            pending_pick: None,
            fit: Fit::Longest,
            studs: 400.0,
            has_ground: true,
            ground: GRASS,
            options: Options::default(),
            out_file: "model.brdb".into(),
            running: None,
            progress: (0, 0),
            picture: None,
        }
    }
}

/// Native takes the file's path, so that the files beside it can be used. The
/// browser gives only what is in the files.
fn pick_model() -> Promise<Option<Input>> {
    let dialog = rfd::AsyncFileDialog::new();
    #[cfg(not(target_arch = "wasm32"))]
    {
        let dialog = dialog.add_filter("glTF models", &["glb", "gltf"]);
        let pick = async move { Some(Input::Path(dialog.pick_file().await?.path().into())) };
        Promise::spawn_thread("pick_model", move || pollster::block_on(pick))
    }
    #[cfg(target_arch = "wasm32")]
    Promise::spawn_async(async move {
        let kinds = ["glb", "gltf", "bin", "png", "jpg", "jpeg", "webp"];
        let mut files = vec![];
        for file in dialog
            .add_filter("glTF models", &kinds)
            .pick_files()
            .await?
        {
            files.push((file.file_name(), file.read().await.into()));
        }
        Some(Input::Files(files))
    })
}

impl GltfApp {
    fn pick(&mut self, input: Input) {
        let name = input.name();
        if name.is_empty() {
            return error!("Select a .glb or .gltf file");
        }
        self.out_file = format!("{}.brdb", file_name(&name));
        self.picture = None;
        self.picked = Some(input);
    }

    fn options(&self) -> Options {
        Options {
            size: match self.fit {
                Fit::Longest => Size::Longest(self.studs),
                Fit::Height => Size::Height(self.studs),
                Fit::Scale => Size::Scale(self.studs),
            },
            ground: self.has_ground.then_some(self.ground),
            ..self.options.clone()
        }
    }

    fn poll(&mut self, ui: &Ui) {
        if let Some(Some(input)) = take_ready(&mut self.pending_pick) {
            self.pick(input);
        }
        if let Some(result) = self.poll_running() {
            self.running = None;
            match result {
                Ok(picture) => {
                    let size = [picture.width() as usize, picture.height() as usize];
                    let image = egui::ColorImage::from_rgb(size, &picture);
                    let name = "gltf_model";
                    self.picture = Some(ui.ctx().load_texture(name, image, Default::default()));
                }
                Err(e) => error!("{e}"),
            }
        }
        if self.pending_pick.is_some() || self.running.is_some() {
            ui.ctx().request_repaint();
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn poll_running(&mut self) -> Option<Result<RgbImage, Failure>> {
        use std::sync::mpsc::TryRecvError;
        let reports = self.running.as_ref()?;
        loop {
            match reports.try_recv() {
                Ok(Report::Progress(done, all)) => self.progress = (done, all),
                Ok(Report::Done(result)) => return Some(result),
                Err(TryRecvError::Empty) => return None,
                Err(TryRecvError::Disconnected) => {
                    return Some(Err(MapError::Write("the conversion stopped".into()).into()));
                }
            }
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn poll_running(&mut self) -> Option<Result<RgbImage, Failure>> {
        let (job, conversion) = self.running.as_mut()?;
        let Some(work) = conversion else {
            return match job.read() {
                Ok(work) => {
                    self.progress = work.progress();
                    *conversion = Some(work);
                    None
                }
                Err(e) => Some(Err(e)),
            };
        };
        let start = js_sys::Date::now();
        while js_sys::Date::now() - start < FRAME_MS {
            match work.step(1) {
                Ok(true) => {}
                Ok(false) => {
                    let work = conversion.take()?;
                    return Some(job.write(work));
                }
                Err(e) => return Some(Err(e)),
            }
        }
        self.progress = work.progress();
        None
    }

    fn generate(&mut self) {
        let Some(input) = self.picked.clone() else {
            return;
        };
        let job = Job {
            input,
            options: self.options(),
            out_file: self.out_file.clone(),
        };
        self.progress = (0, 0);
        self.picture = None;
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (tx, rx) = channel();
            std::thread::spawn(move || {
                let result = convert(&job, &tx);
                // a closed channel means that the window is gone
                let _ = tx.send(Report::Done(result));
            });
            self.running = Some(rx);
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.running = Some((job, None));
        }
    }

    fn draw_input(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            let label = format!("{}  Select model", icons::FOLDER_OPEN);
            if widgets::info(ui, label).clicked() && self.pending_pick.is_none() {
                self.pending_pick = Some(pick_model());
            }
            match &self.picked {
                Some(input) => ui.label(input.name()),
                None => ui.label("A glTF 2.0 model, .glb or .gltf"),
            };
        });
        #[cfg(target_arch = "wasm32")]
        note(
            ui,
            "A .glb has everything in it. Select a .gltf together with its .bin and image files. \
             A model with many triangles can take minutes here, and the desktop version is much \
             faster. Keep this tab in front: browsers pause the ones that are hidden.",
        );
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
                    ui.colored_label(egui::Color32::RED, problem);
                });
            } else {
                out_file_warning_row(t, ui, &self.out_file);
            }

            let hover = "A voxel is 3.2 studs wide. A larger model keeps more detail, and the \
                         file grows";
            t.row_hover(ui, "Size", Some(hover), |ui| {
                ui.horizontal(|ui| {
                    widgets::combo(ui, "gltf_fit", self.fit.name(), 130.0, |ui| {
                        for (fit, name) in Fit::ALL {
                            widgets::combo_item(ui, &mut self.fit, fit, name);
                        }
                    });
                    let studs = egui::DragValue::new(&mut self.studs).suffix(" studs");
                    ui.add(studs.range(0.1..=6400.0).speed(1.0));
                    if self.fit != Fit::Scale {
                        ui.label(format!("{:.0} voxels", self.studs / 3.2));
                    }
                });
            });

            t.row_hover(
                ui,
                "Inside",
                Some("What is behind the model's surface"),
                |ui| {
                    ui.horizontal(|ui| {
                        for (fill, name, hover) in [
                            (
                                Fill::Auto,
                                "Auto",
                                "Closed parts are solid, and the others are thin",
                            ),
                            (Fill::Solid, "Solid", "Parts with gaps are filled in too"),
                            (
                                Fill::Shell,
                                "Shell",
                                "Every surface is thin, with nothing behind it",
                            ),
                        ] {
                            widgets::radio(ui, &mut self.options.fill, fill, name)
                                .on_hover_text(hover);
                        }
                    });
                },
            );

            let hover = "Thinner parts grow to this many voxels. Thin parts of a large model get \
                         holes when seen from far away, so Auto makes them thicker";
            t.row_hover(ui, "Thickness", Some(hover), |ui| {
                // only this one says how large the whole model is
                let auto = (self.fit == Fit::Longest).then(|| thickness_for(self.studs));
                let mut is_auto = self.options.thickness.is_none();
                if widgets::toggle(ui, &mut is_auto, "Auto").changed() {
                    self.options.thickness = (!is_auto).then(|| auto.unwrap_or(thickness_for(0.0)));
                }
                if let Some(thickness) = &mut self.options.thickness {
                    let slider = egui::Slider::new(thickness, 1.0..=4.0);
                    widgets::slider(ui, slider.max_decimals(1));
                } else if let Some(auto) = auto {
                    ui.label(format!("{auto:.1} voxels"));
                }
            });

            t.row_hover(ui, "Surface", Some("How the terrain looks"), |ui| {
                ui.horizontal(|ui| {
                    for (look, name) in [
                        (Look::Smooth, "Smooth"),
                        (Look::Steps, "Steps"),
                        (Look::Studs, "Studs"),
                    ] {
                        widgets::radio(ui, &mut self.options.look, look, name);
                    }
                });
            });

            t.row(ui, "World", |ui| {
                ui.horizontal_wrapped(|ui| {
                    widgets::toggle(ui, &mut self.has_ground, "Flat ground");
                    if self.has_ground {
                        ui.color_edit_button_rgb(&mut self.ground);
                    }
                    widgets::toggle(ui, &mut self.options.spawn, "Spawn point");
                    widgets::toggle(ui, &mut self.options.center, "Stand in the middle")
                        .on_hover_text("Off leaves the model where its file has it");
                });
            });
        });
    }

    pub fn draw(&mut self, ui: &mut Ui) {
        bound_pane_width(ui);
        widgets::section(ui, "Source", |ui| self.draw_input(ui));
        ui.add_space(10.0);
        let idle = self.running.is_none();
        ui.add_enabled_ui(idle, |ui| {
            widgets::section(ui, "Settings", |ui| self.draw_settings(ui));
        });
        if let Some(picture) = &self.picture {
            ui.add_space(10.0);
            widgets::section(ui, "Result", |ui| {
                let width = ui.available_width().min(720.0);
                ui.add(egui::Image::new(picture).max_width(width));
            });
        }
    }

    pub fn draw_footer(&mut self, ui: &mut Ui) {
        bound_pane_width(ui);
        self.poll(ui);
        if self.running.is_some() {
            let (done, all) = self.progress;
            let label = if all == 0 {
                "Reading the model"
            } else if done == all {
                "Writing the world"
            } else {
                "Making terrain"
            };
            let total = (done < all).then_some(all as u64);
            return draw_progress_bar(ui, label, done as u64, total);
        }
        if self.picked.is_none() {
            note(ui, "Select a model to convert");
        } else if let Some(problem) = out_file_problem(&self.out_file) {
            ui.colored_label(egui::Color32::RED, problem);
        } else if widgets::primary(ui, format!("{}  Convert model", icons::DOWNLOAD)).clicked() {
            self.generate();
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn convert(job: &Job, reports: &Sender<Report>) -> Result<RgbImage, Failure> {
    let mut conversion = job.read()?;
    loop {
        let (done, all) = conversion.progress();
        let _ = reports.send(Report::Progress(done, all));
        if !conversion.step(STEP)? {
            let _ = reports.send(Report::Progress(all, all));
            return job.write(conversion);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn painted(app: &mut GltfApp) -> Vec<String> {
        let ctx = egui::Context::default();
        crate::gui::theme::install(&ctx);
        let size = egui::vec2(900.0, 1600.0);
        let mut texts = vec![];
        for _ in 0..3 {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)),
                ..Default::default()
            };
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
        }
        texts
    }

    #[test]
    fn the_pane_converts_only_what_was_picked() {
        let mut app = GltfApp::default();
        let has = |texts: &[String], part: &str| texts.iter().any(|t| t.contains(part));
        let texts = painted(&mut app);
        assert!(
            has(&texts, "Longest side") && has(&texts, "125 voxels"),
            "{texts:?}"
        );
        assert!(
            has(&texts, "SELECT MODEL") && !has(&texts, "CONVERT MODEL"),
            "{texts:?}"
        );

        app.pick(Input::Files(vec![("notes.txt".into(), b"no"[..].into())]));
        assert!(app.picked.is_none());
        let data = ("Red Fox.bin".to_string(), b""[..].into());
        app.pick(Input::Files(vec![
            data,
            ("Red Fox.gltf".into(), b"{}"[..].into()),
        ]));
        assert!(app.out_file.ends_with("Fox.brdb"), "{}", app.out_file);
        assert!(has(&painted(&mut app), "CONVERT MODEL"));
        app.out_file = "fox.brz".into();
        assert!(!has(&painted(&mut app), "CONVERT MODEL"));
    }

    #[test]
    fn the_thickness_follows_the_size_until_it_is_set() {
        let mut app = GltfApp::default();
        let has = |app: &mut GltfApp, part: &str| painted(app).iter().any(|t| t == part);
        assert!(has(&mut app, "1.1 voxels"));
        app.studs = 1600.0;
        assert!(has(&mut app, "3.0 voxels") && app.options().thickness.is_none());
        // how large the whole model gets isn't known before it is read
        app.fit = Fit::Height;
        assert!(!has(&mut app, "3.0 voxels"));
        app.fit = Fit::Longest;
        app.options.thickness = Some(2.0);
        assert!(!has(&mut app, "3.0 voxels") && app.options().thickness == Some(2.0));
    }

    #[test]
    fn the_settings_start_as_the_defaults() {
        let (options, default) = (GltfApp::default().options(), Options::default());
        assert_eq!(
            (options.size, options.ground),
            (default.size, default.ground)
        );
    }
}
