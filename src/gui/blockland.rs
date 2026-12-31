//! The Blockland map pane: pick a map add-on, set how it is converted, and
//! write a world. The work is in [`crate::blmap`].
//!
//! Native converts on a background thread. The browser has no threads, so it
//! does a small part of the work in each frame and stays usable.

use std::path::PathBuf;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::mpsc::{Receiver, Sender, channel};

use egui::{TextureHandle, Ui};
use image::RgbImage;
use log::{error, info, warn};
use poll_promise::Promise;

use crate::blmap::{Conversion, Input, MapError, Options, Sea, file_name, load, voxel::Look};
use crate::gui::{
    theme::{icons, widgets},
    util::{bound_pane_width, draw_progress_bar, note, out_file_warning_row},
};

/// The cubes of voxels to make between two reports of the progress.
#[cfg(not(target_arch = "wasm32"))]
const STEP: usize = 512;
/// The milliseconds of work in one frame of the browser.
#[cfg(target_arch = "wasm32")]
const FRAME_MS: f64 = 40.0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Water {
    Map,
    Height,
    None,
}

impl Water {
    const ALL: [(Self, &'static str); 3] = [
        (Self::Map, "The map's own"),
        (Self::Height, "At a height"),
        (Self::None, "None"),
    ];

    fn name(self) -> &'static str {
        Self::ALL.iter().find(|w| w.0 == self).map_or("", |w| w.1)
    }
}

/// A map that was picked, with its missions.
struct Picked {
    name: String,
    input: Input,
    missions: Vec<String>,
}

/// Everything that a conversion needs, on its own.
struct Job {
    input: Input,
    mission: Option<String>,
    games: Vec<PathBuf>,
    options: Options,
    out_file: String,
}

impl Job {
    fn read(&self) -> Result<Conversion, MapError> {
        let map = load(&self.input, self.mission.as_deref(), &self.games, &self.options)?;
        info!("{}", map.summary());
        Ok(Conversion::new(map, self.options.clone()))
    }

    /// Writes the world and gives its picture.
    fn write(&self, conversion: Conversion) -> Result<RgbImage, MapError> {
        let done = conversion.finish()?;
        for (what, count) in &done.skipped {
            warn!("left out {count} x {what}");
        }
        #[cfg(not(target_arch = "wasm32"))]
        crate::blmap::write(self.out_file.trim().as_ref(), done.world)?;
        #[cfg(target_arch = "wasm32")]
        crate::gui::util::download_bytes(
            self.out_file.trim(),
            &crate::blmap::to_bytes(done.world)?,
        )
        .map_err(MapError::Write)?;
        info!("Wrote {}. It goes in Brickadia's Saved/Worlds folder.", self.out_file);
        Ok(done.picture)
    }
}

#[cfg(not(target_arch = "wasm32"))]
enum Report {
    Progress(usize, usize),
    Done(Result<RgbImage, MapError>),
}

#[cfg(not(target_arch = "wasm32"))]
type Running = Receiver<Report>;

/// The job, and its conversion once the map is read.
#[cfg(target_arch = "wasm32")]
type Running = (Job, Option<Conversion>);

pub struct BlocklandApp {
    picked: Option<Picked>,
    pending_pick: Option<Promise<Option<Input>>>,
    mission: usize,
    games: Vec<PathBuf>,
    #[cfg(not(target_arch = "wasm32"))]
    pending_game: Option<Promise<Option<PathBuf>>>,
    options: Options,
    water: Water,
    water_height: f32,
    out_file: String,
    running: Option<Running>,
    progress: (usize, usize),
    picture: Option<TextureHandle>,
}

impl Default for BlocklandApp {
    fn default() -> Self {
        Self {
            picked: None,
            pending_pick: None,
            mission: 0,
            games: vec![],
            #[cfg(not(target_arch = "wasm32"))]
            pending_game: None,
            options: Options::default(),
            water: Water::Map,
            water_height: 0.0,
            out_file: "map.brdb".into(),
            running: None,
            progress: (0, 0),
            picture: None,
        }
    }
}

/// Native takes the file's path, so that the add-ons beside it can be used.
/// The browser gives only what is in the files.
fn pick_map() -> Promise<Option<Input>> {
    let dialog = rfd::AsyncFileDialog::new().add_filter("Blockland add-ons", &["zip"]);
    #[cfg(not(target_arch = "wasm32"))]
    {
        let pick = async move { Some(Input::Path(dialog.pick_file().await?.path().into())) };
        Promise::spawn_thread("pick_map", move || pollster::block_on(pick))
    }
    #[cfg(target_arch = "wasm32")]
    Promise::spawn_async(async move {
        let mut zips = vec![];
        for file in dialog.pick_files().await? {
            zips.push((file.file_name(), file.read().await.into()));
        }
        Some(Input::Zips(zips))
    })
}

fn input_name(input: &Input) -> String {
    match input {
        Input::Path(path) => {
            path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
        }
        Input::Zips(zips) => zips.iter().map(|z| z.0.as_str()).collect::<Vec<_>>().join(", "),
    }
}

/// `add-ons/map_nyc/nycday.mis` as `nycday`.
fn mission_label(path: &str) -> &str {
    let file = path.rsplit('/').next().unwrap_or(path);
    file.strip_suffix(".mis").unwrap_or(file)
}

pub(super) fn out_file_problem(out_file: &str) -> Option<&'static str> {
    let ends = out_file.trim().to_ascii_lowercase().ends_with(".brdb");
    (!ends).then_some("The output file must end with .brdb, as every world does")
}

impl BlocklandApp {
    fn pick(&mut self, input: Input) {
        let name = input_name(&input);
        match input.missions() {
            Ok(missions) => {
                info!("{name}: {} mission(s)", missions.len());
                self.mission = 0;
                self.name_output(&missions[0]);
                self.picture = None;
                self.picked = Some(Picked { name, input, missions });
            }
            Err(e) => error!("{e}"),
        }
    }

    fn name_output(&mut self, mission: &str) {
        self.out_file = format!("{}.brdb", file_name(mission_label(mission)));
    }

    fn options(&self) -> Options {
        Options {
            water: match self.water {
                Water::Map => Sea::Map,
                Water::Height => Sea::At(self.water_height),
                Water::None => Sea::None,
            },
            ..self.options.clone()
        }
    }

    fn poll(&mut self, ui: &Ui) {
        if let Some(Some(input)) = take_ready(&mut self.pending_pick) {
            self.pick(input);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(Some(folder)) = take_ready(&mut self.pending_game) {
            if folder.join("base").is_dir() {
                self.games.push(folder);
            } else {
                error!("{} has no base folder in it", folder.display());
            }
        }
        let result = self.poll_running();
        if let Some(result) = result {
            self.running = None;
            match result {
                Ok(picture) => {
                    let size = [picture.width() as usize, picture.height() as usize];
                    let image = egui::ColorImage::from_rgb(size, &picture);
                    let name = "blockland_map";
                    self.picture = Some(ui.ctx().load_texture(name, image, Default::default()));
                }
                Err(e) => error!("{e}"),
            }
        }
        let waits = self.pending_pick.is_some() || self.running.is_some();
        #[cfg(not(target_arch = "wasm32"))]
        let waits = waits || self.pending_game.is_some();
        if waits {
            ui.ctx().request_repaint();
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn poll_running(&mut self) -> Option<Result<RgbImage, MapError>> {
        use std::sync::mpsc::TryRecvError;
        let reports = self.running.as_ref()?;
        loop {
            match reports.try_recv() {
                Ok(Report::Progress(done, all)) => self.progress = (done, all),
                Ok(Report::Done(result)) => return Some(result),
                Err(TryRecvError::Empty) => return None,
                Err(TryRecvError::Disconnected) => {
                    return Some(Err(MapError::Write("the conversion stopped".into())));
                }
            }
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn poll_running(&mut self) -> Option<Result<RgbImage, MapError>> {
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
        let Some(picked) = &self.picked else {
            return;
        };
        let job = Job {
            input: picked.input.clone(),
            mission: picked.missions.get(self.mission).cloned(),
            games: self.games.clone(),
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
            let label = format!("{}  Select map", icons::FOLDER_OPEN);
            if widgets::info(ui, label).clicked() && self.pending_pick.is_none() {
                self.pending_pick = Some(pick_map());
            }
            match &self.picked {
                Some(picked) => ui.label(&picked.name),
                None => ui.label("A Blockland map add-on, such as Map_Slate.zip"),
            };
        });
        #[cfg(target_arch = "wasm32")]
        note(
            ui,
            "Some maps use files of other add-ons: select those zips together with the map's. \
             Files of the game itself, such as its trees, are left out here. The desktop version \
             can read them from a Blockland folder.",
        );
        #[cfg(target_arch = "wasm32")]
        note(
            ui,
            "A large map can take many minutes here, and the desktop version is much faster. Keep \
             this tab in front: browsers pause the ones that are hidden.",
        );
        #[cfg(not(target_arch = "wasm32"))]
        ui.horizontal(|ui| {
            let label = format!("{}  Add game folder", icons::FOLDER_OPEN);
            let button = widgets::neutral(ui, label).on_hover_text(
                "Optional. A Blockland folder, the one with base in it: some maps use the game's \
                 own trees, glass, and textures",
            );
            if button.clicked() && self.pending_game.is_none() {
                self.pending_game = Some(Promise::spawn_thread("pick_game", || {
                    let pick = rfd::AsyncFileDialog::new().pick_folder();
                    Some(pollster::block_on(pick)?.path().into())
                }));
            }
            let mut removed = None;
            for (i, folder) in self.games.iter().enumerate() {
                ui.label(folder.display().to_string());
                if widgets::danger_icon(ui, icons::XMARK).clicked() {
                    removed = Some(i);
                }
            }
            if let Some(i) = removed {
                self.games.remove(i);
            }
        });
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

            let missions = self.picked.as_ref().map_or(&[][..], |p| &p.missions);
            if missions.len() > 1 {
                let before = self.mission;
                t.row_hover(ui, "Mission", Some("This add-on has more than one map"), |ui| {
                    let shown = mission_label(&missions[self.mission]);
                    widgets::combo(ui, "blockland_mission", shown, 200.0, |ui| {
                        for (i, path) in missions.iter().enumerate() {
                            widgets::combo_item(ui, &mut self.mission, i, mission_label(path));
                        }
                    });
                });
                if self.mission != before {
                    let path = missions[self.mission].clone();
                    self.name_output(&path);
                }
            }

            let hover = "1 makes a Blockland player as tall as one in Brickadia. Interiors keep \
                         more detail at a larger scale, and the file grows";
            t.row_hover(ui, "Scale", Some(hover), |ui| {
                let scale = egui::Slider::new(&mut self.options.scale, 0.25..=4.0);
                widgets::slider(ui, scale.logarithmic(true).max_decimals(2));
            });

            t.row_hover(ui, "Terrain", Some("The ground between the buildings"), |ui| {
                widgets::toggle(ui, &mut self.options.repeat, "Repeat without end").on_hover_text(
                    "Blockland repeats a map's hills in every direction. Off ends them at the \
                     map's edge. Maps on level ground stay endless either way",
                );
            });

            t.row_hover(ui, "Water", Some("Brickadia has one sea with one height"), |ui| {
                ui.horizontal(|ui| {
                    widgets::combo(ui, "blockland_water", self.water.name(), 160.0, |ui| {
                        for (water, name) in Water::ALL {
                            widgets::combo_item(ui, &mut self.water, water, name);
                        }
                    });
                    if self.water == Water::Height {
                        ui.add(egui::DragValue::new(&mut self.water_height).speed(0.5))
                            .on_hover_text("In Blockland's units: 1 is two studs");
                    }
                });
            });

            t.row_hover(ui, "Surface", Some("How the terrain looks"), |ui| {
                ui.horizontal(|ui| {
                    for (look, name) in
                        [(Look::Smooth, "Smooth"), (Look::Steps, "Steps"), (Look::Studs, "Studs")]
                    {
                        widgets::radio(ui, &mut self.options.look, look, name);
                    }
                });
            });

            t.row_hover(ui, "Include", Some("The parts of the map to convert"), |ui| {
                ui.horizontal_wrapped(|ui| {
                    widgets::toggle(ui, &mut self.options.interiors, "Buildings");
                    widgets::toggle(ui, &mut self.options.shapes, "Trees, props, and glass");
                    widgets::toggle(ui, &mut self.options.scatter, "Scattered trees");
                    widgets::toggle(ui, &mut self.options.lights, "Lights");
                    widgets::toggle(ui, &mut self.options.room_lights, "Extra lights in dark rooms");
                    widgets::toggle(ui, &mut self.options.spawns, "Spawn points");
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
                "Reading the map"
            } else if done == all {
                "Writing the world"
            } else {
                "Making terrain"
            };
            let total = (done < all).then_some(all as u64);
            return draw_progress_bar(ui, label, done as u64, total);
        }
        if self.picked.is_none() {
            note(ui, "Select a map to convert");
        } else if let Some(problem) = out_file_problem(&self.out_file) {
            ui.colored_label(egui::Color32::RED, problem);
        } else if widgets::primary(ui, format!("{}  Convert map", icons::DOWNLOAD)).clicked() {
            self.generate();
        }
    }
}

/// What a promise gave, once it is there.
pub(super) fn take_ready<T: Send>(promise: &mut Option<Promise<T>>) -> Option<T> {
    match promise.take()?.try_take() {
        Ok(value) => Some(value),
        Err(waiting) => {
            *promise = Some(waiting);
            None
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn convert(job: &Job, reports: &Sender<Report>) -> Result<RgbImage, MapError> {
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

    fn painted(app: &mut BlocklandApp) -> Vec<String> {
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
    fn the_pane_shows_what_the_map_needs() {
        let mut app = BlocklandApp::default();
        let has = |texts: &[String], part: &str| texts.iter().any(|t| t.contains(part));
        let texts = painted(&mut app);
        assert!(has(&texts, "Repeat without end") && has(&texts, "SELECT MAP"), "{texts:?}");
        assert!(!has(&texts, "Mission") && !has(&texts, "CONVERT MAP"), "{texts:?}");

        let missions = ["add-ons/map_nyc/nycday.mis", "add-ons/map_nyc/nycnight.mis"];
        app.picked = Some(Picked {
            name: "Map_NYC.zip".into(),
            input: Input::Zips(vec![]),
            missions: missions.map(String::from).into(),
        });
        let texts = painted(&mut app);
        assert!(has(&texts, "nycday") && has(&texts, "CONVERT MAP"), "{texts:?}");
        app.out_file = "nyc.brz".into();
        assert!(!has(&painted(&mut app), "CONVERT MAP"));
    }

    #[test]
    fn a_file_that_is_no_map_is_not_picked() {
        let mut app = BlocklandApp::default();
        app.pick(Input::Zips(vec![("Map_A.zip".into(), b"not a zip"[..].into())]));
        assert!(app.picked.is_none());
    }
}
