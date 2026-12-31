//! Converts a Blockland map add-on to a Brickadia world.

use std::{
    path::PathBuf,
    str::FromStr,
    time::Instant,
};

use clap::{ArgMatches, clap_app};
use heightmap::blmap::{
    Input, Map, Options, Sea, file_name, jpeg, load,
    preview::{Camera, Field},
    voxel::Look,
    write,
};
use indicatif::{ProgressBar, ProgressStyle};
use log::{info, warn};

fn cli() -> clap::App<'static, 'static> {
    clap_app!(blmap2terrain =>
        (version: env!("CARGO_PKG_VERSION"))
        (author: "github.com/Meshiest")
        (about: "Converts a Blockland map add-on to a Brickadia world: its terrain to terrain scripts that repeat without end, its interiors to terrain, and its lights and spawn points to bricks")
        (@arg INPUT: +required "The map: a Map_*.zip or its folder. Files that it uses from other add-ons are read from the ones beside it")
        (@arg output: -o --output +takes_value "Output world, a .brdb (default: the map's name)")
        (@arg mission: --mission +takes_value "Which mission to convert when the add-on has several: a part of its name")
        (@arg game: --game +takes_value +multiple number_of_values(1) "A Blockland folder, the one with base in it, for maps that use the game's own files. Can be given more than once")
        (@arg scale: -s --scale +takes_value "Size of the world next to Blockland's (default 1: one Blockland stud becomes one Brickadia stud). A voxel is 3.2 studs wide, so a larger scale keeps more detail")
        (@arg thickness: --("min-thickness") +takes_value "Grow thinner walls and floors to this many voxels (default 1.1; below 1 they get holes)")
        (@arg band: --band +takes_value "How many voxels around each surface to store (default 16, as the game does). Fewer make a smaller file that looks worse from far away")
        (@arg look: --look +takes_value possible_values(&["smooth", "steps", "studs"]) "How interiors are built: smooth (default) has ramps on slopes, steps has none, and studs has studs")
        (@arg swatches: --swatches +takes_value "Colors for each material of the ground, 1 to 8 (default 4)")
        (@arg brightness: --brightness +takes_value "Multiplier of the lights' brightness (default 1)")
        (@arg water: --water +takes_value +allow_hyphen_values "Height of the sea in the map's own units, or none (default: the highest sea of the map)")
        (@arg norepeat: --("no-repeat") "End the terrain at its edge instead of repeating it")
        (@arg nolights: --("no-lights") "Leave out the lights")
        (@arg noroomlights: --("no-room-lights") "Leave dark rooms dark, with only the lights that the map has")
        (@arg nospawns: --("no-spawns") "Leave out the spawn points")
        (@arg nointeriors: --("no-interiors") "Leave out the interiors, for the ground alone")
        (@arg noshapes: --("no-shapes") "Leave out the shapes, such as trees and glass")
        (@arg noscatter: --("no-scatter") "Leave out the shapes that the map scatters by chance, such as forests")
        (@arg preview: --preview +takes_value "Also draw the world to this image (PNG)")
        (@arg camera: --camera +takes_value +allow_hyphen_values "The preview's camera: x,y,z,tx,ty,tz looks from one point at another, and spawn looks from the first spawn point (default: over the map)")
    )
}

fn main() {
    env_logger::Builder::new()
        .format_timestamp(None)
        .format_target(false)
        .filter_level(log::LevelFilter::Info)
        .init();
    if let Err(e) = run(&cli().get_matches()) {
        log::error!("{e}");
        std::process::exit(1);
    }
}

type Failure = Box<dyn std::error::Error>;

fn number<T: FromStr + PartialOrd>(
    args: &ArgMatches,
    name: &str,
    default: T,
    (from, to): (T, T),
) -> Result<T, Failure> {
    let Some(text) = args.value_of(name) else {
        return Ok(default);
    };
    match text.parse::<T>() {
        Ok(v) if v >= from && v <= to => Ok(v),
        _ => Err(format!("--{name}: {text} is not a number that it can use").into()),
    }
}

fn run(args: &ArgMatches) -> Result<(), Failure> {
    let input = Input::Path(args.value_of("INPUT").unwrap_or_default().into());
    let options = Options {
        scale: number(args, "scale", 1.0, (0.05, 20.0))?,
        thickness: number(args, "thickness", 1.1, (0.0, 8.0))?,
        band: number(args, "band", 16.0, (2.0, 32.0))?,
        look: match args.value_of("look") {
            Some("steps") => Look::Steps,
            Some("studs") => Look::Studs,
            _ => Look::Smooth,
        },
        swatches: number(args, "swatches", 4, (1, 8))?,
        brightness: number(args, "brightness", 1.0, (0.0, 100.0))?,
        lights: !args.is_present("nolights"),
        room_lights: !args.is_present("noroomlights"),
        spawns: !args.is_present("nospawns"),
        interiors: !args.is_present("nointeriors"),
        water: match args.value_of("water") {
            None => Sea::Map,
            Some("none") => Sea::None,
            Some(_) => Sea::At(number(args, "water", 0.0, (-50_000.0, 50_000.0))?),
        },
        shapes: !args.is_present("noshapes"),
        scatter: !args.is_present("noscatter"),
        repeat: !args.is_present("norepeat"),
    };
    let start = Instant::now();
    let games: Vec<PathBuf> = args.values_of("game").into_iter().flatten().map(Into::into).collect();
    let map = load(&input, args.value_of("mission"), &games, &options)?;
    let out = args
        .value_of("output")
        .map_or_else(|| PathBuf::from(format!("{}.brdb", file_name(&map.name))), PathBuf::from);
    if out.extension().is_none_or(|e| !e.eq_ignore_ascii_case("brdb")) {
        return Err("the output must end with .brdb, as every world does".into());
    }
    info!("{}", map.summary());
    for (what, count) in &map.skipped {
        warn!("left out {count} x {what}");
    }

    let bar = ProgressBar::new(0).with_style(ProgressStyle::with_template(
        "terrain [{bar:40}] {pos}/{len} ({eta})",
    )?);
    let chunks = map.chunks(&options, |done, total| {
        bar.set_length(total as u64);
        bar.set_position(done as u64);
    })?;
    bar.finish_and_clear();
    let size: usize = chunks.iter().map(|(_, bytes)| bytes.len()).sum();
    info!("{} chunks of voxels, {:.1} MB", chunks.len() - 1, size as f64 / 1e6);

    let picture = {
        let field = Field::new(&chunks, map.ground.as_ref(), map.water)?;
        if let Some((half, most)) = field.error(&map.faces[..map.interior_faces]) {
            info!("faces are {half} units from the voxels' surface, and 95% within {most}");
        }
        if let Some(path) = args.value_of("preview") {
            let camera = camera(args.value_of("camera"), &map)?;
            field.draw(camera, 1920, 1080).save(path)?;
            info!("drew {path}");
        }
        jpeg(&field.draw(map.overview(), 1280, 720))?
    };
    write(&out, map.world(chunks, Some(picture))?)?;
    info!("wrote {} in {:.1} s", out.display(), start.elapsed().as_secs_f32());
    Ok(())
}

fn camera(text: Option<&str>, map: &Map) -> Result<Camera, Failure> {
    match text {
        None => Ok(map.overview()),
        Some("spawn") => {
            let at = map.spawns.first().copied().unwrap_or_default();
            let (min, max) = map.bounds().unwrap_or_default();
            let to = [0, 1, 2].map(|k| (min[k] + max[k]) / 2.0);
            let eye = at[2] + 60.0;
            Ok(Camera {
                from: [at[0], at[1], eye],
                to: [to[0], to[1], eye],
            })
        }
        Some(numbers) => {
            let v: Vec<f32> = numbers
                .split(',')
                .map(|n| n.trim().parse())
                .collect::<Result<_, _>>()
                .map_err(|_| BAD_CAMERA)?;
            let [x, y, z, tx, ty, tz] = v[..] else {
                return Err(BAD_CAMERA.into());
            };
            Ok(Camera { from: [x, y, z], to: [tx, ty, tz] })
        }
    }
}

const BAD_CAMERA: &str = "--camera takes six numbers, x,y,z,tx,ty,tz, or spawn";
