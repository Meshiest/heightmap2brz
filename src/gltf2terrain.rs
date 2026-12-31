//! Converts a glTF 2.0 model to a Brickadia world of terrain.

use std::{path::PathBuf, str::FromStr, time::Instant};

use clap::{ArgMatches, clap_app};
use heightmap::{
    blmap::{file_name, jpeg, preview::Camera, voxel::Look, write_as},
    gltf::{Fill, GRASS, Input, MADE_BY, Options, Placed, Size, read},
    util::srgb_to_linear_f32,
};
use indicatif::{ProgressBar, ProgressStyle};
use log::{info, warn};

fn cli() -> clap::App<'static, 'static> {
    clap_app!(gltf2terrain =>
        (version: env!("CARGO_PKG_VERSION"))
        (author: "github.com/Meshiest")
        (about: "Converts a glTF 2.0 model or scene to a Brickadia world: the model becomes terrain on flat ground, with a spawn point in front of it")
        (@arg INPUT: +required "The model: a .glb, or a .gltf with its files beside it")
        (@arg output: -o --output +takes_value "Output world, a .brdb (default: the model's name)")
        (@arg fit: --fit +takes_value conflicts_with[height scale] "Studs along the model's longest side (default 400, which is 125 voxels). A voxel is 3.2 studs wide, so a larger model keeps more detail")
        (@arg height: --height +takes_value conflicts_with[scale] "Make the model this many studs high instead")
        (@arg scale: -s --scale +takes_value "Studs for each meter of the model instead. A model at its real size is too small for voxels to show")
        (@arg fill: --fill +takes_value possible_values(&["auto", "solid", "shell"]) "What is inside: auto (default) makes closed parts solid and the others thin sheets, solid also fills those with gaps, and shell leaves everything hollow")
        (@arg thickness: --thickness +takes_value "Thickness of sheets, and the least of anything else, in voxels (default 1.1 up to 400 studs, rising to 3 at 1600; below 1 they get holes, and thin ones get them from far away)")
        (@arg band: --band +takes_value "How many voxels around each surface to store (default 16, as the game does). Fewer make a smaller file that looks worse from far away")
        (@arg look: --look +takes_value possible_values(&["smooth", "steps", "studs"]) "How the surface is built: smooth (default) has ramps on slopes, steps has none, and studs has studs")
        (@arg keep: --("keep-position") "Leave the model where its file has it instead of standing it in the middle of the world")
        (@arg ground: --ground +takes_value "Color of the flat ground, as RRGGBB, or none (default: a dull green)")
        (@arg nospawn: --("no-spawn") "Leave out the spawn point")
        (@arg preview: --preview +takes_value "Also draw the world to this image (PNG)")
        (@arg camera: --camera +takes_value +allow_hyphen_values "The preview's camera: x,y,z,tx,ty,tz looks from one point at another (default: at the front of the model from above)")
        (@arg check: --check "Compare the voxels with the model and report how far apart they are")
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
    (from, to): (T, T),
) -> Result<Option<T>, Failure> {
    let Some(text) = args.value_of(name) else {
        return Ok(None);
    };
    match text.parse::<T>() {
        Ok(v) if v >= from && v <= to => Ok(Some(v)),
        _ => Err(format!("--{name}: {text} is not a number that it can use").into()),
    }
}

fn ground(text: Option<&str>) -> Result<Option<[f32; 3]>, Failure> {
    let Some(text) = text else {
        return Ok(Some(GRASS));
    };
    if text == "none" {
        return Ok(None);
    }
    let hex = text.trim_start_matches('#');
    match u32::from_str_radix(hex, 16) {
        Ok(v) if hex.len() == 6 => Ok(Some(
            [v >> 16, v >> 8, v].map(|v| srgb_to_linear_f32(v as u8)),
        )),
        _ => Err(format!("--ground: {text} is not a color such as 5C8A4A, or none").into()),
    }
}

fn run(args: &ArgMatches) -> Result<(), Failure> {
    let input = Input::Path(args.value_of("INPUT").unwrap_or_default().into());
    let default = Options::default();
    let studs = (0.1, 6400.0);
    let size = match (number(args, "fit", studs)?, number(args, "height", studs)?) {
        (Some(fit), _) => Size::Longest(fit),
        (_, Some(height)) => Size::Height(height),
        _ => number(args, "scale", (1e-6, 1e6))?.map_or(default.size, Size::Scale),
    };
    let options = Options {
        size,
        fill: match args.value_of("fill") {
            Some("solid") => Fill::Solid,
            Some("shell") => Fill::Shell,
            _ => Fill::Auto,
        },
        thickness: number(args, "thickness", (0.0, 8.0))?,
        band: number(args, "band", (2.0, 32.0))?.unwrap_or(default.band),
        look: match args.value_of("look") {
            Some("steps") => Look::Steps,
            Some("studs") => Look::Studs,
            _ => Look::Smooth,
        },
        center: !args.is_present("keep"),
        ground: ground(args.value_of("ground"))?,
        spawn: !args.is_present("nospawn"),
    };
    let out = args.value_of("output").map_or_else(
        || PathBuf::from(format!("{}.brdb", file_name(&input.name()))),
        PathBuf::from,
    );
    if out
        .extension()
        .is_none_or(|e| !e.eq_ignore_ascii_case("brdb"))
    {
        return Err("the output must end with .brdb, as every world does".into());
    }
    let camera = args.value_of("camera").map(camera).transpose()?;

    let start = Instant::now();
    let model = read(&input)?;
    let (triangles, read_in) = (model.triangles.len(), start.elapsed());
    let placed = Placed::new(model, &options)?;
    info!("{}", placed.summary());
    info!(
        "read {triangles} triangles in {:.2} s and sorted them in {:.2} s",
        read_in.as_secs_f32(),
        (start.elapsed() - read_in).as_secs_f32(),
    );
    for (what, count) in &placed.skipped {
        warn!("left out {count} x {what}");
    }

    let bar = ProgressBar::new(0).with_style(ProgressStyle::with_template(
        "terrain [{bar:40}] {pos}/{len} ({eta})",
    )?);
    let before = Instant::now();
    let chunks = placed.chunks(|done, all| {
        bar.set_length(all as u64);
        bar.set_position(done as u64);
    })?;
    bar.finish_and_clear();
    let size: usize = chunks.iter().map(|(_, bytes)| bytes.len()).sum();
    info!(
        "{} cubes of voxels, {:.1} MB, in {:.2} s",
        bar.position(),
        size as f64 / 1e6,
        before.elapsed().as_secs_f32()
    );

    let picture = {
        let field = placed.field(&chunks)?;
        if args.is_present("check") {
            info!("{}", placed.compare(&field, 20_000));
        }
        if let Some(path) = args.value_of("preview") {
            field
                .draw(camera.unwrap_or(placed.overview()), 1920, 1080)
                .save(path)?;
            info!("drew {path}");
        }
        jpeg(&field.draw(placed.overview(), 1280, 720))?
    };
    write_as(MADE_BY, &out, placed.world(chunks, Some(picture))?)?;
    info!(
        "wrote {} in {:.1} s",
        out.display(),
        start.elapsed().as_secs_f32()
    );
    Ok(())
}

fn camera(numbers: &str) -> Result<Camera, Failure> {
    const BAD: &str = "--camera takes six numbers, x,y,z,tx,ty,tz";
    let v: Vec<f32> = numbers
        .split(',')
        .map(|n| n.trim().parse())
        .collect::<Result<_, _>>()
        .map_err(|_| BAD)?;
    let [x, y, z, tx, ty, tz] = v[..] else {
        return Err(BAD.into());
    };
    Ok(Camera {
        from: [x, y, z],
        to: [tx, ty, tz],
    })
}
