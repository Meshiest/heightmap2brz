//! Converts heightmap images to a Brickadia world with terrain.

use std::{path::PathBuf, str::FromStr, time::Instant};

use clap::{ArgMatches, clap_app};
use heightmap::{
    map::{Colormap, ColormapPNG, HeightmapPNG},
    terrain::{
        BLEND, Edges, Options, Terrain,
        world::{file_name, write},
    },
};
use log::{info, warn};

fn cli() -> clap::App<'static, 'static> {
    clap_app!(heightmap2terrain =>
        (version: env!("CARGO_PKG_VERSION"))
        (author: "github.com/Meshiest")
        (about: "Converts heightmap images (PNG/JPG) to a Brickadia world with terrain instead of bricks, which can repeat without end")
        (@arg INPUT: +required +multiple "Heightmap images of one size. The values of several are added up")
        (@arg output: -o --output +takes_value "Output world, a .brdb (default: the first image's name)")
        (@arg colormap: -c --colormap +takes_value "Image with the colors of the ground, in any size (default: colors by height and slope)")
        (@arg size: -s --size +takes_value "World units from one pixel to the next (default 160, which is 16 studs). A voxel of terrain is 32 units, so less than that loses detail")
        (@arg vertical: -v --vertical +takes_value "World units for each step of a pixel's value (default 16, or 1 with --hdmap)")
        (@arg hdmap: --hdmap "Read a high detail rgb color encoded heightmap")
        (@arg repeat: --loop "Repeat the ground without end, instead of ending it at the edge of the image")
        (@arg edges: --edges +takes_value possible_values(&["mirror", "blend", "plain"]) "How the repeats of --loop join: mirror (default) turns every other one around, which always fits. blend fades the edges into each other. plain changes nothing, for images that are made to tile: others get a cliff")
        (@arg blend: --blend +takes_value "How much of each side --edges blend fades, in percent, 1 to 50 (default 12.5)")
        (@arg water: --water +takes_value +allow_hyphen_values "Height of the sea in world units. Black is at 0 (default: no sea)")
        (@arg preview: --preview +takes_value "Also draw the world to this image (PNG)")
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

fn options(args: &ArgMatches) -> Result<Options, Failure> {
    let blend = number(args, "blend", (1.0, 50.0))?;
    if !args.is_present("repeat") && (args.is_present("edges") || blend.is_some()) {
        return Err("--edges and --blend say how repeats join: add --loop".into());
    }
    let edges = match args.value_of("edges") {
        _ if !args.is_present("repeat") => Edges::End,
        Some("plain") => Edges::Plain,
        Some("blend") => Edges::Blend(blend.map_or(BLEND, |b: f32| b / 100.0)),
        _ => Edges::Mirror,
    };
    if blend.is_some() && !matches!(edges, Edges::Blend(_)) {
        return Err("--blend needs --edges blend".into());
    }
    let default = Options::default();
    let vertical = if args.is_present("hdmap") {
        1.0
    } else {
        default.vertical
    };
    Ok(Options {
        size: number(args, "size", (1.0, 10_000.0))?.unwrap_or(default.size),
        vertical: number(args, "vertical", (0.0, 1_000_000.0))?.unwrap_or(vertical),
        edges,
        water: number(args, "water", (-100_000.0, 1_000_000.0))?,
    })
}

fn run(args: &ArgMatches) -> Result<(), Failure> {
    let options = options(args)?;
    let images: Vec<PathBuf> = args
        .values_of("INPUT")
        .into_iter()
        .flatten()
        .map(Into::into)
        .collect();
    let name = images[0]
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let out = args.value_of("output").map_or_else(
        || PathBuf::from(format!("{}.brdb", file_name(&name))),
        PathBuf::from,
    );
    if out
        .extension()
        .is_none_or(|e| !e.eq_ignore_ascii_case("brdb"))
    {
        return Err("the output must end with .brdb, as every world does".into());
    }
    let start = Instant::now();
    let heights = HeightmapPNG::new(images.iter().collect(), args.is_present("hdmap"))?;
    let colors = args
        .value_of("colormap")
        .map(ColormapPNG::new)
        .transpose()?;
    let terrain = Terrain::new(
        &heights,
        colors.as_ref().map(|c| c as &dyn Colormap),
        &options,
    )?;
    if let Some(note) = terrain.shrunk_note() {
        warn!("{note}");
    }
    info!("{}", terrain.summary());
    if let Some(path) = args.value_of("preview") {
        terrain.picture(1920, 1080).save(path)?;
        info!("drew {path}");
    }
    write(&out, "heightmap2terrain", terrain.world(&name)?)?;
    info!(
        "wrote {} in {:.1} s",
        out.display(),
        start.elapsed().as_secs_f32()
    );
    Ok(())
}
