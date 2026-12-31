use brdb::{BrFsReader, Brdb, IntoReader};
use image::{Rgba, RgbaImage};

use super::*;
use crate::map::{ColormapPNG, HeightmapPNG};

fn gray(width: u32, height: u32, value: impl Fn(u32, u32) -> u8) -> RgbaImage {
    RgbaImage::from_fn(width, height, |x, y| {
        let v = value(x, y);
        Rgba([v, v, v, 255])
    })
}

/// A map without any two rows or columns alike, and with steep edges.
fn rough(width: u32, height: u32) -> HeightmapPNG {
    let image = gray(width, height, |x, y| {
        ((x * 7919 + y * 104_729 + x * y) % 256) as u8
    });
    HeightmapPNG::from_images(vec![image], false).unwrap()
}

/// A slope across and along, so that opposite edges are far apart.
fn slope(width: u32, height: u32) -> HeightmapPNG {
    let image = gray(width, height, |x, y| {
        (x * 150 / width + y * 100 / height) as u8
    });
    HeightmapPNG::from_images(vec![image], false).unwrap()
}

fn terrain(heights: &HeightmapPNG, edges: Edges) -> Terrain {
    Terrain::new(
        heights,
        None,
        &Options {
            edges,
            ..Default::default()
        },
    )
    .unwrap()
}

/// The numbers of a table in a part's script.
fn numbers(script: &str, table: &str) -> Vec<Vec<f32>> {
    let start = script.find(&format!("local {table} = {{\n")).unwrap();
    let body = &script[start..start + script[start..].find("\n}\n").unwrap()];
    body.lines()
        .skip(1)
        .map(|l| {
            let row = l.trim().trim_start_matches('{').trim_end_matches("},");
            row.trim_end_matches(',')
                .split(',')
                .map(|v| v.parse().unwrap())
                .collect()
        })
        .collect()
}

const ALL: [Edges; 4] = [Edges::End, Edges::Plain, Edges::Mirror, Edges::Blend(BLEND)];

#[test]
fn heights_are_the_pixels() {
    for (w, h) in [(2, 2), (3, 2), (64, 65), (101, 37), (150, 256)] {
        let map = rough(w, h);
        for edges in [Edges::End, Edges::Plain, Edges::Mirror] {
            let t = terrain(&map, edges);
            for (x, y) in (0..h).flat_map(|y| (0..w).map(move |x| (x, y))) {
                let at = [t.axes[0].place(x as i64), t.axes[1].place(y as i64)];
                let want = map.at(x, y) as f32 * 16.0;
                assert_eq!(
                    t.height(at[0], at[1]),
                    Some(want),
                    "{x} {y} of {w} {h} {edges:?}"
                );
            }
        }
    }
}

#[test]
fn the_scripts_have_the_pixels() {
    let map = rough(150, 90);
    let t = terrain(&map, Edges::End);
    assert_eq!(t.parts(), [3, 2]);
    for (i, (name, script)) in t.scripts()[..6].iter().enumerate() {
        assert_eq!(*name, format!("biomes/part{i}"));
        let rows = numbers(script, "HEIGHTS");
        assert!(rows.len() == 65 && rows.iter().all(|r| r.len() == 65));
        let from = [i % 3 * 64, i / 3 * 64];
        for (y, row) in rows
            .iter()
            .enumerate()
            .take_while(|(y, _)| from[1] + y < 90)
        {
            for (x, &v) in row
                .iter()
                .enumerate()
                .take_while(|(x, _)| from[0] + x < 150)
            {
                let want = map.at((from[0] + x) as u32, (from[1] + y) as u32) as f32 * 16.0;
                assert_eq!(v, want, "{x} {y} of part {i}");
            }
        }
    }
}

#[test]
fn several_images_and_high_detail_ones_are_read_as_the_heightmap_tool_does() {
    let image = gray(5, 4, |x, y| (x * 10 + y) as u8);
    let map = HeightmapPNG::from_images(vec![image.clone(), image], false).unwrap();
    let t = terrain(&map, Edges::End);
    assert_eq!(
        t.height(t.axes[0].place(4), t.axes[1].place(3)),
        Some(86.0 * 16.0)
    );

    let image = RgbaImage::from_fn(4, 4, |x, y| Rgba([0, x as u8, y as u8, 7]));
    let map = HeightmapPNG::from_images(vec![image], true).unwrap();
    let options = Options {
        vertical: 0.25,
        ..Default::default()
    };
    let t = Terrain::new(&map, None, &options).unwrap();
    let want = (2.0 * 65536.0 + 3.0 * 256.0 + 7.0) / 4.0;
    let got = t.height(t.axes[0].place(2), t.axes[1].place(3)).unwrap();
    assert!((got - want).abs() <= 0.051, "{got} {want}");
}

/// The most that the ground rises in a hundredth of a square anywhere on a
/// line over two seams.
fn largest_step(t: &Terrain, along: usize) -> f32 {
    let square = t.axes[along].square;
    let count = t.axes[along].period() * 220;
    let at = |i: usize| {
        let far = (i as f32 / 100.0 - t.axes[along].period() as f32 * 1.1) * square;
        let p = if along == 0 {
            [far, 330.0]
        } else {
            [330.0, far]
        };
        t.height(p[0], p[1]).unwrap()
    };
    (1..count)
        .map(|i| (at(i) - at(i - 1)).abs())
        .fold(0.0, f32::max)
}

#[test]
fn mirrored_and_blended_edges_have_no_cliff_and_plain_ones_do() {
    // one pixel is at most 3 values from the next in the image
    let pixel = 3.0 * 16.0 / 100.0;
    for (w, h) in [(120, 81), (97, 200)] {
        let map = slope(w, h);
        for along in [0, 1] {
            assert!(largest_step(&terrain(&map, Edges::Mirror), along) <= pixel * 1.05);
            let plain = largest_step(&terrain(&map, Edges::Plain), along);
            assert!(plain > 10.0 * pixel, "{plain}");
            // 12 pixels or more for a difference of at most 150 values
            let blend = largest_step(&terrain(&map, Edges::Blend(BLEND)), along);
            assert!(blend < plain / 4.0, "{blend} {plain}");
        }
    }
}

#[test]
fn a_blended_seam_goes_on_as_the_image_does() {
    let map = slope(80, 80);
    let t = terrain(&map, Edges::Blend(0.25));
    assert_eq!((t.axes[0].cells, t.axes[0].period()), (60, 60));
    let at = |x: i64| t.sample(x, 40) / 16.0;
    // the pixel after the last one of the period is the image's own next one
    assert_eq!(
        (at(59), at(60)),
        (map.at(59, 40) as f32, map.at(60, 40) as f32)
    );
    // and what isn't blended is untouched
    assert!((20..60).all(|x| at(x) == map.at(x as u32, 40) as f32));
}

#[test]
fn the_ground_repeats_after_its_period() {
    let map = rough(77, 50);
    for (edges, period) in [
        (Edges::Plain, [77, 50]),
        (Edges::Mirror, [152, 98]),
        // an eighth of 77 is 10, and of 50 is 6
        (Edges::Blend(BLEND), [67, 44]),
    ] {
        let t = terrain(&map, edges);
        assert_eq!(t.axes.map(|a| a.period()), period, "{edges:?}");
        assert_eq!(t.extent(), period.map(|p| p as f32 * 160.0));
        for i in 0..500 {
            // on the 32 units of a voxel, where the sums are exact
            let (x, y) = (
                (i * 37 % 400 - 200) as f32 * 32.0,
                (i * 91 % 400 - 200) as f32 * 32.0,
            );
            let far = [x + 2.0 * t.extent()[0], y - 3.0 * t.extent()[1]];
            let (here, there) = (t.height(x, y).unwrap(), t.height(far[0], far[1]).unwrap());
            assert!(
                (here - there).abs() < 1.0,
                "{x} {y} {edges:?}: {here} {there}"
            );
        }
    }
}

#[test]
fn ground_that_does_not_repeat_ends_at_the_last_pixel() {
    let t = terrain(&rough(31, 18), Edges::End);
    let (left, right) = (t.axes[0].place(0), t.axes[0].place(30));
    let (front, back) = (t.axes[1].place(0), t.axes[1].place(17));
    assert_eq!(t.extent(), [right - left, back - front]);
    for (x, y) in [(left, front), (right, back), (left, back)] {
        assert!(t.height(x, y).is_some());
        assert!(t.colors(x, y).is_some());
    }
    for (x, y) in [
        (left - 1.0, 0.0),
        (right + 1.0, 0.0),
        (0.0, front - 1.0),
        (0.0, back + 1.0),
    ] {
        assert_eq!(t.height(x, y), None);
    }
    let (name, world) = t.scripts().last().unwrap();
    assert!(
        name == "world" && world.contains("\"Part0\", \"Outside\""),
        "{world}"
    );
    assert!(t.scripts().iter().any(|s| s.0 == "biomes/outside"));
    // nothing is outside of ground without an end
    let t = terrain(&rough(31, 18), Edges::Mirror);
    assert!(t.scripts().iter().all(|s| !s.1.contains("Outside")));
}

#[test]
fn an_image_without_squares_is_refused() {
    for (w, h) in [(1, 1), (1, 50), (50, 1)] {
        for edges in ALL {
            let e = Terrain::new(
                &rough(w, h),
                None,
                &Options {
                    edges,
                    ..Default::default()
                },
            );
            assert!(matches!(e, Err(TerrainError::TooThin(..))));
        }
    }
    // the smallest that has one
    for edges in ALL {
        terrain(&rough(2, 2), edges);
    }
}

#[test]
fn ground_past_the_games_height_is_refused_with_a_scale_that_fits() {
    let image = RgbaImage::from_pixel(4, 4, Rgba([255, 0, 0, 0]));
    let map = HeightmapPNG::from_images(vec![image], true).unwrap();
    let Err(TerrainError::TooHigh(top, scale)) = Terrain::new(&map, None, &Options::default())
    else {
        panic!("not refused");
    };
    assert!(top > HIGHEST);
    assert!(
        Terrain::new(
            &map,
            None,
            &Options {
                vertical: scale,
                ..Default::default()
            }
        )
        .is_ok()
    );
}

#[test]
fn large_images_are_made_smaller_and_keep_their_size_on_the_ground() {
    for (w, h) in [(257, 257), (1000, 700), (3000, 90), (900, 1100)] {
        for edges in ALL {
            let t = terrain(&slope(w, h), edges);
            assert!(t.parts()[0] * t.parts()[1] <= PARTS, "{w} {h} {edges:?}");
            let squares = [w, h].map(|p| Plan::squares(p as usize, edges) as f32);
            for k in [0, 1] {
                let size = t.axes[k].cells as f32 * t.axes[k].square;
                assert!((size / (squares[k] * 160.0) - 1.0).abs() < 1e-4);
            }
            let fits = edges != Edges::Plain;
            assert_eq!(
                t.shrunk_note().is_none(),
                w == 257 && fits,
                "{w} {h} {edges:?}"
            );
            // the slope is still the slope
            let pixel = t.axes.map(|a| (a.samples / 2) as f64 * a.step);
            let want = pixel[0] * 150.0 / w as f64 + pixel[1] * 100.0 / h as f64;
            let middle = t.height(0.0, 0.0).unwrap() as f64 / 16.0;
            assert!(
                (middle - want).abs() < 2.0,
                "{middle} {want} {w} {h} {edges:?}"
            );
        }
    }
}

#[test]
fn the_scripts_stay_in_the_limits_of_the_game() {
    // tall heights with fractions, which are the longest to write
    let image = RgbaImage::from_fn(300, 300, |x, y| {
        Rgba([
            0,
            (x * 31 % 256) as u8,
            (y * 17 % 256) as u8,
            (x * y % 256) as u8,
        ])
    });
    let map = HeightmapPNG::from_images(vec![image.clone()], true).unwrap();
    let colors = ColormapPNG::from_image(image);
    for edges in ALL {
        let options = Options {
            vertical: 0.0567,
            edges,
            ..Default::default()
        };
        let t = Terrain::new(&map, Some(&colors), &options).unwrap();
        assert!(t.scripts().iter().map(|s| s.1.len()).sum::<usize>() <= SCRIPT_BYTES);
        assert!(t.scripts().len() <= PARTS + 2);
    }
    // an entry of a table is one instruction. Two lookups in each row of
    // heights and one in each of looks, and then those down the columns.
    // 30,720 entries were seen to load, and 32,512 not to
    let side = PART + 1;
    assert!(side <= 256 && 3 * side * side + 5 * side + 200 < 30_000);
}

#[test]
fn the_ground_takes_the_colors_of_the_closest_pixels() {
    let map = slope(4, 4);
    let image = RgbaImage::from_fn(4, 4, |x, _| {
        if x < 2 {
            Rgba([255, 0, 0, 255])
        } else {
            Rgba([0, 0, 255, 255])
        }
    });
    let t = Terrain::new(
        &map,
        Some(&ColormapPNG::from_image(image)),
        &Options::default(),
    )
    .unwrap();
    // the paints that the game has for red and blue
    let (red, blue) = (vec![color(14)], vec![color(20)]);
    let near = |x: f32| t.colors(x, 0.0).unwrap().to_vec();
    assert_eq!(
        [near(-320.0), near(-90.0), near(-70.0), near(0.0)],
        [red.clone(), red, blue.clone(), blue]
    );
    // a colormap can have another size
    let image = RgbaImage::from_pixel(9, 2, Rgba([255, 0, 0, 255]));
    let t = Terrain::new(
        &map,
        Some(&ColormapPNG::from_image(image)),
        &Options::default(),
    )
    .unwrap();
    assert_eq!(t.covers, [[color(14)]]);
}

#[test]
fn without_a_colormap_the_shape_gives_the_colors() {
    let image = gray(60, 60, |x, _| if x < 30 { 0 } else { 200 });
    let map = HeightmapPNG::from_images(vec![image], false).unwrap();
    let t = terrain(&map, Edges::End);
    let look = |x: i64| t.look(x, 30);
    let looks = [look(5), look(29), look(30), look(50)];
    assert!(
        looks[1] == looks[2] && looks[0] != looks[1] && looks[3] != looks[1],
        "{looks:?}"
    );
    let options = Options {
        water: Some(100.0),
        ..Default::default()
    };
    let wet = Terrain::new(&map, None, &options).unwrap();
    assert_ne!(wet.look(5, 30), look(5));
}

#[test]
fn a_world_has_its_scripts_and_opens() {
    let t = terrain(&rough(70, 40), Edges::End);
    let db = Brdb::new_memory().unwrap();
    db.write_pending("test", t.world("Hills").unwrap()).unwrap();
    let reader = db.into_reader();
    let read = |path: &str| {
        String::from_utf8(reader.read_file(format!("World/0/Terrain/{path}")).unwrap()).unwrap()
    };
    assert_eq!(
        read("Scripts/Index.json"),
        "{\"Modules\":[\"biomes/part0\",\"biomes/part1\",\"biomes/outside\",\"world\"]}"
    );
    assert_eq!(read("Scripts/biomes/part1.luau"), t.scripts()[1].1);
    assert!(reader.read_file("World/0/Terrain/ChunkIndex.bin").is_ok());
}

#[test]
fn a_picture_shows_ground_and_sky() {
    let picture = terrain(&slope(60, 60), Edges::End).picture(160, 90);
    let seen: std::collections::HashSet<_> = picture.pixels().map(|p| p.0).collect();
    assert!(seen.len() > 20);
}
