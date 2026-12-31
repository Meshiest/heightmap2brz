use std::{collections::HashMap, f32::consts::TAU, io::Cursor, path::PathBuf};

use base64::{Engine, engine::general_purpose::STANDARD};
use image::{ImageFormat, Rgba, RgbaImage};

use super::*;
use crate::blmap::{math::dot, voxel::Body};

type Mesh = Vec<[V3; 3]>;

/// A number from 0 to 1 that looks random.
pub fn noise(i: usize) -> f32 {
    let mut v = i as u64 + 0x9e37_79b9_7f4a_7c15;
    v = (v ^ (v >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((v ^ (v >> 31)) >> 40) as f32 / (1u64 << 24) as f32
}

/// Goes round the y axis with a line of `[radius, height]` that ends where it
/// starts or on the axis. One that goes up on the outside faces out.
fn lathe(line: &[[f32; 2]], sides: usize) -> Mesh {
    let at = |side: usize, [radius, y]: [f32; 2]| {
        let (s, c) = ((side % sides) as f32 / sides as f32 * TAU).sin_cos();
        [radius * s, y, radius * c]
    };
    let mut out = vec![];
    for side in 0..sides {
        for ends in line.windows(2) {
            let [a, b] = [at(side, ends[0]), at(side + 1, ends[0])];
            let [d, c] = [at(side, ends[1]), at(side + 1, ends[1])];
            out.extend(
                [[a, b, c], [a, c, d]]
                    .into_iter()
                    .filter(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2]),
            );
        }
    }
    out
}

pub fn ball(center: V3, radius: f32, steps: usize) -> Mesh {
    let line: Vec<_> = (0..=steps)
        .map(|i| match i {
            0 => [0.0, -radius],
            i if i == steps => [0.0, radius],
            i => {
                let (s, c) = (i as f32 / steps as f32 * TAU / 2.0).sin_cos();
                [radius * s, -radius * c]
            }
        })
        .collect();
    lathe(&line, steps)
        .into_iter()
        .map(|t| t.map(|p| add(p, center)))
        .collect()
}

fn cuboid(min: V3, max: V3) -> Mesh {
    let corner = |i: usize| [0, 1, 2].map(|k| if i >> k & 1 == 0 { min[k] } else { max[k] });
    // each side goes round to the left, seen from outside
    [
        [0, 4, 6, 2],
        [1, 3, 7, 5],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 2, 3, 1],
        [4, 5, 7, 6],
    ]
    .into_iter()
    .flat_map(|[a, b, c, d]| [[a, b, c], [a, c, d]])
    .map(|t| t.map(corner))
    .collect()
}

fn turned(mesh: Mesh) -> Mesh {
    mesh.into_iter().map(|[a, b, c]| [a, c, b]).collect()
}

/// A square that faces +z, from 0 to `side`.
fn square(side: f32) -> [V3; 4] {
    [
        [0.0, 0.0, 0.0],
        [side, 0.0, 0.0],
        [side, side, 0.0],
        [0.0, side, 0.0],
    ]
}

const SQUARE: [u32; 6] = [0, 1, 2, 0, 2, 3];

/// A file in the making.
#[derive(Default)]
struct File {
    data: Vec<u8>,
    views: Vec<String>,
    accessors: Vec<String>,
}

impl File {
    fn view(&mut self, bytes: &[u8]) -> usize {
        self.data.resize(self.data.len().next_multiple_of(4), 0);
        let (at, length) = (self.data.len(), bytes.len());
        self.data.extend(bytes);
        self.views.push(format!(
            r#"{{"buffer":0,"byteOffset":{at},"byteLength":{length}}}"#
        ));
        self.views.len() - 1
    }

    fn accessor(&mut self, bytes: &[u8], count: usize, kind: u32, shape: &str) -> usize {
        let view = self.view(bytes);
        self.accessors.push(format!(
            r#"{{"bufferView":{view},"count":{count},"componentType":{kind},"type":"{shape}"}}"#
        ));
        self.accessors.len() - 1
    }

    fn floats<const N: usize>(&mut self, all: &[[f32; N]]) -> usize {
        let bytes: Vec<u8> = all.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        let shape = match N {
            2 => "VEC2",
            3 => "VEC3",
            4 => "VEC4",
            _ => "MAT4",
        };
        self.accessor(&bytes, all.len(), 5126, shape)
    }

    fn indices(&mut self, all: &[u32]) -> usize {
        let bytes: Vec<u8> = all.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.accessor(&bytes, all.len(), 5125, "SCALAR")
    }

    fn mesh(&mut self, mesh: &[[V3; 3]]) -> usize {
        self.floats(mesh.as_flattened())
    }

    /// The JSON with `rest` in it, which has the meshes and nodes.
    fn text(&self, rest: &str, buffer: &str) -> String {
        format!(
            r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{}{buffer}}}],
            "bufferViews":[{}],"accessors":[{}],{rest}}}"#,
            self.data.len(),
            self.views.join(","),
            self.accessors.join(","),
        )
    }

    fn glb(&self, rest: &str) -> Vec<u8> {
        let mut text = self.text(rest, "").into_bytes();
        text.resize(text.len().next_multiple_of(4), b' ');
        let mut data = self.data.clone();
        data.resize(data.len().next_multiple_of(4), 0);
        let mut out = b"glTF\x02\0\0\0".to_vec();
        out.extend((28 + text.len() as u32 + data.len() as u32).to_le_bytes());
        for (kind, part) in [(b"JSON", &text), (b"BIN\0", &data)] {
            out.extend((part.len() as u32).to_le_bytes());
            out.extend(kind);
            out.extend(part);
        }
        out
    }
}

fn read_bytes(name: &str, bytes: Vec<u8>) -> Result<Model, Failure> {
    read(&Input::Files(vec![(name.into(), bytes.into())]))
}

fn read_glb(file: &File, rest: &str) -> Result<Model, Failure> {
    read_bytes("model.glb", file.glb(rest))
}

/// 1 meter is 100 units, and nothing is moved.
fn as_it_is() -> Options {
    Options {
        size: Size::Scale(10.0),
        center: false,
        ground: None,
        spawn: false,
        ..Options::default()
    }
}

/// Places one mesh with a material.
fn placed(mesh: &[[V3; 3]], material: &str, options: &Options) -> Placed {
    let mut file = File::default();
    let points = file.mesh(mesh);
    let rest = format!(
        r#""materials":[{{{material}}}],"nodes":[{{"mesh":0}}],
        "meshes":[{{"primitives":[{{"attributes":{{"POSITION":{points}}},"material":0}}]}}]"#
    );
    Placed::new(read_glb(&file, &rest).unwrap(), options).unwrap()
}

/// Where a point of the file is in a world of `as_it_is`.
fn world(p: V3) -> V3 {
    mul(turn(p), 100.0)
}

fn is_close(a: V3, b: V3) -> bool {
    a.iter().zip(b).all(|(a, b)| (a - b).abs() < 0.02)
}

#[test]
fn right_stays_right_and_up_stays_up() {
    // white in the middle, red to the right, green above, and blue in front
    let mut file = File::default();
    let mut meshes = vec![];
    let mut nodes = vec![];
    let mut materials = vec![];
    let parts = [
        ([0.0; 3], [1.0; 3]),
        ([4.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
        ([0.0, 3.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 0.0, 2.0], [0.0, 0.0, 1.0]),
    ];
    for (i, (at, [r, g, b])) in parts.into_iter().enumerate() {
        let points = file.mesh(&cuboid(at, add(at, [1.0; 3])));
        meshes.push(format!(
            r#"{{"primitives":[{{"attributes":{{"POSITION":{points}}},"material":{i}}}]}}"#
        ));
        nodes.push(format!(r#"{{"mesh":{i}}}"#));
        materials.push(format!(
            r#"{{"pbrMetallicRoughness":{{"baseColorFactor":[{r},{g},{b},1]}}}}"#
        ));
    }
    let rest = format!(
        r#""meshes":[{}],"nodes":[{}],"materials":[{}]"#,
        meshes.join(","),
        nodes.join(","),
        materials.join(",")
    );
    let model = Placed::new(read_glb(&file, &rest).unwrap(), &as_it_is()).unwrap();
    assert_eq!(
        model.shape.counts,
        Counts {
            solid: 48,
            sheet: 0,
            buried: 0
        }
    );
    for (at, color) in parts {
        let middle = world(add(at, [0.5; 3]));
        assert!(model.shape.is_inside(middle));
        let front = add(middle, [-49.0, 0.0, 0.0]);
        assert!(is_close(
            model.shape.color(front, [-1.0, 0.0, 0.0]).unwrap(),
            color
        ));
    }
    assert!(!model.shape.is_inside(world([-3.5, 0.5, 0.5])));

    // and in the picture of someone who looks at the front
    let chunks = model.chunks(|_, _| {}).unwrap();
    let field = model.field(&chunks).unwrap();
    let camera = Camera {
        from: [-1200.0, 50.0, 50.0],
        to: [0.0, 50.0, 50.0],
    };
    let picture = field.draw(camera, 320, 200);
    let middle_of = |k: usize| {
        // the 50 pixels with the strongest color
        let mut all: Vec<_> = picture.enumerate_pixels().collect();
        all.sort_by_key(|(_, _, p)| {
            let other = (0..3).filter(|o| *o != k).map(|o| p.0[o]).max().unwrap();
            i32::from(other) - i32::from(p.0[k])
        });
        let sum = all[..50]
            .iter()
            .fold([0, 0], |s, p| [s[0] + p.0, s[1] + p.1]);
        sum.map(|v| v / 50)
    };
    let (red, green, blue) = (middle_of(0), middle_of(1), middle_of(2));
    assert!(
        red[0] > blue[0] + 20,
        "red is to the right: {red:?} {blue:?}"
    );
    assert!(
        green[1] + 20 < blue[1],
        "green is above: {green:?} {blue:?}"
    );
}

#[test]
fn a_node_moves_what_is_below_it() {
    let mut file = File::default();
    let points = file.mesh(&cuboid([0.0; 3], [1.0; 3]));
    let mesh = format!(r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":{points}}}}}]}}]"#);
    // a quarter turn round y brings x to -z
    let half = 0.5f32.sqrt();
    let parts = format!(
        r#"{mesh},"nodes":[
            {{"children":[1],"translation":[10,0,0],"rotation":[0,{half},0,{half}],"scale":[2,2,2]}},
            {{"mesh":0,"translation":[1,0,0]}}]"#
    );
    let matrix = format!(
        r#"{mesh},"scenes":[{{"nodes":[0]}}],"nodes":[
            {{"children":[1],"matrix":[0,0,-2,0, 0,2,0,0, 2,0,0,0, 10,0,0,1]}},
            {{"mesh":0,"translation":[1,0,0]}}]"#
    );
    for rest in [parts, matrix] {
        let model = Placed::new(read_glb(&file, &rest).unwrap(), &as_it_is()).unwrap();
        // x from 10 to 12, y from 0 to 2, and z from -4 to -2
        assert!(is_close(model.min, [200.0, 1000.0, 0.0]), "{:?}", model.min);
        assert!(
            is_close(model.max, [400.0, 1200.0, 200.0]),
            "{:?}",
            model.max
        );
    }
    // a mirrored one is still solid
    let mirrored = format!(r#"{mesh},"nodes":[{{"mesh":0,"scale":[-1,1,1]}}]"#);
    let model = Placed::new(read_glb(&file, &mirrored).unwrap(), &as_it_is()).unwrap();
    assert_eq!(
        model.shape.counts,
        Counts {
            solid: 12,
            sheet: 0,
            buried: 0
        }
    );
    assert!(model.shape.is_inside(world([-0.5, 0.5, 0.5])));
    assert!(!model.shape.is_inside(world([0.5, 0.5, 0.5])));
}

#[test]
fn a_model_gets_the_size_that_was_asked_for() {
    let mesh = cuboid([3.0, 5.0, 7.0], [4.0, 7.0, 11.0]);
    let size = |size| {
        let model = placed(
            &mesh,
            "",
            &Options {
                size,
                ..Options::default()
            },
        );
        (sub(model.max, model.min), model.min)
    };
    let (longest, min) = size(Size::Longest(400.0));
    assert!(is_close(longest, [4000.0, 1000.0, 2000.0]), "{longest:?}");
    assert!(
        is_close(min, [-2000.0, -500.0, 0.0]),
        "it stands in the middle: {min:?}"
    );
    assert!(is_close(size(Size::Height(50.0)).0, [1000.0, 250.0, 500.0]));
    assert!(is_close(size(Size::Scale(10.0)).0, [400.0, 100.0, 200.0]));
}

/// Checks that the voxels are where the model is, up to `off` units, from all
/// sides. Rays that only touch an edge can miss one of them.
fn compare(model: &Placed, off: f32) {
    let chunks = model.chunks(|_, _| {}).unwrap();
    let found = model.compare(&model.field(&chunks).unwrap(), 3000);
    let most = |list: &[f32]| list.last().copied().unwrap_or(0.0);
    assert!(found.off.len() > 500 && most(&found.off) < off, "{found}");
    assert!(
        found.missed.len() < found.off.len() / 100 && most(&found.missed) < 8.0,
        "{found}"
    );
    assert!(
        found.extra.len() < found.off.len() / 100 && most(&found.extra) < off,
        "{found}"
    );
}

/// A cup with a wall and a bottom that are 4 voxels thick.
fn cup() -> Mesh {
    let line = [
        [0.0, 0.0],
        [9.6, 0.0],
        [9.6, 16.0],
        [8.32, 16.0],
        [8.32, 1.28],
        [0.0, 1.28],
    ];
    lathe(&line, 48)
}

#[test]
fn a_closed_shape_has_no_holes_and_keeps_its_hollows() {
    let model = placed(&cup(), "", &as_it_is());
    assert_eq!(model.shape.counts.sheet, 0);
    let inside = |p: V3| model.shape.is_inside(world(p));
    assert!(
        inside([9.0, 8.0, 0.0]) && inside([0.0, 0.6, 0.0]),
        "the wall and the bottom"
    );
    assert!(
        !inside([0.0, 8.0, 0.0]) && !inside([0.0, 2.0, 0.0]),
        "what is in the cup"
    );

    let chunks = model.chunks(|_, _| {}).unwrap();
    let field = model.field(&chunks).unwrap();
    // the voxels go down to the bottom, and not through it
    for i in 0..200 {
        let (turn, away) = (noise(2 * i) * TAU, noise(2 * i + 1) * 7.5);
        let from = world([away * turn.cos(), 30.0, away * turn.sin()]);
        let (on, _) = field.hit(from, [0.0, 0.0, -1.0]).unwrap();
        assert!((on[2] - 128.0).abs() < 4.0, "{on:?}");
        let (on, _) = field
            .hit([from[0], from[1], -500.0], [0.0, 0.0, 1.0])
            .unwrap();
        assert!(on[2].abs() < 4.0, "{on:?}");
    }
    compare(&model, 24.0);
}

#[test]
fn a_ball_in_a_ball_is_hollow_and_two_that_overlap_are_one() {
    let mut mesh = ball([0.0; 3], 10.0, 24);
    mesh.extend(turned(ball([0.0; 3], 6.0, 24)));
    let model = placed(&mesh, "", &as_it_is());
    assert!(!model.shape.is_inside([0.0; 3]) && model.shape.is_inside(world([8.0, 0.0, 0.0])));

    let mut mesh = ball([0.0; 3], 10.0, 24);
    mesh.extend(ball([8.0, 0.0, 0.0], 10.0, 24));
    let model = placed(&mesh, "", &as_it_is());
    assert!(
        [0.0, 4.0, 8.0]
            .iter()
            .all(|x| model.shape.is_inside(world([*x, 0.1, 0.0])))
    );
    assert!(model.shape.counts.buried > 100);
    compare(&model, 24.0);
}

#[test]
fn a_shape_that_faces_in_is_turned_or_a_room() {
    let mesh = turned(ball([0.0; 3], 10.0, 24));
    let solid = placed(&mesh, r#""doubleSided":true"#, &as_it_is());
    assert!(solid.shape.is_inside([1.0; 3]));
    let room = placed(&mesh, "", &as_it_is());
    assert!(!room.shape.is_inside([1.0; 3]) && room.shape.counts.solid == 0);
    // only some of it faces the wrong way
    let mut mixed = ball([0.0; 3], 10.0, 24);
    for t in mixed.iter_mut().step_by(3) {
        t.swap(0, 1);
    }
    let mixed = placed(&mixed, r#""doubleSided":true"#, &as_it_is());
    assert!(mixed.shape.is_inside([1.0; 3]) && mixed.shape.counts.sheet == 0);
}

#[test]
fn the_side_that_most_triangles_face_wins() {
    let mut first = cuboid([0.0; 3], [10.0; 3]);
    first[0].swap(0, 1);
    // two that only touch at a corner
    let mut pair = cuboid([0.0; 3], [10.0; 3]);
    let mut other = cuboid([10.0; 3], [20.0; 3]);
    for i in [0, 3, 5] {
        other[i].swap(0, 1);
    }
    pair.extend(other);
    for mesh in [first, pair] {
        let model = placed(&mesh, "", &as_it_is());
        assert_eq!((model.shape.counts.solid, model.shape.counts.sheet), (mesh.len(), 0));
    }
}

#[test]
fn a_wide_opening_is_filled_level() {
    let mut mesh = cuboid([0.0; 3], [40.0; 3]);
    mesh.retain(|t| t.iter().any(|p| p[1] < 40.0));
    let model = placed(&mesh, "", &Options { fill: Fill::Solid, ..as_it_is() });
    let chunks = model.chunks(|_, _| {}).unwrap();
    let field = model.field(&chunks).unwrap();
    for x in [4.0, 12.0, 20.0, 31.0] {
        let [_, _, top] = field.hit(world([x, 60.0, 20.0]), [0.0, 0.0, -1.0]).unwrap().0;
        assert!((3000.0..4100.0).contains(&top), "{top} at {x}");
    }
}

#[test]
fn an_open_sheet_is_a_thin_wall() {
    let [a, b, c, d] = square(20.0);
    let model = placed(&[[a, b, c], [a, c, d]], "", &as_it_is());
    assert_eq!(
        model.shape.counts,
        Counts {
            solid: 0,
            sheet: 2,
            buried: 0
        }
    );
    let chunks = model.chunks(|_, _| {}).unwrap();
    let field = model.field(&chunks).unwrap();
    for i in 0..200 {
        let [x, y] = [0, 1].map(|k| 1.0 + 18.0 * noise(2 * i + k));
        let [front, _, _] = field.hit(world([x, y, 9.0]), [1.0, 0.0, 0.0]).unwrap().0;
        let [back, _, _] = field.hit(world([x, y, -9.0]), [-1.0, 0.0, 0.0]).unwrap().0;
        assert!((back - front - 1.1 * VOXEL).abs() < 4.0, "{front} {back}");
    }
    compare(&model, 24.0);
}

#[test]
fn the_sheets_of_a_large_model_are_thicker() {
    for (studs, voxels) in [(1.0, 1.1), (400.0, 1.1), (1600.0, 3.0), (6400.0, 3.0)] {
        assert!((thickness_for(studs) - voxels).abs() < 1e-5, "{studs}");
    }
    assert!((1.5..2.5).contains(&thickness_for(1000.0)));

    // 10 studs for each meter
    for (length, thickness, voxels) in [(40.0, None, 1.1), (160.0, None, 3.0), (160.0, Some(2.0), 2.0)] {
        let [a, b, c, d] = square(1.0).map(|[x, y, z]| [length * x, 10.0 * y, z]);
        let options = Options { thickness, ..as_it_is() };
        let model = placed(&[[a, b, c], [a, c, d]], "", &options);
        let chunks = model.chunks(|_, _| {}).unwrap();
        let field = model.field(&chunks).unwrap();
        for i in 0..50 {
            let [x, y] = [length, 10.0].map(|v| v * (0.1 + 0.8 * noise(i)));
            let [front, _, _] = field.hit(world([x, y, 9.0]), [1.0, 0.0, 0.0]).unwrap().0;
            let [back, _, _] = field.hit(world([x, y, -9.0]), [-1.0, 0.0, 0.0]).unwrap().0;
            let thick = (back - front) / VOXEL;
            assert!((thick - voxels).abs() < 0.13, "{length} m: {thick}, not {voxels}");
        }
    }
}

#[test]
fn a_box_without_a_lid_is_only_filled_when_that_is_asked_for() {
    let mut mesh = cuboid([0.0; 3], [10.0; 3]);
    mesh.retain(|t| t.iter().any(|p| p[1] < 10.0));
    let inside = |fill| {
        let model = placed(&mesh, "", &Options { fill, ..as_it_is() });
        model.shape.is_inside(world([5.0, 4.0, 5.0]))
    };
    assert!(!inside(Fill::Auto) && inside(Fill::Solid) && !inside(Fill::Shell));
    let whole = cuboid([0.0; 3], [10.0; 3]);
    let shell = placed(
        &whole,
        "",
        &Options {
            fill: Fill::Shell,
            ..as_it_is()
        },
    );
    assert!(!shell.shape.is_inside(world([5.0, 4.0, 5.0])));
}

#[test]
fn a_thin_plate_and_a_thin_rod_have_no_holes() {
    // a tenth of a voxel
    let mut mesh = cuboid([0.0; 3], [20.0, 0.032, 20.0]);
    mesh.extend(cuboid([0.0, 5.0, 0.0], [20.0, 5.032, 0.032]));
    let model = placed(&mesh, "", &as_it_is());
    let chunks = model.chunks(|_, _| {}).unwrap();
    let field = model.field(&chunks).unwrap();
    for i in 0..200 {
        let [x, z] = [0, 1].map(|k| 0.5 + 19.0 * noise(2 * i + k));
        assert!(field.hit(world([x, 3.0, z]), [0.0, 0.0, -1.0]).is_some());
        let (on, _) = field.hit(world([x, 9.0, 0.016]), [0.0, 0.0, -1.0]).unwrap();
        assert!(on[2] > 480.0, "the rod has a hole: {on:?}");
    }
}

const RED: [f32; 3] = [1.0, 0.0, 0.0];
const GREEN: [f32; 3] = [0.0, 1.0, 0.0];
const BLUE: [f32; 3] = [0.0, 0.0, 1.0];
const WHITE: [f32; 3] = [1.0; 3];

/// Red and green above blue and white.
fn picture() -> Vec<u8> {
    let image = RgbaImage::from_fn(16, 16, |x, y| {
        let [r, g, b] = [[RED, GREEN], [BLUE, WHITE]][y as usize / 8][x as usize / 8];
        Rgba([r, g, b, 1.0].map(|v| (v * 255.0) as u8))
    });
    png(&image)
}

fn png(image: &RgbaImage) -> Vec<u8> {
    let mut out = Cursor::new(vec![]);
    image.write_to(&mut out, ImageFormat::Png).unwrap();
    out.into_inner()
}

/// A square of 32 meters with a texture. Its lower left corner has the lowest
/// `u` and the highest `v`.
fn textured(image: &[u8], uv: [f32; 4], sampler: &str, info: &str, material: &str) -> Placed {
    let mut file = File::default();
    let points = file.floats(&square(32.0));
    let [u0, v0, u1, v1] = uv;
    let uv = file.floats(&[[u0, v1], [u1, v1], [u1, v0], [u0, v0]]);
    let indices = file.indices(&SQUARE);
    let image = file.view(image);
    let rest = format!(
        r#""nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{{
            "attributes":{{"POSITION":{points},"TEXCOORD_0":{uv}}},
            "indices":{indices},"material":0}}]}}],
        "images":[{{"bufferView":{image},"mimeType":"image/png"}}],
        "samplers":[{{{sampler}}}],"textures":[{{"source":0,"sampler":0}}],
        "materials":[{{{material}"pbrMetallicRoughness":{{
            "baseColorTexture":{{"index":0{info}}}}}}}]"#
    );
    Placed::new(read_glb(&file, &rest).unwrap(), &as_it_is()).unwrap()
}

/// The color at a place of the square, from its lower left corner to 1.
fn color_at(model: &Placed, x: f32, y: f32) -> [f32; 3] {
    let front = add(world([32.0 * x, 32.0 * y, 0.0]), [-10.0, 0.0, 0.0]);
    model.shape.color(front, [-1.0, 0.0, 0.0]).unwrap()
}

#[test]
fn a_texture_is_the_right_way_up_and_repeats_as_it_should() {
    let whole = textured(&picture(), [0.0, 0.0, 1.0, 1.0], "", "", "");
    for (x, y, color) in [
        (0.2, 0.8, RED),
        (0.8, 0.8, GREEN),
        (0.2, 0.2, BLUE),
        (0.8, 0.2, WHITE),
    ] {
        assert!(
            is_close(color_at(&whole, x, y), color),
            "{x} {y} {:?}",
            color_at(&whole, x, y)
        );
    }
    // twice as wide: the right half is past the edge
    let wide = |sampler| {
        let model = textured(&picture(), [0.0, 0.0, 2.0, 1.0], sampler, "", "");
        [0.125, 0.375, 0.625, 0.875].map(|x| {
            let color = color_at(&model, x, 0.8);
            if is_close(color, RED) {
                'r'
            } else if is_close(color, GREEN) {
                'g'
            } else {
                '?'
            }
        })
    };
    assert_eq!(wide(""), ['r', 'g', 'r', 'g']);
    assert_eq!(wide(r#""wrapS":10497"#), ['r', 'g', 'r', 'g']);
    assert_eq!(wide(r#""wrapS":33648"#), ['r', 'g', 'g', 'r']);
    assert_eq!(wide(r#""wrapS":33071"#), ['r', 'g', 'g', 'g']);
}

#[test]
fn a_texture_transform_moves_the_picture() {
    let transform = |inner: &str| {
        let info = format!(r#","extensions":{{"KHR_texture_transform":{{{inner}}}}}"#);
        textured(&picture(), [0.0, 0.0, 1.0, 1.0], "", &info, "")
    };
    let moved = transform(r#""offset":[0.5,0]"#);
    assert!(
        is_close(color_at(&moved, 0.2, 0.8), GREEN) && is_close(color_at(&moved, 0.8, 0.8), RED)
    );
    let small = transform(r#""scale":[0.5,0.5]"#);
    assert!(is_close(color_at(&small, 0.8, 0.2), RED));
    // a quarter turn to the left round the upper left corner: u' = v, v' = -u
    let turned = transform(r#""rotation":1.5707964"#);
    assert!(
        is_close(color_at(&turned, 0.2, 0.8), BLUE),
        "{:?}",
        color_at(&turned, 0.2, 0.8)
    );
    assert!(is_close(color_at(&turned, 0.2, 0.2), WHITE));
}

#[test]
fn colors_multiply() {
    let mut file = File::default();
    let points = file.floats(&square(32.0));
    let tint = file.floats(&[[1.0, 0.5, 0.0, 1.0]; 4]);
    let indices = file.indices(&SQUARE);
    let rest = format!(
        r#""nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{{
            "attributes":{{"POSITION":{points},"COLOR_0":{tint}}},
            "indices":{indices},"material":0}}]}}],
        "materials":[{{"pbrMetallicRoughness":{{"baseColorFactor":[0.5,0.5,0.5,1]}}}}]"#
    );
    let model = Placed::new(read_glb(&file, &rest).unwrap(), &as_it_is()).unwrap();
    assert!(is_close(color_at(&model, 0.5, 0.5), [0.5, 0.25, 0.0]));
}

#[test]
fn a_small_light_leaves_the_rest_its_color() {
    let color = |light: u8, base: &str| {
        let image = image::Rgba([light, light, light, 255]);
        let image = png(&RgbaImage::from_pixel(4, 4, image));
        let mut file = File::default();
        let points = file.floats(&square(32.0));
        let uv = file.floats(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
        let indices = file.indices(&SQUARE);
        let picture = file.view(&image);
        let rest = format!(
            r#""nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{{
                "attributes":{{"POSITION":{points},"TEXCOORD_0":{uv}}},
                "indices":{indices},"material":0}}]}}],
            "images":[{{"bufferView":{picture},"mimeType":"image/png"}}],"textures":[{{"source":0}}],
            "materials":[{{"pbrMetallicRoughness":{{"baseColorFactor":{base}}},
                "emissiveFactor":[1,1,1],"emissiveTexture":{{"index":0}}}}]"#
        );
        color_at(&Placed::new(read_glb(&file, &rest).unwrap(), &as_it_is()).unwrap(), 0.5, 0.5)
    };
    assert!(is_close(color(0, "[1,0,0,1]"), [1.0, 0.0, 0.0]));
    assert!(is_close(color(0, "[0,0,0,1]"), [0.0; 3]));
    assert!(is_close(color(255, "[0,0.15,0,1]"), [1.0; 3]));
}

#[test]
fn what_is_see_through_is_left_out() {
    let image = RgbaImage::from_fn(16, 16, |x, _| {
        Rgba([255, 255, 255, if x < 8 { 0 } else { 255 }])
    });
    for mode in ["MASK", "BLEND"] {
        let mode = format!(r#""alphaMode":"{mode}","#);
        let model = textured(&png(&image), [0.0, 0.0, 1.0, 1.0], "", "", &mode);
        let chunks = model.chunks(|_, _| {}).unwrap();
        let field = model.field(&chunks).unwrap();
        let hit = |x| field.hit(world([x, 16.0, 9.0]), [1.0, 0.0, 0.0]).is_some();
        assert!(!hit(8.0) && hit(24.0), "{mode}");
    }
    let opaque = textured(&png(&image), [0.0, 0.0, 1.0, 1.0], "", "", "");
    assert_eq!(opaque.shape.counts.sheet, 2);
}

#[test]
fn strips_and_fans_face_the_same_way_as_triangles() {
    let mut file = File::default();
    let [a, b, c, d] = square(1.0);
    let strip = file.floats(&[a, b, d, c]);
    let fan = file.floats(&[a, b, c, d]);
    let small = file.accessor(&[0, 1, 2, 0, 2, 3], 6, 5121, "SCALAR");
    let part = |points: usize, mode: u32, more: &str| {
        format!(
            r#""nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{{
                "attributes":{{"POSITION":{points}}},"mode":{mode}{more}}}]}}]"#
        )
    };
    let indexed = format!(r#","indices":{small}"#);
    for rest in [part(strip, 5, ""), part(fan, 6, ""), part(fan, 4, &indexed)] {
        let model = read_glb(&file, &rest).unwrap();
        assert_eq!(model.triangles.len(), 2);
        for t in &model.triangles {
            assert!(is_close(t.across(), [0.0, 0.0, 1.0]), "{rest}");
        }
    }
}

#[test]
fn bones_and_morph_targets_are_at_rest() {
    let mut file = File::default();
    let points = file.floats(&square(1.0));
    let joints = file.accessor(&[1, 0, 0, 0].repeat(4), 4, 5121, "VEC4");
    let shares = file.floats(&[[1.0, 0.0, 0.0, 0.0]; 4]);
    let mut still = [0.0f32; 16];
    (0..4).for_each(|k| still[k * 5] = 1.0);
    let inverse = file.floats(&[still, still]);
    let skinned = format!(
        r#""nodes":[{{"mesh":0,"skin":0,"translation":[100,0,0]}},{{}},{{"translation":[0,5,0]}}],
        "skins":[{{"joints":[1,2],"inverseBindMatrices":{inverse}}}],
        "meshes":[{{"primitives":[{{"attributes":{{
            "POSITION":{points},"JOINTS_0":{joints},"WEIGHTS_0":{shares}}},"mode":6}}]}}]"#
    );
    // the bone moves it, and its own node does not
    let model = read_glb(&file, &skinned).unwrap();
    assert!(is_close(model.triangles[0].points[2], [0.0, 5.0, 0.0]));

    let moves = file.floats(&[[0.0, 0.0, 4.0]; 4]);
    let morphed = format!(
        r#""nodes":[{{"mesh":0}}],"meshes":[{{"weights":[0.5],"primitives":[{{
            "attributes":{{"POSITION":{points}}},"mode":6,"targets":[{{"POSITION":{moves}}}]}}]}}]"#
    );
    let model = read_glb(&file, &morphed).unwrap();
    assert!(
        model
            .triangles
            .iter()
            .flat_map(|t| t.points)
            .all(|p| p[2] == 2.0)
    );
}

#[test]
fn files_are_found_beside_the_model_and_nowhere_else() {
    let mut file = File::default();
    let points = file.mesh(&cuboid([0.0; 3], [1.0; 3]));
    let rest = format!(
        r#""nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{points}}}}}]}}]"#
    );
    let read_with = |uri: &str| {
        let text = file.text(&rest, &format!(r#","uri":"{uri}""#));
        read(&Input::Files(vec![
            ("some data.bin".into(), file.data.clone().into()),
            ("model.gltf".into(), text.into_bytes().into()),
        ]))
    };
    let data = STANDARD.encode(&file.data);
    for uri in [
        "some%20data.bin",
        &format!("data:application/octet-stream;base64,{data}"),
    ] {
        assert_eq!(read_with(uri).unwrap().triangles.len(), 12);
    }
    for uri in [
        "gone.bin",
        "data:,",
        "data:x;base64,*",
        "http://a.example/some%20data.bin",
    ] {
        assert!(matches!(read_with(uri), Err(Failure::Empty(_))), "{uri}");
    }

    // a real folder with a secret beside it
    let folder = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/gltf2terrain-test");
    let inner = folder.join("model");
    std::fs::create_dir_all(&inner).unwrap();
    std::fs::write(folder.join("secret.bin"), &file.data).unwrap();
    std::fs::write(inner.join("data.bin"), &file.data).unwrap();
    let absolute = folder
        .join("secret.bin")
        .to_string_lossy()
        .replace('\\', "/");
    let read_from = |uri: &str| {
        let path = inner.join("model.gltf");
        std::fs::write(&path, file.text(&rest, &format!(r#","uri":"{uri}""#))).unwrap();
        read(&Input::Path(path))
    };
    assert_eq!(read_from("./data.bin").unwrap().triangles.len(), 12);
    let secrets = [
        "../secret.bin",
        "%2e%2e/secret.bin",
        "..\\\\secret.bin",
        "x/../../secret.bin",
        "file:../secret.bin",
        &absolute,
        &format!("file:///{absolute}"),
        "/secret.bin",
        "",
        ".",
    ];
    for uri in secrets {
        assert!(read_from(uri).is_err(), "{uri}");
    }
    std::fs::remove_dir_all(&folder).unwrap();
}

/// Reads and converts whatever it can, and must come back.
fn try_all(name: &str, bytes: Vec<u8>) -> bool {
    let Ok(model) = read_bytes(name, bytes) else {
        return false;
    };
    let options = Options {
        size: Size::Longest(30.0),
        ..Options::default()
    };
    let Ok(model) = Placed::new(model, &options) else {
        return false;
    };
    model
        .chunks(|_, _| {})
        .is_ok_and(|chunks| model.field(&chunks).is_ok())
}

#[test]
fn broken_files_give_an_error() {
    let mut file = File::default();
    let points = file.mesh(&cuboid([0.0; 3], [1.0; 3]));
    let indices = file.indices(&(0..36).collect::<Vec<_>>());
    let rest = format!(
        r#""nodes":[{{"mesh":0,"scale":[1,1,1]}}],"meshes":[{{"primitives":[{{
            "attributes":{{"POSITION":{points}}},"indices":{indices}}}]}}]"#
    );
    let whole = file.glb(&rest);
    assert!(try_all("a.glb", whole.clone()));
    for length in 0..whole.len() {
        assert!(!try_all("a.glb", whole[..length].to_vec()), "{length}");
    }
    // some of these still work, and none may stop the program
    for i in 0..3000 {
        let mut bytes = whole.clone();
        for k in 0..1 + i % 3 {
            let at = (noise(i * 7 + k) * bytes.len() as f32) as usize;
            bytes[at] = (noise(i * 7 + 3 + k) * 256.0) as u8;
        }
        try_all("a.glb", bytes);
    }
    for other in [&b""[..], b"glTF", b"{}", b"[1]", b"\xff\xfe{", b"solid stl"] {
        assert!(matches!(
            read_bytes("a.gltf", other.to_vec()),
            Err(Failure::NotGltf(_))
        ));
    }
    let old = br#"{"asset":{"version":"1.0"}}"#;
    assert!(read_bytes("a.gltf", old.to_vec()).is_err_and(|e| e.to_string().contains("1.0")));
    assert!(matches!(read_bytes("a.txt", whole), Err(Failure::Read(_))));
}

#[test]
fn hostile_numbers_are_refused() {
    let points = |accessor: &str, view: &str, buffer: &str| {
        format!(
            r#"{{"asset":{{"version":"2.0"}},"buffers":[{{{buffer}}}],"bufferViews":[{{"buffer":0{view}}}],
            "accessors":[{{"bufferView":0,"componentType":5126,"type":"VEC3"{accessor}}}],
            "nodes":[{{"mesh":0}}],
            "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}}}}]}}]}}"#
        )
    };
    let data =
        r#""byteLength":36,"uri":"data:;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA""#;
    let view = r#","byteLength":36"#;
    let good = points(r#","count":3"#, view, data);
    assert_eq!(
        read_bytes("a.gltf", good.into_bytes())
            .unwrap()
            .triangles
            .len(),
        1
    );
    let most = u64::MAX;
    let bad = [
        points(r#","count":4"#, view, data),
        points(r#","count":100000000"#, view, data),
        points(&format!(r#","count":{most}"#), view, data),
        points(&format!(r#","count":3,"byteOffset":{most}"#), view, data),
        points(
            r#","count":3"#,
            &format!(r#","byteLength":36,"byteOffset":{most}"#),
            data,
        ),
        points(r#","count":3"#, &format!(r#","byteLength":{most}"#), data),
        points(
            r#","count":3"#,
            &format!(r#","byteLength":36,"byteStride":{most}"#),
            data,
        ),
        // zeros that take no room in the file
        points(r#","count":3"#, view, data).replace(r#""bufferView":0,"#, ""),
        points(r#","count":3000000000"#, view, data).replace(r#""bufferView":0,"#, ""),
        points(r#","count":133000000"#, view, data).replace(r#""bufferView":0,"#, ""),
        points(r#","count":133000000"#, r#","byteLength":36,"byteStride":0"#, data),
    ];
    for text in bad {
        assert!(
            read_bytes("a.gltf", text.clone().into_bytes()).is_err(),
            "{text}"
        );
    }
}

#[test]
fn hostile_nodes_and_corners_are_left_out() {
    let mut file = File::default();
    let mut mesh = cuboid([0.0; 3], [1.0; 3]);
    mesh.push([[f32::NAN; 3], [0.0; 3], [1.0; 3]]);
    mesh.push([[f32::INFINITY; 3], [0.0; 3], [1.0; 3]]);
    mesh.push([[3e38; 3], [0.0; 3], [1.0; 3]]);
    let points = file.mesh(&mesh);
    let indices = file.indices(&[0, 1, 4_000_000_000]);
    let meshes = format!(
        r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":{points}}}}},
            {{"attributes":{{"POSITION":{points}}},"indices":{indices}}},
            {{"attributes":{{"POSITION":999}}}}]}}]"#
    );
    let nodes = r#""nodes":[{"mesh":0},{"mesh":0,"children":[2]},{"mesh":0,"children":[1]},
        {"children":[3,77]},{"mesh":55},{"mesh":0,"skin":9}],"scene":0,
        "scenes":[{"nodes":[0,1,2,3,4,99]}]"#;
    let model = read_glb(&file, &format!("{meshes},{nodes}")).unwrap();
    assert_eq!(model.triangles.len(), 12);
    let count = |part: &str| {
        let found = model.skipped.iter().find(|(what, _)| what.contains(part));
        found.map_or(0, |(_, count)| *count)
    };
    assert_eq!(count("corner"), 4, "{:?}", model.skipped);
    assert_eq!(count("loop"), 2);
    assert_eq!(count("mesh: missing"), 1);

    // a chain that is far too long to follow with calls
    let length = 50_000;
    let chain: Vec<_> = (1..length)
        .map(|i| format!(r#"{{"mesh":0,"children":[{i}]}}"#))
        .collect();
    let deep = format!(r#"{meshes},"nodes":[{},{{}}]"#, chain.join(","));
    let one = File {
        data: vec![0; 36],
        ..File::default()
    };
    assert!(read_glb(&one, &deep).is_err());
    let far = format!(r#"{meshes},"nodes":[{{"mesh":0,"translation":[1e6,1e6,0]}}]"#);
    assert!(Placed::new(read_glb(&file, &far).unwrap(), &as_it_is()).is_err());
}

#[test]
fn what_is_not_supported_is_named() {
    let mut file = File::default();
    let points = file.mesh(&cuboid([0.0; 3], [1.0; 3]));
    file.accessors
        .push(r#"{"count":36,"componentType":5126,"type":"VEC3"}"#.into());
    let view = file.view(&[0; 64]);
    file.views[view] = file.views[view].replace(
        '}',
        r#","extensions":{"EXT_meshopt_compression":{"buffer":0,"byteLength":9,"count":1}}}"#,
    );
    file.accessors.push(format!(
        r#"{{"bufferView":{view},"count":3,"componentType":5126,"type":"VEC3"}}"#
    ));
    let part =
        |points: usize, more: &str| format!(r#"{{"attributes":{{"POSITION":{points}}}{more}}}"#);
    let draco = r#","extensions":{"KHR_draco_mesh_compression":{"bufferView":0,"attributes":{}}}"#;
    let list = [
        part(points, ""),
        part(points, r#","mode":0"#),
        part(points, r#","mode":1"#),
        part(points + 1, draco),
        part(points + 2, ""),
    ];
    let rest = format!(
        r#""extensionsRequired":["ABC_thing"],"nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{}]}}]"#,
        list.join(",")
    );
    let model = read_glb(&file, &rest).unwrap();
    assert_eq!(model.triangles.len(), 12);
    for part in ["points", "lines", "Draco", "meshopt", "ABC_thing"] {
        assert!(
            model.skipped.keys().any(|k| k.contains(part)),
            "{part}: {:?}",
            model.skipped
        );
    }
}

#[test]
fn every_model_can_have_the_largest_size() {
    for i in 0..30 {
        let mesh = cuboid([0.0; 3], [0.1 + 9.0 * noise(i), 0.1, 0.1]);
        let size = Size::Longest(6400.0);
        placed(&mesh, "", &Options { size, ..Options::default() });
    }
}

#[test]
fn a_model_that_is_too_large_is_refused() {
    let mesh = cuboid([0.0; 3], [1.0; 3]);
    let mut file = File::default();
    let points = file.mesh(&mesh);
    let rest = format!(
        r#""nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{points}}}}}]}}]"#
    );
    let place = |size| {
        let model = read_glb(&file, &rest).unwrap();
        Placed::new(
            model,
            &Options {
                size,
                ..Options::default()
            },
        )
    };
    for size in [
        Size::Scale(1e6),
        Size::Longest(1e9),
        Size::Scale(f32::INFINITY),
        Size::Scale(f32::NAN),
    ] {
        assert!(matches!(place(size), Err(Failure::TooBig(_))), "{size:?}");
    }
    assert!(matches!(
        place(Size::Longest(6400.0)).unwrap().plan(),
        Err(Failure::TooBig(_))
    ));
}

#[test]
fn steps_make_the_same_world_as_all_at_once() {
    let mesh = ball([0.0; 3], 10.0, 16);
    let options = Options::default();
    let chunks = placed(&mesh, "", &options).chunks(|_, _| {}).unwrap();
    let mut work = Conversion::new(placed(&mesh, "", &options)).unwrap();
    let mut steps = 1;
    while work.step(3).unwrap() {
        steps += 1;
    }
    assert!(steps > 10 && work.progress().0 == work.progress().1);
    let bytes = |files: ChunkFiles| {
        files
            .into_iter()
            .map(|(at, bytes)| (format!("{at:?}"), bytes))
            .collect::<HashMap<_, _>>()
    };
    let again = Conversion::new(placed(&mesh, "", &options)).unwrap();
    let mut again = again;
    while again.step(100).unwrap() {}
    assert!(bytes(chunks) == bytes(again.plan.files()));
    let done = work.finish().unwrap();
    assert_eq!(done.picture.dimensions(), (1280, 720));
}

#[test]
fn the_spawn_point_looks_at_the_front() {
    let mesh = cuboid([0.0; 3], [1.0, 2.0, 1.0]);
    let on_ground = placed(&mesh, "", &Options::default());
    assert_eq!(on_ground.bricks.len(), 1);
    let at = on_ground.bricks[0].position;
    assert!((at.x as f32) < on_ground.min[0] - 100.0 && at.y == 0 && at.z == 2);
    // with no ground there is a floor below it
    let floating = placed(
        &mesh,
        "",
        &Options {
            ground: None,
            ..Options::default()
        },
    );
    assert_eq!(floating.bricks.len(), 2);
    let none = placed(
        &mesh,
        "",
        &Options {
            spawn: false,
            ..Options::default()
        },
    );
    assert!(none.bricks.is_empty() && dot(none.min, none.min) > 0.0);
}
