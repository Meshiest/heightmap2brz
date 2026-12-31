//! Reads a glTF 2.0 file (`.glb`, or `.gltf` with its files) into triangles.
//! The file can be broken or hostile: every number that it gives is checked,
//! and what can't be used is left out and named.

use std::{
    collections::{BTreeMap, HashMap},
    io::Cursor,
    path::{Path, PathBuf},
    sync::Arc,
};

use base64::{Engine, engine::general_purpose::STANDARD};
use gltf_json::{
    self as json, Index, Root,
    accessor::{ComponentType, Type},
    material::AlphaMode,
    mesh::{Mode, Primitive, Semantic},
    texture::WrappingMode,
    validation::Checked,
};

use super::{
    Failure,
    shape::{Material, Triangle, Wrap},
};
use crate::{blmap::textures::Texture, util::srgb_to_linear_f32_table};

/// The largest file, and the most bytes of all of a model's buffers.
const MAX_BYTES: u64 = 1 << 30;
/// The most triangles of a model.
const MAX_TRIANGLES: usize = 5_000_000;
/// The most numbers to read for all of a model's meshes.
const MAX_NUMBERS: u64 = 400_000_000;
/// The most that one accessor without any data of its own can have.
const MAX_ZEROS: usize = 16_000_000;
/// The longest side of an image that is decoded, and the most pixels of all.
const MAX_SIDE: u32 = 16_384;
const MAX_PIXELS: u64 = 1 << 30;
/// Larger images are made smaller by a whole number. A model is seldom more
/// than a few hundred voxels long, so nothing is lost.
const KEPT_SIDE: usize = 1024;
/// How opaque a see-through part has to be to be there.
const OPAQUE: f32 = 0.4;
/// Glass that is less opaque than this can't be seen.
const CLEAR: f32 = 0.02;

/// Where a model is.
#[derive(Debug, Clone)]
pub enum Input {
    /// A `.glb` or `.gltf`. Files that it names are read from its folder.
    Path(PathBuf),
    /// The names and bytes of the picked files, one of them the model.
    Files(Vec<(String, Arc<[u8]>)>),
}

fn is_model(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    name.ends_with(".glb") || name.ends_with(".gltf")
}

impl Input {
    /// The model's file name without its ending.
    pub fn name(&self) -> String {
        let name = match self {
            Self::Path(path) => path.file_name().map(|n| n.to_string_lossy().into_owned()),
            Self::Files(files) => files.iter().map(|f| &f.0).find(|n| is_model(n)).cloned(),
        };
        let name = name.unwrap_or_default();
        name.rsplit_once('.')
            .map_or(name.as_str(), |(stem, _)| stem)
            .to_owned()
    }

    fn model(&self) -> Result<Arc<[u8]>, Failure> {
        match self {
            Self::Path(path) => {
                let bytes = read_file(path)
                    .map_err(|e| Failure::Read(format!("{}: {e}", path.display())))?;
                Ok(bytes.into())
            }
            Self::Files(files) => files
                .iter()
                .find(|(name, _)| is_model(name))
                .map(|(_, bytes)| Arc::clone(bytes))
                .ok_or_else(|| Failure::Read("no .glb or .gltf was selected".into())),
        }
    }

    /// A file that the model names. It can only be one below its own folder.
    fn beside(&self, uri: &str) -> Result<Arc<[u8]>, String> {
        let relative = safe_path(uri).ok_or_else(|| format!("{uri}: not in the model's folder"))?;
        match self {
            Self::Path(path) => {
                let folder = match path.parent() {
                    Some(p) if p != Path::new("") => p,
                    _ => Path::new("."),
                };
                // a link could still lead out of the folder
                let missing = |e: std::io::Error| format!("{uri}: {e}");
                let folder = folder.canonicalize().map_err(missing)?;
                let file = folder.join(&relative).canonicalize().map_err(missing)?;
                if !file.starts_with(&folder) {
                    return Err(format!("{uri}: not in the model's folder"));
                }
                Ok(read_file(&file).map_err(|e| format!("{uri}: {e}"))?.into())
            }
            Self::Files(files) => {
                // a browser gives only the names, without the folders
                let name = relative
                    .file_name()
                    .map(|n| n.to_string_lossy())
                    .unwrap_or_default();
                files
                    .iter()
                    .find(|(n, _)| *n == name)
                    .map(|(_, bytes)| Arc::clone(bytes))
                    .ok_or_else(|| format!("{name}: select it together with the model"))
            }
        }
    }
}

fn read_file(path: &Path) -> Result<Vec<u8>, String> {
    let about = std::fs::metadata(path).map_err(|e| e.to_string())?;
    if !about.is_file() {
        return Err("not a file".into());
    }
    if about.len() > MAX_BYTES {
        return Err("larger than 1 GB".into());
    }
    std::fs::read(path).map_err(|e| e.to_string())
}

/// The path of a relative URI, or `None` for one that could lead out of the
/// folder that it starts from.
fn safe_path(uri: &str) -> Option<PathBuf> {
    let mut bytes = vec![];
    let mut rest = uri.bytes();
    while let Some(b) = rest.next() {
        bytes.push(match b {
            b'%' => {
                let digit = |b: Option<u8>| char::from(b?).to_digit(16);
                (digit(rest.next())? * 16 + digit(rest.next())?) as u8
            }
            b => b,
        });
    }
    let text = String::from_utf8(bytes).ok()?;
    let mut out = PathBuf::new();
    for part in text.split(['/', '\\']) {
        // a colon is a drive, a scheme such as http:, or a hidden stream
        if part.is_empty() || part == ".." || part.contains(|c: char| c == ':' || c.is_control()) {
            return None;
        }
        if part != "." {
            out.push(part);
        }
    }
    (!out.as_os_str().is_empty()).then_some(out)
}

/// The triangles of a model at rest, in its own axes and units.
#[derive(Default)]
pub struct Model {
    pub name: String,
    pub triangles: Vec<Triangle>,
    pub materials: Vec<Material>,
    /// What was left out, each with how often.
    pub skipped: BTreeMap<String, usize>,
}

pub fn read(input: &Input) -> Result<Model, Failure> {
    let bytes = input.model()?;
    let (text, binary) = split(&bytes).map_err(Failure::NotGltf)?;
    let root = Root::from_slice(text).map_err(|e| Failure::NotGltf(e.to_string()))?;
    if !root.asset.version.starts_with("2.") {
        return Err(Failure::NotGltf(format!(
            "it is version {}, not 2.0",
            root.asset.version
        )));
    }
    let mut reader = Reader {
        input,
        root: &root,
        binary,
        buffers: HashMap::new(),
        images: HashMap::new(),
        materials: HashMap::new(),
        numbers: 0,
        bytes: 0,
        pixels: 0,
        out: Model {
            name: input.name(),
            ..Default::default()
        },
    };
    reader.scene()?;
    let model = reader.out;
    if model.triangles.is_empty() {
        let why: Vec<_> = model.skipped.into_keys().collect();
        return Err(Failure::Empty(why.join("; ")));
    }
    Ok(model)
}

/// The JSON and the binary part of a file.
fn split(bytes: &[u8]) -> Result<(&[u8], Option<&[u8]>), String> {
    let Some(rest) = bytes.strip_prefix(b"glTF") else {
        // some editors put a byte order mark before the text
        return Ok((bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes), None));
    };
    let number = |at: usize| -> Option<u32> {
        Some(u32::from_le_bytes(rest.get(at..at + 4)?.try_into().ok()?))
    };
    match number(0) {
        Some(2) => {}
        Some(other) => return Err(format!("it is version {other} of .glb, not 2")),
        None => return Err("the file ends in its header".into()),
    }
    let (mut text, mut binary) = (None, None);
    let mut at = 8;
    while let (Some(length), Some(kind)) = (number(at), rest.get(at + 4..at + 8)) {
        let from = at + 8;
        let to = from
            .checked_add(length as usize)
            .filter(|&to| to <= rest.len());
        let to = to.ok_or("the file ends in the middle of a part")?;
        match kind {
            b"JSON" if text.is_none() => text = Some(&rest[from..to]),
            b"BIN\0" if binary.is_none() => binary = Some(&rest[from..to]),
            _ => {}
        }
        at = to;
    }
    Ok((text.ok_or("the file has no JSON part")?, binary))
}

/// Rows of a matrix without the last one, which is always 0 0 0 1.
type Matrix = [[f64; 4]; 3];

const STILL: Matrix = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
];

/// `a` after `b`.
fn after(a: &Matrix, b: &Matrix) -> Matrix {
    [0, 1, 2].map(|r| {
        [0, 1, 2, 3].map(|c| {
            (0..3).map(|k| a[r][k] * b[k][c]).sum::<f64>() + if c == 3 { a[r][3] } else { 0.0 }
        })
    })
}

fn apply(m: &Matrix, p: [f64; 3]) -> [f64; 3] {
    m.map(|r| r[0] * p[0] + r[1] * p[1] + r[2] * p[2] + r[3])
}

/// Negative for a transform that mirrors.
fn determinant(m: &Matrix) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// A matrix from its columns, as the file has it.
fn from_columns(m: &[f32]) -> Matrix {
    [0, 1, 2].map(|r| [0, 1, 2, 3].map(|c| f64::from(m[c * 4 + r])))
}

fn local(node: &json::Node) -> Matrix {
    if let Some(m) = &node.matrix {
        return from_columns(m);
    }
    let [x, y, z] = node.translation.unwrap_or_default().map(f64::from);
    let [sx, sy, sz] = node.scale.unwrap_or([1.0; 3]).map(f64::from);
    let [i, j, k, w] = node.rotation.unwrap_or_default().0.map(f64::from);
    let size = i * i + j * j + k * k + w * w;
    // twice each product, over the size, for a rotation that is not length 1
    let s = if size > 0.0 { 2.0 / size } else { 0.0 };
    [
        [
            (1.0 - s * (j * j + k * k)) * sx,
            s * (i * j - k * w) * sy,
            s * (i * k + j * w) * sz,
            x,
        ],
        [
            s * (i * j + k * w) * sx,
            (1.0 - s * (i * i + k * k)) * sy,
            s * (j * k - i * w) * sz,
            y,
        ],
        [
            s * (i * k - j * w) * sx,
            s * (j * k + i * w) * sy,
            (1.0 - s * (i * i + j * j)) * sz,
            z,
        ],
    ]
}

/// The numbers of an accessor, `width` of them for each element.
struct Numbers<T> {
    width: usize,
    all: Vec<T>,
}

impl<T: Copy> Numbers<T> {
    fn len(&self) -> usize {
        self.all.len() / self.width
    }

    fn get<const N: usize>(&self, at: usize) -> Option<[T; N]> {
        let from = at.checked_mul(self.width)?;
        self.all
            .get(from..from.checked_add(self.width)?)?
            .get(..N)?
            .try_into()
            .ok()
    }
}

/// Why a part can't be used: `Fatal` ends the reading.
enum Problem {
    Skip(String),
    Fatal(Failure),
}

impl From<String> for Problem {
    fn from(why: String) -> Self {
        Self::Skip(why)
    }
}

impl From<&str> for Problem {
    fn from(why: &str) -> Self {
        Self::Skip(why.into())
    }
}

type Part<T> = Result<T, Problem>;

struct Reader<'a> {
    input: &'a Input,
    root: &'a Root,
    binary: Option<&'a [u8]>,
    buffers: HashMap<usize, Result<Arc<[u8]>, String>>,
    images: HashMap<usize, Option<Arc<Texture>>>,
    /// The places in the model of the file's materials, and of the one that
    /// parts without a material have.
    materials: HashMap<Option<usize>, u32>,
    numbers: u64,
    bytes: u64,
    pixels: u64,
    out: Model,
}

/// The extensions that change nothing here, or that are read.
const KNOWN: [&str; 21] = [
    "KHR_texture_transform",
    "KHR_mesh_quantization",
    "KHR_materials_pbrSpecularGlossiness",
    "KHR_materials_unlit",
    "KHR_materials_transmission",
    "KHR_materials_volume",
    "KHR_materials_ior",
    "KHR_materials_emissive_strength",
    "KHR_materials_specular",
    "KHR_materials_clearcoat",
    "KHR_materials_sheen",
    "KHR_materials_iridescence",
    "KHR_materials_anisotropy",
    "KHR_materials_variants",
    "KHR_materials_dispersion",
    "KHR_lights_punctual",
    "KHR_animation_pointer",
    "KHR_xmp_json_ld",
    "EXT_texture_webp",
    // named where they are used
    "KHR_draco_mesh_compression",
    "KHR_texture_basisu",
];

const MESHOPT: [&str; 2] = ["EXT_meshopt_compression", "KHR_meshopt_compression"];

impl Reader<'_> {
    fn skip(&mut self, what: impl Into<String>) {
        *self.out.skipped.entry(what.into()).or_default() += 1;
    }

    fn scene(&mut self) -> Result<(), Failure> {
        let root = self.root;
        for name in &root.extensions_required {
            if !KNOWN.contains(&name.as_str()) && !MESHOPT.contains(&name.as_str()) {
                self.skip(format!(
                    "extension {name}: not supported, so parts can be missing"
                ));
            }
        }
        let places = self.places();
        let scene = root.scene.map_or(root.scenes.first(), |i| root.get(i));
        let mut open: Vec<usize> = match scene {
            Some(scene) => scene.nodes.iter().map(Index::value).collect(),
            // every node, as the ones below others are seen only once
            None => (0..root.nodes.len()).collect(),
        };
        let mut seen = vec![false; root.nodes.len()];
        open.reverse();
        while let Some(at) = open.pop() {
            let Some(node) = root.nodes.get(at) else {
                self.skip("node: missing");
                continue;
            };
            if std::mem::replace(&mut seen[at], true) {
                continue;
            }
            open.extend(node.children.iter().flatten().rev().map(Index::value));
            let Some(mesh) = node.mesh else {
                continue;
            };
            let Some(place) = &places[at] else {
                self.skip("node: in a loop of nodes");
                continue;
            };
            let Some(mesh) = root.get(mesh) else {
                self.skip("mesh: missing");
                continue;
            };
            let others = node.extensions.as_ref().map(|e| &e.others);
            if others.is_some_and(|o| o.contains_key("EXT_mesh_gpu_instancing")) {
                self.skip("instances (EXT_mesh_gpu_instancing): only one of them is made");
            }
            let bones = match node.skin.map(|skin| self.bones(skin, &places)).transpose() {
                Ok(bones) => bones,
                Err(Problem::Fatal(e)) => return Err(e),
                Err(Problem::Skip(why)) => {
                    self.skip(format!("skin: {why}"));
                    None
                }
            };
            let weights = node.weights.as_ref().or(mesh.weights.as_ref());
            let weights = weights.map_or(&[][..], |w| &w[..]);
            for primitive in &mesh.primitives {
                match self.primitive(primitive, place, bones.as_deref(), weights, at as u32) {
                    Ok(()) => {}
                    Err(Problem::Fatal(e)) => return Err(e),
                    Err(Problem::Skip(why)) => self.skip(why),
                }
            }
        }
        Ok(())
    }

    /// Where each node is, or `None` for one in a loop.
    fn places(&self) -> Vec<Option<Matrix>> {
        let nodes = &self.root.nodes;
        let mut is_child = vec![false; nodes.len()];
        for child in nodes.iter().flat_map(|n| n.children.iter().flatten()) {
            if let Some(slot) = is_child.get_mut(child.value()) {
                *slot = true;
            }
        }
        let mut out = vec![None; nodes.len()];
        let mut open: Vec<(usize, Matrix)> = (0..nodes.len())
            .filter(|&i| !is_child[i])
            .map(|i| (i, STILL))
            .collect();
        while let Some((at, above)) = open.pop() {
            let Some(slot @ None) = out.get_mut(at) else {
                continue;
            };
            let place = after(&above, &local(&nodes[at]));
            *slot = Some(place);
            open.extend(
                nodes[at]
                    .children
                    .iter()
                    .flatten()
                    .map(|c| (c.value(), place)),
            );
        }
        out
    }

    /// What each bone of a skin does to a corner of the mesh.
    fn bones(&mut self, skin: Index<json::Skin>, places: &[Option<Matrix>]) -> Part<Vec<Matrix>> {
        let skin = self.root.get(skin).ok_or("missing")?;
        let inverse = skin
            .inverse_bind_matrices
            .map(|i| self.numbers(i, |v| v))
            .transpose()?;
        let bone = |(i, joint): (usize, &Index<json::Node>)| {
            let place = places
                .get(joint.value())
                .copied()
                .flatten()
                .ok_or("a joint is missing")?;
            let Some(inverse) = &inverse else {
                return Ok(place);
            };
            let inverse: [f32; 16] = inverse.get(i).ok_or("a joint has no matrix")?;
            Ok(after(&place, &from_columns(&inverse)))
        };
        skin.joints.iter().enumerate().map(bone).collect()
    }

    fn primitive(
        &mut self,
        primitive: &Primitive,
        place: &Matrix,
        bones: Option<&[Matrix]>,
        weights: &[f32],
        object: u32,
    ) -> Part<()> {
        let mode = match primitive.mode {
            Checked::Valid(Mode::Points) => return Err("points: they have no surface".into()),
            Checked::Valid(Mode::Lines | Mode::LineLoop | Mode::LineStrip) => {
                return Err("lines: they have no surface".into());
            }
            Checked::Valid(mode) => mode,
            Checked::Invalid => return Err("mesh: of an unknown kind".into()),
        };
        let root = self.root;
        let attribute = |of: Semantic| primitive.attributes.get(&Checked::Valid(of)).copied();
        let place_of = attribute(Semantic::Positions).ok_or("mesh: it has no positions")?;
        let others = primitive.extensions.as_ref().map(|e| &e.others);
        let packed = others.is_some_and(|o| o.contains_key("KHR_draco_mesh_compression"));
        // some files have the mesh in both ways
        if packed && root.get(place_of).is_none_or(|a| a.buffer_view.is_none()) {
            return Err("mesh: Draco compression is not supported".into());
        }
        let mut points = self.numbers(place_of, f64::from)?;
        if points.width != 3 {
            return Err("mesh: its positions are not in 3 dimensions".into());
        }
        let targets = primitive.targets.iter().flatten().zip(weights);
        for (target, &weight) in targets.filter(|t| *t.1 != 0.0) {
            let Some(moves) = target.positions else {
                continue;
            };
            let moves = self.numbers(moves, f64::from)?;
            if moves.all.len() != points.all.len() {
                return Err("mesh: a morph target has another number of corners".into());
            }
            for (p, m) in points.all.iter_mut().zip(&moves.all) {
                *p += m * f64::from(weight);
            }
        }

        let material = self.material(primitive.material)?;
        let (number, set, transform) = material;
        let uv = attribute(Semantic::TexCoords(set))
            .map(|i| self.numbers(i, |v| v))
            .transpose()?;
        let tint = attribute(Semantic::Colors(0))
            .map(|i| self.numbers(i, |v| v))
            .transpose()?;
        let mut skins = vec![];
        for set in 0.. {
            let (joints, shares) = (Semantic::Joints(set), Semantic::Weights(set));
            let (Some(_), Some(joints), Some(shares)) =
                (bones, attribute(joints), attribute(shares))
            else {
                break;
            };
            skins.push((self.numbers(joints, |v| v)?, self.numbers(shares, |v| v)?));
        }

        // a mirrored part would face in
        let mut mirrored = determinant(place) < 0.0;
        let mut corners = Vec::with_capacity(points.len());
        for i in 0..points.len() {
            let p: [f64; 3] = points.get(i).unwrap_or([f64::NAN; 3]);
            let moved = match bones.filter(|_| !skins.is_empty()) {
                Some(bones) => bend(bones, &skins, i),
                None => Some(*place),
            };
            if let (0, Some(m), Some(_)) = (i, &moved, bones) {
                mirrored = determinant(m) < 0.0;
            }
            corners.push(moved.map_or([f32::NAN; 3], |m| apply(&m, p).map(|v| v as f32)));
        }

        let list = primitive.indices.map(|i| self.indices(i)).transpose()?;
        let count = list.as_ref().map_or(corners.len(), Vec::len);
        let at = |i: usize| list.as_ref().map_or(i as u32, |l| l[i]);
        let triangles = match mode {
            Mode::Triangles => count / 3,
            _ => count.saturating_sub(2),
        };
        if self.out.triangles.len() + triangles > MAX_TRIANGLES {
            return Err(Problem::Fatal(Failure::TooBig(format!(
                "it has more than {MAX_TRIANGLES} triangles"
            ))));
        }
        let mut broken = 0;
        for i in 0..triangles {
            let mut t = match mode {
                Mode::TriangleStrip if i % 2 == 1 => [i + 1, i, i + 2],
                Mode::TriangleStrip => [i, i + 1, i + 2],
                Mode::TriangleFan => [i + 1, i + 2, 0],
                _ => [i * 3, i * 3 + 1, i * 3 + 2],
            }
            .map(|i| at(i) as usize);
            if mirrored {
                t.swap(1, 2);
            }
            let mut ends = [[0.0; 3]; 3];
            let mut is_right = true;
            for (end, &i) in ends.iter_mut().zip(&t) {
                match corners.get(i) {
                    // past this, the square of a length is no number
                    Some(p) if p.iter().all(|v| v.abs() < 1e15) => *end = *p,
                    _ => is_right = false,
                }
            }
            if !is_right {
                broken += 1;
                continue;
            }
            if ends[0] == ends[1] || ends[1] == ends[2] || ends[0] == ends[2] {
                continue;
            }
            let finite = |v: f32, or: f32| if v.is_finite() { v } else { or };
            self.out.triangles.push(Triangle {
                points: ends,
                uv: t.map(|i| {
                    let uv = uv.as_ref().and_then(|n| n.get::<2>(i)).unwrap_or_default();
                    let [u, v] = uv.map(f64::from);
                    transform.map(|r| finite((r[0] * u + r[1] * v + r[2]) as f32, 0.0))
                }),
                tint: t.map(|i| {
                    let Some(tint) = &tint else {
                        return [1.0; 4];
                    };
                    let [r, g, b] = tint.get(i).unwrap_or([1.0; 3]);
                    let a = tint.get::<4>(i).map_or(1.0, |c| c[3]);
                    [r, g, b, a].map(|v| finite(v, 1.0).clamp(0.0, 1.0))
                }),
                material: number,
                object,
            });
        }
        if broken > 0 {
            *self
                .out
                .skipped
                .entry("triangle: a corner is missing or not a number".into())
                .or_default() += broken;
        }
        Ok(())
    }

    /// The numbers of an accessor. Whole ones that stand for a part of 1 are
    /// turned into that.
    fn numbers<T: Copy + Default>(
        &mut self,
        index: Index<json::Accessor>,
        make: fn(f32) -> T,
    ) -> Part<Numbers<T>> {
        self.elements(index, |bytes, kind, normal| {
            let v = number(bytes, kind) as f32;
            make(match kind {
                ComponentType::I8 if normal => (v / 127.0).max(-1.0),
                ComponentType::U8 if normal => v / 255.0,
                ComponentType::I16 if normal => (v / 32767.0).max(-1.0),
                ComponentType::U16 if normal => v / 65535.0,
                _ => v,
            })
        })
    }

    fn indices(&mut self, index: Index<json::Accessor>) -> Part<Vec<u32>> {
        let list = self.elements(index, |bytes, kind, _| number(bytes, kind) as u32)?;
        if list.width == 1 {
            Ok(list.all)
        } else {
            Err("mesh: its indices are not numbers".into())
        }
    }

    fn elements<T: Copy + Default>(
        &mut self,
        index: Index<json::Accessor>,
        make: impl Fn(&[u8], ComponentType, bool) -> T,
    ) -> Part<Numbers<T>> {
        let root = self.root;
        let accessor = root.get(index).ok_or("mesh: some of its data is missing")?;
        let (Checked::Valid(kind), Checked::Valid(shape)) =
            (accessor.component_type, accessor.type_)
        else {
            return Err("mesh: its data is of an unknown kind".into());
        };
        let kind = kind.0;
        let width = match shape {
            Type::Scalar => 1,
            Type::Vec2 => 2,
            Type::Vec3 => 3,
            Type::Vec4 => 4,
            Type::Mat4 => 16,
            _ => return Err("mesh: its data is of an unknown kind".into()),
        };
        let count = accessor.count.0;
        self.numbers = self.numbers.saturating_add(count.saturating_mul(width));
        if self.numbers > MAX_NUMBERS {
            return Err(Problem::Fatal(Failure::TooBig(
                "its meshes have too much data".into(),
            )));
        }
        let (count, width) = (count as usize, width as usize);
        let size = kind.size();
        let read = |bytes: &[u8]| make(bytes, kind, accessor.normalized);
        let mut all = vec![];
        if let Some(view) = accessor.buffer_view {
            let offset = accessor.byte_offset.map_or(0, |o| o.0);
            let bytes = self.view(view, offset)?;
            let stride = root
                .get(view)
                .and_then(|v| v.byte_stride)
                .map_or(size * width, |s| s.0);
            if stride < size * width {
                return Err("mesh: its data overlaps".into());
            }
            // before anything is allocated for what the file says it has
            let last = count.checked_sub(1).map(|last| last.checked_mul(stride));
            let fits = |last: Option<usize>| {
                last.and_then(|v| v.checked_add(size * width)).is_some_and(|v| v <= bytes.len())
            };
            if last.is_some_and(|last| !fits(last)) {
                return Err("mesh: its data ends too early".into());
            }
            all.resize(count * width, T::default());
            for (i, out) in all.chunks_exact_mut(width).enumerate() {
                let from = i.checked_mul(stride);
                let element =
                    from.and_then(|from| bytes.get(from..from.checked_add(size * width)?));
                let element = element.ok_or("mesh: its data ends too early")?;
                for (out, bytes) in out.iter_mut().zip(element.chunks_exact(size)) {
                    *out = read(bytes);
                }
            }
        }
        if accessor.buffer_view.is_none() {
            if count * width > MAX_ZEROS {
                return Err("mesh: its data is missing".into());
            }
            all.resize(count * width, T::default());
        }
        if let Some(sparse) = &accessor.sparse {
            let Checked::Valid(at_kind) = sparse.indices.component_type else {
                return Err("mesh: its data is of an unknown kind".into());
            };
            let at_size = at_kind.0.size();
            let places = self.view(sparse.indices.buffer_view, sparse.indices.byte_offset.0)?;
            let values = self.view(sparse.values.buffer_view, sparse.values.byte_offset.0)?;
            let count = usize::try_from(sparse.count.0)
                .unwrap_or(usize::MAX)
                .min(count);
            let each = places
                .chunks_exact(at_size)
                .zip(values.chunks_exact(size * width));
            for (place, value) in each.take(count) {
                let from = (number(place, at_kind.0) as usize).checked_mul(width);
                let out = from.and_then(|from| all.get_mut(from..from.checked_add(width)?));
                for (out, bytes) in out.into_iter().flatten().zip(value.chunks_exact(size)) {
                    *out = read(bytes);
                }
            }
        }
        Ok(Numbers { width, all })
    }

    /// The bytes of a buffer view from `offset` on.
    fn view(&mut self, index: Index<json::buffer::View>, offset: u64) -> Part<Bytes> {
        let view = self
            .root
            .get(index)
            .ok_or("mesh: some of its data is missing")?;
        let others = view.extensions.as_ref().map(|e| &e.others);
        if others.is_some_and(|o| MESHOPT.iter().any(|name| o.contains_key(*name))) {
            return Err("mesh: meshopt compression is not supported".into());
        }
        let all = self.buffer(view.buffer.value())?;
        let from = view.byte_offset.map_or(0, |o| o.0);
        let range = || {
            let to = usize::try_from(from.checked_add(view.byte_length.0)?).ok()?;
            let from = usize::try_from(from.checked_add(offset)?).ok()?;
            (from <= to && to <= all.len()).then_some(from..to)
        };
        let range = range().ok_or("mesh: its data ends too early")?;
        Ok(Bytes { all, range })
    }

    fn buffer(&mut self, index: usize) -> Part<Arc<[u8]>> {
        if !self.buffers.contains_key(&index) {
            let found = self.load_buffer(index).map_err(|e| format!("buffer {e}"));
            if let Ok(bytes) = &found {
                self.bytes += bytes.len() as u64;
                if self.bytes > MAX_BYTES {
                    return Err(Problem::Fatal(Failure::TooBig(
                        "its buffers are over 1 GB".into(),
                    )));
                }
            }
            self.buffers.insert(index, found);
        }
        Ok(self.buffers[&index].clone()?)
    }

    fn load_buffer(&self, index: usize) -> Result<Arc<[u8]>, String> {
        let buffer = self.root.buffers.get(index).ok_or("missing")?;
        match &buffer.uri {
            Some(uri) => self.uri(uri),
            None if index == 0 => Ok(self.binary.ok_or("0: the file has no binary part")?.into()),
            None => Err(format!("{index}: it has no data")),
        }
    }

    fn uri(&self, uri: &str) -> Result<Arc<[u8]>, String> {
        let Some(data) = uri.strip_prefix("data:") else {
            return self.input.beside(uri);
        };
        let (kind, data) = data.split_once(',').ok_or("in the file: broken")?;
        if !kind.ends_with(";base64") {
            return Err("in the file: not base64".into());
        }
        Ok(STANDARD
            .decode(data.trim())
            .map_err(|e| format!("in the file: {e}"))?
            .into())
    }

    /// The place of a material in the model, the UV set that it uses, and
    /// what it does to that.
    #[allow(clippy::type_complexity)]
    fn material(
        &mut self,
        index: Option<Index<json::Material>>,
    ) -> Part<(u32, u32, [[f64; 3]; 2])> {
        const PLAIN: [[f64; 3]; 2] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let root = self.root;
        let material = index.and_then(|i| root.get(i));
        let look = material.map(Look::of);
        let (mut set, mut transform) = (0, PLAIN);
        if let Some(info) = look.as_ref().and_then(|l| l.texture) {
            set = info.tex_coord;
            let moved = info
                .extensions
                .as_ref()
                .and_then(|e| e.texture_transform.as_ref());
            if let Some(t) = moved {
                set = t.tex_coord.unwrap_or(set);
                let [x, y] = t.offset.0.map(f64::from);
                let [w, h] = t.scale.0.map(f64::from);
                let (s, c) = f64::from(t.rotation.0).sin_cos();
                transform = [[c * w, s * h, x], [-s * w, c * h, y]];
            }
        }
        let key = material.and(index).map(|i| i.value());
        if let Some(&at) = self.materials.get(&key) {
            return Ok((at, set, transform));
        }
        let mut made = Material::default();
        if let (Some(material), Some(look)) = (material, look) {
            let sane = |v: f32| if v.is_finite() { v.clamp(0.0, 1.0) } else { 1.0 };
            made.color = look.color.map(sane);
            made.below = look.below.map(|below| below.map(sane));
            made.double_sided = material.double_sided;
            if let Some(info) = look.texture {
                (made.texture, made.wrap) = self.texture(info.index);
            }
            let opacity = |m: &Material| {
                m.color[3]
                    * m.cover()
                        .map_or(1.0, |t| t.opacity([0.0; 2], f32::MAX))
            };
            made.cut = match material.alpha_mode {
                Checked::Valid(AlphaMode::Mask) => {
                    let cutoff = material.alpha_cutoff.unwrap_or_default().0;
                    let even = made.cover().is_none();
                    Some(if even { cutoff } else { cutoff.min(OPAQUE) })
                }
                Checked::Valid(AlphaMode::Blend) => {
                    let glass = made.cover().is_none_or(|t| t.is_glass());
                    // painted voxels can't be see-through, so glass is not
                    Some(if glass { CLEAR } else { OPAQUE * made.color[3] })
                }
                _ => None,
            };
            if made
                .cut
                .is_some_and(|cut| cut > 0.0 && opacity(&made) == 0.0)
            {
                self.skip("material: it can't be seen");
            }
        }
        let at = self.out.materials.len() as u32;
        self.out.materials.push(made);
        self.materials.insert(key, at);
        Ok((at, set, transform))
    }

    fn texture(&mut self, index: Index<json::Texture>) -> (Option<Arc<Texture>>, [Wrap; 2]) {
        let root = self.root;
        let Some(texture) = root.get(index) else {
            self.skip("texture: missing");
            return Default::default();
        };
        let wrap = texture
            .sampler
            .and_then(|s| root.get(s))
            .map_or(Default::default(), |s| {
                [s.wrap_s, s.wrap_t].map(|w| match w {
                    Checked::Valid(WrappingMode::ClampToEdge) => Wrap::Clamp,
                    Checked::Valid(WrappingMode::MirroredRepeat) => Wrap::Mirror,
                    _ => Wrap::Repeat,
                })
            });
        let others = texture.extensions.as_ref().map(|e| &e.others);
        let webp = others
            .and_then(|o| o.get("EXT_texture_webp"))
            .and_then(|e| e.get("source")?.as_u64())
            .and_then(|i| usize::try_from(i).ok());
        let source = [webp, Some(texture.source.value())];
        let Some(image) = source
            .into_iter()
            .flatten()
            .find(|i| *i < root.images.len())
        else {
            let basis = others.is_some_and(|o| o.contains_key("KHR_texture_basisu"));
            self.skip(if basis {
                "texture: KTX2 images are not supported"
            } else {
                "texture: it has no image"
            });
            return (None, wrap);
        };
        if !self.images.contains_key(&image) {
            let found = self.image(image);
            let found = found.map_err(|why| self.skip(format!("image {why}"))).ok();
            self.images.insert(image, found.map(Arc::new));
        }
        (self.images[&image].clone(), wrap)
    }

    fn image(&mut self, index: usize) -> Result<Texture, String> {
        let root = self.root;
        let image = &root.images[index];
        let bytes = match (&image.uri, image.buffer_view) {
            (Some(uri), _) => self.uri(uri)?,
            (None, Some(view)) => match self.view(view, 0) {
                Ok(bytes) => bytes[..].into(),
                Err(Problem::Skip(why)) => return Err(format!("{index}: {why}")),
                Err(Problem::Fatal(e)) => return Err(format!("{index}: {e}")),
            },
            _ => return Err(format!("{index}: it has no data")),
        };
        let open = || {
            image::ImageReader::new(Cursor::new(&bytes[..]))
                .with_guessed_format()
                .map_err(|e| format!("{index}: {e}"))
        };
        let wrong = |e: image::ImageError| format!("{index}: {e}");
        let (w, h) = open()?.into_dimensions().map_err(wrong)?;
        self.pixels += u64::from(w) * u64::from(h);
        if w > MAX_SIDE || h > MAX_SIDE || self.pixels > MAX_PIXELS {
            return Err(format!("{index}: too large"));
        }
        let mut reader = open()?;
        let mut limits = image::Limits::default();
        limits.max_alloc = Some(MAX_BYTES * 2);
        reader.limits(limits);
        smaller(&reader.decode().map_err(wrong)?.to_rgba8())
            .ok_or_else(|| format!("{index}: it is empty"))
    }
}

/// How a material looks, whichever way it says so.
struct Look<'a> {
    color: [f32; 4],
    texture: Option<&'a json::texture::Info>,
    /// The color that the texture's light is added to, when it is a light.
    below: Option<[f32; 3]>,
}

impl<'a> Look<'a> {
    fn of(material: &'a json::Material) -> Self {
        let older = material
            .extensions
            .as_ref()
            .and_then(|e| e.pbr_specular_glossiness.as_ref());
        if let Some(older) = older {
            return Self {
                color: older.diffuse_factor.0,
                texture: older.diffuse_texture.as_ref(),
                below: None,
            };
        }
        let base = &material.pbr_metallic_roughness;
        let mut out = Self {
            color: base.base_color_factor.0,
            texture: base.base_color_texture.as_ref(),
            below: None,
        };
        let light = material.emissive_factor.0;
        if light.iter().any(|v| *v > 0.0) {
            let dark = out.color[..3].iter().all(|v| *v < 0.01);
            let [r, g, b, opacity] = out.color;
            if material.emissive_texture.is_some() && (dark || out.texture.is_none()) {
                // a lamp or a screen can be black until it is lit
                out.below = Some([r, g, b]);
                out.color = [light[0], light[1], light[2], opacity];
                out.texture = material.emissive_texture.as_ref();
            } else if out.texture.is_none() || dark {
                out.color = [r + light[0], g + light[1], b + light[2], opacity];
                out.texture = None;
            }
        }
        out
    }
}

/// Some bytes of a buffer.
struct Bytes {
    all: Arc<[u8]>,
    range: std::ops::Range<usize>,
}

impl std::ops::Deref for Bytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.all[self.range.clone()]
    }
}

fn number(bytes: &[u8], kind: ComponentType) -> f64 {
    match (kind, bytes) {
        (ComponentType::I8, &[a]) => f64::from(a as i8),
        (ComponentType::U8, &[a]) => f64::from(a),
        (ComponentType::I16, &[a, b]) => f64::from(i16::from_le_bytes([a, b])),
        (ComponentType::U16, &[a, b]) => f64::from(u16::from_le_bytes([a, b])),
        (ComponentType::U32, &[a, b, c, d]) => f64::from(u32::from_le_bytes([a, b, c, d])),
        (ComponentType::F32, &[a, b, c, d]) => f64::from(f32::from_le_bytes([a, b, c, d])),
        _ => 0.0,
    }
}

/// What the bones do to a corner together, each by its share.
fn bend(bones: &[Matrix], skins: &[(Numbers<f32>, Numbers<f32>)], corner: usize) -> Option<Matrix> {
    let (mut out, mut whole) = ([[0.0; 4]; 3], 0.0);
    for (joints, shares) in skins {
        let (joints, shares) = (joints.get::<4>(corner)?, shares.get::<4>(corner)?);
        for (joint, share) in joints
            .into_iter()
            .zip(shares)
            .filter(|(_, share)| *share > 0.0)
        {
            let bone = bones.get(joint as usize)?;
            let share = f64::from(share);
            whole += share;
            for (out, bone) in out.iter_mut().flatten().zip(bone.iter().flatten()) {
                *out += bone * share;
            }
        }
    }
    (whole > 0.0).then(|| out.map(|r| r.map(|v| v / whole)))
}

/// An image as a texture that is not larger than it has to be.
fn smaller(image: &image::RgbaImage) -> Option<Texture> {
    let (w, h) = (image.width() as usize, image.height() as usize);
    let step = w.max(h).div_ceil(KEPT_SIDE).max(1);
    let table = srgb_to_linear_f32_table();
    let mut texels = vec![];
    let (to_w, to_h) = (w.div_ceil(step), h.div_ceil(step));
    for y in 0..to_h {
        for x in 0..to_w {
            let (mut color, mut opaque, mut count) = ([0f32; 3], 0f32, 0f32);
            for py in y * step..((y + 1) * step).min(h) {
                for px in x * step..((x + 1) * step).min(w) {
                    let [r, g, b, a] = image.get_pixel(px as u32, py as u32).0;
                    // what is see-through still has a color, for when all is
                    let a = f32::from(a) / 255.0;
                    let share = a.max(1e-4);
                    for (sum, v) in color.iter_mut().zip([r, g, b]) {
                        *sum += table[v as usize] * share;
                    }
                    opaque += a;
                    count += share;
                }
            }
            let [r, g, b] = color.map(|v| v / count);
            let all = (((y + 1) * step).min(h) - y * step) * (((x + 1) * step).min(w) - x * step);
            texels.push([r, g, b, opaque / all as f32]);
        }
    }
    (to_w > 0 && to_h > 0).then(|| Texture::from_texels(to_w, to_h, texels))
}
