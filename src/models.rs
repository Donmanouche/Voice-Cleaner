//! Finds the trained networks inside the person's own copy of the plugins (a folder or
//! the zip it came in) and loads them when they are first used. Nothing is copied.

use crate::nn::{Network, Res};
use base64::Engine;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Weak};

pub const BINS: usize = 512;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum NetId {
    Broad1,
    Broad2,
    Eco,
    Dialogue1,
    Dialogue2,
    Singing1,
}

impl NetId {
    pub const NOISE: [NetId; 3] = [NetId::Broad1, NetId::Broad2, NetId::Eco];
    pub const REVERB: [NetId; 3] = [NetId::Dialogue1, NetId::Dialogue2, NetId::Singing1];

    /// The number that identifies this network inside its information file.
    pub fn uuid(self) -> i64 {
        match self {
            NetId::Broad1 => 4444,
            NetId::Broad2 => 3333,
            NetId::Eco => 7000,
            NetId::Dialogue1 => 1000,
            NetId::Dialogue2 => 1475,
            NetId::Singing1 => 1500,
        }
    }
    /// Which part of the app it belongs to: 0 removes the room echo, 1 the noise.
    pub fn part(self) -> usize {
        NetId::NOISE.contains(&self) as usize
    }
    pub fn label(self) -> &'static str {
        match self {
            NetId::Broad1 => "Broad 1",
            NetId::Broad2 => "Broad 2",
            NetId::Eco => "Broad ECO",
            NetId::Dialogue1 => "Dialogue 1",
            NetId::Dialogue2 => "Dialogue 2",
            NetId::Singing1 => "Singing 1",
        }
    }
    pub fn hint(self) -> &'static str {
        match self {
            NetId::Broad1 => "All-round. Keeps voice detail and quieter second voices.",
            NetId::Broad2 => "For harsh surroundings. Keeps mostly the main, close voice.",
            NetId::Eco => "For speech only. Needs much less computer power.",
            NetId::Dialogue1 => "For speech. Keeps background sounds.",
            NetId::Dialogue2 => "For speech, a second flavour with stronger removal.",
            NetId::Singing1 => "For singing, best with one singer. Keeps background music.",
        }
    }
}

pub struct Model {
    pub net: Network,
    /// Middle and spread, in decibels, of the voice-to-rest ratio of every band.
    pub mean: Vec<f32>,
    pub spread: Vec<f32>,
}

enum Source {
    Folder,
    Zip(Mutex<zip::ZipArchive<std::fs::File>>),
}

/// The Waves plugin that holds the models of each part, and what the part does.
pub const PLUGINS: [&str; 2] = ["Clarity Vx DeReverb", "Clarity Vx"];
pub const PARTS: [&str; 2] = ["Echo removal", "Noise removal"];

/// The models in use. Each part may come from a place of its own, or be missing.
#[derive(Clone, Default)]
pub struct Library {
    parts: [Option<Arc<Place>>; 2],
}

/// A folder or zip with models in it.
pub struct Place {
    source: Source,
    root: PathBuf,
    /// For every network: the path of its description file, inside the folder or zip.
    found: HashMap<NetId, String>,
    loaded: Mutex<HashMap<NetId, Arc<Model>>>,
}

/// No network file is anywhere near this size; it guards against damaged archives.
const LIMIT: u64 = 200 << 20;

/// Places in use, so several plugins in one project share the same networks.
static OPEN: Mutex<Vec<(PathBuf, Weak<Place>)>> = Mutex::new(vec![]);

impl Library {
    /// Everything found in one place.
    pub fn open(path: &Path) -> Res<Self> {
        Self::default().with(path, None)
    }

    /// Adds the models of one place. `part` is the one that was asked for: it must be there, and the other part
    /// is only filled in if it was missing. Without it, everything found there is used.
    pub fn with(&self, path: &Path, part: Option<usize>) -> Res<Self> {
        let place = Place::shared(path)?;
        if let Some(p) = part.filter(|p| !place.has_part(*p)) {
            return Err(format!("{} was found there, but not {}. Nothing was changed.", PLUGINS[1 - p], PLUGINS[p]));
        }
        let mut new = self.clone();
        for p in 0..2 {
            if place.has_part(p) && (part.is_none_or(|q| q == p) || new.parts[p].is_none()) {
                new.parts[p] = Some(place.clone());
            }
        }
        Ok(new)
    }

    pub fn has_part(&self, part: usize) -> bool {
        self.parts[part].is_some()
    }

    pub fn is_empty(&self) -> bool {
        self.parts.iter().all(Option::is_none)
    }

    pub fn has(&self, id: NetId) -> bool {
        self.parts[id.part()].as_ref().is_some_and(|p| p.has(id))
    }

    pub fn count(&self, part: usize) -> usize {
        [NetId::REVERB, NetId::NOISE][part].into_iter().filter(|id| self.has(*id)).count()
    }

    pub fn path(&self, part: usize) -> Option<&Path> {
        self.parts[part].as_ref().map(|p| p.root.as_path())
    }

    pub fn get(&self, id: NetId) -> Res<Arc<Model>> {
        self.parts[id.part()].as_ref().ok_or_else(|| format!("{} was not found.", PLUGINS[id.part()]))?.get(id)
    }

    /// Reads all networks now, so switching while listening has no gap.
    pub fn warm_up(&self) {
        for id in NetId::NOISE.into_iter().chain(NetId::REVERB).filter(|id| self.has(*id)) {
            let _ = self.get(id);
        }
    }

    /// What is missing, in words, if only one part is there.
    pub fn gap(&self) -> Option<String> {
        let p = (0..2).find(|p| !self.has_part(*p) && self.has_part(1 - p))?;
        Some(format!("{} found, but not {}. {} is off.", PLUGINS[1 - p], PLUGINS[p], PARTS[p]))
    }
}

impl Place {
    /// Opens a place, or hands out the one that is already open.
    pub fn shared(path: &Path) -> Res<Arc<Self>> {
        let mut open = OPEN.lock().unwrap_or_else(|e| e.into_inner());
        open.retain(|(_, l)| l.strong_count() > 0);
        if let Some(l) = open.iter().find(|(p, _)| p == path).and_then(|(_, l)| l.upgrade()) {
            return Ok(l);
        }
        let l = Arc::new(Self::open(path)?);
        open.push((path.into(), Arc::downgrade(&l)));
        Ok(l)
    }

    fn open(path: &Path) -> Res<Self> {
        let nice = |e: std::io::Error| format!("Could not open {}: {e}", path.display());
        let mut lib = if path.is_dir() {
            Place { source: Source::Folder, root: path.into(), found: HashMap::new(), loaded: Default::default() }
        } else {
            let zip = zip::ZipArchive::new(std::fs::File::open(path).map_err(nice)?)
                .map_err(|_| "This is not a zip file. Choose your Waves folder, its Data folder, or a zip of it.".to_string())?;
            Place { source: Source::Zip(Mutex::new(zip)), root: path.into(), found: HashMap::new(), loaded: Default::default() }
        };
        for info in lib.info_files() {
            // Every network has an information file named "<name>.data" next to it.
            let Ok(raw) = lib.read(&info) else { continue };
            let Some(id) = decode(&raw).ok().and_then(|xml| identify(&xml)) else { continue };
            lib.found.entry(id).or_insert(info.trim_end_matches(".data").to_string());
        }
        if lib.found.is_empty() {
            return Err("No listening models were found there. Choose your Waves folder, its Data folder, or a zip of it.".into());
        }
        Ok(lib)
    }

    fn info_files(&self) -> Vec<String> {
        let mut out = vec![];
        match &self.source {
            Source::Folder => {
                let mut todo = vec![(self.root.clone(), 0)];
                while let Some((dir, depth)) = todo.pop() {
                    for e in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
                        let Ok(kind) = e.file_type() else { continue };
                        if kind.is_dir() && depth < 9 {
                            todo.push((e.path(), depth + 1));
                        } else if kind.is_file() && e.path().extension().is_some_and(|x| x == "data") {
                            out.push(e.path().to_string_lossy().into_owned());
                        }
                    }
                }
            }
            Source::Zip(z) => {
                let z = z.lock().unwrap();
                out.extend(z.file_names().filter(|n| n.ends_with(".data") && !n.contains("__MACOSX")).map(String::from));
            }
        }
        out.sort();
        out
    }

    fn read(&self, name: &str) -> Res<Vec<u8>> {
        let bad = |e: String| format!("Could not read a listening model: {e}");
        let mut v = vec![];
        match &self.source {
            Source::Folder => {
                let f = std::fs::File::open(name).map_err(|e| bad(e.to_string()))?;
                f.take(LIMIT).read_to_end(&mut v).map_err(|e| bad(e.to_string()))?;
            }
            Source::Zip(z) => {
                let mut z = z.lock().unwrap();
                let f = z.by_name(name).map_err(|e| bad(e.to_string()))?;
                f.take(LIMIT).read_to_end(&mut v).map_err(|e| bad(e.to_string()))?;
            }
        }
        Ok(v)
    }

    fn has(&self, id: NetId) -> bool {
        self.found.contains_key(&id)
    }

    fn has_part(&self, part: usize) -> bool {
        self.found.keys().any(|id| id.part() == part)
    }

    fn get(&self, id: NetId) -> Res<Arc<Model>> {
        if let Some(m) = self.loaded.lock().unwrap().get(&id) {
            return Ok(m.clone());
        }
        let base = self.found.get(&id).ok_or(format!("\"{}\" is not in this copy of the plugins.", id.label()))?;
        let net = Network::load(&decode(&self.read(base)?)?, &self.read(&format!("{base}.bin"))?)?;
        if net.input_len() != BINS {
            return Err("this network has an unexpected size".into());
        }
        let stats: Vec<f32> =
            self.read(&format!("{base}.stats"))?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // First all the averages, then all the spreads (512 or 513 of each).
        let half = stats.len() / 2;
        if half < BINS {
            return Err("the network's statistics file is too short".into());
        }
        let model = Arc::new(Model {
            net,
            mean: stats[..BINS].to_vec(),
            spread: stats[half..half + BINS].iter().map(|s| s * std::f32::consts::SQRT_2).collect(),
        });
        self.loaded.lock().unwrap().insert(id, model.clone());
        Ok(model)
    }
}

fn decode(raw: &[u8]) -> Res<String> {
    let clean: Vec<u8> = raw.iter().copied().filter(|b| !b.is_ascii_whitespace()).collect();
    let bytes = base64::engine::general_purpose::STANDARD.decode(clean).map_err(|_| "a model file is damaged")?;
    String::from_utf8(bytes).map_err(|_| "a model file is damaged".into())
}

fn identify(xml: &str) -> Option<NetId> {
    let doc = roxmltree::Document::parse(xml.trim_start_matches('\u{feff}').trim()).ok()?;
    let all = NetId::NOISE.into_iter().chain(NetId::REVERB);
    let texts: Vec<i64> = doc
        .descendants()
        .filter(|n| n.is_element() && n.tag_name().name().to_ascii_lowercase().contains("uuid"))
        .filter_map(|n| n.text()?.trim().parse().ok())
        .collect();
    all.into_iter().find(|id| texts.contains(&id.uuid()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Makes a Waves-like folder that holds only the information files of some networks.
    fn waves(name: &str, ids: &[NetId]) -> PathBuf {
        let root = std::env::temp_dir().join(format!("voice-cleaner-{name}-{}", std::process::id()));
        for id in ids {
            let dir = root.join("Data").join(PLUGINS[id.part()]).join("Network").join(id.uuid().to_string());
            std::fs::create_dir_all(&dir).unwrap();
            let xml = format!("<Info><NetworkUUID>{}</NetworkUUID></Info>", id.uuid());
            std::fs::write(dir.join("x.data"), base64::engine::general_purpose::STANDARD.encode(xml)).unwrap();
        }
        root
    }

    #[test]
    fn each_part_has_its_own_place() {
        let (noise, echo, both) = (waves("noise", &NetId::NOISE), waves("echo", &NetId::REVERB), waves("both", &[NetId::Eco, NetId::Dialogue2]));
        let n = Library::open(&noise).unwrap();
        assert_eq!((n.count(0), n.count(1)), (0, 3));
        assert_eq!(n.gap().unwrap(), "Clarity Vx found, but not Clarity Vx DeReverb. Echo removal is off.");
        assert!(n.with(&noise, Some(0)).is_err());
        // Two separate places work together, whichever comes first.
        let two = n.with(&echo, Some(0)).unwrap();
        assert_eq!((two.count(0), two.count(1), two.gap()), (3, 3, None));
        assert_eq!((two.path(0), two.path(1)), (Some(echo.as_path()), Some(noise.as_path())));
        // Asking for one part leaves the other alone, but fills it in if it was missing.
        let kept = n.with(&both, Some(0)).unwrap();
        assert_eq!((kept.path(0), kept.path(1)), (Some(both.as_path()), Some(noise.as_path())));
        let filled = Library::default().with(&both, Some(0)).unwrap();
        assert_eq!((filled.count(0), filled.count(1)), (1, 1));
        assert!(Library::default().is_empty() && Library::default().gap().is_none());
        for d in [noise, echo, both] {
            std::fs::remove_dir_all(d).unwrap();
        }
    }

    #[test]
    fn finds_an_installed_copy() {
        let home = std::env::temp_dir().join(format!("voice-cleaner-home-{}", std::process::id()));
        let made = waves("wine", &NetId::NOISE);
        let waves = home.join(".wine/drive_c/Program Files (x86)/Waves");
        std::fs::create_dir_all(waves.parent().unwrap()).unwrap();
        std::fs::rename(&made, &waves).unwrap();
        let lib = crate::search(vec![], &crate::usual_places(Some(&home), None));
        assert_eq!((lib.count(0), lib.count(1)), (0, 3));
        std::fs::remove_dir_all(home).unwrap();
    }

    /// Compares a network with recorded reference answers:
    /// VC_MODELS=<folder or zip> VC_REFERENCE=<folder with A.in, A.out, …> cargo test
    #[test]
    fn networks_match_reference() {
        let _quiet = crate::QUIET.read().unwrap_or_else(|e| e.into_inner());
        let (Some(models), Some(dir)) = (std::env::var_os("VC_MODELS"), std::env::var_os("VC_REFERENCE")) else { return };
        let lib = Library::open(Path::new(&models)).unwrap();
        let names = [("A", NetId::Broad1), ("C", NetId::Broad2), ("F", NetId::Eco), ("D130a", NetId::Dialogue1), ("D132", NetId::Dialogue2), ("V125", NetId::Singing1)];
        for (name, id) in names {
            let read = |e: &str| -> Option<Vec<f32>> {
                let raw = std::fs::read(Path::new(&dir).join(format!("{name}.{e}"))).ok()?;
                Some(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
            };
            let (Some(x), Some(y)) = (read("in"), read("out")) else { continue };
            let model = lib.get(id).unwrap();
            let (mut memory, mut out, mut worst) = (Default::default(), vec![0.0; BINS], (0.0f32, 0, 0));
            for (f, (x, y)) in x.chunks_exact(BINS).zip(y.chunks_exact(BINS)).enumerate() {
                model.net.run(x, &mut memory, &mut out).unwrap();
                let d = out.iter().zip(y).map(|(a, b)| (a - b).abs()).enumerate().fold((0, 0.0f32), |m, v| if v.1 > m.1 { v } else { m });
                if f % 60 == 0 {
                    println!("{name} frame {f}: {:.1e}", d.1);
                }
                if d.1 > worst.0 {
                    worst = (d.1, f, d.0);
                }
            }
            println!("{name}: biggest difference {:.1e} at frame {} band {}", worst.0, worst.1, worst.2);
            assert!(worst.0 < 1e-3);
        }
    }
}
