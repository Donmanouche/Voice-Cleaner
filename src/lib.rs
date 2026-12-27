//! Voice Cleaner: the sound engine and the window, shared by the program and the plugins.

pub mod audio;
pub mod dsp;
pub mod models;
pub mod nn;
pub mod player;
pub mod plugin;
pub mod presets;
pub mod rack;
pub mod stream;
pub mod ui;
pub mod widgets;

use models::{Library, PLUGINS};
use presets::Memory;
use rack::Settings;
use std::path::{Path, PathBuf};

/// A file next to the project may name the place of the models, so the app opens ready.
const HINT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/library.txt");

#[derive(Default)]
pub struct Options {
    pub file: Option<PathBuf>,
    /// Places of the models; empty means looking for them.
    pub models: Vec<PathBuf>,
    pub example: bool,
    pub play: bool,
    pub mute: bool,
    pub settings: Option<Settings>,
    pub screenshot: Option<PathBuf>,
    pub frames: u32,
    pub small: bool,
}

/// The models to start with: the remembered places first, then the hint, then an installed copy of the plugins.
pub fn find_models(memory: &Memory) -> Library {
    let hint = std::fs::read_to_string(HINT).ok().map(|t| PathBuf::from(t.trim()));
    let known = [
        (Some(0), memory.echo_models.clone()),
        (Some(1), memory.noise_models.clone()),
        (None, memory.models.clone()),
        (None, hint),
    ];
    let known = known.into_iter().filter_map(|(part, p)| Some((part, p.filter(|p| !p.as_os_str().is_empty())?))).collect();
    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from);
    let prefix = std::env::var_os("WINEPREFIX").map(PathBuf::from);
    search(known, &usual_places(home.as_deref(), prefix))
}

/// Takes each part from the first place that has it. The Waves folders are looked at only for what is still missing.
fn search(known: Vec<(Option<usize>, PathBuf)>, waves: &[PathBuf]) -> Library {
    let mut lib = Library::default();
    let mut add = |part: usize, p: &Path| {
        if !lib.has_part(part) && p.exists() {
            lib = lib.with(p, Some(part)).unwrap_or(lib.clone());
        }
    };
    for (part, p) in &known {
        for i in (0..2).filter(|i| part.is_none_or(|q| q == *i)) {
            add(i, p);
        }
    }
    for w in waves {
        for (i, plugin) in PLUGINS.iter().enumerate() {
            add(i, &w.join("Data").join(plugin));
        }
    }
    lib
}

/// Where the Waves installer puts its folder, on this system and inside Wine.
fn usual_places(home: Option<&Path>, prefix: Option<PathBuf>) -> Vec<PathBuf> {
    let programs = ["Program Files (x86)/Waves", "Program Files/Waves"];
    if cfg!(windows) {
        return programs.iter().map(|p| Path::new("C:/").join(p)).collect();
    }
    if cfg!(target_os = "macos") {
        return vec!["/Applications/Waves".into()];
    }
    let mut bottles: Vec<PathBuf> = prefix.into_iter().collect();
    if let Some(home) = home {
        bottles.push(home.join(".wine"));
        for many in [".local/share/wineprefixes", ".local/share/bottles/bottles", ".var/app/com.usebottles.bottles/data/bottles/bottles"] {
            let mut found: Vec<PathBuf> = std::fs::read_dir(home.join(many)).into_iter().flatten().flatten().map(|e| e.path()).collect();
            found.sort();
            bottles.append(&mut found);
        }
    }
    bottles.iter().flat_map(|b| programs.map(|p| b.join("drive_c").join(p))).collect()
}

/// The real-time test needs the processor for itself: it holds this alone, the heavy tests share it.
#[cfg(test)]
pub static QUIET: std::sync::RwLock<()> = std::sync::RwLock::new(());
