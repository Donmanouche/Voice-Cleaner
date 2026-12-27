//! Ready-made starting points, and the person's own ones, kept in their settings folder.

use crate::dsp::{Mode, NoiseCfg, ReverbCfg};
use crate::models::NetId::*;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub fn noise() -> Vec<(String, NoiseCfg)> {
    let p = |name: &str, amount, net, double, width| (name.to_string(), NoiseCfg { on: true, amount, net, double, width });
    vec![
        p("Start: nothing removed", 0.0, Broad1, false, 100.0),
        p("Soften light, steady noise", 50.0, Broad1, false, 100.0),
        p("Soften steady noise", 75.0, Broad1, false, 100.0),
        p("Soften steady noise, narrower stereo", 100.0, Broad1, false, 30.0),
        p("Remove steady noise", 100.0, Broad1, false, 100.0),
        p("Soften harsh noise and other voices", 75.0, Broad2, false, 100.0),
        p("Remove harsh noise and other voices, mono", 100.0, Broad2, true, 0.0),
        p("Remove different left/right noise, mono", 100.0, Broad1, true, 0.0),
        p("Light on the computer: speech", 100.0, Eco, false, 100.0),
        p("Light on the computer: speech, mono", 100.0, Eco, true, 0.0),
    ]
}

pub fn reverb() -> Vec<(String, ReverbCfg)> {
    let p = |name: &str, amount, net, mode| (name.to_string(), ReverbCfg { on: true, amount, net, mode, presence: 50.0 });
    vec![
        p("Start: nothing removed", 0.0, Dialogue1, Mode::SingleStereo),
        p("Speech: less room 1", 70.0, Dialogue1, Mode::SingleStereo),
        p("Speech: less room 2", 70.0, Dialogue2, Mode::SingleStereo),
        p("Speech: no room 1", 100.0, Dialogue1, Mode::DoubleMono),
        p("Speech: no room 2", 100.0, Dialogue2, Mode::DoubleMono),
        p("Solo singer: less room", 70.0, Singing1, Mode::DoubleMono),
        p("Solo singer: no room", 100.0, Singing1, Mode::DoubleMono),
        p("Stereo singing: less room", 70.0, Singing1, Mode::SingleStereo),
        p("Stereo singing: no room", 100.0, Singing1, Mode::SingleStereo),
    ]
}

/// Everything remembered between sessions.
#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Memory {
    /// One place for all models, as written by the first version.
    pub models: Option<PathBuf>,
    pub echo_models: Option<PathBuf>,
    pub noise_models: Option<PathBuf>,
    pub noise: Vec<(String, NoiseCfg)>,
    pub reverb: Vec<(String, ReverbCfg)>,
    pub volume: Option<f32>,
}

fn file() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from).filter(|p| p.is_absolute());
    let base = base.or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))?;
    Some(base.join("voice-cleaner").join("settings.json"))
}

impl Memory {
    pub fn load() -> Self {
        file().and_then(|f| std::fs::read(f).ok()).and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
    }

    pub fn save(&self) -> Result<(), String> {
        let bad = |e: std::io::Error| format!("Could not remember your settings: {e}");
        let file = file().ok_or("Could not find your settings folder.")?;
        if let Some(dir) = file.parent() {
            std::fs::create_dir_all(dir).map_err(bad)?;
        }
        let text = serde_json::to_vec_pretty(self).map_err(|e| e.to_string())?;
        // Write next to it first, so a crash cannot leave half a file.
        let part = file.with_extension("part");
        std::fs::write(&part, text).and_then(|_| std::fs::rename(&part, &file)).map_err(bad)
    }
}
