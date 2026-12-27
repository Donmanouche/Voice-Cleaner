//! The full chain: reverb removal first, then noise removal (the order the original
//! manuals recommend), for whole files and for live or preview sound.

use crate::audio::Clip;
use crate::dsp::{Job, NoiseCfg, ReverbCfg, Stage};
use crate::models::Library;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct Settings {
    pub reverb: ReverbCfg,
    pub noise: NoiseCfg,
}

pub struct Rack {
    pub reverb: Stage,
    pub noise: Stage,
}

impl Rack {
    pub fn new(rate: u32, channels: usize, s: &Settings) -> Self {
        Self { reverb: Stage::new(rate, channels, Job::Reverb(s.reverb)), noise: Stage::new(rate, channels, Job::Noise(s.noise)) }
    }

    pub fn set(&mut self, s: &Settings, lib: Option<&Library>) -> Result<(), String> {
        let mut trouble = Ok(());
        for (stage, job) in [(&mut self.reverb, Job::Reverb(s.reverb)), (&mut self.noise, Job::Noise(s.noise))] {
            let model = match lib {
                // A part whose models are missing lets the sound through unchanged.
                Some(l) if job.on() && l.has_part(job.net().part()) => match l.get(job.net()) {
                    Ok(m) => Some(m),
                    Err(e) => {
                        trouble = Err(e);
                        None
                    }
                },
                _ => None,
            };
            stage.set(job, model);
        }
        trouble
    }

    /// Back to silence, keeping the networks.
    pub fn clear(&mut self, s: &Settings) {
        self.reverb.clear(Job::Reverb(s.reverb));
        self.noise.clear(Job::Noise(s.noise));
    }

    pub fn delay(&self) -> usize {
        self.reverb.delay() + self.noise.delay()
    }

    pub fn process(&mut self, sound: &mut [Vec<f32>]) {
        self.reverb.process(sound);
        self.noise.process(sound);
    }
}

/// Shared with the window while a file is being cleaned.
#[derive(Default)]
pub struct Progress {
    per_mille: AtomicU32,
    pub stop: AtomicBool,
}

impl Progress {
    pub fn get(&self) -> f32 {
        self.per_mille.load(Ordering::Relaxed) as f32 / 1000.0
    }
}

/// Cleans a whole recording. The result lines up exactly with the original.
pub fn clean(clip: &Clip, s: &Settings, lib: &Library, progress: &Arc<Progress>) -> Result<Clip, String> {
    const BLOCK: usize = 4096;
    let mut rack = Rack::new(clip.rate, clip.ch.len(), s);
    rack.set(s, Some(lib))?;
    let (len, delay) = (clip.len(), rack.delay());
    let mut out: Vec<Vec<f32>> = clip.ch.iter().map(|_| Vec::with_capacity(len + delay)).collect();
    let mut at = 0;
    while at < len + delay {
        if progress.stop.load(Ordering::Relaxed) {
            return Err("Stopped.".into());
        }
        let n = BLOCK.min(len + delay - at);
        let mut block: Vec<Vec<f32>> = clip.ch.iter().map(|c| (at..at + n).map(|i| c.get(i).copied().unwrap_or(0.0)).collect()).collect();
        rack.process(&mut block);
        for (o, b) in out.iter_mut().zip(&block) {
            o.extend_from_slice(b);
        }
        if let Some(e) = rack.reverb.error.take().or(rack.noise.error.take()) {
            return Err(e);
        }
        at += n;
        progress.per_mille.store((at * 1000 / (len + delay)) as u32, Ordering::Relaxed);
    }
    for o in &mut out {
        o.drain(..delay);
    }
    Ok(Clip { rate: clip.rate, ch: out })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    /// With the models of one part only, the other part changes nothing.
    /// VC_NOISE=<Clarity Vx only> VC_ECHO=<Clarity Vx DeReverb only> cargo test
    #[test]
    fn one_part_works_alone() {
        let _quiet = crate::QUIET.read().unwrap_or_else(|e| e.into_inner());
        let bytes: &[u8] = include_bytes!("../assets/example.wav");
        let (mut clip, _) = Clip::read(Box::new(std::io::Cursor::new(bytes)), Some("wav")).unwrap();
        clip.ch.iter_mut().for_each(|c| c.truncate(96_000));
        let (mut both, mut none) = (Settings::default(), Settings::default());
        (both.reverb.amount, both.noise.amount) = (70.0, 100.0);
        (none.reverb.on, none.noise.on) = (false, false);
        let run = |s: &Settings, lib: &Library| clean(&clip, s, lib, &Default::default()).unwrap().ch;
        let far = |a: &[Vec<f32>], b: &[Vec<f32>]| a[0].iter().zip(&b[0]).fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
        // No models at all: the sound comes out as it went in.
        assert!(far(&run(&both, &Library::default()), &clip.ch) < 1e-5);
        for (name, part) in [("VC_ECHO", 0), ("VC_NOISE", 1)] {
            let Some(place) = std::env::var_os(name) else { continue };
            let lib = Library::open(Path::new(&place)).unwrap();
            assert!(lib.has_part(part) && !lib.has_part(1 - part));
            let mut alone = both;
            if part == 0 { alone.noise.on = false } else { alone.reverb.on = false }
            let (a, b) = (run(&both, &lib), run(&alone, &lib));
            assert!(far(&a, &b) < 1e-5, "{name}");
            assert!(far(&a, &run(&none, &lib)) > 0.01, "{name} does nothing");
        }
    }
}
