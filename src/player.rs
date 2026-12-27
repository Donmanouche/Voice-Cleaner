//! Plays a recording through the cleaning chain, or cleans the live input, in real time.
//! A worker thread does the calculations and hands finished sound to the sound card
//! through a small queue, so the knobs can move while listening.

use crate::audio::{working_rate, Clip};
use crate::dsp::Spectrum;
use crate::models::Library;
use crate::rack::{Rack, Settings};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, SampleRate};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const BLOCK: usize = 512;
/// Loudness of the recording as heard, one value per this many samples.
pub const PEAK_STEP: usize = 1024;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum State {
    Stopped,
    Playing,
    Live,
}

pub enum Cmd {
    Play(Arc<Clip>, usize),
    Live,
    Stop,
}

pub struct Shared {
    pub settings: Mutex<Settings>,
    pub library: Mutex<Option<Arc<Library>>>,
    pub state: Mutex<State>,
    pub at: AtomicUsize,
    pub original: AtomicBool,
    pub repeat: AtomicBool,
    pub reset_reverb: AtomicBool,
    pub reset_noise: AtomicBool,
    volume: AtomicU32,
    pub views: Mutex<(Spectrum, Spectrum)>,
    pub heard: Mutex<Vec<f32>>,
    pub trouble: Mutex<Option<String>>,
    /// Times the computer did not keep up.
    pub gaps: AtomicUsize,
}

impl Shared {
    pub fn new() -> Arc<Self> {
        Arc::new(Shared {
            settings: Default::default(),
            library: Default::default(),
            state: Mutex::new(State::Stopped),
            at: Default::default(),
            original: Default::default(),
            repeat: Default::default(),
            reset_reverb: Default::default(),
            reset_noise: Default::default(),
            volume: AtomicU32::new(1f32.to_bits()),
            views: Default::default(),
            heard: Default::default(),
            trouble: Default::default(),
            gaps: Default::default(),
        })
    }
    pub fn set_volume(&self, v: f32) {
        self.volume.store(v.to_bits(), Relaxed);
    }
    pub fn volume(&self) -> f32 {
        f32::from_bits(self.volume.load(Relaxed))
    }
    pub fn complain(&self, e: String) {
        *self.trouble.lock().unwrap() = Some(e);
    }
}

pub struct Player {
    pub shared: Arc<Shared>,
    tx: Sender<Cmd>,
}

impl Default for Player {
    fn default() -> Self {
        Self::new()
    }
}

impl Player {
    /// For the plugin: the music program plays the sound, so there is nothing to start here.
    pub fn silent(shared: Arc<Shared>) -> Self {
        Self { shared, tx: std::sync::mpsc::channel().0 }
    }

    pub fn new() -> Self {
        let shared = Shared::new();
        let (tx, rx) = std::sync::mpsc::channel();
        let s = shared.clone();
        std::thread::spawn(move || worker(rx, s));
        Self { shared, tx }
    }

    pub fn send(&self, c: Cmd) {
        // Show the new state at once; the worker corrects it if something fails.
        *self.shared.state.lock().unwrap() = match &c {
            Cmd::Play(..) => State::Playing,
            Cmd::Live => State::Live,
            Cmd::Stop => State::Stopped,
        };
        let _ = self.tx.send(c);
    }

    pub fn state(&self) -> State {
        *self.shared.state.lock().unwrap()
    }
}

fn worker(rx: Receiver<Cmd>, shared: Arc<Shared>) {
    let mut next = None;
    loop {
        let cmd = match next.take() {
            Some(c) => c,
            None => match rx.recv() {
                Ok(c) => c,
                Err(_) => return,
            },
        };
        *shared.state.lock().unwrap() = match &cmd {
            Cmd::Play(..) => State::Playing,
            Cmd::Live => State::Live,
            Cmd::Stop => State::Stopped,
        };
        let result = match cmd {
            Cmd::Stop => Ok(None),
            Cmd::Play(clip, from) => play(&clip, from, &rx, &shared),
            Cmd::Live => live(&rx, &shared),
        };
        next = result.unwrap_or_else(|e| {
            shared.complain(e);
            None
        });
        if next.is_none() {
            // A newer request may already be waiting; it sets its own state.
            next = rx.try_recv().ok();
        }
        if next.is_none() {
            *shared.state.lock().unwrap() = State::Stopped;
            let mut views = shared.views.lock().unwrap();
            let v = &mut *views;
            for s in [&mut v.0, &mut v.1] {
                s.before.fill(0.0);
                s.after.fill(0.0);
            }
        }
    }
}

struct Output {
    _stream: cpal::Stream,
    queue: rtrb::Producer<[f32; 2]>,
    rate: u32,
    capacity: usize,
    started: Arc<AtomicBool>,
}

/// Picks the closest thing to 1–2 channels at the wanted rate that the device offers.
fn choose(list: impl Iterator<Item = cpal::SupportedStreamConfigRange>, rate: u32) -> Option<cpal::SupportedStreamConfig> {
    list.filter(|c| matches!(c.sample_format(), SampleFormat::F32 | SampleFormat::I16 | SampleFormat::I32) && c.channels() > 0)
        .map(|c| c.with_sample_rate(SampleRate(rate.clamp(c.min_sample_rate().0, c.max_sample_rate().0))))
        .min_by_key(|c| {
            (c.sample_rate().0.abs_diff(rate), c.channels().abs_diff(2), if c.sample_format() == SampleFormat::F32 { 0 } else { 1 })
        })
}

fn open_output(rate: u32, seconds: f32, shared: &Arc<Shared>) -> Result<Output, String> {
    let device = cpal::default_host().default_output_device().ok_or("No loudspeaker or headphones were found.")?;
    let bad = |e: String| format!("Could not start the sound output: {e}");
    let cfg = choose(device.supported_output_configs().map_err(|e| bad(e.to_string()))?, rate).ok_or("The sound output cannot be used.")?;
    let out_rate = cfg.sample_rate().0;
    let channels = cfg.channels() as usize;
    let capacity = ((out_rate as f32 * seconds) as usize).max(BLOCK * 4);
    let (queue, mut from) = rtrb::RingBuffer::<[f32; 2]>::new(capacity);
    let started = Arc::new(AtomicBool::new(false));
    let (s, go) = (shared.clone(), started.clone());
    let mut volume = 0.0f32;
    let mut next = move || -> [f32; 2] {
        volume += (s.volume() - volume) * 0.002;
        match from.pop() {
            Ok(f) => {
                go.store(true, Relaxed);
                [f[0] * volume, f[1] * volume]
            }
            Err(_) => {
                if go.swap(false, Relaxed) {
                    s.gaps.fetch_add(1, Relaxed);
                }
                [0.0; 2]
            }
        }
    };
    let format = cfg.sample_format();
    let conf: cpal::StreamConfig = cfg.into();
    macro_rules! build {
        ($t:ty, $conv:expr) => {
            device.build_output_stream(
                &conf,
                move |data: &mut [$t], _: &cpal::OutputCallbackInfo| {
                    for frame in data.chunks_mut(channels) {
                        let v = next();
                        for (c, s) in frame.iter_mut().enumerate() {
                            let x = if channels == 1 { (v[0] + v[1]) * 0.5 } else if c < 2 { v[c] } else { 0.0 };
                            *s = $conv(x.clamp(-1.0, 1.0));
                        }
                    }
                },
                |_| {},
                None,
            )
        };
    }
    let stream = match format {
        SampleFormat::F32 => build!(f32, |x: f32| x),
        SampleFormat::I16 => build!(i16, |x: f32| (x * 32767.0) as i16),
        _ => build!(i32, |x: f32| (x as f64 * 2147483647.0) as i32),
    }
    .map_err(|e| bad(e.to_string()))?;
    stream.play().map_err(|e| bad(e.to_string()))?;
    Ok(Output { _stream: stream, queue, rate: out_rate, capacity, started })
}

/// Smooth in-between values, for sound cards that do not run at the recording's rate.
struct Converter {
    step: f64,
    at: f64,
    last: [[f32; 2]; 4],
}

impl Converter {
    fn new(from: u32, to: u32) -> Self {
        Self { step: from as f64 / to as f64, at: 0.0, last: [[0.0; 2]; 4] }
    }
    fn push(&mut self, f: [f32; 2], mut give: impl FnMut([f32; 2])) {
        if self.step == 1.0 {
            return give(f);
        }
        self.last.rotate_left(1);
        self.last[3] = f;
        while self.at < 1.0 {
            let t = self.at as f32;
            give([0, 1].map(|c| {
                let [a, b, d, e] = self.last.map(|v| v[c]);
                let m = (d - a) * 0.5;
                let n = (e - b) * 0.5;
                let (t2, t3) = (t * t, t * t * t);
                (2.0 * t3 - 3.0 * t2 + 1.0) * b + (t3 - 2.0 * t2 + t) * m + (3.0 * t2 - 2.0 * t3) * d + (t3 - t2) * n
            }));
            self.at += self.step;
        }
        self.at -= 1.0;
    }
}

pub struct Engine {
    pub rack: Rack,
    pub lib: Option<Arc<Library>>,
    /// The settings in use; empty makes the engine look at them (and the models) again.
    pub set: Option<Settings>,
    /// The untouched sound, held back so it lines up with the cleaned sound.
    dry: Vec<std::collections::VecDeque<f32>>,
    mix: f32,
}

impl Engine {
    fn new(rate: u32, channels: usize, shared: &Shared) -> Self {
        let s = *shared.settings.lock().unwrap();
        Self::with(rate, channels, s, shared.original.load(Relaxed), shared)
    }

    pub fn with(rate: u32, channels: usize, s: Settings, original: bool, shared: &Shared) -> Self {
        let rack = Rack::new(rate, channels, &s);
        let dry = vec![std::iter::repeat_n(0.0, rack.delay()).collect(); channels];
        shared.reset_noise.store(false, Relaxed);
        shared.reset_reverb.store(false, Relaxed);
        Self { rack, lib: shared.library.lock().unwrap().clone(), set: None, dry, mix: if original { 1.0 } else { 0.0 } }
    }

    fn run(&mut self, block: &mut [Vec<f32>], shared: &Shared) {
        // Models may have been added in the window.
        self.follow_models(shared);
        let s = *shared.settings.lock().unwrap();
        self.run_with(block, s, shared.original.load(Relaxed), shared);
    }

    /// Takes over models that were chosen since.
    pub fn follow_models(&mut self, shared: &Shared) {
        if let Ok(now) = shared.library.try_lock() {
            if now.as_ref().map(Arc::as_ptr) != self.lib.as_ref().map(Arc::as_ptr) {
                self.lib = now.clone();
                self.set = None;
            }
        }
    }

    /// Back to silence, as if just started with these settings.
    pub fn clear(&mut self, s: Settings, original: bool) {
        self.rack.clear(&s);
        self.dry.iter_mut().for_each(|d| d.iter_mut().for_each(|v| *v = 0.0));
        self.mix = if original { 1.0 } else { 0.0 };
    }

    pub fn run_with(&mut self, block: &mut [Vec<f32>], s: Settings, original: bool, shared: &Shared) {
        if self.set != Some(s) {
            self.set = Some(s);
            if let Err(e) = self.rack.set(&s, self.lib.as_deref()) {
                shared.complain(e);
            }
        }
        if shared.reset_reverb.swap(false, Relaxed) {
            self.rack.reverb.forget();
        }
        if shared.reset_noise.swap(false, Relaxed) {
            self.rack.noise.forget();
        }
        let before: Vec<Vec<f32>> = self
            .dry
            .iter_mut()
            .zip(block.iter())
            .map(|(d, b)| {
                d.extend(b.iter());
                d.drain(..b.len()).collect()
            })
            .collect();
        self.rack.process(block);
        let want = if original { 1.0 } else { 0.0 };
        for i in 0..block[0].len() {
            self.mix += (want - self.mix) * 0.002;
            for (b, d) in block.iter_mut().zip(&before) {
                b[i] += (d[i] - b[i]) * self.mix;
            }
        }
        if let Some(e) = self.rack.reverb.error.take().or(self.rack.noise.error.take()) {
            shared.complain(e);
        }
        if let Ok(mut v) = shared.views.try_lock() {
            v.0.clone_from(&self.rack.reverb.view);
            v.1.clone_from(&self.rack.noise.view);
        }
    }
}

fn play(clip: &Clip, from: usize, rx: &Receiver<Cmd>, shared: &Arc<Shared>) -> Result<Option<Cmd>, String> {
    let mut out = open_output(clip.rate, 0.15, shared)?;
    let mut engine = Engine::new(clip.rate, clip.ch.len(), shared);
    let mut conv = Converter::new(clip.rate, out.rate);
    let delay = engine.rack.delay();
    let mut from = from.min(clip.len());
    let mut fed = from; // next sample to put in
    let mut skip = delay; // the first results are only the start-up delay
    let mut ending = false;
    // Space one block needs once it is converted to the sound card's rate.
    let room = BLOCK * out.rate as usize / clip.rate as usize + 16;
    shared.at.store(from, Relaxed);
    loop {
        if let Ok(c) = rx.try_recv() {
            return Ok(Some(c));
        }
        let waiting = (out.capacity - out.queue.slots()) as f64 * clip.rate as f64 / out.rate as f64;
        let done = fed.saturating_sub(delay).max(from);
        shared.at.store(done.saturating_sub(waiting as usize).clamp(from, clip.len()), Relaxed);
        if ending {
            if out.queue.slots() == out.capacity {
                out.started.store(false, Relaxed);
                std::thread::sleep(Duration::from_millis(60));
                shared.at.store(0, Relaxed);
                return Ok(None);
            }
            // The end of the recording is not a gap.
            std::thread::sleep(Duration::from_millis(5));
            continue;
        }
        if out.queue.slots() < room {
            std::thread::sleep(Duration::from_millis(4));
            continue;
        }
        let mut block: Vec<Vec<f32>> =
            clip.ch.iter().map(|c| (fed..fed + BLOCK).map(|i| c.get(i).copied().unwrap_or(0.0)).collect()).collect();
        engine.run(&mut block, shared);
        let first = fed as isize - delay as isize; // recording position of block[0]
        fed += BLOCK;
        let mut heard = shared.heard.lock().unwrap();
        for i in 0..BLOCK {
            if skip > 0 {
                skip -= 1;
                continue;
            }
            let at = first + i as isize;
            if at < 0 || at as usize >= clip.len() {
                ending = at >= 0;
                break;
            }
            let f = [block[0][i], block[block.len() - 1][i]];
            if let Some(p) = heard.get_mut(at as usize / PEAK_STEP) {
                let v = f[0].abs().max(f[1].abs());
                *p = if at as usize % PEAK_STEP == 0 || *p < 0.0 { v } else { p.max(v) };
            }
            conv.push(f, |v| {
                let _ = out.queue.push(v);
            });
        }
        drop(heard);
        if ending && shared.repeat.load(Relaxed) && clip.len() > 0 {
            ending = false;
            // Keep the network's memory: repeated passes let it settle on the room and noise.
            from = 0;
            fed = 0;
            skip = delay;
        }
    }
}

fn live(rx: &Receiver<Cmd>, shared: &Arc<Shared>) -> Result<Option<Cmd>, String> {
    let device = cpal::default_host().default_input_device().ok_or("No microphone or sound input was found.")?;
    let bad = |e: String| format!("Could not start the sound input: {e}");
    let cfg = choose(device.supported_input_configs().map_err(|e| bad(e.to_string()))?, 48_000).ok_or("The sound input cannot be used.")?;
    let rate = cfg.sample_rate().0;
    if working_rate(rate) != rate {
        return Err("The sound input runs at an unusual speed; choose 44.1 to 96 kHz in the system's sound settings.".into());
    }
    let channels = cfg.channels() as usize;
    let used = channels.min(2);
    let (mut to, mut queue) = rtrb::RingBuffer::<[f32; 2]>::new(rate as usize / 2);
    let mut take = move |a: f32, b: f32| {
        let _ = to.push([a, b]);
    };
    let format = cfg.sample_format();
    let conf: cpal::StreamConfig = cfg.into();
    macro_rules! build {
        ($t:ty, $conv:expr) => {
            device.build_input_stream(
                &conf,
                move |data: &[$t], _: &cpal::InputCallbackInfo| {
                    for f in data.chunks_exact(channels) {
                        take($conv(f[0]), $conv(f[used - 1]));
                    }
                },
                |_| {},
                None,
            )
        };
    }
    let input = match format {
        SampleFormat::F32 => build!(f32, |x: f32| if x.is_finite() { x } else { 0.0 }),
        SampleFormat::I16 => build!(i16, |x: i16| x as f32 / 32768.0),
        _ => build!(i32, |x: i32| (x as f64 / 2147483648.0) as f32),
    }
    .map_err(|e| bad(e.to_string()))?;
    let mut out = open_output(rate, 0.12, shared)?;
    let mut conv = Converter::new(rate, out.rate);
    let mut engine = Engine::new(rate, used, shared);
    input.play().map_err(|e| bad(e.to_string()))?;
    // A little silence first, so small hiccups do not cause gaps.
    for _ in 0..out.rate / 40 {
        let _ = out.queue.push([0.0; 2]);
    }
    loop {
        if let Ok(c) = rx.try_recv() {
            return Ok(Some(c));
        }
        if queue.slots() < BLOCK {
            std::thread::sleep(Duration::from_millis(2));
            continue;
        }
        let mut block = vec![Vec::with_capacity(BLOCK); used];
        for _ in 0..BLOCK {
            let f = queue.pop().unwrap_or([0.0; 2]);
            for (c, b) in block.iter_mut().enumerate() {
                b.push(f[c]);
            }
        }
        engine.run(&mut block, shared);
        for i in 0..BLOCK {
            conv.push([block[0][i], block[used - 1][i]], |v| {
                let _ = out.queue.push(v);
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Needs a pretend sound card, so it only runs on request (`cargo test -- --ignored`): VC_SOUND_TEST is a folder with
    /// in.wav, and an ALSA configuration (ALSA_CONFIG_PATH) has a default device that writes to out.raw there.
    #[test]
    #[ignore]
    fn plays_the_same_sound_it_saves() {
        let dir = std::path::PathBuf::from(std::env::var_os("VC_SOUND_TEST").unwrap());
        let lib = Arc::new(Library::open(std::env::var_os("VC_MODELS").unwrap().as_ref()).unwrap());
        let (clip, _) = Clip::open(&dir.join("in.wav")).unwrap();
        let clip = Arc::new(clip);
        let mut s = Settings::default();
        s.noise.amount = 100.0;
        s.reverb.amount = 70.0;
        let player = Player::new();
        *player.shared.settings.lock().unwrap() = s;
        *player.shared.library.lock().unwrap() = Some(lib.clone());
        let finish = |limit: u64| {
            let t = std::time::Instant::now();
            while player.state() != State::Stopped && t.elapsed().as_secs() < limit {
                std::thread::sleep(Duration::from_millis(10));
            }
            assert_eq!(*player.shared.trouble.lock().unwrap(), None);
        };
        *player.shared.heard.lock().unwrap() = vec![-1.0; clip.len().div_ceil(PEAK_STEP)];
        player.send(Cmd::Play(clip.clone(), 0));
        finish(40);
        assert_eq!(player.state(), State::Stopped);
        assert!(player.shared.heard.lock().unwrap().iter().all(|v| *v >= 0.0));
        std::fs::rename(dir.join("out.raw"), dir.join("played.raw")).unwrap();
        crate::rack::clean(&clip, &s, &lib, &Default::default()).unwrap().save(&dir.join("saved.wav"), crate::audio::Depth::Float32).unwrap();
        player.send(Cmd::Live);
        finish(4);
        assert_eq!(player.state(), State::Live);
        player.send(Cmd::Stop);
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(player.state(), State::Stopped);
    }
}
