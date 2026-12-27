//! Cleaning inside a music program. The program asks for sound in small, urgent pieces,
//! while the network works in larger bursts. So a helper thread does the cleaning, and
//! the sound comes back a little later, always by the same amount.

use crate::player::{Engine, Shared};
use crate::rack::Settings;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Samples that travel to the helper together.
const SIZE: usize = 256;
type Sound = [[f32; SIZE]; 2];

struct Job {
    number: u64,
    /// Forget everything heard before this piece.
    fresh: bool,
    settings: Settings,
    original: bool,
    sound: Sound,
}

struct Done {
    number: u64,
    sound: Sound,
}

pub struct Stream {
    to: rtrb::Producer<Job>,
    from: rtrb::Consumer<Done>,
    helper: Option<std::thread::JoinHandle<()>>,
    quit: Arc<AtomicBool>,
    shared: Arc<Shared>,
    /// Pieces the helper may be behind.
    slack: u64,
    delay: usize,
    filling: Sound,
    giving: Sound,
    pos: usize,
    number: u64,
    start: u64,
    fresh: bool,
    early: Option<Done>,
}

impl Stream {
    /// `most` is the largest number of samples the program asks for at once.
    pub fn new(rate: u32, channels: usize, most: usize, settings: Settings, original: bool, shared: Arc<Shared>) -> Self {
        // One step between two frames is enough time for the network.
        let engine_delay = crate::dsp::frame_length(rate);
        let slack = (engine_delay / 2 / SIZE - 1) as u64;
        let room = slack as usize + most / SIZE + 64;
        let (to, jobs) = rtrb::RingBuffer::new(room);
        let (done, from) = rtrb::RingBuffer::new(room);
        let quit = Arc::new(AtomicBool::new(false));
        let (q, s) = (quit.clone(), shared.clone());
        let helper = std::thread::Builder::new().name("voice-cleaner".into()).spawn(move || help(jobs, done, q, s, rate, channels, settings, original)).ok();
        Self {
            to,
            from,
            helper,
            quit,
            shared,
            slack,
            delay: engine_delay * 2 + (slack as usize + 1) * SIZE,
            filling: [[0.0; SIZE]; 2],
            giving: [[0.0; SIZE]; 2],
            pos: 0,
            number: 0,
            start: 0,
            fresh: true,
            early: None,
        }
    }

    /// The sound comes out this many samples later than it went in.
    pub fn delay(&self) -> usize {
        self.delay
    }

    /// Start again from silence. Safe to call from the sound thread.
    pub fn reset(&mut self) {
        self.filling = [[0.0; SIZE]; 2];
        self.giving = [[0.0; SIZE]; 2];
        self.pos = 0;
        self.start = self.number;
        self.fresh = true;
        self.early = None;
    }

    /// Replaces the sound with the cleaned sound. `patience` is how long this may wait
    /// for the helper in total.
    pub fn process(&mut self, sound: &mut [&mut [f32]], settings: Settings, original: bool, patience: Duration) {
        let len = sound.first().map_or(0, |c| c.len());
        let until = Instant::now() + patience;
        let mut at = 0;
        while at < len {
            let n = (SIZE - self.pos).min(len - at);
            for (c, s) in sound.iter_mut().take(2).enumerate() {
                let part = &mut s[at..at + n];
                self.filling[c][self.pos..self.pos + n].copy_from_slice(part);
                part.copy_from_slice(&self.giving[c][self.pos..self.pos + n]);
            }
            at += n;
            self.pos += n;
            if self.pos == SIZE {
                self.pos = 0;
                self.turn(settings, original, until);
            }
        }
    }

    fn turn(&mut self, settings: Settings, original: bool, until: Instant) {
        let mut job = Job { number: self.number, fresh: self.fresh, settings, original, sound: self.filling };
        for c in &mut job.sound {
            c.iter_mut().filter(|v| !v.is_finite()).for_each(|v| *v = 0.0);
        }
        // A piece that gets lost must not swallow the fresh start.
        self.fresh = loop {
            match self.to.push(job) {
                Ok(()) => break false,
                Err(rtrb::PushError::Full(back)) => job = back,
            }
            if !self.wait(until) {
                break self.fresh;
            }
        };
        let wanted = (self.number + 1).checked_sub(self.slack + 1).filter(|w| *w >= self.start);
        self.number += 1;
        self.giving = [[0.0; SIZE]; 2];
        let Some(wanted) = wanted else {
            while self.from.peek().is_ok_and(|d| d.number < self.start) {
                let _ = self.from.pop();
            }
            return;
        };
        loop {
            match self.early.take().or_else(|| self.from.pop().ok()) {
                Some(d) if d.number == wanted => {
                    self.giving = d.sound;
                    return;
                }
                Some(d) if d.number > wanted => {
                    self.early = Some(d);
                    return;
                }
                Some(_) => {}
                None => {
                    if !self.wait(until) {
                        self.shared.gaps.fetch_add(1, Relaxed);
                        return;
                    }
                }
            }
        }
    }

    /// Lets the helper go on for a moment; false once there is no more time.
    fn wait(&self, until: Instant) -> bool {
        let Some(h) = self.helper.as_ref().filter(|h| !h.is_finished()) else { return false };
        h.thread().unpark();
        if Instant::now() >= until {
            return false;
        }
        std::thread::sleep(Duration::from_micros(100));
        true
    }

    /// Wakes the helper; called once after every round of sound.
    pub fn wake(&self) {
        if let Some(h) = &self.helper {
            h.thread().unpark();
        }
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // The helper must be gone before the program may unload the plugin.
        self.quit.store(true, Relaxed);
        if let Some(h) = self.helper.take() {
            h.thread().unpark();
            let _ = h.join();
        }
    }
}

/// Finds the listening models the way the window does, unless they are already open.
fn find_models(shared: &Shared) {
    if shared.library.lock().unwrap().is_some() {
        return;
    }
    let found = crate::find_models(&crate::presets::Memory::load());
    if !found.is_empty() {
        *shared.library.lock().unwrap() = Some(Arc::new(found));
    }
}

#[allow(clippy::too_many_arguments)]
fn help(
    mut jobs: rtrb::Consumer<Job>,
    mut done: rtrb::Producer<Done>,
    quit: Arc<AtomicBool>,
    shared: Arc<Shared>,
    rate: u32,
    channels: usize,
    settings: Settings,
    original: bool,
) {
    find_models(&shared);
    let mut engine = Engine::with(rate, channels, settings, original, &shared);
    // Load the chosen networks before the first sound arrives.
    if let Err(e) = engine.rack.set(&settings, engine.lib.as_deref()) {
        shared.complain(e);
    }
    let mut block = vec![vec![0.0f32; SIZE]; channels];
    let mut quiet = 0;
    while !quit.load(Relaxed) {
        let Ok(job) = jobs.pop() else {
            std::thread::park_timeout(Duration::from_millis(20));
            quiet += 1;
            if quiet == 15 {
                // The program stopped playing: let the graphs come to rest.
                let mut v = shared.views.lock().unwrap();
                let v = &mut *v;
                for s in [&mut v.0, &mut v.1] {
                    s.before.fill(0.0);
                    s.after.fill(0.0);
                }
            }
            continue;
        };
        quiet = 0;
        if job.fresh {
            engine.clear(job.settings, job.original);
        }
        // Another place for the models may have been chosen in the window.
        engine.follow_models(&shared);
        for (b, s) in block.iter_mut().zip(&job.sound) {
            b.copy_from_slice(s);
        }
        engine.run_with(&mut block, job.settings, job.original, &shared);
        let mut out = Done { number: job.number, sound: [[0.0; SIZE]; 2] };
        for (o, b) in out.sound.iter_mut().zip(&block) {
            o.copy_from_slice(b);
        }
        // Full only when nobody listens any more; the sound thread copes with a missing piece.
        let _ = done.push(out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::Clip;
    use crate::models::Library;
    use std::path::Path;

    fn clip() -> Clip {
        let bytes: &[u8] = include_bytes!("../assets/example.wav");
        Clip::read(Box::new(std::io::Cursor::new(bytes)), Some("wav")).unwrap().0
    }

    fn feed(s: &mut Stream, x: &[Vec<f32>], sizes: &[usize], cfg: Settings, original: bool) -> Vec<Vec<f32>> {
        let mut out = x.to_vec();
        let (mut at, mut k) = (0, 0);
        while at < out[0].len() {
            let n = sizes[k % sizes.len()].min(out[0].len() - at);
            let mut part: Vec<&mut [f32]> = out.iter_mut().map(|c| &mut c[at..at + n]).collect();
            s.process(&mut part, cfg, original, Duration::from_secs(20));
            s.wake();
            at += n;
            k += 1;
        }
        out
    }

    /// The plugin must give exactly what the program saves, only later, whatever
    /// the size of the pieces it is asked for, and again after a fresh start.
    #[test]
    fn plugin_sounds_like_the_program() {
        let _quiet = crate::QUIET.read().unwrap_or_else(|e| e.into_inner());
        let Some(place) = std::env::var_os("VC_MODELS") else { return };
        let lib = Arc::new(Library::open(Path::new(&place)).unwrap());
        let mut c = clip();
        // Two different sides.
        let right = c.ch[0].iter().enumerate().map(|(i, v)| v * 0.6 + c.ch[0][i.saturating_sub(40)] * 0.2).collect();
        c.ch = vec![c.ch[0].clone(), right];
        c.ch.iter_mut().for_each(|c| c.truncate(48_000 * 4));
        let mut cfg = Settings::default();
        cfg.noise.amount = 100.0;
        cfg.reverb.amount = 80.0;
        let want = crate::rack::clean(&c, &cfg, &lib, &Default::default()).unwrap();
        let shared = Shared::new();
        *shared.library.lock().unwrap() = Some(lib);
        let mut s = Stream::new(c.rate, 2, 4096, cfg, false, shared.clone());
        let d = s.delay();
        let mut x = c.ch.clone();
        x.iter_mut().for_each(|c| c.resize(c.len() + d, 0.0));
        for sizes in [&[64usize][..], &[1, 511, 77, 4096, 300], &[2048]] {
            let y = feed(&mut s, &x, sizes, cfg, false);
            for (a, b) in y.iter().zip(&want.ch) {
                // Filtering smears a trace of sound to just before its start, but no earlier.
                assert!(a[..d - 2 * crate::dsp::frame_length(c.rate)].iter().all(|v| *v == 0.0), "sound before its time");
                let worst = a[d..].iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
                assert!(worst < 1e-6, "{sizes:?}: {worst}");
            }
            s.reset();
        }
        // The original must come through untouched, at the same moment.
        let y = feed(&mut s, &x, &[128], cfg, true);
        let worst = y[0][d..].iter().zip(&c.ch[0]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(worst < 1e-6, "original: {worst}");
        assert_eq!(shared.gaps.load(Relaxed), 0);
        assert!(shared.trouble.lock().unwrap().is_none());
    }

    /// Asked in real time for small pieces, the helper must always be ready in time.
    #[test]
    fn plugin_keeps_up() {
        let _quiet = crate::QUIET.write().unwrap_or_else(|e| e.into_inner());
        let Some(place) = std::env::var_os("VC_MODELS") else { return };
        let shared = Shared::new();
        *shared.library.lock().unwrap() = Some(Arc::new(Library::open(Path::new(&place)).unwrap()));
        let mut cfg = Settings::default();
        cfg.noise.amount = 100.0;
        cfg.reverb.amount = 100.0;
        let c = clip();
        let mut s = Stream::new(c.rate, 1, 64, cfg, false, shared.clone());
        std::thread::sleep(Duration::from_millis(800));
        let begin = Instant::now();
        for (i, x) in c.ch[0].chunks_exact(64).take(48_000 * 4 / 64).enumerate() {
            let due = Duration::from_secs_f64(i as f64 * 64.0 / c.rate as f64);
            std::thread::sleep(due.saturating_sub(begin.elapsed()));
            let mut x = x.to_vec();
            s.process(&mut [&mut x[..]], cfg, false, Duration::ZERO);
            s.wake();
        }
        assert_eq!(shared.gaps.load(Relaxed), 0);
    }
}
