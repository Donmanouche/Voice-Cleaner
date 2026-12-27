//! The two cleaning stages. Each one cuts the sound into short overlapping frames, asks
//! a trained network how much of every frequency is voice, turns the answer into a
//! volume for that frequency, and puts the frames back together.

use crate::models::{Model, NetId, BINS};
use crate::nn::{Memory, Res};
use realfft::num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub const MIN_RATE: u32 = 44_100;
pub const MAX_RATE: u32 = 96_000;

/// The network sees its frequencies in a rotated order.
const INPUT_SHIFT: usize = 50;
const OUTPUT_SHIFT: usize = 39;
const RATE_FOR_LONG_FRAMES: u32 = 64_000;
const TOP_BINS: usize = 5;
const FADE_MS: f64 = 20.0;

// Presence: eight bands that give back the voice colour lost with the reverb.
const EDGES: [f64; 9] = [80.0, 120.0, 200.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 10000.0];
const BOOST_DB: [f32; 8] = [0.0, 4.0, 1.0, 1.0, 1.0, 3.0, 4.0, 4.0];
const LIMIT_DB: f32 = 20.0;
const SQUASH_DB: [f32; 3] = [18.0, 20.0, 25.2];
const PRESENCE_MS: f64 = 381.0;
const PRESENCE_FLOOR: f32 = 0.001;
const BLEND: usize = 4;

#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct NoiseCfg {
    pub on: bool,
    /// Main knob, 0–100.
    pub amount: f32,
    pub net: NetId,
    /// Analyse left and right separately instead of together.
    pub double: bool,
    /// 100 keeps the stereo picture, 0 gives mono.
    pub width: f32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum Mode {
    SingleStereo,
    DoubleMono,
    DoubleStereo,
    SingleMono,
}

impl Mode {
    pub const ALL: [Mode; 4] = [Mode::SingleStereo, Mode::DoubleMono, Mode::DoubleStereo, Mode::SingleMono];
    pub fn label(self) -> &'static str {
        match self {
            Mode::SingleStereo => "Single / Stereo",
            Mode::DoubleMono => "Double / Mono",
            Mode::DoubleStereo => "Double / Stereo",
            Mode::SingleMono => "Single / Mono",
        }
    }
    pub fn double(self) -> bool {
        matches!(self, Mode::DoubleMono | Mode::DoubleStereo)
    }
    pub fn mono(self) -> bool {
        matches!(self, Mode::DoubleMono | Mode::SingleMono)
    }
}

#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct ReverbCfg {
    pub on: bool,
    /// Main knob, 0–100.
    pub amount: f32,
    pub net: NetId,
    pub mode: Mode,
    /// 0 = off, 50 = matches the original colour, 100 = extra closeness.
    pub presence: f32,
}

impl Default for NoiseCfg {
    fn default() -> Self {
        Self { on: true, amount: 0.0, net: NetId::Broad1, double: false, width: 100.0 }
    }
}

impl Default for ReverbCfg {
    fn default() -> Self {
        Self { on: true, amount: 0.0, net: NetId::Dialogue1, mode: Mode::SingleStereo, presence: 50.0 }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Job {
    Noise(NoiseCfg),
    Reverb(ReverbCfg),
}

impl Job {
    pub fn on(&self) -> bool {
        match self {
            Job::Noise(c) => c.on,
            Job::Reverb(c) => c.on,
        }
    }
    pub fn net(&self) -> NetId {
        match self {
            Job::Noise(c) => c.net,
            Job::Reverb(c) => c.net,
        }
    }
    fn double(&self) -> bool {
        match self {
            Job::Noise(c) => c.double,
            Job::Reverb(c) => c.mode.double(),
        }
    }
    fn width(&self) -> f64 {
        match self {
            Job::Noise(c) => (c.width as f64 / 100.0).clamp(0.0, 1.0),
            Job::Reverb(c) => {
                if c.mode.mono() {
                    0.0
                } else {
                    1.0
                }
            }
        }
    }
    /// How strongly the network's answer is applied, 0–1.
    pub fn strength(&self) -> f32 {
        match self {
            Job::Noise(c) => curve(&[0.0, 40.0, 100.0], &[0.0, 80.0, 100.0], c.amount) * 0.01,
            Job::Reverb(c) => {
                let linked = curve(&[0.0, 50.0, 100.0], &[0.0, 70.0, 100.0], c.amount);
                curve(&[0.0, 40.0, 100.0], &[0.0, 80.0, 100.0], linked) * 0.01
            }
        }
    }
}

/// Straight lines between points, flat outside them.
fn curve(x: &[f32], y: &[f32], v: f32) -> f32 {
    let v = v.clamp(x[0], x[x.len() - 1]);
    let i = (1..x.len() - 1).find(|&i| v <= x[i]).unwrap_or(x.len() - 1);
    y[i - 1] + (y[i] - y[i - 1]) * (v - x[i - 1]) / (x[i] - x[i - 1])
}

fn db(v: f32) -> f32 {
    10f32.powf(v / 20.0)
}

/// How much of the old value a smoother keeps per step.
fn keep(ms: f64, steps_per_second: f64) -> f64 {
    let t = ms * steps_per_second * 0.001;
    if t > 0.0 {
        (-1.0 / t).exp()
    } else {
        0.0
    }
}

/// Table of the inverse error function from −1 to 1 in steps of 0.001.
fn inverse_error_table() -> Vec<f32> {
    fn erf(x: f64) -> f64 {
        let (mut term, mut sum) = (x, x);
        for n in 1..200 {
            term *= -x * x / n as f64;
            sum += term / (2 * n + 1) as f64;
        }
        sum * 2.0 / std::f64::consts::PI.sqrt()
    }
    let solve = |p: f64| {
        let (mut lo, mut hi) = (0.0f64, 3.0f64);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if erf(mid) < p {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    };
    // The first entry is the value for 1 − 10⁻⁷; the last one repeats its neighbour.
    let start = 3.766_562_581_5;
    (0..=2000)
        .map(|i| {
            let p = (i as f64 - 1000.0) / 1000.0;
            (match i {
                0 => -start,
                2000 => solve(0.999),
                _ => solve(p.abs()) * p.signum(),
            }) as f32
        })
        .collect()
}

/// What the little graph shows: average level per frequency, before and after.
#[derive(Clone, Default)]
pub struct Spectrum {
    pub before: Vec<f32>,
    pub after: Vec<f32>,
    pub bin_hz: f32,
    pub frame: usize,
}

struct Channel {
    /// The last full frame of input.
    history: Vec<f32>,
    /// Finished sound being given out, and the tail that still needs the next frame.
    ready: Vec<f32>,
    tail: Vec<f32>,
    dry: Vec<f32>,
    memory: Memory,
    spectrum: Vec<Complex32>,
    level: Vec<f32>,
    answer: Vec<f32>,
    gain: Vec<f32>,
}

pub struct Stage {
    pub job: Job,
    model: Option<Arc<Model>>,
    frame: usize,
    hop: usize,
    pos: usize,
    window: Vec<f32>,
    fwd: Arc<dyn RealToComplex<f32>>,
    inv: Arc<dyn ComplexToReal<f32>>,
    scratch: Vec<f32>,
    ch: Vec<Channel>,
    table: Vec<f32>,
    input_scale: f32,
    // Presence
    edges: [usize; 9],
    presence_keep: f32,
    sum_in: [f32; 8],
    sum_out: [f32; 8],
    // Smooth switching
    fade_keep: f64,
    width: f64,
    wet: f64,
    asleep: bool,
    pub view: Spectrum,
    pub error: Option<String>,
}

/// Samples per frame, which is also the delay of one stage.
pub fn frame_length(rate: u32) -> usize {
    if rate < RATE_FOR_LONG_FRAMES {
        2048
    } else {
        4096
    }
}

impl Stage {
    pub fn new(rate: u32, channels: usize, job: Job) -> Self {
        let frame = frame_length(rate);
        let hop = frame / 2;
        let mut plan = RealFftPlanner::<f32>::new();
        let bins = hop + 1;
        let ch = (0..channels)
            .map(|_| Channel {
                history: vec![0.0; frame],
                ready: vec![0.0; hop],
                tail: vec![0.0; hop],
                dry: vec![0.0; hop],
                memory: Memory::default(),
                spectrum: vec![Complex32::default(); bins],
                level: vec![0.0; bins],
                answer: vec![0.0; BINS],
                gain: vec![1.0; bins],
            })
            .collect();
        Self {
            job,
            model: None,
            frame,
            hop,
            pos: 0,
            window: (0..frame).map(|i| (std::f32::consts::PI * (i as f32 + 0.5) / frame as f32).sin()).collect(),
            fwd: plan.plan_fft_forward(frame),
            inv: plan.plan_fft_inverse(frame),
            scratch: vec![0.0; frame],
            ch,
            table: inverse_error_table(),
            input_scale: db(if rate < 50_000 { -6.0 } else { -12.0 }),
            edges: EDGES.map(|f| ((f * frame as f64 / rate as f64) as usize).min(BINS)),
            presence_keep: keep(PRESENCE_MS, (rate as usize / hop) as f64) as f32,
            sum_in: [0.0; 8],
            sum_out: [0.0; 8],
            fade_keep: keep(FADE_MS, rate as f64),
            width: job.width(),
            wet: if job.on() { 1.0 } else { 0.0 },
            asleep: !job.on(),
            view: Spectrum { before: vec![0.0; bins], after: vec![0.0; bins], bin_hz: rate as f32 / frame as f32, frame },
            error: None,
        }
    }

    /// The sound comes out this many samples later than it went in.
    pub fn delay(&self) -> usize {
        self.frame
    }

    pub fn set(&mut self, job: Job, model: Option<Arc<Model>>) {
        let same = match (&self.model, &model) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        if !same {
            self.model = model;
            self.forget();
        }
        self.job = job;
    }

    /// Clears what the network remembers, like the plugins' reset button.
    pub fn forget(&mut self) {
        self.ch.iter_mut().for_each(|c| c.memory.reset());
        self.error = None;
    }

    /// Back to silence, as if just started with this job.
    pub fn clear(&mut self, job: Job) {
        self.forget();
        for c in &mut self.ch {
            for v in [&mut c.history, &mut c.ready, &mut c.tail, &mut c.dry] {
                v.fill(0.0);
            }
        }
        self.pos = 0;
        self.sum_in = [0.0; 8];
        self.sum_out = [0.0; 8];
        self.width = job.width();
        self.wet = if job.on() { 1.0 } else { 0.0 };
        self.asleep = !job.on();
    }

    pub fn process(&mut self, sound: &mut [Vec<f32>]) {
        let n = sound.first().map_or(0, |c| c.len());
        let (hop, k) = (self.hop, self.fade_keep);
        for i in 0..n {
            let (width_to, wet_to) = (self.job.width(), if self.job.on() { 1.0 } else { 0.0 });
            self.width = (self.width - width_to) * k + width_to;
            self.wet = (self.wet - wet_to) * k + wet_to;
            let p = self.pos;
            let mut dry = [0.0f32; 2];
            let mut wet = [0.0f32; 2];
            for (c, ch) in self.ch.iter_mut().enumerate() {
                wet[c] = ch.ready[p];
                dry[c] = ch.dry[p];
                // While this hop fills up, the previous hop waits in the first half.
                ch.history[hop + p] = sound[c][i];
            }
            if self.ch.len() == 2 {
                let (same, other) = ((1.0 + self.width) as f32 * 0.5, (1.0 - self.width) as f32 * 0.5);
                wet = [wet[0] * same + wet[1] * other, wet[1] * same + wet[0] * other];
            }
            let m = self.wet as f32;
            for c in 0..self.ch.len() {
                sound[c][i] = wet[c] * m + dry[c] * (1.0 - m);
            }
            self.pos += 1;
            if self.pos == hop {
                self.pos = 0;
                self.next_frame();
            }
        }
    }

    fn next_frame(&mut self) {
        let hop = self.hop;
        let idle = !self.job.on() && self.wet < 1e-4;
        for c in &mut self.ch {
            c.dry.copy_from_slice(&c.history[..hop]);
        }
        if idle {
            if !self.asleep {
                self.asleep = true;
                self.forget();
                for c in &mut self.ch {
                    c.tail.fill(0.0);
                    c.ready.fill(0.0);
                }
                self.view.before.fill(0.0);
                self.view.after.fill(0.0);
            }
        } else {
            self.asleep = false;
            for c in &mut self.ch {
                for ((s, h), w) in self.scratch.iter_mut().zip(&c.history).zip(&self.window) {
                    *s = h * w;
                }
                // The sizes always match, so the transform cannot fail.
                let _ = self.fwd.process(&mut self.scratch, &mut c.spectrum);
                for (l, s) in c.level.iter_mut().zip(&c.spectrum) {
                    *l = (s.re * s.re + s.im * s.im).sqrt();
                }
            }
            if let Err(e) = self.gains() {
                self.error = Some(e);
                self.ch.iter_mut().for_each(|c| c.gain.fill(1.0));
            }
            let scale = 1.0 / self.frame as f32;
            for c in &mut self.ch {
                for (s, g) in c.spectrum.iter_mut().zip(&c.gain) {
                    *s *= *g;
                }
                c.spectrum[0].im = 0.0;
                c.spectrum[hop].im = 0.0;
                let _ = self.inv.process(&mut c.spectrum, &mut self.scratch);
                for i in 0..hop {
                    c.ready[i] = c.tail[i] + self.scratch[i] * self.window[i] * scale;
                    c.tail[i] = self.scratch[hop + i] * self.window[hop + i] * scale;
                }
            }
            let share = 1.0 / self.ch.len() as f32;
            for k in 0..=hop {
                self.view.before[k] = self.ch.iter().map(|c| c.level[k]).sum::<f32>() * share;
                self.view.after[k] = self.ch.iter().map(|c| c.level[k] * c.gain[k]).sum::<f32>() * share;
            }
        }
        for c in &mut self.ch {
            c.history.copy_within(hop.., 0);
        }
    }

    /// Asks the network about this frame and works out the volume of every frequency.
    fn gains(&mut self) -> Res<()> {
        let strength = self.job.strength();
        let Some(model) = self.model.clone() else {
            self.ch.iter_mut().for_each(|c| c.gain.fill(1.0));
            return Ok(());
        };
        let together = self.ch.len() == 2 && !self.job.double();
        let mut seen = [0.0f32; BINS];
        let mut raw = [0.0f32; BINS];
        for c in 0..self.ch.len() {
            if together && c == 1 {
                let (a, b) = self.ch.split_at_mut(1);
                b[0].answer.copy_from_slice(&a[0].answer);
                break;
            }
            for (j, s) in seen.iter_mut().enumerate() {
                let k = (j + INPUT_SHIFT) % BINS;
                let level = if together { (self.ch[0].level[k] + self.ch[1].level[k]) * 0.5 } else { self.ch[c].level[k] };
                *s = level * self.input_scale;
            }
            model.net.run(&seen, &mut self.ch[c].memory, &mut raw)?;
            for j in 0..BINS {
                let share = self.voice_share(raw[(j + OUTPUT_SHIFT) % BINS], model.mean[j], model.spread[j]);
                self.ch[c].answer[j] = share;
            }
        }
        let presence = match self.job {
            Job::Reverb(r) => Some(r.presence),
            Job::Noise(_) => None,
        };
        for c in 0..self.ch.len() {
            let mut lift = [1.0f32; BINS + 1];
            if let Some(p) = presence {
                self.presence(c, p, &mut lift);
            }
            let noise = presence.is_none();
            let ch = &mut self.ch[c];
            for k in 0..BINS {
                ch.gain[k] = 1.0 - strength + strength * ch.answer[k] * lift[k];
            }
            // Above the network's range, follow its highest few bands.
            let mut top = ch.gain[BINS - TOP_BINS..BINS].iter().sum::<f32>() / TOP_BINS as f32;
            if noise {
                top = top.min(1.0);
            }
            ch.gain[BINS..].fill(top);
        }
        Ok(())
    }

    /// Network answer (0–1) → voice-to-rest ratio → share of the sound that is voice.
    fn voice_share(&self, answer: f32, mean: f32, spread: f32) -> f32 {
        let at = (2.0 * answer).clamp(0.0, 2.0) * 1000.0;
        let i = (at as usize).min(1999);
        let t = self.table[i] + (self.table[i + 1] - self.table[i]) * (at - i as f32);
        let ratio = ((mean + spread * t) * std::f32::consts::LN_10 / 10.0).exp();
        if ratio.is_finite() {
            (ratio / (1.0 + ratio)).clamp(0.0, 1.0)
        } else {
            1.0
        }
    }

    fn presence(&mut self, c: usize, presence: f32, lift: &mut [f32; BINS + 1]) {
        let amount = (presence / 50.0).clamp(0.0, 1.0);
        let extra = (presence / 50.0).max(1.0) - 1.0;
        if amount <= 0.0 {
            return;
        }
        let ch = &self.ch[c];
        let limit = db(LIMIT_DB);
        let keep = self.presence_keep;
        let mut g = [1.0f32; 8];
        for b in 0..8 {
            let (lo, hi) = (self.edges[b], self.edges[b + 1]);
            let norm = 2.0 / (self.frame as f32 * (hi - lo).max(1) as f32);
            let before: f32 = ch.level[lo..hi].iter().sum::<f32>() * norm;
            let after: f32 = ch.level[lo..hi].iter().zip(&ch.answer[lo..hi]).map(|(l, a)| l * a).sum::<f32>() * norm;
            self.sum_in[b] = self.sum_in[b] * keep + before * (1.0 - keep);
            self.sum_out[b] = self.sum_out[b] * keep + after * (1.0 - keep);
            g[b] = (self.sum_in[b] + PRESENCE_FLOOR) / (self.sum_out[b] + PRESENCE_FLOOR) * amount + 1.0 - amount;
        }
        // The three highest bands bend towards the limit instead of running into it.
        for (b, t) in SQUASH_DB.iter().enumerate() {
            let t = db(-t);
            let v = (g[5 + b] - 1.0) / (limit - 1.0);
            g[5 + b] = (limit - 1.0) * (1.0 + t) * v / (t + v) + 1.0;
        }
        for b in 0..8 {
            g[b] = (g[b] * db(BOOST_DB[b] * extra)).min(limit);
            lift[self.edges[b]..self.edges[b + 1]].fill(g[b]);
        }
        // Soften the steps between neighbouring bands over a few frequencies.
        for b in 0..7 {
            let (lo, next) = (self.edges[b], self.edges[b + 1]);
            for (n, k) in (lo.max((next + 1).saturating_sub(BLEND))..next).enumerate() {
                let n = (n + 1) as f32;
                lift[k + (BLEND - 1) / 2] = ((BLEND as f32 - n) * g[b] + n * g[b + 1]) / BLEND as f32;
            }
        }
    }
}
