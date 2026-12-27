//! Opening sound files, changing their sample rate when needed, and saving WAV files.

use crate::dsp::{MAX_RATE, MIN_RATE};
use std::path::Path;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::{MediaSource, MediaSourceStream};
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

#[derive(Clone, Default)]
pub struct Clip {
    pub rate: u32,
    /// One or two channels of equal length.
    pub ch: Vec<Vec<f32>>,
}

pub const EXTENSIONS: [&str; 10] = ["wav", "flac", "mp3", "ogg", "m4a", "aac", "aif", "aiff", "caf", "mka"];

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Depth {
    Bits16,
    Bits24,
    Float32,
}

impl Clip {
    pub fn len(&self) -> usize {
        self.ch.first().map_or(0, |c| c.len())
    }
    pub fn seconds(&self) -> f64 {
        self.len() as f64 / self.rate.max(1) as f64
    }

    /// Opens a file. Also returns a remark when the sound had to be adapted.
    pub fn open(path: &Path) -> Result<(Clip, Option<String>), String> {
        let file = std::fs::File::open(path).map_err(|e| format!("Could not open the file: {e}"))?;
        Self::read(Box::new(file), path.extension().and_then(|e| e.to_str()))
    }

    pub fn read(source: Box<dyn MediaSource>, extension: Option<&str>) -> Result<(Clip, Option<String>), String> {
        let mut hint = Hint::new();
        if let Some(e) = extension {
            hint.with_extension(e);
        }
        let unknown = |_| "This file is not a sound format the app understands.".to_string();
        let stream = MediaSourceStream::new(source, Default::default());
        let gapless = FormatOptions { enable_gapless: true, ..Default::default() };
        let mut format =
            symphonia::default::get_probe().format(&hint, stream, &gapless, &MetadataOptions::default()).map_err(unknown)?.format;
        let track = format.default_track().ok_or("There is no sound in this file.")?;
        let id = track.id;
        let mut decoder = symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default()).map_err(unknown)?;
        let mut clip = Clip::default();
        let mut sources = 0;
        loop {
            let packet = match format.next_packet() {
                Ok(p) => p,
                Err(Error::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(Error::ResetRequired) => break,
                Err(e) if clip.len() == 0 => return Err(format!("Could not read the sound: {e}")),
                Err(_) => break,
            };
            if packet.track_id() != id {
                continue;
            }
            let audio = match decoder.decode(&packet) {
                Ok(a) => a,
                Err(Error::DecodeError(_)) => continue, // skip a damaged piece
                Err(e) => return Err(format!("Could not read the sound: {e}")),
            };
            let spec = *audio.spec();
            let count = spec.channels.count();
            if clip.ch.is_empty() {
                clip.rate = spec.rate;
                sources = count;
                clip.ch = vec![vec![]; count.clamp(1, 2)];
            }
            if count == 0 || count != sources || spec.rate != clip.rate {
                continue;
            }
            let mut buf = SampleBuffer::<f32>::new(audio.capacity() as u64, spec);
            buf.copy_interleaved_ref(audio);
            for frame in buf.samples().chunks_exact(count) {
                for (c, s) in clip.ch.iter_mut().zip(frame) {
                    c.push(if s.is_finite() { *s } else { 0.0 });
                }
            }
        }
        if clip.len() == 0 || clip.rate == 0 {
            return Err("There is no sound in this file.".into());
        }
        let mut notes = vec![];
        if sources > 2 {
            notes.push("only the first two channels are used".to_string());
        }
        let wanted = working_rate(clip.rate);
        if wanted != clip.rate {
            notes.push(format!("converted from {} to {} for cleaning", khz(clip.rate), khz(wanted)));
            clip = clip.resampled(wanted);
        }
        Ok((clip, if notes.is_empty() { None } else { Some(notes.join("; ")) }))
    }

    pub fn save(&self, path: &Path, depth: Depth) -> Result<(), String> {
        let bad = |e: hound::Error| format!("Could not save the file: {e}");
        let (bits, format) = match depth {
            Depth::Bits16 => (16, hound::SampleFormat::Int),
            Depth::Bits24 => (24, hound::SampleFormat::Int),
            Depth::Float32 => (32, hound::SampleFormat::Float),
        };
        let spec = hound::WavSpec { channels: self.ch.len() as u16, sample_rate: self.rate, bits_per_sample: bits, sample_format: format };
        let mut w = hound::WavWriter::create(path, spec).map_err(bad)?;
        for i in 0..self.len() {
            for c in &self.ch {
                match depth {
                    Depth::Float32 => w.write_sample(c[i]).map_err(bad)?,
                    _ => {
                        let top = (1i64 << (bits - 1)) as f64;
                        w.write_sample((c[i] as f64 * top).round().clamp(-top, top - 1.0) as i32).map_err(bad)?
                    }
                }
            }
        }
        w.finalize().map_err(bad)
    }

    pub fn peak(&self) -> f32 {
        self.ch.iter().flatten().fold(0.0, |m, s| m.max(s.abs()))
    }

    pub fn resampled(&self, to: u32) -> Clip {
        if to == self.rate {
            return self.clone();
        }
        Clip { rate: to, ch: self.ch.iter().map(|c| resample(c, self.rate, to)).collect() }
    }
}

/// The networks were made for 44.1–96 kHz sound; anything else is converted first.
pub fn working_rate(rate: u32) -> u32 {
    if rate < MIN_RATE {
        48_000
    } else {
        rate.min(MAX_RATE)
    }
}

pub fn khz(rate: u32) -> String {
    format!("{} kHz", rate as f32 / 1000.0)
}

/// Windowed-sinc conversion with a table of filter positions.
fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    fn gcd(a: u64, b: u64) -> u64 {
        if b == 0 {
            a
        } else {
            gcd(b, a % b)
        }
    }
    let g = gcd(from as u64, to as u64);
    let (up, down) = (to as u64 / g, from as u64 / g);
    let cut = (to as f64 / from as f64).min(1.0) * 0.95;
    let half = (32.0 / cut).ceil() as i64;
    let phases = up.min(4096);
    let table: Vec<Vec<f32>> = (0..phases)
        .map(|p| {
            let frac = p as f64 / phases as f64;
            let row: Vec<f64> = (-half + 1..=half)
                .map(|k| {
                    let t = k as f64 - frac;
                    let r = t / half as f64;
                    let window = if r.abs() < 1.0 { 0.42 + 0.5 * (std::f64::consts::PI * r).cos() + 0.08 * (2.0 * std::f64::consts::PI * r).cos() } else { 0.0 };
                    let a = std::f64::consts::PI * t * cut;
                    window * cut * if a.abs() < 1e-9 { 1.0 } else { a.sin() / a }
                })
                .collect();
            let sum: f64 = row.iter().sum();
            row.iter().map(|v| (v / sum) as f32).collect()
        })
        .collect();
    let n = (x.len() as u64 * up).div_ceil(down);
    (0..n)
        .map(|i| {
            let at = i * down;
            let base = (at / up) as i64;
            let row = &table[((at % up) * phases / up) as usize];
            row.iter().zip(base - half + 1..).map(|(w, k)| if k >= 0 { w * x.get(k as usize).copied().unwrap_or(0.0) } else { 0.0 }).sum()
        })
        .collect()
}
