//! Voice Cleaner: removes background noise and room echo from recordings and live sound.
//!
//! voice-cleaner [file]                       open the window (with a recording)
//!   --models <folder or zip>                 where the listening models are (repeat it for two places)
//!   --example                                open the built-in example
//!   --play                                   start playing at once
//!   --mute                                   with the volume at zero
//!   --set reverb=70,noise=100,...            starting settings
//!   --small                                  start at the smallest size
//!   --screenshot <file.png>                  save a picture of the window and exit
//! voice-cleaner clean <in> <out.wav> [reverb=70 reverb-model=dialogue1 mode=0 presence=50
//!                     noise=100 noise-model=broad1 double=0 width=100] [--models <..>]
#![cfg_attr(windows, windows_subsystem = "windows")]

use std::path::PathBuf;
use voice_cleaner::models::{Library, NetId};
use voice_cleaner::rack::{self, Settings};
use voice_cleaner::{audio, dsp, find_models, presets, ui, widgets, Options};

fn main() {
    if let Err(e) = run(std::env::args().skip(1).collect()) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

fn run(args: Vec<String>) -> Result<(), String> {
    let mut o = Options { frames: 120, ..Default::default() };
    let mut plain = vec![];
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        let mut value = || it.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--models" => o.models.push(value()?.into()),
            "--example" => o.example = true,
            "--play" => o.play = true,
            "--mute" => o.mute = true,
            "--screenshot" => o.screenshot = Some(value()?.into()),
            "--frames" => o.frames = value()?.parse().map_err(|_| "--frames needs a number")?,
            "--small" => o.small = true,
            "--set" => {
                let mut s = Settings::default();
                for part in value()?.split(',') {
                    setting(&mut s, part)?;
                }
                o.settings = Some(s);
            }
            _ => plain.push(a),
        }
    }
    if plain.first().is_some_and(|p| p == "clean") {
        return clean(&plain[1..], o.models);
    }
    o.file = plain.first().map(PathBuf::from);
    window(o)
}

fn setting(s: &mut Settings, part: &str) -> Result<(), String> {
    let (name, value) = part.split_once('=').ok_or(format!("\"{part}\" should look like name=value"))?;
    let number = || value.parse::<f32>().ok().filter(|v| (0.0..=100.0).contains(v)).ok_or(format!("{name} needs a number from 0 to 100"));
    let net = |list: [NetId; 3]| {
        let plain = |t: &str| t.to_lowercase().replace([' ', '-'], "");
        list.into_iter().find(|n| plain(n.label()) == plain(value)).ok_or(format!("unknown model \"{value}\""))
    };
    match name {
        "reverb" => s.reverb.amount = number()?,
        "noise" => s.noise.amount = number()?,
        "presence" => s.reverb.presence = number()?,
        "width" => s.noise.width = number()?,
        "double" => s.noise.double = number()? > 0.0,
        "mode" => s.reverb.mode = *dsp::Mode::ALL.get(number()? as usize).ok_or("mode goes from 0 to 3")?,
        "reverb-model" => s.reverb.net = net(NetId::REVERB)?,
        "noise-model" => s.noise.net = net(NetId::NOISE)?,
        "reverb-on" => s.reverb.on = number()? > 0.0,
        "noise-on" => s.noise.on = number()? > 0.0,
        _ => return Err(format!("unknown setting \"{name}\"")),
    }
    Ok(())
}

fn clean(a: &[String], models: Vec<PathBuf>) -> Result<(), String> {
    let [input, output, rest @ ..] = a else { return Err("use: clean <in> <out.wav> [noise=100 …]".into()) };
    let mut s = Settings::default();
    for part in rest {
        setting(&mut s, part)?;
    }
    s.reverb.on &= s.reverb.amount > 0.0;
    s.noise.on &= s.noise.amount > 0.0;
    let lib = if models.is_empty() { find_models(&presets::Memory::load()) } else { models.iter().try_fold(Library::default(), |l, p| l.with(p, None))? };
    if lib.is_empty() {
        return Err("Say where the models are with --models <folder or zip>".into());
    }
    let wanted = [s.reverb.on, s.noise.on];
    if (0..2).any(|p| wanted[p]) && !(0..2).any(|p| wanted[p] && lib.has_part(p)) {
        return Err(lib.gap().unwrap_or_default());
    }
    if let Some(gap) = lib.gap().filter(|_| wanted[0] && wanted[1]) {
        eprintln!("{gap}");
    }
    let (clip, note) = audio::Clip::open(input.as_ref())?;
    let start = std::time::Instant::now();
    let out = rack::clean(&clip, &s, &lib, &Default::default())?;
    let took = start.elapsed().as_secs_f64();
    out.save(output.as_ref(), audio::Depth::Float32)?;
    println!("{:.1} s of sound at {} cleaned in {took:.1} s {}", clip.seconds(), audio::khz(clip.rate), note.unwrap_or_default());
    Ok(())
}

fn window(o: Options) -> Result<(), String> {
    let quiet = o.screenshot.is_some();
    if quiet && cfg!(target_os = "linux") && std::env::var_os("DISPLAY").is_some() {
        // A Wayland desktop stops drawing hidden windows; the X11 way in keeps going.
        std::env::remove_var("WAYLAND_DISPLAY");
        std::env::remove_var("WAYLAND_SOCKET");
    }
    let mut view = eframe::egui::ViewportBuilder::default()
        .with_title("Voice Cleaner")
        .with_app_id("voice-cleaner")
        .with_inner_size(if o.small { [1020.0, 660.0] } else { [1180.0, 760.0] })
        .with_min_inner_size([1020.0, 660.0])
        .with_drag_and_drop(true)
        .with_icon(widgets::icon());
    if quiet {
        view = view.with_active(false);
        if cfg!(windows) {
            view = view.with_window_level(eframe::egui::WindowLevel::AlwaysOnBottom);
        }
    }
    let mut native = eframe::NativeOptions { viewport: view, ..Default::default() };
    // Never wait for the screen, which may be off or locked while the picture is taken.
    native.glow_options.vsync = !quiet;
    #[cfg(target_os = "macos")]
    if quiet {
        use eframe::winit::platform::macos::EventLoopBuilderExtMacOS;
        native.event_loop_builder = Some(Box::new(|b| {
            b.with_activate_ignoring_other_apps(false);
        }));
    }
    eframe::run_native("Voice Cleaner", native, Box::new(move |cc| Ok(Box::new(ui::App::new(&cc.egui_ctx, o))))).map_err(|e| e.to_string())
}
