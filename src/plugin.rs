//! The same cleaning and the same two cards as a plugin for music programs (VST3 and CLAP).

use crate::dsp::{Mode, NoiseCfg, ReverbCfg, MAX_RATE, MIN_RATE};
use crate::models::NetId;
use crate::player::Shared;
use crate::rack::Settings;
use crate::stream::Stream;
use crate::ui::App;
use eframe::egui;
use nice_plug::context::gui::GuiContext;
use nice_plug::editor::dpi::LogicalSize;
use nice_plug::prelude::*;
use nice_plug_egui::{create_egui_editor, EguiEditor, EguiEditorState, EguiNiceSettings, NiceEguiApp, RepaintNotifier};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;
use std::time::Duration;

const WINDOW: LogicalSize<f32> = LogicalSize::new(1100.0, 500.0);
const SMALLEST: LogicalSize<f32> = LogicalSize::new(1020.0, 440.0);

/// Everything the music program can automate and remembers with its project.
/// The names in quotes must never change, or saved projects lose their settings.
#[derive(Params)]
pub struct Knobs {
    #[id = "bypass"]
    bypass: BoolParam,
    #[id = "echo_on"]
    echo_on: BoolParam,
    #[id = "echo"]
    echo: FloatParam,
    #[id = "echo_model"]
    echo_model: IntParam,
    #[id = "echo_mode"]
    echo_mode: IntParam,
    #[id = "presence"]
    presence: FloatParam,
    #[id = "noise_on"]
    noise_on: BoolParam,
    #[id = "noise"]
    noise: FloatParam,
    #[id = "noise_model"]
    noise_model: IntParam,
    #[id = "noise_double"]
    noise_double: BoolParam,
    #[id = "width"]
    width: FloatParam,
}

fn percent(name: &str, start: f32) -> FloatParam {
    FloatParam::new(name, start, FloatRange::Linear { min: 0.0, max: 100.0 }).with_step_size(0.1).with_unit(" %")
}

/// A choice from a short list, shown by name.
fn choice(name: &str, start: usize, names: Vec<&'static str>) -> IntParam {
    let list = names.clone();
    IntParam::new(name, start as i32, IntRange::Linear { min: 0, max: names.len() as i32 - 1 })
        .with_value_to_string(Arc::new(move |v| names.get(v as usize).unwrap_or(&"").to_string()))
        .with_string_to_value(Arc::new(move |t| list.iter().position(|n| n.eq_ignore_ascii_case(t.trim())).map(|i| i as i32)))
}

fn on_off(name: &str, start: bool) -> BoolParam {
    BoolParam::new(name, start)
        .with_value_to_string(Arc::new(|v| if v { "On" } else { "Off" }.to_string()))
        .with_string_to_value(Arc::new(|t| match t.trim().to_ascii_lowercase().as_str() {
            "on" => Some(true),
            "off" => Some(false),
            _ => None,
        }))
}

fn place<T: PartialEq>(list: &[T], v: T) -> usize {
    list.iter().position(|x| *x == v).unwrap_or(0)
}

impl Default for Knobs {
    fn default() -> Self {
        let s = Settings::default();
        Self {
            bypass: on_off("Bypass", false).make_bypass(),
            echo_on: on_off("Echo: on", s.reverb.on),
            echo: percent("Echo: removed", s.reverb.amount),
            echo_model: choice("Echo: listening model", place(&NetId::REVERB, s.reverb.net), NetId::REVERB.map(NetId::label).to_vec()),
            echo_mode: choice("Echo: analysis / result", place(&Mode::ALL, s.reverb.mode), Mode::ALL.map(Mode::label).to_vec()),
            presence: percent("Echo: presence", s.reverb.presence),
            noise_on: on_off("Noise: on", s.noise.on),
            noise: percent("Noise: removed", s.noise.amount),
            noise_model: choice("Noise: listening model", place(&NetId::NOISE, s.noise.net), NetId::NOISE.map(NetId::label).to_vec()),
            noise_double: on_off("Noise: double analysis", s.noise.double),
            width: percent("Noise: stereo width", s.noise.width),
        }
    }
}

impl Knobs {
    /// What the sound engine uses, including modulation by the music program.
    fn heard(&self) -> Settings {
        self.read(|p| p.value(), |p| p.value(), |p| p.value())
    }

    /// What the knobs stand at.
    fn shown(&self) -> Settings {
        // Rounded to the knobs' own steps, so presets are recognised.
        let round = |v: f32| (v * 10.0).round() / 10.0;
        self.read(|p| p.unmodulated_plain_value(), |p| p.unmodulated_plain_value(), move |p| round(p.unmodulated_plain_value()))
    }

    fn read(&self, b: impl Fn(&BoolParam) -> bool, i: impl Fn(&IntParam) -> i32, f: impl Fn(&FloatParam) -> f32) -> Settings {
        let pick = |p: &IntParam| i(p).max(0) as usize;
        Settings {
            reverb: ReverbCfg {
                on: b(&self.echo_on),
                amount: f(&self.echo).clamp(0.0, 100.0),
                net: NetId::REVERB[pick(&self.echo_model).min(2)],
                mode: Mode::ALL[pick(&self.echo_mode).min(3)],
                presence: f(&self.presence).clamp(0.0, 100.0),
            },
            noise: NoiseCfg {
                on: b(&self.noise_on),
                amount: f(&self.noise).clamp(0.0, 100.0),
                net: NetId::NOISE[pick(&self.noise_model).min(2)],
                double: b(&self.noise_double),
                width: f(&self.width).clamp(0.0, 100.0),
            },
        }
    }
}

/// Keeps the window's settings and the music program's parameters the same.
struct Link {
    knobs: Arc<Knobs>,
    /// Parameters as last seen, to notice when the music program moves one.
    seen: Settings,
    seen_bypass: bool,
    /// Knobs being moved right now; the music program is told when that ends.
    held: [bool; 11],
}

impl Link {
    fn new(knobs: Arc<Knobs>) -> Self {
        let seen = knobs.shown();
        let seen_bypass = knobs.bypass.unmodulated_plain_value();
        Self { knobs, seen, seen_bypass, held: [false; 11] }
    }

    /// Takes over what the music program changed, except for knobs in the person's hand.
    fn take(&mut self, now: Settings) -> Settings {
        let p = self.knobs.shown();
        let mut s = now;
        macro_rules! follow {
            ($($i:literal $a:ident . $b:ident),*) => {$(
                if p.$a.$b != self.seen.$a.$b && !self.held[$i] {
                    s.$a.$b = p.$a.$b;
                }
            )*};
        }
        follow!(0 reverb.on, 1 reverb.amount, 2 reverb.net, 3 reverb.mode, 4 reverb.presence);
        follow!(5 noise.on, 6 noise.amount, 7 noise.net, 8 noise.double, 9 noise.width);
        self.seen = p;
        s
    }

    /// Tells the music program what changed in the window between `was` and `now`.
    fn give(&mut self, set: &ParamSetter, was: Settings, now: Settings, pressed: bool) {
        let k = self.knobs.clone();
        let held = &mut self.held;
        macro_rules! tell {
            ($i:literal, $param:ident, $changed:expr, $value:expr) => {
                if $changed {
                    if !held[$i] {
                        held[$i] = true;
                        set.begin_set_parameter(&k.$param);
                    }
                    set.set_parameter(&k.$param, $value);
                }
                if held[$i] && !pressed {
                    held[$i] = false;
                    set.end_set_parameter(&k.$param);
                }
            };
        }
        let (a, b) = (was.reverb, now.reverb);
        tell!(0, echo_on, a.on != b.on, b.on);
        tell!(1, echo, a.amount != b.amount, b.amount);
        tell!(2, echo_model, a.net != b.net, place(&NetId::REVERB, b.net) as i32);
        tell!(3, echo_mode, a.mode != b.mode, place(&Mode::ALL, b.mode) as i32);
        tell!(4, presence, a.presence != b.presence, b.presence);
        let (a, b) = (was.noise, now.noise);
        tell!(5, noise_on, a.on != b.on, b.on);
        tell!(6, noise, a.amount != b.amount, b.amount);
        tell!(7, noise_model, a.net != b.net, place(&NetId::NOISE, b.net) as i32);
        tell!(8, noise_double, a.double != b.double, b.double);
        tell!(9, width, a.width != b.width, b.width);
    }

    fn bypass(&mut self, set: &ParamSetter, was: bool, now: bool) {
        if was != now {
            set.begin_set_parameter(&self.knobs.bypass);
            set.set_parameter(&self.knobs.bypass, now);
            set.end_set_parameter(&self.knobs.bypass);
        }
    }

    /// One picture of the window, with news going both ways.
    fn draw(&mut self, app: &mut App, set: &ParamSetter, ui: &mut egui::Ui) {
        let was = self.take(app.now);
        if was != app.now {
            app.follow(was);
        }
        let shared = app.shared().clone();
        let bypass = self.knobs.bypass.unmodulated_plain_value();
        if bypass != self.seen_bypass {
            self.seen_bypass = bypass;
            shared.original.store(bypass, Relaxed);
        }
        let original = shared.original.load(Relaxed);
        app.draw(ui);
        let pressed = ui.ctx().input(|i| i.pointer.any_down());
        self.give(set, was, app.now, pressed);
        self.bypass(set, original, shared.original.load(Relaxed));
    }
}

/// The plugin's window. It keeps its undo steps and A/B settings while it is closed.
pub struct Panel {
    shared: Arc<Shared>,
    link: Link,
    app: Option<App>,
    host: Option<GuiContext>,
}

impl NiceEguiApp for Panel {
    fn build(&mut self, ctx: egui::Context, host: GuiContext, _: &mut nice_plug_egui::Frame) -> Result<(), nice_plug_egui::baseview::HandlerError> {
        stay_loaded();
        self.host = Some(host);
        self.shared.original.store(self.link.knobs.bypass.unmodulated_plain_value(), Relaxed);
        match &mut self.app {
            Some(a) => a.attach(&ctx),
            None => self.app = Some(App::for_plugin(&ctx, self.shared.clone(), self.link.knobs.shown())),
        }
        Ok(())
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &mut nice_plug_egui::Frame) {
        if let (Some(app), Some(host)) = (&mut self.app, &self.host) {
            self.link.draw(app, &host.param_setter(), ui);
        }
    }
}

/// The window may still be loading models or showing a file dialog in the background when
/// the music program removes the plugin, so its code must stay in memory.
fn stay_loaded() {
    #[cfg(target_os = "linux")]
    // Only looks up which file this function lives in and marks it as "keep".
    unsafe {
        let mut info: libc::Dl_info = std::mem::zeroed();
        if libc::dladdr(stay_loaded as fn() as *const libc::c_void, &mut info) != 0 && !info.dli_fname.is_null() {
            libc::dlopen(info.dli_fname, libc::RTLD_NOW | libc::RTLD_NOLOAD | libc::RTLD_NODELETE);
        }
    }
}

pub struct VoiceCleaner {
    knobs: Arc<Knobs>,
    shared: Arc<Shared>,
    window: Arc<EguiEditorState>,
    repaint: RepaintNotifier,
    panel: Option<Panel>,
    stream: Option<Stream>,
    /// Rate, channels, largest piece, and whether the sound is rendered to a file.
    setup: (u32, usize, u32, bool),
}

impl Default for VoiceCleaner {
    fn default() -> Self {
        let knobs = Arc::new(Knobs::default());
        let shared = Shared::new();
        let panel = Panel { shared: shared.clone(), link: Link::new(knobs.clone()), app: None, host: None };
        Self {
            knobs,
            shared,
            window: EguiEditorState::from_size(WINDOW, 1.0),
            repaint: RepaintNotifier::new(),
            panel: Some(panel),
            stream: None,
            setup: (0, 0, 0, false),
        }
    }
}

impl Plugin for VoiceCleaner {
    const NAME: &'static str = "Voice Cleaner";
    const VENDOR: &'static str = "Zencha";
    const URL: &'static str = "https://zencha.org";
    const EMAIL: &'static str = "";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");
    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[
        AudioIOLayout { main_input_channels: NonZeroU32::new(2), main_output_channels: NonZeroU32::new(2), ..AudioIOLayout::const_default() },
        AudioIOLayout { main_input_channels: NonZeroU32::new(1), main_output_channels: NonZeroU32::new(1), ..AudioIOLayout::const_default() },
    ];

    type Editor = EguiEditor<Panel>;
    type SysExMessage = ();
    type BackgroundTask = ();

    fn params(&self) -> Arc<dyn Params> {
        self.knobs.clone()
    }

    fn editor(&mut self, _: AsyncExecutor<Self>) -> Option<Self::Editor> {
        let settings = EguiNiceSettings::new().with_tile(Self::NAME).with_resize_hint(ResizeHint::resizable().with_min_logical_size(SMALLEST));
        create_egui_editor(self.window.clone(), self.repaint.clone(), settings, self.panel.take()?)
    }

    fn activate(&mut self, layout: &AudioIOLayout, cfg: &BufferConfig, context: &mut impl ActivateContext<Self>) -> bool {
        let channels = layout.main_output_channels.map_or(0, |c| c.get()) as usize;
        let setup = (cfg.sample_rate.round() as u32, channels, cfg.max_buffer_size, cfg.process_mode == ProcessMode::Offline);
        if self.stream.is_none() || setup != self.setup {
            self.setup = setup;
            self.stream = None;
            if !(MIN_RATE..=MAX_RATE).contains(&setup.0) {
                self.shared.complain("This part works from 44.1 to 96 kHz. At this project's rate the sound passes through unchanged.".into());
            } else if channels > 0 {
                let s = Stream::new(setup.0, channels, setup.2 as usize, self.knobs.heard(), self.knobs.bypass.value(), self.shared.clone());
                self.stream = Some(s);
            }
        }
        context.set_latency_samples(self.stream.as_ref().map_or(0, |s| s.delay()) as u32);
        true
    }

    fn reset(&mut self) {
        if let Some(s) = &mut self.stream {
            s.reset();
        }
    }

    fn deactivate(&mut self) {
        self.stream = None;
    }

    fn process(&mut self, buffer: &mut Buffer, _: &mut AuxiliaryBuffers, _: &mut impl ProcessContext<Self>) -> ProcessStatus {
        let Some(s) = &mut self.stream else { return ProcessStatus::Normal };
        // Rendering to a file can wait for the result; live sound only for part of its turn.
        let patience = if self.setup.3 { Duration::from_secs(20) } else { Duration::from_secs_f64(buffer.samples() as f64 / self.setup.0 as f64 * 0.6) };
        s.process(buffer.as_slice(), self.knobs.heard(), self.knobs.bypass.value(), patience);
        s.wake();
        ProcessStatus::Tail(s.delay() as u32)
    }
}

impl ClapPlugin for VoiceCleaner {
    const CLAP_ID: &'static str = "org.zencha.voicecleaner";
    const CLAP_DESCRIPTION: Option<&'static str> = Some("Removes room echo and background noise from voices");
    const CLAP_MANUAL_URL: Option<&'static str> = None;
    const CLAP_SUPPORT_URL: Option<&'static str> = None;
    const CLAP_FEATURES: &'static [ClapFeature] = &[ClapFeature::AudioEffect, ClapFeature::Restoration, ClapFeature::Stereo, ClapFeature::Mono];
}

impl Vst3Plugin for VoiceCleaner {
    const VST3_CLASS_ID: [u8; 16] = *b"ZenchaVoiceClean";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] = &[Vst3SubCategory::Fx, Vst3SubCategory::Restoration];
}

nice_export_clap!(VoiceCleaner);
nice_export_vst3!(VoiceCleaner);

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui::{pos2, vec2, Event, Modifiers, PointerButton, Pos2, RawInput, Rect};
    use nice_plug::context::gui::GuiContextInner;
    use nice_plug::params::internals::ParamPtr;
    use std::sync::Mutex;

    /// A music program that writes down what it is told and passes it on at once.
    #[derive(Default)]
    struct Program {
        log: Mutex<Vec<&'static str>>,
    }

    impl GuiContextInner for Program {
        fn plugin_api(&self) -> PluginApi {
            PluginApi::Clap
        }
        unsafe fn raw_begin_set_parameter(&self, _: ParamPtr) {
            self.log.lock().unwrap().push("begin");
        }
        unsafe fn raw_set_parameter_normalized(&self, p: ParamPtr, v: f32) {
            unsafe { p._internal_set_normalized_value(v) };
            self.log.lock().unwrap().push("set");
        }
        unsafe fn raw_end_set_parameter(&self, _: ParamPtr) {
            self.log.lock().unwrap().push("end");
        }
        fn get_state(&self) -> PluginState {
            unimplemented!()
        }
        fn set_state(&self, _: PluginState) {}
        fn request_restart(&self) {}
    }

    struct Hand {
        ctx: egui::Context,
        app: App,
        link: Link,
        program: Program,
        time: f64,
    }

    impl Hand {
        fn frame(&mut self, events: Vec<Event>) {
            self.time += 0.1;
            let screen = Rect::from_min_size(Pos2::ZERO, vec2(1100.0, 500.0));
            let input = RawInput { screen_rect: Some(screen), time: Some(self.time), events, focused: true, ..Default::default() };
            let (app, link, set) = (&mut self.app, &mut self.link, ParamSetter::new(&self.program));
            let mut out = self.ctx.run_ui(input, |ui| link.draw(app, &set, ui));
            out.textures_delta.clear();
        }
        fn press(&mut self, p: Pos2, pressed: bool) {
            self.frame(vec![Event::PointerMoved(p), Event::PointerButton { pos: p, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE }]);
        }
        fn click(&mut self, p: Pos2) {
            self.time += 1.0;
            self.frame(vec![Event::PointerMoved(p)]);
            self.press(p, true);
            self.press(p, false);
            self.frame(vec![]);
        }
        fn log(&self) -> Vec<&'static str> {
            std::mem::take(&mut *self.program.log.lock().unwrap())
        }
    }

    #[test]
    fn window_and_music_program_stay_in_step() {
        let ctx = egui::Context::default();
        let knobs = Arc::new(Knobs::default());
        let mut app = App::for_plugin(&ctx, Shared::new(), knobs.shown());
        app.without_models();
        let mut h = Hand { ctx, app, link: Link::new(knobs.clone()), program: Program::default(), time: 0.0 };
        h.frame(vec![]);
        h.frame(vec![]);
        assert!(h.log().is_empty(), "nothing was touched");

        // Dragging the noise knob: one gesture, and the program gets the final value.
        let knob = pos2(851.0, 257.0);
        h.frame(vec![Event::PointerMoved(knob)]);
        h.press(knob, true);
        for i in 1..=5 {
            h.frame(vec![Event::PointerMoved(knob - vec2(0.0, i as f32 * 22.0))]);
        }
        h.press(knob - vec2(0.0, 110.0), false);
        h.frame(vec![]);
        assert_eq!(h.app.now.noise.amount, 50.0);
        assert_eq!(knobs.heard().noise.amount, 50.0);
        let log = h.log();
        assert_eq!((log[0], *log.last().unwrap()), ("begin", "end"));
        assert_eq!(log.iter().filter(|l| **l != "set").count(), 2, "{log:?}");

        // Undo tells the program too.
        h.click(pos2(182.0, 31.0));
        assert_eq!(knobs.heard().noise.amount, 0.0);

        // The next preset changes several settings at once.
        h.click(pos2(456.0, 87.0));
        h.click(pos2(456.0, 87.0));
        assert_eq!(knobs.shown(), h.app.now);
        assert_ne!(knobs.shown().reverb, Settings::default().reverb);
        h.log();

        // Automation moves the knobs in the window, without an echo back to the program.
        unsafe {
            knobs.echo.as_ptr()._internal_set_normalized_value(0.333);
            knobs.noise_model.as_ptr()._internal_set_normalized_value(1.0);
            knobs.bypass.as_ptr()._internal_set_normalized_value(1.0);
        }
        h.frame(vec![]);
        assert_eq!((h.app.now.reverb.amount, h.app.now.noise.net), (33.3, NetId::NOISE[2]));
        assert!(h.app.shared().original.load(Relaxed));
        h.frame(vec![]);
        assert!(h.log().is_empty());

        // "Cleaned" and "Original" are the program's bypass.
        h.click(pos2(508.0, 31.0));
        assert!(!knobs.bypass.value());
        assert_eq!(h.log(), ["begin", "set", "end"]);
        h.click(pos2(583.0, 31.0));
        assert!(knobs.bypass.value());
    }
}
