//! The window: two cleaning cards, the recording below them, and everything around it.

use crate::audio::{khz, Clip, Depth, EXTENSIONS};
use crate::dsp::Mode;
use crate::models::{Library, NetId, PARTS, PLUGINS};
use crate::player::{Cmd, Player, Shared, State, PEAK_STEP};
use crate::presets::{self, Memory};
use crate::rack::{self, Progress, Settings};
use crate::widgets::{self as w, *};
use crate::Options;
use eframe::egui::{self, *};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;

static EXAMPLE: &[u8] = include_bytes!("../assets/example.wav");

/// Results that come back from work done beside the window.
enum News {
    /// The models now in use, and whether the person just chose them.
    Models(Result<Arc<Library>, String>, bool),
    Opened(String, Option<PathBuf>, Result<(Clip, Option<String>), String>),
    PickedFile(PathBuf),
    /// A place for the models of one part (0 echo, 1 noise), or of whatever is found there.
    PickedModels(Option<usize>, PathBuf),
    SaveTo(PathBuf),
    Saved(Result<(PathBuf, f32), String>),
    DialogClosed,
}

enum Models {
    Missing,
    Loading,
    Ready(Arc<Library>),
}

struct Recording {
    name: String,
    path: Option<PathBuf>,
    clip: Arc<Clip>,
    peaks: Vec<f32>,
}

pub struct App {
    /// Inside a music program: no recording, no saving, the host plays the sound.
    plugin: bool,
    player: Player,
    tx: Sender<News>,
    rx: Receiver<News>,
    ctx: Context,
    pub now: Settings,
    settled: Settings,
    undo: Vec<Settings>,
    redo: Vec<Settings>,
    slots: [Settings; 2],
    slot: usize,
    models: Models,
    memory: Memory,
    remember: bool,
    rec: Option<Recording>,
    opening: bool,
    dialog: bool,
    saving: Option<Arc<Progress>>,
    depth: Depth,
    message: Option<(String, bool, f64)>,
    graphs: [Graph; 2],
    energy: [f32; 2],
    preset_name: [String; 2],
    naming: Option<(usize, String)>,
    /// The window that shows where the listening models are.
    choosing: bool,
    /// The button under the pointer that has a help text, and since when.
    help: Option<(Id, f64)>,
    play_when_ready: bool,
    shot: Option<(PathBuf, u32)>,
    drawn: u32,
    shot_asked: bool,
    shot_done: Arc<AtomicBool>,
    gaps: usize,
}

impl App {
    pub fn new(ctx: &Context, o: Options) -> Self {
        Self::build(ctx, o, None)
    }

    /// The same two cards for the plugin, looking at the plugin's own sound engine.
    pub fn for_plugin(ctx: &Context, shared: Arc<Shared>, settings: Settings) -> Self {
        Self::build(ctx, Options { settings: Some(settings), ..Default::default() }, Some(shared))
    }

    /// A plugin window was opened again: everything tied to the old window starts fresh.
    pub fn attach(&mut self, ctx: &Context) {
        w::style(ctx);
        self.ctx = ctx.clone();
        self.message = None;
        self.graphs = Default::default();
        self.memory = Memory::load();
    }

    /// Takes over settings that the music program changed; they are not steps to undo.
    pub fn follow(&mut self, s: Settings) {
        let calm = self.now == self.settled;
        self.now = s;
        if calm {
            self.settled = s;
        }
    }

    /// For tests: the controls work as if the models were still being read, and nothing is remembered.
    #[cfg(test)]
    pub fn without_models(&mut self) {
        (self.tx, self.rx) = channel();
        self.models = Models::Loading;
        self.remember = false;
    }

    pub fn shared(&self) -> &Arc<Shared> {
        &self.player.shared
    }

    fn build(ctx: &Context, o: Options, plugin: Option<Arc<Shared>>) -> Self {
        w::style(ctx);
        let (tx, rx) = channel();
        let memory = Memory::load();
        let inside = plugin.is_some();
        let player = plugin.map_or_else(Player::new, Player::silent);
        player.shared.set_volume(if o.mute { 0.0 } else { memory.volume.unwrap_or(1.0) });
        let now = o.settings.unwrap_or_default();
        *player.shared.settings.lock().unwrap() = now;
        let mut app = Self {
            plugin: inside,
            player,
            tx,
            rx,
            ctx: ctx.clone(),
            now,
            settled: now,
            undo: vec![],
            redo: vec![],
            slots: [now; 2],
            slot: 0,
            models: Models::Missing,
            remember: !o.mute && o.screenshot.is_none(),
            memory,
            rec: None,
            opening: false,
            dialog: false,
            saving: None,
            depth: Depth::Bits24,
            message: None,
            graphs: Default::default(),
            energy: [0.0; 2],
            preset_name: Default::default(),
            naming: None,
            choosing: false,
            help: None,
            play_when_ready: o.play,
            shot: o.screenshot.map(|p| (p, o.frames)),
            drawn: 0,
            shot_asked: false,
            shot_done: Default::default(),
            gaps: 0,
        };
        let there = app.player.shared.library.lock().unwrap().clone();
        let (places, memory) = (o.models, app.memory.clone());
        app.load(false, move || match there {
            _ if !places.is_empty() => places.iter().try_fold(Library::default(), |l, p| l.with(p, None)).map(Arc::new),
            Some(l) => Ok(l),
            None => Ok(Arc::new(crate::find_models(&memory))),
        });
        if let Some(f) = o.file {
            app.open(f);
        } else if o.example {
            app.open_example();
        }
        app
    }

    /// Runs something beside the window and wakes the window with the result.
    fn beside(&self, job: impl FnOnce() -> News + Send + 'static) {
        let (tx, ctx) = (self.tx.clone(), self.ctx.clone());
        std::thread::spawn(move || {
            let _ = tx.send(job());
            ctx.request_repaint();
        });
    }

    fn say(&mut self, text: impl Into<String>, bad: bool) {
        self.message = Some((text.into(), bad, self.ctx.input(|i| i.time)));
    }

    /// Finds and reads models beside the window.
    fn load(&mut self, chosen: bool, find: impl FnOnce() -> Result<Arc<Library>, String> + Send + 'static) {
        self.models = Models::Loading;
        self.beside(move || News::Models(find().inspect(|l| l.warm_up()), chosen));
    }

    /// Adds the models of a place the person chose, for one part or for whatever is found there.
    fn load_models(&mut self, part: Option<usize>, p: PathBuf) {
        let now = self.player.shared.library.lock().unwrap().clone().unwrap_or_default();
        self.load(true, move || now.with(&p, part).map(Arc::new));
    }

    /// False if the part (0 echo, 1 noise) cannot work because its models are missing.
    fn has_part(&self, part: usize) -> bool {
        match &self.models {
            Models::Ready(l) => l.has_part(part),
            Models::Loading => true,
            Models::Missing => false,
        }
    }

    fn ask_models(&mut self, part: usize, zip: bool) {
        let title = format!("Choose your Waves folder with {}", PLUGINS[part]);
        self.ask(move |d| {
            let d = d.set_title(title);
            if zip { d.add_filter("Zip", &["zip"]).pick_file() } else { d.pick_folder() }.map(|p| News::PickedModels(Some(part), p))
        });
    }

    fn open(&mut self, p: PathBuf) {
        self.player.send(Cmd::Stop);
        self.opening = true;
        self.beside(move || {
            let name = p.file_name().map_or("recording".into(), |n| n.to_string_lossy().into_owned());
            let clip = Clip::open(&p);
            News::Opened(name, Some(p), clip)
        });
    }

    fn open_example(&mut self) {
        self.player.send(Cmd::Stop);
        self.opening = true;
        self.beside(|| News::Opened("Example: noisy voice in an empty room".into(), None, Clip::read(Box::new(std::io::Cursor::new(EXAMPLE)), Some("wav"))));
    }

    fn ask(&mut self, what: impl FnOnce(rfd::FileDialog) -> Option<News> + Send + 'static) {
        if !self.dialog {
            self.dialog = true;
            self.beside(move || what(rfd::FileDialog::new()).unwrap_or(News::DialogClosed));
        }
    }

    fn ask_file(&mut self) {
        self.ask(|d| d.set_title("Open a recording").add_filter("Sound", &EXTENSIONS).add_filter("All files", &["*"]).pick_file().map(News::PickedFile));
    }

    fn ask_save(&mut self) {
        let Some(r) = &self.rec else { return };
        let stem = Path::new(&r.name).file_stem().map_or("recording".into(), |s| s.to_string_lossy().into_owned());
        let stem = if r.path.is_none() { "example".into() } else { stem };
        let dir = r.path.as_ref().and_then(|p| p.parent()).map(Path::to_path_buf);
        self.ask(move |d| {
            let d = d.set_title("Save the cleaned recording").add_filter("WAV sound", &["wav"]).set_file_name(format!("{stem} - cleaned.wav"));
            if let Some(dir) = dir { d.set_directory(dir) } else { d }.save_file().map(News::SaveTo)
        });
    }

    fn save(&mut self, mut path: PathBuf) {
        let (Some(r), Models::Ready(lib)) = (&self.rec, &self.models) else { return };
        if !path.extension().is_some_and(|e| e.eq_ignore_ascii_case("wav")) {
            let mut name = path.file_name().unwrap_or_default().to_os_string();
            name.push(".wav");
            path.set_file_name(name);
            if path.exists() {
                return self.say("A file with that name already exists. Choose the name with .wav at the end to replace it.", true);
            }
        }
        if r.path.as_ref().is_some_and(|p| p.canonicalize().ok().is_some_and(|a| path.canonicalize().ok() == Some(a))) {
            return self.say("That would replace your original recording. Please choose another name.", true);
        }
        let (clip, lib, s, depth) = (r.clip.clone(), lib.clone(), self.now, self.depth);
        let progress = Arc::new(Progress::default());
        self.saving = Some(progress.clone());
        self.beside(move || {
            News::Saved(rack::clean(&clip, &s, &lib, &progress).and_then(|out| {
                let mut part = path.clone().into_os_string();
                part.push(".part");
                let part = PathBuf::from(part);
                let done = out.save(&part, depth).and_then(|_| std::fs::rename(&part, &path).map_err(|e| format!("Could not save the file: {e}")));
                if let Err(e) = done {
                    let _ = std::fs::remove_file(&part);
                    return Err(e);
                }
                Ok((path, out.peak()))
            }))
        });
    }

    fn news(&mut self) {
        while let Ok(n) = self.rx.try_recv() {
            match n {
                News::Models(Ok(l), chosen) => {
                    let place = |p| l.path(p).map(Path::to_path_buf);
                    let (echo, noise) = (place(0), place(1));
                    let m = &self.memory;
                    if (echo.is_some() && echo != m.echo_models) || (noise.is_some() && noise != m.noise_models) {
                        self.change_memory(|m| {
                            m.echo_models = echo.or(m.echo_models.take());
                            m.noise_models = noise.or(m.noise_models.take());
                        });
                    }
                    if chosen {
                        self.say(l.gap().unwrap_or("Your listening models are ready.".into()), false);
                    }
                    if l.is_empty() {
                        self.models = Models::Missing;
                    } else {
                        *self.player.shared.library.lock().unwrap() = Some(l.clone());
                        self.models = Models::Ready(l);
                    }
                }
                News::Models(Err(e), _) => {
                    self.models = match self.player.shared.library.lock().unwrap().clone() {
                        Some(l) => Models::Ready(l),
                        None => Models::Missing,
                    };
                    self.say(e, true);
                }
                News::Opened(name, path, result) => {
                    self.opening = false;
                    match result {
                        Ok((clip, note)) => {
                            let peaks: Vec<f32> = (0..clip.len().div_ceil(PEAK_STEP))
                                .map(|i| {
                                    let to = ((i + 1) * PEAK_STEP).min(clip.len());
                                    clip.ch.iter().flat_map(|c| &c[i * PEAK_STEP..to]).fold(0.0f32, |m, s| m.max(s.abs()))
                                })
                                .collect();
                            *self.player.shared.heard.lock().unwrap() = vec![-1.0; peaks.len()];
                            self.player.shared.at.store(0, Relaxed);
                            self.rec = Some(Recording { name, path, clip: Arc::new(clip), peaks });
                            self.message = None;
                            if let Some(n) = note {
                                self.say(format!("Note: {n}."), false);
                            }
                        }
                        Err(e) => self.say(e, true),
                    }
                }
                News::PickedFile(p) => {
                    self.dialog = false;
                    self.open(p);
                }
                News::PickedModels(part, p) => {
                    self.dialog = false;
                    self.load_models(part, p);
                }
                News::SaveTo(p) => {
                    self.dialog = false;
                    self.save(p);
                }
                News::DialogClosed => self.dialog = false,
                News::Saved(r) => {
                    self.saving = None;
                    match r {
                        Ok((p, peak)) => {
                            let name = p.file_name().unwrap_or_default().to_string_lossy().into_owned();
                            if peak > 1.0 && self.depth != Depth::Float32 {
                                self.say(format!("Saved \"{name}\", but its loudest moments were too loud and got cut. Save as 32-bit to keep them."), true)
                            } else {
                                self.say(format!("Saved \"{name}\"."), false)
                            }
                        }
                        Err(e) => self.say(e.clone(), e != "Stopped."),
                    }
                }
            }
        }
        let trouble = self.player.shared.trouble.lock().unwrap().take();
        if let Some(e) = trouble {
            self.say(e, true);
        }
        let ready = matches!(self.models, Models::Ready(_)) && self.rec.is_some();
        if self.play_when_ready && ready {
            self.play_when_ready = false;
            self.play(0);
        }
    }

    fn write_memory(&mut self) {
        if self.remember {
            if let Err(e) = self.memory.save() {
                self.say(e, true);
            }
        }
    }

    /// Changes one thing in the newest saved version, as other windows may have saved too.
    fn change_memory(&mut self, change: impl FnOnce(&mut Memory)) {
        if self.remember {
            self.memory = Memory::load();
        }
        change(&mut self.memory);
        self.write_memory();
    }

    fn play(&mut self, from: usize) {
        if let Some(r) = &self.rec {
            self.gaps = self.player.shared.gaps.load(Relaxed);
            self.player.send(Cmd::Play(r.clip.clone(), if from >= r.clip.len() { 0 } else { from }));
        }
    }

    fn toggle_play(&mut self) {
        match self.player.state() {
            State::Stopped => self.play(self.player.shared.at.load(Relaxed)),
            _ => self.player.send(Cmd::Stop),
        }
    }

    fn step_back(&mut self, forward: bool) {
        let (from, to) = if forward { (&mut self.redo, &mut self.undo) } else { (&mut self.undo, &mut self.redo) };
        if let Some(s) = from.pop() {
            to.push(self.now);
            self.now = s;
            self.settled = s;
            self.after_change();
        }
    }

    /// The cleaned waveform drawn so far no longer matches the knobs.
    fn after_change(&mut self) {
        self.player.shared.heard.lock().unwrap().fill(-1.0);
    }

    fn switch_slot(&mut self, to: usize) {
        self.slots[self.slot] = self.now;
        self.slot = to;
        self.now = self.slots[to];
        self.settled = self.now;
        self.undo.clear();
        self.redo.clear();
        self.after_change();
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut Ui, _: &mut eframe::Frame) {
        self.draw(ui);
    }

    fn on_exit(&mut self, _: Option<&eframe::glow::Context>) {
        self.player.send(Cmd::Stop);
        let v = self.player.shared.volume();
        self.change_memory(|m| m.volume = Some(v));
    }
}

impl App {
    pub fn draw(&mut self, ui: &mut Ui) {
        self.news();
        let ctx = ui.ctx().clone();
        self.keys(&ctx);
        let full = ui.max_rect();
        ui.painter().rect_filled(full, 0.0, BACK);
        let inner = full.shrink2(vec2(16.0, 10.0));
        let bar = Rect::from_min_size(inner.min, vec2(inner.width(), 42.0));
        let low = Rect::from_min_max(pos2(inner.left(), inner.bottom() - if self.plugin { 22.0 } else { 262.0 }), inner.max);
        let mid = Rect::from_min_max(pos2(inner.left(), bar.bottom() + 8.0), pos2(inner.right(), low.top() - if self.plugin { 6.0 } else { 12.0 }));
        self.toolbar(ui, bar);
        let half = (mid.width() - 12.0) / 2.0;
        self.refresh_graphs(&ctx);
        self.card(ui, Rect::from_min_size(mid.min, vec2(half, mid.height())), 0);
        self.card(ui, Rect::from_min_size(mid.min + vec2(half + 12.0, 0.0), vec2(half, mid.height())), 1);
        if self.plugin {
            self.status(ui, low);
        } else {
            self.deck(ui, low);
        }
        self.name_window(&ctx);
        self.models_window(&ctx);

        // Files dropped anywhere on the window.
        let (dropped, hovering) = ctx.input(|i| (i.raw.dropped_files.first().map(|f| f.path().to_path_buf()), !i.raw.hovered_files.is_empty()));
        if let Some(p) = dropped {
            if p.is_dir() || p.extension().is_some_and(|e| e.eq_ignore_ascii_case("zip")) {
                self.load_models(None, p);
            } else if !self.plugin {
                self.open(p);
            }
        }
        if hovering {
            let p = ctx.layer_painter(LayerId::new(Order::Foreground, Id::unique("drop")));
            p.rect_filled(full, 0.0, Color32::from_black_alpha(170));
            p.rect_stroke(full.shrink(18.0), 16.0, Stroke::new(2.0, w::NOISE.accent), StrokeKind::Inside);
            p.text(full.center(), Align2::CENTER_CENTER, if self.plugin { "Drop your Waves folder or zip here" } else { "Drop your recording here" }, FontId::proportional(26.0), INK);
        }

        if self.now != self.settled && !ctx.input(|i| i.pointer.any_down()) {
            self.undo.push(self.settled);
            if self.undo.len() > 200 {
                self.undo.remove(0);
            }
            self.redo.clear();
            self.settled = self.now;
            self.after_change();
        }
        *self.player.shared.settings.lock().unwrap() = self.now;

        let busy = self.player.state() != State::Stopped || self.energy.iter().any(|e| *e > 0.01);
        if self.shot.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(16));
        } else if self.plugin {
            ctx.request_repaint_after(std::time::Duration::from_millis(if busy { 16 } else { 40 }));
        } else if busy {
            ctx.request_repaint();
        } else if self.saving.is_some() || self.opening || self.message.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(60));
        }
        self.screenshot(&ctx);
    }

    fn screenshot(&mut self, ctx: &Context) {
        let Some((path, frames)) = &self.shot else { return };
        self.drawn += 1;
        // Wait for what was asked to open, but not for ever.
        let loading = self.opening || matches!(self.models, Models::Loading) || self.play_when_ready;
        if self.drawn >= *frames && (!loading || self.drawn > frames + 900) && !self.shot_asked {
            self.shot_asked = true;
            let (path, done) = (path.clone(), self.shot_done.clone());
            ctx.request_screenshot(move |image| {
                if let Err(e) = write_png(&path, &image) {
                    eprintln!("Could not save the picture: {e}");
                }
                done.store(true, Relaxed);
            });
        }
        if self.shot_done.load(Relaxed) {
            ctx.send_viewport_cmd(ViewportCommand::Close);
        }
    }

    fn keys(&mut self, ctx: &Context) {
        if ctx.text_edit_focused() || self.naming.is_some() || self.choosing {
            return;
        }
        let cut = |m: Modifiers, k: Key| ctx.input_mut(|i| i.consume_key(m, k));
        if cut(Modifiers::COMMAND | Modifiers::SHIFT, Key::Z) || cut(Modifiers::COMMAND, Key::Y) {
            self.step_back(true);
        }
        if cut(Modifiers::COMMAND, Key::Z) {
            self.step_back(false);
        }
        if self.plugin {
            return;
        }
        if cut(Modifiers::COMMAND, Key::O) {
            self.ask_file();
        }
        if cut(Modifiers::COMMAND, Key::S) && self.can_save() {
            self.ask_save();
        }
        if cut(Modifiers::NONE, Key::Space) {
            self.toggle_play();
        }
        if cut(Modifiers::NONE, Key::Home) {
            self.go_to(0);
        }
    }

    fn can_save(&self) -> bool {
        self.rec.is_some() && self.saving.is_none() && matches!(self.models, Models::Ready(_))
    }

    fn go_to(&mut self, at: usize) {
        if self.player.state() == State::Playing {
            self.play(at);
        } else if self.player.state() == State::Stopped {
            self.player.shared.at.store(at, Relaxed);
        }
    }

    fn refresh_graphs(&mut self, ctx: &Context) {
        let time = ctx.input(|i| i.time);
        let v = self.player.shared.views.lock().unwrap();
        for (i, s) in [&v.0, &v.1].into_iter().enumerate() {
            self.graphs[i].update(s, time);
            let power: f32 = s.before.iter().map(|m| m * m).sum::<f32>() / (s.frame.max(1) as f32).powi(2);
            let e = (power.sqrt() * 6.0).min(1.0);
            self.energy[i] += (e - self.energy[i]) * 0.15;
        }
    }

    fn toolbar(&mut self, ui: &mut Ui, rect: Rect) {
        ui.scope_builder(UiBuilder::new().max_rect(rect).layout(Layout::left_to_right(Align::Center)), |ui| {
            ui.label(RichText::new("Voice Cleaner").size(20.0).strong().color(INK));
            ui.add_space(10.0);
            if !self.plugin {
                if ui.button("Open recording…").on_hover_text("Ctrl+O, or drop a file on the window").clicked() {
                    self.ask_file();
                }
                if ui.button("Example").on_hover_text("A noisy voice in an echoing room, to try things out").clicked() {
                    self.open_example();
                }
                ui.add_space(6.0);
            }
            if ui.add_enabled(!self.undo.is_empty(), Button::new("Undo")).on_hover_text("Ctrl+Z").clicked() {
                self.step_back(false);
            }
            if ui.add_enabled(!self.redo.is_empty(), Button::new("Redo")).on_hover_text("Ctrl+Shift+Z").clicked() {
                self.step_back(true);
            }
            ui.add_space(6.0);
            let mut slot = self.slot;
            let tip = "Keep two different settings and switch between them to compare";
            if pick(ui, &mut slot, &[(0, "A", tip), (1, "B", tip)], INK, 34.0) {
                self.switch_slot(slot);
            }
            let copy = if self.slot == 0 { "Copy A to B" } else { "Copy B to A" };
            if ui.button(copy).on_hover_text("Copy these settings to the other one").clicked() {
                self.slots[1 - self.slot] = self.now;
            }
            if self.plugin {
                ui.add_space(6.0);
                self.listen_to(ui);
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let (text, colour) = match &self.models {
                    Models::Missing => ("Choose listening models…".to_string(), w::ROOM.accent),
                    Models::Loading => ("Getting models ready…".into(), SOFT),
                    Models::Ready(l) => (format!("{} listening models ready", l.count(0) + l.count(1)), Color32::from_rgb(120, 214, 150)),
                };
                let r = ui.button(RichText::new(text).size(13.0).color(colour));
                self.models_help(&r);
                if r.clicked() {
                    self.choosing = true;
                }
            });
        });
    }

    /// Explains what to choose, once the pointer has stayed on the button for half a second.
    fn models_help(&mut self, r: &Response) {
        const WAIT: f64 = 0.5;
        let now = r.ctx.input(|i| i.time);
        if !r.hovered() {
            if self.help.is_some_and(|(id, _)| id == r.id) {
                self.help = None;
            }
            return;
        }
        let since = match self.help {
            Some((id, since)) if id == r.id => since,
            _ => now,
        };
        // A click means the person knows; the text stays away until the pointer comes back.
        let since = if r.clicked() { f64::INFINITY } else { since };
        self.help = Some((r.id, since));
        if now - since < WAIT {
            if since.is_finite() {
                r.ctx.request_repaint_after(std::time::Duration::from_secs_f64(since + WAIT - now));
            }
            return;
        }
        let mut tip = Tooltip::for_widget(r).width(360.0);
        tip.popup = tip.popup.frame(Frame::popup(&r.ctx.global_style()).inner_margin(12.0));
        tip.show(|ui| {
            ui.label(RichText::new("Choose your Waves folder, its Data folder, or a zip of it.").strong().color(INK));
            ui.label("You don't need to pick individual files.");
            ui.add_space(4.0);
            for (part, look) in [(1, w::NOISE), (0, w::ROOM)] {
                ui.horizontal(|ui| {
                    dot(ui, look.accent);
                    ui.label(format!("{} needs {}", PARTS[part], PLUGINS[part]));
                });
            }
            ui.add_space(4.0);
            ui.label("One of the two is enough to start.");
        });
    }

    /// One line for each part: whether its models are there, where, and buttons to choose another place.
    fn models_window(&mut self, ctx: &Context) {
        if !self.choosing {
            return;
        }
        let mut open = true;
        let r = Modal::new(Id::unique("models")).frame(Frame::popup(&ctx.global_style()).inner_margin(18.0)).show(ctx, |ui| {
            ui.set_width(560.0);
            ui.label(RichText::new("Listening models").size(17.0).color(INK));
            ui.label(RichText::new("They come from your own copy of the Waves plugins. One of the two is enough.").size(13.0).color(SOFT));
            for (part, look) in [(1, w::NOISE), (0, w::ROOM)] {
                ui.add_space(10.0);
                let lib = if let Models::Ready(l) = &self.models { Some(l.clone()) } else { None };
                let place = lib.as_ref().and_then(|l| Some((l.count(part), l.path(part)?.display().to_string())));
                ui.push_id(part, |ui| {
                    ui.horizontal(|ui| {
                        dot(ui, if place.is_some() { look.accent } else { FAINT });
                        ui.label(RichText::new(format!("{}: {}", PARTS[part], PLUGINS[part])).size(15.0).color(INK));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let zip = ui.button("Choose zip…");
                            let folder = ui.button("Choose folder…");
                            self.models_help(&zip);
                            self.models_help(&folder);
                            if zip.clicked() || folder.clicked() {
                                self.ask_models(part, zip.clicked());
                            }
                        });
                    });
                    let text = match (&place, &self.models) {
                        (_, Models::Loading) => RichText::new("Looking for models…").color(SOFT),
                        (Some((n, p)), _) => {
                            let models = if *n == 1 { "model" } else { "models" };
                            RichText::new(format!("{n} {models} found in {p}")).color(Color32::from_rgb(120, 214, 150))
                        }
                        _ => RichText::new(format!("Not found. {} is off.", PARTS[part])).color(SOFT),
                    };
                    ui.horizontal(|ui| {
                        ui.add_space(18.0);
                        ui.add(Label::new(text.size(12.0)).truncate());
                    });
                });
            }
            if let Some((text, true, _)) = &self.message {
                ui.add_space(8.0);
                ui.label(RichText::new(text).size(13.0).color(Color32::from_rgb(255, 150, 120)));
            }
            ui.add_space(10.0);
            ui.with_layout(Layout::right_to_left(Align::Min), |ui| {
                if ui.button("Close").clicked() {
                    open = false;
                }
            });
        });
        self.choosing = open && !r.should_close();
    }

    /// Card 0 removes the room, card 1 the noise.
    fn card(&mut self, ui: &mut Ui, rect: Rect, which: usize) {
        let look = [w::ROOM, w::NOISE][which];
        let there = self.has_part(which);
        let on = there && if which == 0 { self.now.reverb.on } else { self.now.noise.on };
        let p = ui.painter().with_clip_rect(rect);
        p.rect_filled(rect, 14.0, look.base);
        let side = 176.0;
        let head = 54.0;
        let area = Rect::from_min_max(rect.min + vec2(14.0, head), rect.max - vec2(14.0, 12.0));
        let left = Rect::from_min_size(area.min, vec2(side, area.height()));
        let rest = Rect::from_min_max(pos2(left.right() + 10.0, area.top()), area.max);
        let graph_d = (rest.width() * 0.37).min(rest.height() - 60.0).min(190.0);
        let knob_area = Rect::from_min_max(rest.min, pos2(rest.right() - graph_d - 8.0, rest.bottom()));
        let knob_d = knob_area.width().min(knob_area.height() - 56.0).min(300.0);
        let knob = Rect::from_center_size(pos2(knob_area.center().x, knob_area.center().y - 24.0), Vec2::splat(knob_d));
        glow(&p, knob.center(), knob_d * 0.95, fade(look.glow, if on { 0.85 } else { 0.25 }));
        p.rect_stroke(rect, 14.0, Stroke::new(1.0, fade(look.accent, if on { 0.28 } else { 0.1 })), StrokeKind::Inside);

        ui.push_id(which, |ui| {
            if !there {
                ui.disable();
            }
            let line = Rect::from_min_size(rect.min + vec2(14.0, 10.0), vec2(rect.width() - 28.0, 34.0));
            self.card_head(ui, line, which, look);
            ui.scope_builder(UiBuilder::new().max_rect(left), |ui| {
                ui.set_width(side);
                if which == 0 {
                    self.reverb_controls(ui, look, side)
                } else {
                    self.noise_controls(ui, look, side)
                }
            });
            let value = if which == 0 { &mut self.now.reverb.amount } else { &mut self.now.noise.amount };
            let decor = [Decor::Rings, Decor::Dots][which];
            let name = ["Room echo removed", "Noise removed"][which];
            Knob { value, reset: 0.0, look, decor, name, energy: self.energy[which], lit: on }
                .show(ui, knob)
                .on_hover_text_at_pointer("Drag, scroll or use the arrow keys. Hold Shift for small steps. Double-click for zero.");
            let number = Rect::from_center_size(pos2(knob.center().x, knob.bottom() + 14.0), vec2(74.0, 30.0));
            ui.scope(|ui| {
                ui.style_mut().override_font_id = Some(FontId::proportional(20.0));
                ui.visuals_mut().widgets.inactive.weak_bg_fill = Color32::from_black_alpha(70);
                ui.visuals_mut().widgets.inactive.fg_stroke.color = if on { INK } else { FAINT };
                ui.put(number, DragValue::new(value).range(0.0..=100.0).speed(0.4).max_decimals(1).custom_formatter(|v, _| format!("{}", (v * 10.0).round() / 10.0))).on_hover_text("Click to type a number");
            });
            ui.painter().text(number.center_bottom() + vec2(0.0, 13.0), Align2::CENTER_CENTER, name, FontId::proportional(12.0), SOFT);

            let graph = Rect::from_center_size(pos2(rest.right() - graph_d / 2.0, knob.center().y), Vec2::splat(graph_d));
            self.graphs[which].show(ui, graph, look, on);
            ui.interact(graph, ui.scope_id().with("graph"), Sense::hover())
                .on_hover_text("White line: the sound coming in, low tones left, high tones right.\nBright colour: what is being taken away.");
            let y = graph.bottom() + 16.0;
            for (x, colour, text) in [(-0.46, INK, "sound"), (0.04, look.removed, "removed")] {
                let at = pos2(graph.center().x + graph_d * x, y);
                ui.painter().circle_filled(at, 4.0, fade(colour, if on { 1.0 } else { 0.4 }));
                ui.painter().text(at + vec2(9.0, 0.0), Align2::LEFT_CENTER, text, FontId::proportional(12.0), SOFT);
            }
        });
        if !there {
            p.rect_filled(rect, 14.0, fade(look.base, 0.72));
            p.text(rect.center() - vec2(0.0, 30.0), Align2::CENTER_CENTER, format!("{} is off", PARTS[which]), FontId::proportional(17.0), INK);
            let button = Button::new(RichText::new(format!("Add {} models…", PLUGINS[which])).color(look.accent));
            let r = ui.put(Rect::from_center_size(rect.center() + vec2(0.0, 6.0), vec2(270.0, 34.0)), button);
            self.models_help(&r);
            if r.clicked() {
                self.choosing = true;
            }
        }
    }

    fn card_head(&mut self, ui: &mut Ui, rect: Rect, which: usize, look: Look) {
        ui.scope_builder(UiBuilder::new().max_rect(rect).layout(Layout::left_to_right(Align::Center)), |ui| {
            let on = if which == 0 { &mut self.now.reverb.on } else { &mut self.now.noise.on };
            let title = ["Remove room echo", "Remove noise"][which];
            switch(ui, on, look.accent, title).on_hover_text("Turn this part on or off");
            ui.label(RichText::new(title).size(17.0).strong().color(if *on { INK } else { SOFT }));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let r = ui.button("Reset").on_hover_text("Make the listening model forget what it has heard so far.\nUseful after a loud bang or when the place changes.");
                if r.clicked() {
                    let s = &self.player.shared;
                    if which == 0 { &s.reset_reverb } else { &s.reset_noise }.store(true, Relaxed);
                }
                self.preset_menu(ui, which);
            });
        });
    }

    fn preset_menu(&mut self, ui: &mut Ui, which: usize) {
        // Both kinds as whole settings, so the rest does not need to know which card it is.
        let base = self.now;
        let own = if which == 0 { self.memory.reverb.len() } else { self.memory.noise.len() };
        let list: Vec<(String, Settings)> = if which == 0 {
            presets::reverb().into_iter().chain(self.memory.reverb.clone()).map(|(n, c)| (n, Settings { reverb: c, ..base })).collect()
        } else {
            presets::noise().into_iter().chain(self.memory.noise.clone()).map(|(n, c)| (n, Settings { noise: c, ..base })).collect()
        };
        let named = list.iter().position(|(n, _)| *n == self.preset_name[which]);
        let same = list.iter().position(|(_, s)| *s == base);
        let current = named.filter(|i| list[*i].1 == base).or(same);
        let mut choose = None;
        if icon_button(ui, Icon::Next, "", None, true, vec2(28.0, 30.0), "Next preset").on_hover_text("Next preset").clicked() {
            choose = Some(current.or(named).map_or(0, |i| (i + 1) % list.len()));
        }
        let shown = match (current, named) {
            (Some(i), _) => list[i].0.clone(),
            (None, Some(i)) => format!("{} (changed)", list[i].0),
            _ => "Own settings".into(),
        };
        let first_own = list.len() - own;
        let mut forget = None;
        let width = (ui.available_width() - 46.0).clamp(90.0, 210.0);
        ComboBox::from_id_salt("preset").selected_text(RichText::new(shown).size(13.0)).width(width).truncate().height(420.0).show_ui(ui, |ui| {
            for (i, (name, _)) in list.iter().enumerate() {
                if i == first_own {
                    ui.separator();
                }
                ui.horizontal(|ui| {
                    if ui.selectable_label(current == Some(i), name).clicked() {
                        choose = Some(i);
                        ui.close();
                    }
                    if i >= first_own && ui.small_button("Delete").clicked() {
                        forget = Some(i - first_own);
                    }
                });
            }
            ui.separator();
            if ui.selectable_label(false, "Save these settings as a preset…").clicked() {
                self.naming = Some((which, String::new()));
                ui.close();
            }
        });
        if icon_button(ui, Icon::Previous, "", None, true, vec2(28.0, 30.0), "Previous preset").on_hover_text("Previous preset").clicked() {
            choose = Some(current.or(named).map_or(0, |i| (i + list.len() - 1) % list.len()));
        }
        if let Some(i) = choose {
            self.now = list[i].1;
            self.preset_name[which] = list[i].0.clone();
        }
        if let Some(i) = forget {
            if which == 0 {
                let name = self.memory.reverb[i].0.clone();
                self.change_memory(|m| m.reverb.retain(|(n, _)| *n != name));
            } else {
                let name = self.memory.noise[i].0.clone();
                self.change_memory(|m| m.noise.retain(|(n, _)| *n != name));
            }
        }
    }

    fn name_window(&mut self, ctx: &Context) {
        let Some((which, mut name)) = self.naming.take() else { return };
        let mut open = true;
        let r = Modal::new(Id::unique("name")).show(ctx, |ui| {
            ui.set_width(300.0);
            ui.label(RichText::new("Name your preset").size(17.0).color(INK));
            let field = ui.add(TextEdit::singleline(&mut name).desired_width(300.0).char_limit(60));
            if !field.lost_focus() {
                field.request_focus();
            }
            let enter = field.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
            let title = name.trim().to_string();
            ui.horizontal(|ui| {
                if (ui.add_enabled(!title.is_empty(), Button::new("Save")).clicked() || enter) && !title.is_empty() {
                    open = false;
                    let other = |n: &String| *n != title;
                    let now = self.now;
                    self.change_memory(|m| {
                        if which == 0 {
                            m.reverb.retain(|(n, _)| other(n));
                            m.reverb.push((title.clone(), now.reverb));
                        } else {
                            m.noise.retain(|(n, _)| other(n));
                            m.noise.push((title.clone(), now.noise));
                        }
                    });
                    self.preset_name[which] = title.clone();
                }
                if ui.button("Cancel").clicked() {
                    open = false;
                }
            });
        });
        if open && !r.should_close() {
            self.naming = Some((which, name));
        }
    }

    fn model_box(&mut self, ui: &mut Ui, which: usize, side: f32) {
        ui.label(RichText::new("Listening model").size(12.0).color(SOFT));
        let (net, list) = if which == 0 { (&mut self.now.reverb.net, NetId::REVERB) } else { (&mut self.now.noise.net, NetId::NOISE) };
        let lib = match &self.models {
            Models::Ready(l) => Some(l.clone()),
            _ => None,
        };
        ComboBox::from_id_salt("model").selected_text(net.label()).width(side).show_ui(ui, |ui| {
            for id in list {
                let there = lib.as_ref().is_none_or(|l| l.has(id));
                ui.add_enabled_ui(there, |ui| ui.selectable_value(net, id, id.label()).on_hover_text(id.hint()));
            }
        });
        ui.add(Label::new(RichText::new(net.hint()).size(12.0).color(SOFT)).wrap());
        ui.add_space(8.0);
    }

    fn reverb_controls(&mut self, ui: &mut Ui, look: Look, side: f32) {
        self.model_box(ui, 0, side);
        let r = &mut self.now.reverb;
        ui.label(RichText::new("Analysis / Result").size(12.0).color(SOFT));
        ComboBox::from_id_salt("mode")
            .selected_text(r.mode.label())
            .width(side)
            .show_ui(ui, |ui| {
                for m in Mode::ALL {
                    ui.selectable_value(&mut r.mode, m, m.label());
                }
            })
            .response
            .on_hover_text("Single: left and right are judged together, which keeps the stereo picture steady.\nDouble: each side is judged alone, for sides that differ a lot (twice the work).\nMono: both sides are blended into one at the end.");
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Presence").size(12.0).color(SOFT));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| ui.label(RichText::new(format!("{:.0}", r.presence)).size(13.0).color(INK)));
        });
        slider(ui, &mut r.presence, Some(50.0), 50.0, if r.on { look.accent } else { FAINT }, "Presence", side)
            .on_hover_text("Gives back the warmth and closeness that leaves together with the room.\n50 matches the colour of the recording, more sounds closer. Double-click for 50.");
    }

    fn noise_controls(&mut self, ui: &mut Ui, look: Look, side: f32) {
        self.model_box(ui, 1, side);
        let n = &mut self.now.noise;
        ui.label(RichText::new("Analysis").size(12.0).color(SOFT));
        let colour = if n.on { look.accent } else { FAINT };
        pick(
            ui,
            &mut n.double,
            &[
                (false, "Single", "Left and right are judged together, which keeps the stereo picture steady"),
                (true, "Double", "Each side is judged alone, for noise that differs left and right (twice the work)"),
            ],
            colour,
            (side - 4.0) / 2.0,
        );
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let (rect, _) = ui.allocate_exact_size(Vec2::splat(58.0), Sense::hover());
            Knob { value: &mut n.width, reset: 100.0, look, decor: Decor::Plain, name: "Stereo width", energy: 0.0, lit: n.on }
                .show(ui, rect)
                .on_hover_text("100 keeps the stereo picture, 0 blends both sides into one (mono)");
            ui.vertical(|ui| {
                ui.add_space(4.0);
                ui.label(RichText::new("Stereo width").size(12.0).color(SOFT));
                ui.add(DragValue::new(&mut n.width).range(0.0..=100.0).speed(0.4).max_decimals(0));
            });
        });
    }

    fn listen_to(&mut self, ui: &mut Ui) {
        let mut original = self.player.shared.original.load(Relaxed);
        let tips = ("Hear the cleaned sound", "Hear the sound as it was, at the same moment");
        if pick(ui, &mut original, &[(false, "Cleaned", tips.0), (true, "Original", tips.1)], INK, 74.0) {
            self.player.shared.original.store(original, Relaxed);
        }
    }

    /// The plugin's bottom line: news, or what to do first.
    fn status(&mut self, ui: &mut Ui, rect: Rect) {
        let time = ui.input(|i| i.time);
        if self.message.as_ref().is_some_and(|(_, bad, since)| time - since > if *bad { 12.0 } else { 7.0 }) {
            self.message = None;
        }
        let (text, colour) = match (&self.message, &self.models) {
            (Some((t, true, _)), _) => (t.as_str(), Color32::from_rgb(255, 150, 120)),
            (Some((t, false, _)), _) => (t.as_str(), Color32::from_rgb(140, 220, 165)),
            (None, Models::Missing) => ("First choose your listening models at the top right. Until then the sound passes through unchanged.", w::ROOM.accent),
            _ => ("Echo is removed first, then noise. Double-click a knob to set it back.", FAINT),
        };
        ui.painter().with_clip_rect(rect).text(rect.left_center() + vec2(2.0, 0.0), Align2::LEFT_CENTER, text, FontId::proportional(13.0), colour);
    }

    /// The recording and the buttons that belong to it.
    fn deck(&mut self, ui: &mut Ui, rect: Rect) {
        ui.painter().rect_filled(rect, 14.0, PANEL);
        let inner = rect.shrink2(vec2(14.0, 10.0));
        let top = Rect::from_min_size(inner.min, vec2(inner.width(), 24.0));
        let buttons = Rect::from_min_max(pos2(inner.left(), inner.bottom() - 38.0), inner.max);
        let wave = Rect::from_min_max(pos2(inner.left(), top.bottom() + 6.0), pos2(inner.right(), buttons.top() - 8.0));
        let state = self.player.state();
        let clock = |s: f64| format!("{}:{:04.1}", (s / 60.0) as u32, s % 60.0);

        let p = ui.painter().with_clip_rect(rect);
        let title = match (&self.rec, state) {
            (_, State::Live) => "Live: cleaning your microphone".to_string(),
            (Some(r), _) => r.name.clone(),
            _ => "No recording yet".into(),
        };
        let name = p.text(top.left_center(), Align2::LEFT_CENTER, title, FontId::proportional(15.0), INK);
        if let (Some(r), true) = (&self.rec, state != State::Live) {
            let at = self.player.shared.at.load(Relaxed) as f64 / r.clip.rate as f64;
            let kind = if r.clip.ch.len() == 2 { "stereo" } else { "mono" };
            let text = format!("{} / {}    {}, {kind}", clock(at), clock(r.clip.seconds()), khz(r.clip.rate));
            p.text(top.right_center(), Align2::RIGHT_CENTER, text, FontId::proportional(13.0), SOFT);
        }
        let time = ui.input(|i| i.time);
        if let Some((text, bad, since)) = &self.message {
            let life = if *bad { 12.0 } else { 7.0 };
            if time - since > life {
                self.message = None;
            } else {
                let c = if *bad { Color32::from_rgb(255, 150, 120) } else { Color32::from_rgb(140, 220, 165) };
                p.text(pos2(name.right() + 20.0, top.center().y), Align2::LEFT_CENTER, text, FontId::proportional(13.0), c);
            }
        } else if state != State::Stopped && self.player.shared.gaps.load(Relaxed) > self.gaps + 3 {
            self.gaps = self.player.shared.gaps.load(Relaxed);
            self.say("The computer cannot keep up while listening. Try Broad ECO or Single analysis. Saving is not affected.", true);
        }
        self.waveform(ui, wave, state);

        ui.scope_builder(UiBuilder::new().max_rect(buttons).layout(Layout::left_to_right(Align::Center)), |ui| {
            let some = self.rec.is_some();
            let playing = state == State::Playing;
            if icon_button(ui, Icon::Start, "", None, some, vec2(38.0, 34.0), "Back to the start").on_hover_text("Back to the start (Home)").clicked() {
                self.go_to(0);
            }
            let (icon, word) = if playing { (Icon::Pause, "Pause") } else { (Icon::Play, "Play") };
            if icon_button(ui, icon, word, Some(w::NOISE.accent), some, vec2(104.0, 34.0), word).on_hover_text("Space").clicked() {
                if state == State::Live {
                    self.play(0);
                } else {
                    self.toggle_play();
                }
            }
            let mut repeat = self.player.shared.repeat.load(Relaxed);
            if ui.add(toggle(repeat, "Repeat")).on_hover_text("Start again at the end").clicked() {
                repeat = !repeat;
                self.player.shared.repeat.store(repeat, Relaxed);
            }
            ui.add_space(8.0);
            self.listen_to(ui);
            ui.add_space(8.0);
            ui.label("Volume");
            let mut volume = self.player.shared.volume() * 100.0;
            if slider(ui, &mut volume, None, 100.0, SOFT, "Volume", 104.0).changed() {
                self.player.shared.set_volume(volume / 100.0);
            }
            ui.add_space(8.0);
            let live = state == State::Live;
            let b = toggle(live, if live { "Stop live" } else { "Live microphone" });
            if ui.add(b).on_hover_text("Clean what your microphone or sound input hears, as you speak.\nWear headphones, or the loudspeaker will whistle.").clicked() {
                self.gaps = self.player.shared.gaps.load(Relaxed);
                self.player.send(if live { Cmd::Stop } else { Cmd::Live });
                if !live {
                    self.say("Wear headphones, or the loudspeaker will whistle.", false);
                }
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if let Some(s) = self.saving.clone() {
                    if ui.button("Stop").clicked() {
                        s.stop.store(true, Relaxed);
                    }
                    ui.add(ProgressBar::new(s.get()).desired_width(190.0).text(format!("Cleaning {:.0} %", s.get() * 100.0)).fill(Color32::from_rgb(40, 120, 126)));
                    return;
                }
                let can = self.can_save();
                let text = RichText::new("Save cleaned file…").strong();
                let b = if can { Button::new(text.color(Color32::from_rgb(24, 18, 12))).fill(w::ROOM.accent) } else { Button::new(text) };
                let b = b.min_size(vec2(0.0, 34.0));
                if ui.add_enabled(can, b).on_hover_text("Clean the whole recording and save it as a new file (Ctrl+S)").clicked() {
                    self.ask_save();
                }
                let depth = |d| match d {
                    Depth::Bits16 => "16-bit",
                    Depth::Bits24 => "24-bit",
                    Depth::Float32 => "32-bit",
                };
                ComboBox::from_id_salt("depth").selected_text(depth(self.depth)).width(72.0).show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.depth, Depth::Bits16, "16-bit (CD quality)");
                    ui.selectable_value(&mut self.depth, Depth::Bits24, "24-bit (studio)");
                    ui.selectable_value(&mut self.depth, Depth::Float32, "32-bit (never cuts loud moments)");
                });
            });
        });
    }

    fn waveform(&mut self, ui: &mut Ui, rect: Rect, state: State) {
        let r = ui.interact(rect, ui.scope_id().with("wave"), Sense::click_and_drag());
        let p = ui.painter().with_clip_rect(rect);
        p.rect_filled(rect, 8.0, Color32::from_rgb(12, 14, 20));
        if self.rec.is_none() || state == State::Live {
            let text = match (state, &self.models, self.opening) {
                (State::Live, ..) => "Speak, and watch the round graphs above",
                (_, _, true) => "Opening…",
                (_, Models::Missing, _) => "First choose your listening models at the top right, then drop a recording here",
                _ => "Drop a recording here, or click to choose one",
            };
            p.text(rect.center(), Align2::CENTER_CENTER, text, FontId::proportional(15.0), SOFT);
            if r.on_hover_cursor(CursorIcon::PointingHand).clicked() && state != State::Live {
                self.ask_file();
            }
            return;
        }
        let rec = self.rec.as_ref().unwrap();
        let heard = self.player.shared.heard.lock().unwrap();
        let n = rec.peaks.len();
        let top = rec.peaks.iter().fold(0.05f32, |m, v| m.max(*v));
        let columns = (rect.width() / 3.0) as usize;
        for c in 0..columns {
            let (a, b) = (c * n / columns, ((c + 1) * n / columns).max(c * n / columns + 1).min(n));
            let most = |v: &[f32]| v.get(a..b).map_or(-1.0, |s| s.iter().fold(-1.0f32, |m, x| m.max(*x)));
            let x = rect.left() + c as f32 * 3.0 + 1.5;
            let bar = |level: f32, colour| {
                let h = (level / top).clamp(0.0, 1.0).sqrt() * (rect.height() / 2.0 - 5.0);
                p.line_segment([pos2(x, rect.center().y - h - 0.5), pos2(x, rect.center().y + h + 0.5)], Stroke::new(2.0, colour));
            };
            let done = most(&heard);
            bar(most(&rec.peaks), if done < 0.0 { Color32::from_rgb(92, 100, 122) } else { Color32::from_rgb(86, 58, 88) });
            if done >= 0.0 {
                bar(done, w::NOISE.accent);
            }
        }
        drop(heard);
        let len = rec.clip.len();
        let spot = |x: f32| ((x - rect.left()) / rect.width()).clamp(0.0, 1.0);
        let mut at = self.player.shared.at.load(Relaxed) as f32 / len as f32;
        let released = r.clicked() || r.drag_stopped();
        if let (true, Some(m)) = (released || r.dragged() || r.is_pointer_button_down_on(), r.interact_pointer_pos()) {
            at = spot(m.x);
        }
        let x = rect.left() + rect.width() * at;
        p.line_segment([pos2(x, rect.top()), pos2(x, rect.bottom())], Stroke::new(2.0, INK));
        p.circle_filled(pos2(x, rect.top() + 4.0), 4.0, INK);
        if released {
            self.go_to((at as f64 * len as f64) as usize);
        }
        r.on_hover_text_at_pointer("Click to jump there. Grey-purple is the original, bright is the cleaned sound.");
    }
}

/// A small round mark in front of a line.
fn dot(ui: &mut Ui, colour: Color32) {
    let (rect, _) = ui.allocate_exact_size(vec2(10.0, 14.0), Sense::hover());
    ui.painter().circle_filled(rect.center(), 4.0, colour);
}

fn write_png(path: &Path, image: &egui::ColorImage) -> Result<(), String> {
    let f = std::fs::File::create(path).map_err(|e| e.to_string())?;
    let mut e = png::Encoder::new(std::io::BufWriter::new(f), image.size[0] as u32, image.size[1] as u32);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Eight);
    let data: Vec<u8> = image.pixels.iter().flat_map(|p| [p.r(), p.g(), p.b()]).collect();
    e.write_header().and_then(|mut w| w.write_image_data(&data)).map_err(|e| e.to_string())
}

/// A button that stays lit while its option is on.
fn toggle(on: bool, label: &str) -> Button<'_> {
    let b = Button::new(RichText::new(label).color(if on { Color32::from_rgb(16, 18, 24) } else { INK })).min_size(vec2(0.0, 34.0));
    if on { b.fill(INK) } else { b }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Hand {
        ctx: Context,
        app: App,
        time: f64,
    }

    impl Hand {
        fn new() -> Self {
            let ctx = Context::default();
            let models: Vec<PathBuf> = std::env::var_os("VC_MODELS").map(PathBuf::from).into_iter().collect();
            let app = App::new(&ctx, Options { models, example: true, mute: true, ..Default::default() });
            let mut h = Self { ctx, app, time: 0.0 };
            for _ in 0..400 {
                h.frame(vec![]);
                if h.app.rec.is_some() && !matches!(h.app.models, Models::Loading) {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            h
        }
        fn frame(&mut self, events: Vec<Event>) {
            self.time += 0.1;
            let input = RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1180.0, 760.0))), time: Some(self.time), events, focused: true, ..Default::default() };
            let app = &mut self.app;
            let mut out = self.ctx.run_ui(input, |ui| app.draw(ui));
            out.textures_delta.clear();
        }
        fn press(&mut self, p: Pos2, down: bool) {
            self.frame(vec![Event::PointerMoved(p), Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: down, modifiers: Modifiers::NONE }]);
        }
        fn click(&mut self, x: f32, y: f32) {
            self.time += 1.0;
            self.frame(vec![Event::PointerMoved(pos2(x, y))]);
            self.press(pos2(x, y), true);
            self.press(pos2(x, y), false);
            self.frame(vec![]);
        }
        fn drag(&mut self, from: Pos2, by: Vec2) {
            self.time += 1.0;
            self.frame(vec![Event::PointerMoved(from)]);
            self.press(from, true);
            for i in 1..=10 {
                self.frame(vec![Event::PointerMoved(from + by * i as f32 / 10.0)]);
            }
            self.press(from + by, false);
            self.frame(vec![]);
        }
        fn key(&mut self, key: Key, modifiers: Modifiers) {
            self.frame(vec![Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers }]);
            self.frame(vec![]);
        }
    }

    /// Uses every control at the places seen in the window's picture.
    #[test]
    fn controls_do_what_they_say() {
        let _quiet = crate::QUIET.read().unwrap_or_else(|e| e.into_inner());
        let mut h = Hand::new();
        assert!(h.app.rec.is_some());
        if !matches!(h.app.models, Models::Ready(_)) {
            h.app.without_models();
        }
        // Big knobs: drag, undo, redo, arrow keys, double-click.
        h.drag(pos2(323.0, 265.0), vec2(0.0, -100.0));
        assert_eq!(h.app.now.reverb.amount, 45.0);
        h.drag(pos2(903.0, 265.0), vec2(0.0, -300.0));
        assert_eq!(h.app.now.noise.amount, 100.0);
        h.key(Key::ArrowDown, Modifiers::NONE);
        assert_eq!(h.app.now.noise.amount, 99.0);
        h.click(409.0, 31.0); // Undo
        assert_eq!(h.app.now.noise.amount, 100.0);
        h.key(Key::Z, Modifiers::COMMAND);
        assert_eq!((h.app.now.noise.amount, h.app.now.reverb.amount), (0.0, 45.0));
        h.click(469.0, 31.0); // Redo
        assert_eq!(h.app.now.noise.amount, 100.0);
        // A and B, copying.
        h.click(563.0, 31.0);
        assert_eq!(h.app.now, Settings::default());
        h.click(530.0, 31.0);
        assert_eq!(h.app.now.reverb.amount, 45.0);
        h.click(636.0, 31.0);
        h.click(563.0, 31.0);
        assert_eq!(h.app.now.reverb.amount, 45.0);
        // Switches, analysis, width, presence.
        h.click(49.0, 87.0);
        h.click(629.0, 87.0);
        assert!(!h.app.now.reverb.on && !h.app.now.noise.on);
        h.click(49.0, 87.0);
        h.click(740.0, 255.0);
        assert!(h.app.now.noise.double && h.app.now.reverb.on);
        h.drag(pos2(639.0, 311.0), vec2(0.0, 100.0));
        assert_eq!(h.app.now.noise.width, 55.0);
        h.click(190.0, 335.0);
        assert!(h.app.now.reverb.presence > 90.0);
        // Presets: next from the current one, and the list.
        h.click(1076.0, 87.0);
        assert_eq!(h.app.now.noise, presets::noise()[0].1);
        h.click(1076.0, 87.0);
        assert_eq!(h.app.now.noise, presets::noise()[1].1);
        h.click(831.0, 87.0);
        assert_eq!(h.app.now.noise, presets::noise()[0].1);
        h.click(953.0, 87.0);
        h.click(900.0, 170.0);
        assert_ne!(h.app.now.noise, presets::noise()[0].1);
        // Listening model list.
        h.click(118.0, 151.0);
        h.click(90.0, 222.0);
        assert_ne!(h.app.now.reverb.net, NetId::Dialogue1);
        // Reset buttons, Original, Repeat, jumping in the recording.
        h.click(1122.0, 87.0);
        assert!(h.app.player.shared.reset_noise.load(Relaxed));
        h.click(381.0, 721.0);
        assert!(h.app.player.shared.original.load(Relaxed));
        h.click(220.0, 721.0);
        assert!(h.app.player.shared.repeat.load(Relaxed));
        h.click(590.0, 610.0);
        let at = h.app.player.shared.at.load(Relaxed) as f32 / h.app.rec.as_ref().unwrap().clip.len() as f32;
        assert!((at - 0.5).abs() < 0.01, "{at}");
        h.key(Key::Home, Modifiers::NONE);
        assert_eq!(h.app.player.shared.at.load(Relaxed), 0);
    }

    /// The help appears after half a second on the button, not before, and goes with the pointer.
    #[test]
    fn help_waits_half_a_second() {
        let _quiet = crate::QUIET.read().unwrap_or_else(|e| e.into_inner());
        let mut h = Hand::new();
        let button = pos2(1080.0, 31.0);
        let shown = |h: &Hand| h.app.help.is_some_and(|(_, since)| h.time - since >= 0.5);
        h.frame(vec![Event::PointerMoved(button)]);
        h.frame(vec![]);
        let start = h.app.help.unwrap().1;
        while h.time - start < 0.35 {
            h.frame(vec![]);
            assert!(!shown(&h));
        }
        for _ in 0..3 {
            h.frame(vec![]);
        }
        assert!(shown(&h));
        h.frame(vec![Event::PointerMoved(pos2(700.0, 610.0))]);
        h.frame(vec![]);
        assert!(h.app.help.is_none());
        // A click opens the window with one line for each part.
        h.click(button.x, button.y);
        assert!(h.app.choosing);
    }

    /// Without its models a card does nothing, and its button opens the window to add them.
    #[test]
    fn a_card_without_models_is_off() {
        let _quiet = crate::QUIET.read().unwrap_or_else(|e| e.into_inner());
        let mut h = Hand::new();
        h.app.models = Models::Missing;
        let before = h.app.now;
        h.drag(pos2(323.0, 200.0), vec2(0.0, -100.0));
        h.click(49.0, 87.0);
        assert_eq!(h.app.now, before);
        h.click(300.0, 274.0);
        assert!(h.app.choosing);
    }

    #[test]
    fn saving_keeps_the_original_safe() {
        let _quiet = crate::QUIET.read().unwrap_or_else(|e| e.into_inner());
        let mut h = Hand::new();
        if !matches!(h.app.models, Models::Ready(_)) {
            return;
        }
        let dir = std::env::temp_dir().join(format!("voice-cleaner-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let source = dir.join("voice.wav");
        std::fs::write(&source, EXAMPLE).unwrap();
        h.app.rec.as_mut().unwrap().path = Some(source.clone());
        h.app.save(source.clone());
        assert!(h.app.saving.is_none() && h.app.message.as_ref().unwrap().1);
        assert_eq!(std::fs::read(&source).unwrap(), EXAMPLE);
        h.app.now.noise.amount = 100.0;
        h.app.save(dir.join("clean"));
        while h.app.saving.is_some() {
            std::thread::sleep(std::time::Duration::from_millis(20));
            h.frame(vec![]);
        }
        let (clip, _) = Clip::open(&dir.join("clean.wav")).unwrap();
        assert_eq!(clip.len(), h.app.rec.as_ref().unwrap().clip.len());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
