//! The hand-drawn parts of the window: knobs, sliders, switches, the round graph.

use eframe::egui::{self, *};
use std::f32::consts::{PI, TAU};

pub const BACK: Color32 = Color32::from_rgb(13, 15, 21);
pub const PANEL: Color32 = Color32::from_rgb(21, 24, 33);
pub const RAISED: Color32 = Color32::from_rgb(33, 37, 49);
pub const EDGE: Color32 = Color32::from_rgb(46, 51, 66);
pub const INK: Color32 = Color32::from_rgb(232, 235, 243);
pub const SOFT: Color32 = Color32::from_rgb(160, 167, 186);
pub const FAINT: Color32 = Color32::from_rgb(104, 111, 131);

/// Colours of one of the two cards.
#[derive(Clone, Copy)]
pub struct Look {
    pub base: Color32,
    pub glow: Color32,
    pub accent: Color32,
    pub removed: Color32,
}

pub const ROOM: Look = Look {
    base: Color32::from_rgb(38, 28, 25),
    glow: Color32::from_rgb(122, 74, 38),
    accent: Color32::from_rgb(250, 168, 84),
    removed: Color32::from_rgb(226, 122, 44),
};
pub const NOISE: Look = Look {
    base: Color32::from_rgb(18, 33, 44),
    glow: Color32::from_rgb(22, 96, 116),
    accent: Color32::from_rgb(92, 220, 214),
    removed: Color32::from_rgb(222, 84, 190),
};

pub fn fade(c: Color32, a: f32) -> Color32 {
    c.gamma_multiply(a.clamp(0.0, 1.0))
}

pub fn mix(a: Color32, b: Color32, t: f32) -> Color32 {
    a.lerp_to_gamma(b, t.clamp(0.0, 1.0))
}

pub fn style(ctx: &Context) {
    ctx.set_theme(Theme::Dark);
    ctx.all_styles_mut(|s| {
        s.text_styles.insert(TextStyle::Body, FontId::proportional(14.0));
        s.text_styles.insert(TextStyle::Button, FontId::proportional(14.0));
        s.text_styles.insert(TextStyle::Small, FontId::proportional(12.0));
        s.spacing.button_padding = vec2(10.0, 6.0);
        s.spacing.interact_size.y = 30.0;
        s.spacing.item_spacing = vec2(8.0, 8.0);
        s.interaction.selectable_labels = false;
        let v = &mut s.visuals;
        v.panel_fill = BACK;
        v.window_fill = Color32::from_rgb(27, 31, 42);
        v.window_stroke = Stroke::new(1.0, EDGE);
        v.extreme_bg_color = Color32::from_rgb(12, 14, 20);
        v.override_text_color = None;
        v.selection.bg_fill = Color32::from_rgb(52, 92, 116);
        v.selection.stroke = Stroke::new(1.0, INK);
        for (w, fill, text) in [
            (&mut v.widgets.noninteractive, PANEL, SOFT),
            (&mut v.widgets.inactive, RAISED, INK),
            (&mut v.widgets.hovered, Color32::from_rgb(45, 50, 66), Color32::WHITE),
            (&mut v.widgets.active, Color32::from_rgb(56, 62, 82), Color32::WHITE),
            (&mut v.widgets.open, Color32::from_rgb(45, 50, 66), Color32::WHITE),
        ] {
            w.bg_fill = fill;
            w.weak_bg_fill = fill;
            w.fg_stroke = Stroke::new(1.0, text);
            w.bg_stroke = Stroke::NONE;
            w.corner_radius = CornerRadius::same(7);
            w.expansion = 0.0;
        }
        v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, EDGE);
        v.widgets.hovered.bg_stroke = Stroke::new(1.0, Color32::from_rgb(84, 92, 116));
    });
}

/// A soft round light.
pub fn glow(p: &Painter, centre: Pos2, radius: f32, colour: Color32) {
    let mut m = Mesh::default();
    const N: u32 = 48;
    let rings = [(0.0, 1.0), (0.35, 0.72), (0.65, 0.3), (1.0, 0.0)];
    for (r, a) in rings {
        for i in 0..N {
            m.colored_vertex(centre + Vec2::angled(i as f32 * TAU / N as f32) * radius * r, fade(colour, a));
        }
    }
    for r in 0..rings.len() as u32 - 1 {
        for i in 0..N {
            let (a, b) = (r * N + i, r * N + (i + 1) % N);
            m.add_triangle(a, b, a + N);
            m.add_triangle(b, b + N, a + N);
        }
    }
    p.add(m);
}

fn arc(p: &Painter, c: Pos2, r: f32, from: f32, to: f32, s: Stroke) {
    let n = ((to - from).abs() * r / 3.0).ceil().max(2.0) as usize;
    let points: Vec<Pos2> = (0..=n).map(|i| c + Vec2::angled(from + (to - from) * i as f32 / n as f32) * r).collect();
    if to - from > 0.001 {
        p.circle_filled(points[0], s.width / 2.0, s.color);
        p.circle_filled(points[n], s.width / 2.0, s.color);
        p.line(points, s);
    }
}

const START: f32 = PI * 0.75;
const SWEEP: f32 = PI * 1.5;

#[derive(Clone, Copy, PartialEq)]
pub enum Decor {
    /// Echo rings that die away as more of the room is removed.
    Rings,
    /// Restless dots that settle on a clean line as more noise is removed.
    Dots,
    Plain,
}

pub struct Knob<'a> {
    pub value: &'a mut f32,
    pub reset: f32,
    pub look: Look,
    pub decor: Decor,
    pub name: &'a str,
    /// 0–1: how loud the sound is now; makes the decoration move.
    pub energy: f32,
    pub lit: bool,
}

impl Knob<'_> {
    /// Drag up or down, scroll, use the arrow keys, or double-click to go back.
    pub fn show(self, ui: &mut Ui, rect: Rect) -> Response {
        let Knob { value, reset, look, decor, name, energy, lit } = self;
        let id = ui.scope_id().with(("knob", name));
        let c = rect.center();
        let radius = rect.width().min(rect.height()) / 2.0;
        let big = decor != Decor::Plain;
        let dial = if big { radius * 0.7 } else { radius * 0.86 };
        let mut r = ui.interact(Rect::from_center_size(c, Vec2::splat(dial * 2.15)), id, Sense::click_and_drag());
        let old = *value;
        if r.drag_started() || r.clicked() {
            r.request_focus();
        }
        if r.dragged() {
            let fine = if ui.input(|i| i.modifiers.shift) { 0.2 } else { 1.0 };
            let d = r.drag_delta();
            // The exact value is kept aside, so slow movements add up.
            let exact = ui.data(|m| m.get_temp::<f32>(id)).unwrap_or(*value);
            let exact = (exact + (d.x - d.y) * 0.45 * fine).clamp(0.0, 100.0);
            ui.data_mut(|m| m.insert_temp(id, exact));
            *value = if fine < 1.0 { (exact * 10.0).round() / 10.0 } else { exact.round() };
        } else {
            ui.data_mut(|m| m.remove::<f32>(id));
        }
        if r.double_clicked() {
            *value = reset;
        }
        if r.hovered() {
            let turn = ui.input(|i| i.smooth_scroll_delta().y);
            if turn != 0.0 {
                let left = ui.data(|m| m.get_temp::<f32>(id.with("wheel"))).unwrap_or(0.0) + turn / 12.0;
                *value = (*value + left.trunc()).clamp(0.0, 100.0);
                ui.data_mut(|m| m.insert_temp(id.with("wheel"), left.fract()));
            }
        }
        if r.has_focus() {
            ui.memory_mut(|m| {
                m.set_focus_lock_filter(id, EventFilter { vertical_arrows: true, horizontal_arrows: true, ..Default::default() })
            });
            let step = ui.input(|i| {
                let n = |k| i.num_presses(k) as f32;
                n(Key::ArrowUp) + n(Key::ArrowRight) - n(Key::ArrowDown) - n(Key::ArrowLeft) + 10.0 * (n(Key::PageUp) - n(Key::PageDown))
            });
            *value = (*value + step).clamp(0.0, 100.0);
        }
        if *value != old {
            r.mark_changed();
        }
        let shown = *value;
        r.widget_info(|| WidgetInfo::slider(true, shown as f64, name));

        let p = ui.painter();
        let t = *value / 100.0;
        let accent = if lit { look.accent } else { FAINT };
        let time = ui.input(|i| i.time) as f32;
        match decor {
            Decor::Rings => {
                for i in 0..5 {
                    let phase = (i as f32 + (time * 0.35 * energy.min(1.0)).fract()) / 5.0;
                    let a = (1.0 - phase) * (0.12 + 0.5 * (1.0 - t)) * if lit { 1.0 } else { 0.4 };
                    // As the room goes, the echoes draw in towards the voice.
                    let rr = dial * 1.1 + (radius * 1.0 - dial * 1.1) * phase * (1.0 - 0.75 * t);
                    p.circle_stroke(c, rr, Stroke::new(2.2 * (1.0 - phase) + 0.6, fade(accent, a)));
                }
            }
            Decor::Dots => {
                const N: usize = 96;
                for i in 0..N {
                    let f = i as f32;
                    // Fixed scatter for every dot, moving only while there is sound.
                    let h = ((f * 12.9898).sin() * 43758.547).fract().abs();
                    let wobble = (time * (2.0 + h * 5.0) + f * 1.7).sin() * energy * 0.35;
                    let loose = (1.0 - t).powf(1.3) * (h + wobble).clamp(0.0, 1.2);
                    let rr = dial * 1.14 + (radius - dial * 1.14) * loose;
                    let a = if lit { 0.35 + 0.5 * t.max(1.0 - h) } else { 0.25 };
                    let col = mix(if lit { look.removed } else { FAINT }, accent, t.max(1.0 - loose * 2.5));
                    p.circle_filled(c + Vec2::angled(f * TAU / N as f32) * rr, 1.7, fade(col, a));
                }
            }
            Decor::Plain => {}
        }
        // The dial itself.
        let body = dial * if big { 0.78 } else { 0.72 };
        if big {
            for i in 0..4 {
                let k = i as f32;
                p.circle_filled(c + vec2(0.0, 4.0 + k), body + 5.0 - k, Color32::from_black_alpha(26));
            }
        }
        p.circle_filled(c, body, Color32::from_rgb(24, 26, 35));
        p.circle_filled(c - vec2(0.0, body * 0.02), body * 0.95, Color32::from_rgb(40, 44, 57));
        p.circle_filled(c, body * 0.88, Color32::from_rgb(30, 33, 44));
        let w = if big { 6.0 } else { 3.5 };
        let track = dial * 0.93;
        arc(p, c, track, START, START + SWEEP, Stroke::new(w, Color32::from_black_alpha(130)));
        if t > 0.0 {
            arc(p, c, track, START, START + SWEEP * t, Stroke::new(w, accent));
        }
        let dir = Vec2::angled(START + SWEEP * t);
        p.line_segment([c + dir * body * 0.62, c + dir * body * 0.84], Stroke::new(if big { 4.0 } else { 2.5 }, accent));
        if r.has_focus() {
            p.circle_stroke(c, body + 1.0, Stroke::new(1.0, fade(INK, 0.5)));
        }
        r.on_hover_cursor(CursorIcon::ResizeVertical)
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum Icon {
    Play,
    Pause,
    Start,
    Next,
    Previous,
}

/// A button with a drawn sign and, if wanted, a word next to it.
pub fn icon_button(ui: &mut Ui, icon: Icon, label: &str, fill: Option<Color32>, enabled: bool, size: Vec2, name: &str) -> Response {
    let (rect, r) = ui.allocate_exact_size(size, if enabled { Sense::click() } else { Sense::hover() });
    r.widget_info(|| WidgetInfo::labeled(Role::Button, enabled, name));
    let v = ui.style().interact(&r);
    let back = match fill {
        Some(f) if enabled => if r.hovered() { mix(f, Color32::WHITE, 0.2) } else { f },
        _ if enabled => v.weak_bg_fill,
        _ => fade(RAISED, 0.6),
    };
    let ink = if !enabled { FAINT } else if fill.is_some() { Color32::from_rgb(14, 20, 26) } else { INK };
    let p = ui.painter();
    p.rect_filled(rect, 7.0, back);
    if r.has_focus() {
        p.rect_stroke(rect, 7.0, Stroke::new(1.5, INK), StrokeKind::Inside);
    }
    let text = (!label.is_empty()).then(|| p.layout_no_wrap(label.into(), FontId::proportional(15.0), ink));
    let wide = text.as_ref().map_or(0.0, |g| g.size().x + 9.0);
    let c = pos2(rect.center().x - wide / 2.0, rect.center().y);
    let tri = |x: f32, h: f32, d: f32| Shape::convex_polygon(vec![c + vec2(x - d * h * 0.8, -h), c + vec2(x + d * h * 0.8, 0.0), c + vec2(x - d * h * 0.8, h)], ink, Stroke::NONE);
    let bar = |x: f32, h: f32| p.rect_filled(Rect::from_center_size(c + vec2(x, 0.0), vec2(3.4, h * 2.0)), 1.0, ink);
    match icon {
        Icon::Play => _ = p.add(tri(0.0, 6.5, 1.0)),
        Icon::Next => _ = p.add(tri(0.0, 4.5, 1.0)),
        Icon::Previous => _ = p.add(tri(0.0, 4.5, -1.0)),
        Icon::Pause => {
            bar(-3.2, 6.5);
            bar(3.2, 6.5);
        }
        Icon::Start => {
            bar(-6.0, 6.0);
            p.add(tri(2.0, 6.0, -1.0));
        }
    }
    if let Some(g) = text {
        p.galley(pos2(c.x + 14.0, c.y - g.size().y / 2.0), g, ink);
    }
    if enabled { r.on_hover_cursor(CursorIcon::PointingHand) } else { r }
}

/// On/off switch.
pub fn switch(ui: &mut Ui, on: &mut bool, colour: Color32, name: &str) -> Response {
    let (rect, mut r) = ui.allocate_exact_size(vec2(38.0, 22.0), Sense::click());
    if r.clicked() {
        *on = !*on;
        r.mark_changed();
    }
    let now = *on;
    r.widget_info(|| WidgetInfo::selected(Role::CheckBox, true, now, name));
    let t = ui.ctx().animate_bool_with_time(r.id, *on, 0.12);
    let p = ui.painter();
    p.rect_filled(rect, 11.0, mix(Color32::from_rgb(48, 52, 66), fade(colour, 0.85), t));
    p.circle_filled(pos2(rect.left() + 11.0 + 16.0 * t, rect.center().y), 8.0, mix(SOFT, Color32::WHITE, t));
    if r.has_focus() {
        p.rect_stroke(rect.expand(2.0), 13.0, Stroke::new(1.0, fade(INK, 0.6)), StrokeKind::Outside);
    }
    r.on_hover_cursor(CursorIcon::PointingHand)
}

/// Two or more choices side by side; returns true when the choice changed.
pub fn pick<T: PartialEq + Copy>(ui: &mut Ui, now: &mut T, options: &[(T, &str, &str)], colour: Color32, each: f32) -> bool {
    let (rect, _) = ui.allocate_exact_size(vec2(each * options.len() as f32 + 4.0, 30.0), Sense::hover());
    ui.painter().rect_filled(rect, 8.0, Color32::from_black_alpha(90));
    let mut changed = false;
    for (i, (v, label, tip)) in options.iter().enumerate() {
        let cell = Rect::from_min_size(rect.min + vec2(2.0 + i as f32 * each, 2.0), vec2(each, 26.0));
        let r = ui.interact(cell, ui.scope_id().with(("pick", label, i)), Sense::click()).on_hover_cursor(CursorIcon::PointingHand);
        let on = *now == *v;
        r.widget_info(|| WidgetInfo::selected(Role::RadioButton, true, on, *label));
        if on {
            ui.painter().rect_filled(cell, 6.0, fade(colour, 0.9));
        } else if r.hovered() || r.has_focus() {
            ui.painter().rect_filled(cell, 6.0, Color32::from_white_alpha(14));
        }
        let ink = if on { Color32::from_rgb(16, 18, 24) } else { SOFT };
        ui.painter().text(cell.center(), Align2::CENTER_CENTER, label, FontId::proportional(13.0), ink);
        if r.clicked() && !on {
            *now = *v;
            changed = true;
        }
        if !tip.is_empty() {
            r.on_hover_text(*tip);
        }
    }
    changed
}

/// A 0–100 slider with a marked middle.
pub fn slider(ui: &mut Ui, value: &mut f32, middle: Option<f32>, reset: f32, colour: Color32, name: &str, width: f32) -> Response {
    let (rect, mut r) = ui.allocate_exact_size(vec2(width, 22.0), Sense::click_and_drag());
    let (x0, x1, y) = (rect.left() + 8.0, rect.right() - 8.0, rect.center().y);
    if (r.dragged() || r.clicked()) && !r.double_clicked() {
        if let Some(p) = r.interact_pointer_pos() {
            let v = ((p.x - x0) / (x1 - x0) * 100.0).clamp(0.0, 100.0).round();
            if v != *value {
                *value = v;
                r.mark_changed();
            }
        }
    }
    if r.double_clicked() {
        *value = reset;
        r.mark_changed();
    }
    if r.has_focus() {
        ui.memory_mut(|m| m.set_focus_lock_filter(r.id, EventFilter { horizontal_arrows: true, ..Default::default() }));
        let step = ui.input(|i| i.num_presses(Key::ArrowRight) as f32 - i.num_presses(Key::ArrowLeft) as f32);
        if step != 0.0 {
            *value = (*value + step).clamp(0.0, 100.0);
            r.mark_changed();
        }
    }
    let now = *value;
    r.widget_info(|| WidgetInfo::slider(true, now as f64, name));
    let p = ui.painter();
    let at = x0 + (x1 - x0) * now / 100.0;
    let line = |a: f32, b: f32| Rect::from_min_max(pos2(a, y - 2.0), pos2(b, y + 2.0));
    p.rect_filled(line(x0, x1), 2.0, Color32::from_black_alpha(130));
    if let Some(m) = middle {
        let x = x0 + (x1 - x0) * m / 100.0;
        p.line_segment([pos2(x, y - 7.0), pos2(x, y + 7.0)], Stroke::new(1.0, fade(SOFT, 0.6)));
    }
    p.rect_filled(line(x0, at), 2.0, colour);
    let big = r.hovered() || r.dragged() || r.has_focus();
    p.circle_filled(pos2(at, y), if big { 8.0 } else { 7.0 }, INK);
    r.on_hover_cursor(CursorIcon::ResizeHorizontal)
}

pub const POINTS: usize = 500;
const LOW_HZ: f32 = 15.625;
const HIGH_HZ: f32 = 21357.437;
/// Seconds between two updates of the graph (80 in the originals, read as milliseconds).
const STEP: f64 = 0.080;

fn point_hz(i: usize) -> f32 {
    LOW_HZ * (HIGH_HZ / LOW_HZ).powf(i as f32 / (POINTS - 1) as f32)
}

/// Smoothed curves for the round graph: the sound before and after, in decibels.
#[derive(Clone)]
pub struct Graph {
    pub before: Vec<f32>,
    pub after: Vec<f32>,
    last: f64,
}

impl Default for Graph {
    fn default() -> Self {
        Self { before: vec![-140.0; POINTS], after: vec![-140.0; POINTS], last: 0.0 }
    }
}

impl Graph {
    pub fn update(&mut self, view: &crate::dsp::Spectrum, now: f64) {
        if now - self.last < STEP || view.before.len() < 2 {
            return;
        }
        // Keep an even beat, but don't try to catch up after a pause.
        self.last = if now - self.last < 2.0 * STEP { self.last + STEP } else { now };
        let base = 10.0 * (view.frame as f32 / 2.0).log10();
        for (curve, bins) in [(&mut self.before, &view.before), (&mut self.after, &view.after)] {
            for (i, v) in curve.iter_mut().enumerate() {
                let at = (point_hz(i) / view.bin_hz).min(bins.len() as f32 - 1.001);
                let k = at as usize;
                let level = bins[k] + (bins[k + 1] - bins[k]) * (at - k as f32);
                let db = 20.0 * level.max(1e-7).log10() - base;
                // Quick to rise, slow to fall.
                let old = if db > *v { 0.65 } else { 0.9 };
                *v = *v * old + db * (1.0 - old);
            }
        }
    }

    pub fn show(&self, ui: &Ui, rect: Rect, look: Look, lit: bool) {
        let c = rect.center();
        let radius = rect.width().min(rect.height()) / 2.0;
        let p = ui.painter_at(rect.expand(2.0));
        p.circle_filled(c, radius, Color32::from_rgb(10, 12, 18));
        for (hz, label) in [(100.0, "100"), (1000.0, "1k"), (10000.0, "10k")] {
            let x = c.x - radius + 2.0 * radius * (hz / LOW_HZ as f64).ln() as f32 / (HIGH_HZ / LOW_HZ).ln();
            let h = (radius * radius - (x - c.x).powi(2)).max(0.0).sqrt();
            p.line_segment([pos2(x, c.y - h), pos2(x, c.y + h)], Stroke::new(1.0, Color32::from_white_alpha(12)));
            p.text(pos2(x, c.y + h.min(radius * 0.84) - 10.0), Align2::CENTER_CENTER, label, FontId::proportional(10.0), FAINT);
        }
        // −120 to +27 dB from bottom to top, kept inside the circle.
        let place = |i: usize, db: f32| {
            let x = c.x - radius + 2.0 * radius * i as f32 / (POINTS - 1) as f32;
            let h = (radius * radius - (x - c.x).powi(2)).max(0.0).sqrt();
            let y = c.y + radius - 2.0 * radius * ((6.8027 * db + 816.33) / 1000.0).clamp(0.0, 1.1);
            pos2(x, y.clamp(c.y - h, c.y + h))
        };
        let mut m = Mesh::default();
        let mut kept = Mesh::default();
        let ink = if lit { look.removed } else { FAINT };
        for i in 0..POINTS {
            let (a, b) = (place(i, self.before[i]), place(i, self.after[i].min(self.before[i])));
            let floor = place(i, -500.0);
            let n = 2 * i as u32;
            m.colored_vertex(a, fade(ink, 0.95));
            m.colored_vertex(b, fade(ink, 0.45));
            kept.colored_vertex(b, fade(look.accent, if lit { 0.38 } else { 0.1 }));
            kept.colored_vertex(floor, fade(look.accent, 0.04));
            if i > 0 {
                for mesh in [&mut m, &mut kept] {
                    mesh.add_triangle(n - 2, n - 1, n);
                    mesh.add_triangle(n - 1, n + 1, n);
                }
            }
        }
        p.add(kept);
        p.add(m);
        let line = |v: &[f32]| -> Vec<Pos2> { v.iter().enumerate().skip(2).take(POINTS - 4).map(|(i, d)| place(i, *d)).collect() };
        if self.before.iter().any(|d| *d > -115.0) {
            p.line(line(&self.before), Stroke::new(1.4, fade(INK, 0.9)));
        }
        p.circle_stroke(c, radius, Stroke::new(1.5, Color32::from_white_alpha(38)));
    }
}

/// The app's own picture: a clean wave coming out of scattered dots.
pub fn icon() -> egui::IconData {
    const S: usize = 128;
    let mut rgba = vec![0u8; S * S * 4];
    for y in 0..S {
        for x in 0..S {
            let (fx, fy) = (x as f32 + 0.5 - 64.0, y as f32 + 0.5 - 64.0);
            let inside = (62.0 - (fx * fx + fy * fy).sqrt()).clamp(0.0, 1.0);
            let wave = (fx * 0.11).sin() * 24.0 * (-(fx / 40.0).powi(2)).exp();
            let near = (1.0 - ((fy - wave).abs() - 4.0).max(0.0) / 2.0).clamp(0.0, 1.0);
            let t = (fx + 64.0) / 128.0;
            let bg = [20.0, 28.0, 40.0];
            let ink = [250.0 + (92.0 - 250.0) * t, 168.0 + (220.0 - 168.0) * t, 84.0 + (214.0 - 84.0) * t];
            let o = (y * S + x) * 4;
            for k in 0..3 {
                rgba[o + k] = (bg[k] + (ink[k] - bg[k]) * near) as u8;
            }
            rgba[o + 3] = (inside * 255.0) as u8;
        }
    }
    egui::IconData { rgba, width: S as u32, height: S as u32 }
}
