//! The image area. It owns the previews, the zoom and the pan, and shows one of two stages: the
//! before/after view (the result fills the area, the original shows left of a draggable split),
//! or the edit stage of [`canvas_view`], where the border of the picture is dragged to add canvas.

use eframe::egui::{self, Key, Modifiers, Rect, TextureHandle, TextureOptions, Vec2, vec2};
use scaleup_core::{Margins, Registry};

use crate::state::{self, Settings};
use crate::ui::canvas_view::{self, EditInput, EditView, ExtendKey, Stage, StageFacts};
use crate::ui::{canvas_edit, theme};
use crate::worker::Which;

const MIN_ZOOM: f32 = 0.1;
const MAX_ZOOM: f32 = 64.0;
/// What one press of + or - multiplies or divides the zoom by.
const ZOOM_STEP: f32 = 1.25;
/// How close to the split line, in points, a press takes hold of it while zoomed in.
const SPLIT_GRAB: f32 = 12.0;

/// Where an image of size `image` lands inside an `area`-sized view. Zoom 1 fits and centres it.
pub fn fit_rect(image: Vec2, area: Vec2, zoom: f32, pan: Vec2) -> Rect {
    let size = image * fit_scale(image, area) * zoom;
    Rect::from_center_size((area / 2.0 + pan).to_pos2(), size)
}

fn fit_scale(image: Vec2, area: Vec2) -> f32 {
    (area.x / image.x.max(1.0)).min(area.y / image.y.max(1.0))
}

/// The zoom and pan that scale the view by `factor` while the point under `cursor` stays put.
pub fn zoom_about(zoom: f32, pan: Vec2, area: Vec2, cursor: Vec2, factor: f32) -> (f32, Vec2) {
    let centre = area / 2.0 + pan;
    let new_centre = cursor + (centre - cursor) * factor;
    (zoom * factor, new_centre - area / 2.0)
}

/// Where a `before`-sized source lands inside `frame`, the on-screen rectangle of the result of
/// extending it by `m`: at `(left, top) × scale`, `scale` being the frame size over the canvas size.
pub fn before_rect(frame: Rect, before: Vec2, m: Margins) -> Rect {
    let canvas = before + vec2((m.left + m.right) as f32, (m.top + m.bottom) as f32);
    let scale = frame.size() / canvas.max(Vec2::splat(1.0));
    Rect::from_min_size(
        frame.min + vec2(m.left as f32, m.top as f32) * scale,
        before * scale,
    )
}

/// The four bands of `outer` around `inner` (top, bottom, left, right); `inner` lies inside `outer`.
pub fn around(outer: Rect, inner: Rect) -> [Rect; 4] {
    let (o, i) = (outer, inner);
    [
        Rect::from_min_max(o.min, egui::pos2(o.max.x, i.min.y)),
        Rect::from_min_max(egui::pos2(o.min.x, i.max.y), o.max),
        Rect::from_min_max(egui::pos2(o.min.x, i.min.y), egui::pos2(i.min.x, i.max.y)),
        Rect::from_min_max(egui::pos2(i.max.x, i.min.y), egui::pos2(o.max.x, i.max.y)),
    ]
}

/// The zoom at which one image pixel covers one physical pixel.
pub fn one_to_one_zoom(image: Vec2, area: Vec2, pixels_per_point: f32) -> f32 {
    1.0 / (pixels_per_point * fit_scale(image, area))
}

/// Whether a primary drag pressed at `press_x` moves the split line at `split_x`: anywhere while the
/// image fits the view, near the line while zoomed in. Any other primary drag moves the picture,
/// and so does every one while there is no result to compare with.
pub fn drag_moves_split(zoom: f32, press_x: f32, split_x: f32, has_result: bool) -> bool {
    // A little over 1: a zoom scrolled back to the fit is rarely exact.
    let fits = zoom <= 1.001;
    has_result && (fits || (press_x - split_x).abs() <= SPLIT_GRAB)
}

/// What a key does to the view.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ViewKey {
    Fit,
    OneToOne,
    /// Multiplies the zoom.
    Zoom(f32),
}

/// The view action of a key press. Shift is allowed, because some keyboards need it for + or the
/// digits; with Ctrl, Cmd or Alt the key belongs to something else (Ctrl and + scales the window).
pub fn view_key(modifiers: Modifiers, key: Key) -> Option<ViewKey> {
    if modifiers.any() && !modifiers.shift_only() {
        return None;
    }
    match key {
        Key::Num0 => Some(ViewKey::Fit),
        Key::Num1 => Some(ViewKey::OneToOne),
        Key::Plus | Key::Equals => Some(ViewKey::Zoom(ZOOM_STEP)),
        Key::Minus => Some(ViewKey::Zoom(1.0 / ZOOM_STEP)),
        _ => None,
    }
}

/// Whether the view's keys work now: the pointer is over the view or it has the focus, and no popup
/// or text field is using the keyboard.
fn keys_apply(ui: &egui::Ui, rect: Rect, focused: bool) -> bool {
    (focused || ui.rect_contains_pointer(rect))
        && !egui::Popup::is_any_open(ui.ctx())
        && !ui.ctx().text_edit_focused()
}

/// Applies the view keys pressed this frame to a `native`-sized image fitted in an `area`-sized view.
fn apply_view_keys(ui: &egui::Ui, native: Vec2, area: Vec2, zoom: &mut f32, pan: &mut Vec2) {
    let pressed: Vec<ViewKey> = ui.input(|i| {
        i.events
            .iter()
            .filter_map(|e| match e {
                egui::Event::Key {
                    key,
                    pressed: true,
                    modifiers,
                    ..
                } => view_key(*modifiers, *key),
                _ => None,
            })
            .collect()
    });
    for key in pressed {
        match key {
            ViewKey::Fit => (*zoom, *pan) = (1.0, Vec2::ZERO),
            ViewKey::OneToOne => {
                *zoom = one_to_one_zoom(native, area, ui.ctx().pixels_per_point());
                *pan = Vec2::ZERO;
            }
            ViewKey::Zoom(factor) => {
                let target = (*zoom * factor).clamp(MIN_ZOOM, MAX_ZOOM);
                (*zoom, *pan) = zoom_about(*zoom, *pan, area, area / 2.0, target / *zoom);
            }
        }
    }
}

/// What a primary drag in the before/after view does, decided when it starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ViewDrag {
    Split,
    Pan,
}

struct Side {
    texture: TextureHandle,
    /// Size of the file on disk; the texture may be a downscaled copy.
    size: Vec2,
}

pub struct CompareView {
    before: Option<Side>,
    after: Option<Side>,
    /// Canvas the result added around the "before" image; zero when it was not extended.
    margins: Margins,
    /// Split position across the view, 0..1.
    split: f32,
    zoom: f32,
    pan: Vec2,
    /// The primary drag in progress in the before/after view.
    drag: Option<ViewDrag>,
    /// The edit stage's drag and layout.
    edit: EditView,
    /// The extend settings the shown result was made with, when known; after a change, the
    /// settings as last seen, so the next change is noticed too.
    result_key: Option<ExtendKey>,
    /// Since the result arrived the extension was changed or "Adjust canvas" pressed: show Edit
    /// (until "Show result" or a new result).
    editing: bool,
}

impl Default for CompareView {
    fn default() -> Self {
        Self {
            before: None,
            after: None,
            margins: Margins::default(),
            split: 0.5,
            zoom: 1.0,
            pan: Vec2::ZERO,
            drag: None,
            edit: EditView::default(),
            result_key: None,
            editing: false,
        }
    }
}

/// What the image area needs from the rest of the window each frame.
pub struct StageInput<'a> {
    /// The settings the edit stage reads and its handles write (the sidebar edits the same ones).
    pub settings: &'a mut Settings,
    pub registry: &'a Registry,
    /// A single image is selected (not a folder).
    pub single: bool,
    /// A run or a download is in progress.
    pub running: bool,
    /// The history step on screen, as its chip names it; `None` when the picture is not a step.
    pub step: Option<String>,
    /// The settings that history step was made with: "Adjust canvas" puts its extension back.
    pub step_settings: Option<&'a Settings>,
    /// How far the run is (`0..=1`) and the name of its phase, shown over the picture while
    /// `running`.
    pub progress: Option<(f32, &'a str)>,
}

/// Zooms about the pointer with the scroll wheel, between the view's limits.
pub fn wheel_zoom(
    ui: &egui::Ui,
    resp: &egui::Response,
    rect: Rect,
    zoom: &mut f32,
    pan: &mut Vec2,
) {
    if !resp.hovered() {
        return;
    }
    let delta = ui.input(|i| i.smooth_scroll_delta.y);
    if delta != 0.0
        && let Some(pos) = resp.hover_pos()
    {
        let target = (*zoom * (delta / 200.0).exp()).clamp(MIN_ZOOM, MAX_ZOOM);
        (*zoom, *pan) = zoom_about(*zoom, *pan, rect.size(), pos - rect.min, target / *zoom);
    }
}

impl CompareView {
    /// Forgets both images and the view position.
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    /// Uploads a decoded preview. A new "before" also retires the old result. `margins` is the
    /// canvas a result added around the "before" image (zero for a "before").
    pub fn set(
        &mut self,
        ctx: &egui::Context,
        which: Which,
        image: egui::ColorImage,
        size: [u32; 2],
        margins: Margins,
    ) {
        // Sharp pixels when magnified (a 20×20 icon stays readable), smooth when shrunk.
        let options = TextureOptions {
            magnification: egui::TextureFilter::Nearest,
            ..TextureOptions::LINEAR
        };
        let name = match which {
            Which::Before => "before",
            Which::After => "after",
        };
        let side = Side {
            texture: ctx.load_texture(name, image, options),
            size: vec2(size[0] as f32, size[1] as f32),
        };
        match which {
            Which::Before => {
                self.before = Some(side);
                self.after = None;
                self.margins = Margins::default();
            }
            Which::After => {
                self.after = Some(side);
                self.margins = margins;
                // A new result is shown as a result.
                self.editing = false;
                self.result_key = None;
                self.edit.clear();
            }
        }
    }

    /// Remembers the settings the result just shown was made with: changing their extension later
    /// goes back to the edit stage.
    pub fn result_settings(&mut self, settings: &Settings) {
        self.result_key = Some(ExtendKey::of(settings, self.source()));
    }

    /// The size of the "before" image, the source of the next run.
    fn source(&self) -> Option<[u32; 2]> {
        self.before
            .as_ref()
            .map(|s| [s.size.x as u32, s.size.y as u32])
    }

    /// Whether a change of the extension (or "Adjust canvas") holds the edit stage (tests).
    #[cfg(test)]
    pub fn editing(&self) -> bool {
        self.editing
    }

    pub fn is_empty(&self) -> bool {
        self.before.is_none() && self.after.is_none()
    }

    /// The file sizes of the "before" and "after" shown (tests check which pair is on screen).
    #[cfg(test)]
    pub fn sizes(&self) -> [Option<[u32; 2]>; 2] {
        let size = |s: &Option<Side>| s.as_ref().map(|s| [s.size.x as u32, s.size.y as u32]);
        [size(&self.before), size(&self.after)]
    }

    /// The layout the edit stage drew last, in screen coordinates (tests aim the pointer with it).
    #[cfg(test)]
    pub fn edit_layout(&self) -> Option<crate::ui::canvas_edit::CanvasLayout> {
        self.edit.last_layout()
    }

    /// Whether there is a split between a "before" and an "after" to move.
    fn has_split(&self) -> bool {
        self.before.is_some() && self.after.is_some()
    }

    fn split_x(&self, rect: Rect) -> f32 {
        rect.left() + rect.width() * self.split
    }

    /// The pointer on the before/after view of a `native`-sized image.
    fn handle_input(&mut self, ui: &egui::Ui, resp: &egui::Response, rect: Rect, native: Vec2) {
        use egui::PointerButton::{Middle, Primary, Secondary};
        wheel_zoom(ui, resp, rect, &mut self.zoom, &mut self.pan);
        if resp.dragged_by(Middle) || resp.dragged_by(Secondary) {
            self.pan += resp.drag_delta();
        }
        if resp.drag_started_by(Primary)
            && let Some(origin) = ui.input(|i| i.pointer.press_origin())
        {
            let split_x = self.split_x(rect);
            let on_split = drag_moves_split(self.zoom, origin.x, split_x, self.has_split());
            self.drag = Some(if on_split {
                ViewDrag::Split
            } else {
                ViewDrag::Pan
            });
        }
        if resp.dragged_by(Primary) {
            match self.drag {
                Some(ViewDrag::Split) => {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        self.split = ((pos.x - rect.left()) / rect.width()).clamp(0.0, 1.0);
                    }
                }
                Some(ViewDrag::Pan) => self.pan += resp.drag_delta(),
                // A drag that began on the edit stage, before a run took its place.
                None => {}
            }
        } else {
            self.drag = None;
        }
        if resp.double_clicked_by(Primary) {
            let fitted = self.zoom == 1.0 && self.pan == Vec2::ZERO;
            self.zoom = if fitted {
                one_to_one_zoom(native, rect.size(), ui.ctx().pixels_per_point())
            } else {
                1.0
            };
            self.pan = Vec2::ZERO;
        }
    }

    /// The pointer's shape over the view, the picture being at `image_rect`: what a drag would do.
    fn set_cursor(&self, ui: &egui::Ui, resp: &egui::Response, rect: Rect, image_rect: Rect) {
        let split_x = self.split_x(rect);
        let icon = match (self.drag, resp.hover_pos()) {
            (Some(ViewDrag::Split), _) => egui::CursorIcon::ResizeHorizontal,
            (Some(ViewDrag::Pan), _) => egui::CursorIcon::Grabbing,
            (None, Some(p)) if self.has_split() && (p.x - split_x).abs() <= SPLIT_GRAB => {
                egui::CursorIcon::ResizeHorizontal
            }
            (None, Some(p))
                if image_rect.contains(p)
                    && !drag_moves_split(self.zoom, p.x, split_x, self.has_split()) =>
            {
                egui::CursorIcon::Grab
            }
            _ => return,
        };
        ui.ctx().set_cursor_icon(icon);
    }

    /// The split as a widget with a name and a value: Left and Right move it while it has the
    /// focus (Shift for small steps), and a screen reader can step it.
    fn split_keyboard(&mut self, ui: &egui::Ui, resp: &egui::Response) {
        use egui::accesskit::Action;
        resp.widget_info(|| {
            egui::WidgetInfo::labeled(egui::Role::Splitter, true, "Before and after split")
        });
        let mut step = ui.input(|i| {
            i.num_accesskit_action_requests(resp.id, Action::Increment) as f32
                - i.num_accesskit_action_requests(resp.id, Action::Decrement) as f32
        }) * 0.05;
        if resp.has_focus() {
            ui.memory_mut(|m| {
                m.set_focus_lock_filter(
                    resp.id,
                    egui::EventFilter {
                        horizontal_arrows: true,
                        ..Default::default()
                    },
                )
            });
            step += ui.input(|i| {
                // With Alt the arrows walk the history.
                if i.modifiers.any() && !i.modifiers.shift_only() {
                    return 0.0;
                }
                let by = if i.modifiers.shift { 0.01 } else { 0.05 };
                (i.num_presses(Key::ArrowRight) as f32 - i.num_presses(Key::ArrowLeft) as f32) * by
            });
        }
        self.split = (self.split + step).clamp(0.0, 1.0);
        let split = self.split;
        ui.ctx().accesskit_node_builder(resp.id, |node| {
            node.set_value(format!("{:.0}% before", split * 100.0));
            if split < 1.0 {
                node.add_action(Action::Increment);
            }
            if split > 0.0 {
                node.add_action(Action::Decrement);
            }
        });
    }

    /// The stage the image area shows with these settings.
    fn stage(&mut self, input: &StageInput<'_>) -> Stage {
        if self.after.is_some() {
            let key = ExtendKey::of(input.settings, self.source());
            if self.result_key.as_ref().is_some_and(|k| *k != key) {
                self.editing = true;
                self.result_key = Some(key);
            }
        }
        canvas_view::stage(StageFacts {
            extend_on: input.settings.extend_enabled,
            image: input.single && self.before.is_some(),
            running: input.running,
            has_result: self.after.is_some(),
            editing: self.editing,
        })
    }

    /// Draws the image area. Returns true when it changed the settings or the stage, so the rest
    /// of the window can be drawn again with them.
    pub fn show(&mut self, ui: &mut egui::Ui, input: StageInput<'_>) -> bool {
        let rect = ui.available_rect_before_wrap();
        if self.stage(&input) == Stage::Edit
            && let Some(before) = &self.before
        {
            self.drag = None;
            let source = [before.size.x as u32, before.size.y as u32];
            if !self.edit.dragging() && keys_apply(ui, rect, canvas_view::handle_focused(ui.ctx()))
            {
                let native = EditView::canvas_pixels(input.settings, source);
                let area = EditView::fit_area(rect).size();
                apply_view_keys(ui, native, area, &mut self.zoom, &mut self.pan);
            }
            let changed = self.edit.show(
                ui,
                rect,
                &mut self.zoom,
                &mut self.pan,
                EditInput {
                    texture: &before.texture,
                    source,
                    settings: input.settings,
                    registry: input.registry,
                },
            );
            let native = EditView::canvas_pixels(input.settings, source);
            let fit = EditView::fit_area(rect);
            let has_result = self.after.is_some();
            let mut back = false;
            let bar = Toolbar {
                rect,
                fit,
                native,
                zoom_hint: "Zoom: scroll or press + and -. Right-drag to move.",
            };
            toolbar(ui, bar, &mut self.zoom, &mut self.pan, |ui| {
                match canvas_view::size_text(input.settings, source) {
                    Ok(text) => theme::overlay_chip(ui, &text, theme::OVERLAY).on_hover_text(
                        "Image size to canvas size. Drag the border to add canvas: \
                         Shift moves every side, Alt the opposite side too.",
                    ),
                    Err(why) => theme::overlay_chip(ui, &why, theme::DANGER)
                        .on_hover_text("These margins cannot be used for this image"),
                };
                back = has_result
                    && ui
                        .add(theme::overlay_button("Show result"))
                        .on_hover_text("Shows the last result again")
                        .clicked();
                let no_canvas = canvas_edit::current_margins(input.settings, source)
                    .is_some_and(|m| m == Margins::default());
                if no_canvas && canvas_view::drag_keys_hint_fits(ui, bar_rect(rect).width()) {
                    theme::overlay_chip(ui, canvas_view::DRAG_KEYS_HINT, theme::OVERLAY);
                }
            });
            if back {
                // The result on screen (a run's, or the history step's) shows again as it is; a
                // later change of the extension comes back here.
                self.editing = false;
                self.edit.clear();
            }
            return changed || back;
        }
        self.edit.clear();
        let mut changed = false;
        let image = input.single && self.before.is_some() && !input.running;
        let adjust = image && input.settings.extend_enabled && self.after.is_some();
        let offer = image && !input.settings.extend_enabled;
        let has_result = self.after.is_some();
        let progress = input.progress.filter(|_| input.running);
        let Some(native) = self.show_result(ui, rect, progress) else {
            return false;
        };
        let bar = Toolbar {
            rect,
            fit: rect,
            native,
            zoom_hint: "Zoom: scroll or press + and -. Drag to move when zoomed in.",
        };
        toolbar(ui, bar, &mut self.zoom, &mut self.pan, |ui| {
            if adjust
                && ui
                    .add(theme::overlay_button("Adjust canvas"))
                    .on_hover_text("Change the added canvas and run again")
                    .clicked()
            {
                // A history step goes on from its own fill and margins, which may not be the
                // sidebar's (after Try several, or Back to an older step).
                if let Some(step) = input.step_settings {
                    *input.settings = state::with_extend_of(input.settings, step);
                }
                self.editing = true;
                changed = true;
            }
            if offer
                && ui
                    .add(theme::overlay_button("Extend canvas…"))
                    .on_hover_text("Add canvas around the image by dragging its border")
                    .clicked()
            {
                input.settings.extend_enabled = true;
                self.editing = true;
                changed = true;
            }
            // Which history step this result is, cut short with … when the row is short.
            if let Some(text) = input.step.as_deref().filter(|_| has_result) {
                theme::overlay_chip_elided(ui, text, theme::OVERLAY).on_hover_text(text);
            }
        });
        changed
    }

    /// The before/after view; returns the size of the image it fits, `None` with nothing to show.
    /// `progress` of a run dims the picture and shows over it.
    fn show_result(
        &mut self,
        ui: &mut egui::Ui,
        rect: Rect,
        progress: Option<(f32, &str)>,
    ) -> Option<Vec2> {
        let resp = ui.allocate_rect(rect, egui::Sense::click_and_drag());
        let native = self
            .after
            .as_ref()
            .or(self.before.as_ref())
            .map(|s| s.size)?;
        self.handle_input(ui, &resp, rect, native);
        let has_split = self.has_split();
        if has_split {
            self.split_keyboard(ui, &resp);
        } else {
            resp.widget_info(|| {
                egui::WidgetInfo::labeled(egui::Role::Image, true, "Image preview")
            });
        }
        let keys = keys_apply(ui, rect, resp.has_focus());
        if keys {
            apply_view_keys(ui, native, rect.size(), &mut self.zoom, &mut self.pan);
        }
        // Holding B shows the whole "before"; the split stays where it was.
        let peek = keys
            && has_split
            && ui.input(|i| {
                i.key_down(Key::B) && (i.modifiers.is_none() || i.modifiers.shift_only())
            });

        let painter = ui.painter_at(rect);
        let image_rect =
            fit_rect(native, rect.size(), self.zoom, self.pan).translate(rect.min.to_vec2());
        let uv = Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
        let white = egui::Color32::WHITE;
        let split_x = if peek {
            rect.right()
        } else {
            self.split_x(rect)
        };
        self.set_cursor(ui, &resp, rect, image_rect);

        if let Some(after) = &self.after {
            painter.image(after.texture.id(), image_rect, uv, white);
        }
        if let Some(before) = &self.before {
            let (clip, before_r) = if self.after.is_some() {
                let mut r = rect;
                r.set_right(split_x);
                (r, before_rect(image_rect, before.size, self.margins))
            } else {
                (rect, image_rect)
            };
            let painter = painter.with_clip_rect(clip);
            painter.image(before.texture.id(), before_r, uv, white);
            // On the "before" side, the canvas the extension added shows the result, dimmed.
            if self.after.is_some() && self.margins != Margins::default() {
                for band in around(image_rect, before_r) {
                    painter.rect_filled(band, 0.0, egui::Color32::from_black_alpha(150));
                }
            }
        }

        let label = |pos: egui::Pos2, align: egui::Align2, text: &str| {
            let galley_rect = painter.text(
                pos,
                align,
                text,
                egui::FontId::proportional(14.0),
                egui::Color32::WHITE,
            );
            painter.rect_filled(galley_rect.expand(4.0), 4.0, theme::OVERLAY);
            painter.text(
                pos,
                align,
                text,
                egui::FontId::proportional(14.0),
                egui::Color32::WHITE,
            );
        };
        let sized = |name: &str, side: &Side| format!("{name} · {}×{}", side.size.x, side.size.y);
        let left = rect.left_top() + vec2(12.0, 12.0);
        match (&self.before, &self.after) {
            (Some(before), Some(_)) if peek => {
                label(left, egui::Align2::LEFT_TOP, &sized("Before", before));
            }
            (Some(before), Some(after)) => {
                paint_split(&painter, rect, split_x, resp.has_focus());
                label(left, egui::Align2::LEFT_TOP, &sized("Before", before));
                label(
                    rect.right_top() + vec2(-12.0, 12.0),
                    egui::Align2::RIGHT_TOP,
                    &sized("After", after),
                );
            }
            (Some(before), None) => {
                label(left, egui::Align2::LEFT_TOP, &sized("Original", before));
            }
            _ => {}
        }
        if !has_split && resp.has_focus() {
            // No knob to show the focus on: a ring around the view.
            painter.rect_stroke(
                rect,
                0.0,
                ui.visuals().widgets.active.bg_stroke,
                egui::StrokeKind::Inside,
            );
        }
        if let Some((fraction, phase)) = progress {
            painter.rect_filled(
                image_rect.intersect(rect),
                0.0,
                egui::Color32::from_black_alpha(90),
            );
            paint_progress(&painter, rect, fraction, phase);
        }
        Some(native)
    }
}

/// The split line and its knob at `split_x`; the knob takes the accent while it has the focus.
fn paint_split(painter: &egui::Painter, rect: Rect, split_x: f32, focused: bool) {
    // A dark edge under the white line and knob: they stay visible on a bright picture.
    let edge = theme::ON_IMAGE_EDGE;
    let white = egui::Color32::WHITE;
    let line = [
        egui::pos2(split_x, rect.top()),
        egui::pos2(split_x, rect.bottom()),
    ];
    let knob = egui::pos2(split_x, rect.center().y);
    painter.line_segment(line, egui::Stroke::new(4.0_f32, edge));
    painter.circle_filled(knob, 10.0, edge);
    painter.line_segment(line, egui::Stroke::new(2.0_f32, white));
    painter.circle_filled(knob, 8.0, white);
    if focused {
        painter.circle_filled(knob, 6.0, theme::ACCENT);
    }
}

/// The chip in the middle of `rect` with the phase of a run and a bar filled to `fraction`.
fn paint_progress(painter: &egui::Painter, rect: Rect, fraction: f32, phase: &str) {
    let width = (rect.width() - 48.0).clamp(0.0, 240.0);
    let galley = painter.layout(
        phase.to_owned(),
        egui::FontId::proportional(14.0),
        egui::Color32::WHITE,
        width,
    );
    let (gap, bar_height) = (8.0, 6.0);
    let content = vec2(width, galley.size().y + gap + bar_height);
    let inner = Rect::from_center_size(rect.center(), content);
    painter.rect_filled(inner.expand(12.0), 6.0, theme::OVERLAY);
    let text_at = egui::pos2(
        inner.center().x - galley.size().x / 2.0 - galley.rect.left(),
        inner.top(),
    );
    painter.galley(text_at, galley, egui::Color32::WHITE);
    let track = Rect::from_min_max(
        egui::pos2(inner.left(), inner.bottom() - bar_height),
        inner.max,
    );
    painter.rect_filled(track, 3.0, egui::Color32::from_gray(225));
    let mut done = track;
    done.set_width(track.width() * fraction.clamp(0.0, 1.0));
    painter.rect_filled(done, 3.0, theme::ACCENT);
}

/// Where the row of chips goes in the view `rect`.
fn bar_rect(rect: Rect) -> Rect {
    Rect::from_min_size(
        rect.left_bottom() + vec2(12.0, -40.0),
        vec2((rect.width() - 24.0).max(0.0), 28.0),
    )
}

/// What the row of chips is about.
struct Toolbar {
    /// The view it is at the bottom of.
    rect: Rect,
    /// Where the image fits at zoom 1.
    fit: Rect,
    /// The size of that image.
    native: Vec2,
    /// How to zoom and move, the zoom chip's hover text.
    zoom_hint: &'static str,
}

/// The row of chips at the bottom of the view: Fit, 1:1 and the zoom, then what `extra` adds (the
/// stage's own chips).
fn toolbar(
    ui: &mut egui::Ui,
    bar: Toolbar,
    zoom: &mut f32,
    pan: &mut Vec2,
    extra: impl FnOnce(&mut egui::Ui),
) {
    let Toolbar {
        rect,
        fit,
        native,
        zoom_hint,
    } = bar;
    let bar = bar_rect(rect);
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(bar));
    let ppp = ui.ctx().pixels_per_point();
    child.horizontal(|ui| {
        if ui
            .add(theme::overlay_button("Fit"))
            .on_hover_text("Show the whole image (0)")
            .clicked()
        {
            *zoom = 1.0;
            *pan = Vec2::ZERO;
        }
        if ui
            .add(theme::overlay_button("1:1"))
            .on_hover_text("One image pixel per screen pixel (1)")
            .clicked()
        {
            *zoom = one_to_one_zoom(native, fit.size(), ppp);
            *pan = Vec2::ZERO;
        }
        // Image pixels per screen pixel, as a percentage.
        let percent = 100.0 * *zoom / one_to_one_zoom(native, fit.size(), ppp);
        theme::overlay_chip(ui, &format!("{percent:.0}%"), theme::OVERLAY).on_hover_text(zoom_hint);
        extra(ui);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui::{pos2, vec2};

    fn margins(left: u32, top: u32, right: u32, bottom: u32) -> Margins {
        Margins {
            left,
            top,
            right,
            bottom,
        }
    }

    #[test]
    fn before_rect_without_margins_is_the_frame() {
        let frame = Rect::from_min_size(pos2(10.0, 20.0), vec2(400.0, 300.0));
        assert_eq!(
            before_rect(frame, vec2(100.0, 75.0), Margins::default()),
            frame
        );
    }

    #[test]
    fn before_rect_sits_at_its_offset_inside_the_extended_frame() {
        // 1200×800 extended by 200 left and right is a 1600×800 canvas, shown 800×400 at (10, 20):
        // half size, so the source starts 100 points in and is 600×400.
        let frame = Rect::from_min_size(pos2(10.0, 20.0), vec2(800.0, 400.0));
        assert_eq!(
            before_rect(frame, vec2(1200.0, 800.0), margins(200, 0, 200, 0)),
            Rect::from_min_size(pos2(110.0, 20.0), vec2(600.0, 400.0))
        );
        // Uneven margins on both axes: canvas 100+10+30 × 50+5+15 = 140×70, shown at 2×.
        let frame = Rect::from_min_size(pos2(0.0, 0.0), vec2(280.0, 140.0));
        assert_eq!(
            before_rect(frame, vec2(100.0, 50.0), margins(10, 5, 30, 15)),
            Rect::from_min_size(pos2(20.0, 10.0), vec2(200.0, 100.0))
        );
    }

    #[test]
    fn around_covers_the_frame_outside_the_inner_rect() {
        let outer = Rect::from_min_max(pos2(0.0, 0.0), pos2(100.0, 100.0));
        let inner = Rect::from_min_max(pos2(10.0, 20.0), pos2(90.0, 80.0));
        assert_eq!(
            around(outer, inner),
            [
                Rect::from_min_max(pos2(0.0, 0.0), pos2(100.0, 20.0)),
                Rect::from_min_max(pos2(0.0, 80.0), pos2(100.0, 100.0)),
                Rect::from_min_max(pos2(0.0, 20.0), pos2(10.0, 80.0)),
                Rect::from_min_max(pos2(90.0, 20.0), pos2(100.0, 80.0)),
            ]
        );
        // Nothing around a rect that fills the frame.
        assert!(around(outer, outer).iter().all(|r| r.area() == 0.0));
    }

    #[test]
    fn fit_rect_letterboxes() {
        let r = fit_rect(vec2(4000.0, 3000.0), vec2(800.0, 800.0), 1.0, Vec2::ZERO);
        assert_eq!(r, Rect::from_min_max(pos2(0.0, 100.0), pos2(800.0, 700.0)));
    }

    #[test]
    fn fit_rect_zoom_2x() {
        let r = fit_rect(vec2(4000.0, 3000.0), vec2(800.0, 800.0), 2.0, Vec2::ZERO);
        assert_eq!(
            r,
            Rect::from_min_max(pos2(-400.0, -200.0), pos2(1200.0, 1000.0))
        );
    }

    #[test]
    fn fit_rect_applies_pan() {
        let r = fit_rect(
            vec2(100.0, 100.0),
            vec2(100.0, 100.0),
            1.0,
            vec2(10.0, -5.0),
        );
        assert_eq!(r.min, pos2(10.0, -5.0));
    }

    #[test]
    fn zoom_about_keeps_the_point_under_the_cursor() {
        let (image, area) = (vec2(400.0, 300.0), vec2(800.0, 600.0));
        let (zoom, pan) = (1.5, vec2(30.0, -20.0));
        let cursor = vec2(100.0, 200.0);
        let before = fit_rect(image, area, zoom, pan);
        let u = (cursor - before.min.to_vec2()) / before.size();
        let (z2, p2) = zoom_about(zoom, pan, area, cursor, 2.0);
        assert_eq!(z2, 3.0);
        let after = fit_rect(image, area, z2, p2);
        let u2 = (cursor - after.min.to_vec2()) / after.size();
        assert!((u - u2).length() < 1e-5, "{u:?} {u2:?}");
    }

    #[test]
    fn one_to_one_zoom_maps_image_pixels_to_physical_pixels() {
        // 1600 px wide fits an 800 pt area at zoom 1; with 2 px per point that is already 1:1.
        assert_eq!(
            one_to_one_zoom(vec2(1600.0, 100.0), vec2(800.0, 800.0), 2.0),
            1.0
        );
        assert_eq!(
            one_to_one_zoom(vec2(1600.0, 100.0), vec2(800.0, 800.0), 1.0),
            2.0
        );
    }

    #[test]
    fn a_drag_moves_the_split_at_fit_and_near_the_line_when_zoomed() {
        // At the fit (or smaller): anywhere.
        assert!(drag_moves_split(1.0, 10.0, 400.0, true));
        assert!(drag_moves_split(0.5, 790.0, 400.0, true));
        // Zoomed in: within 12 points of the line.
        assert!(drag_moves_split(2.0, 388.0, 400.0, true));
        assert!(drag_moves_split(2.0, 412.0, 400.0, true));
        assert!(!drag_moves_split(2.0, 387.0, 400.0, true));
        assert!(!drag_moves_split(2.0, 413.0, 400.0, true));
        // Nothing to compare with: never.
        assert!(!drag_moves_split(1.0, 400.0, 400.0, false));
        assert!(!drag_moves_split(2.0, 400.0, 400.0, false));
    }

    #[test]
    fn view_keys_leave_the_window_shortcuts_alone() {
        let none = Modifiers::NONE;
        assert_eq!(view_key(none, Key::Num0), Some(ViewKey::Fit));
        assert_eq!(view_key(none, Key::Num1), Some(ViewKey::OneToOne));
        assert_eq!(view_key(none, Key::Equals), Some(ViewKey::Zoom(1.25)));
        assert_eq!(view_key(none, Key::Minus), Some(ViewKey::Zoom(0.8)));
        // + is Shift and = on many keyboards.
        assert_eq!(
            view_key(Modifiers::SHIFT, Key::Plus),
            Some(ViewKey::Zoom(1.25))
        );
        assert_eq!(view_key(none, Key::A), None);
        for m in [Modifiers::COMMAND, Modifiers::CTRL, Modifiers::ALT] {
            for key in [Key::Num0, Key::Num1, Key::Plus, Key::Equals, Key::Minus] {
                assert_eq!(view_key(m, key), None, "{m:?} {key:?}");
            }
        }
    }

    use egui_kittest::{Harness, kittest::Queryable};

    /// The image area alone, under a text field.
    struct Bench {
        view: CompareView,
        settings: Settings,
        registry: Registry,
        running: bool,
        progress: Option<(f32, &'static str)>,
        text: String,
        rect: Rect,
    }

    impl Bench {
        fn ui(&mut self, ui: &mut egui::Ui) {
            ui.add(egui::TextEdit::singleline(&mut self.text).hint_text("Text"));
            self.rect = ui.available_rect_before_wrap();
            self.view.show(
                ui,
                StageInput {
                    settings: &mut self.settings,
                    registry: &self.registry,
                    single: true,
                    running: self.running,
                    step: None,
                    step_settings: None,
                    progress: self.progress,
                },
            );
        }

        fn one_to_one(&self, native: Vec2) -> f32 {
            one_to_one_zoom(native, self.rect.size(), 1.0)
        }
    }

    /// A 400×300 image, with a 1600×1200 result when `after`; the pointer is in the middle.
    fn bench(after: bool, settings: Settings) -> Harness<'static, Bench> {
        let state = Bench {
            view: CompareView::default(),
            settings,
            registry: Registry::with_dir(std::env::temp_dir()),
            running: false,
            progress: None,
            text: String::new(),
            rect: Rect::ZERO,
        };
        let mut harness = Harness::builder()
            .with_size([900.0, 600.0])
            // Short frames: two clicks in a row are a double click.
            .with_step_dt(0.05)
            .build_ui_state(|ui, b: &mut Bench| b.ui(ui), state);
        let ctx = harness.ctx.clone();
        let image = || egui::ColorImage::filled([4, 3], egui::Color32::GRAY);
        let none = Margins::default();
        let view = &mut harness.state_mut().view;
        view.set(&ctx, Which::Before, image(), [400, 300], none);
        if after {
            view.set(&ctx, Which::After, image(), [1600, 1200], none);
        }
        harness.step();
        harness.hover_at(harness.state().rect.center());
        harness.step();
        harness
    }

    fn drag(harness: &mut Harness<'_, Bench>, from: egui::Pos2, by: Vec2) {
        harness.hover_at(from);
        harness.step();
        harness.drag_at(from);
        harness.step();
        for part in [0.5, 1.0] {
            harness.hover_at(from + by * part);
            harness.step();
        }
        harness.drop_at(from + by);
        harness.step();
    }

    /// Every text painted in the last frame.
    fn painted(harness: &Harness<'_, Bench>) -> Vec<String> {
        fn texts(shape: &egui::Shape, out: &mut Vec<String>) {
            match shape {
                egui::Shape::Text(t) => out.push(t.galley.text().to_owned()),
                egui::Shape::Vec(v) => v.iter().for_each(|s| texts(s, out)),
                _ => {}
            }
        }
        let mut out = Vec::new();
        for s in &harness.output().shapes {
            texts(&s.shape, &mut out);
        }
        out
    }

    const SPLIT: &str = "Before and after split";

    #[test]
    fn the_focused_split_moves_with_the_arrow_keys() {
        let mut harness = bench(true, Settings::default());
        harness.get_by_label(SPLIT).focus();
        harness.step();
        harness.step();
        let split = |h: &Harness<'_, Bench>| h.state().view.split;
        let close = |a: f32, b: f32| (a - b).abs() < 1e-5;
        harness.key_press(Key::ArrowRight);
        harness.step();
        assert!(close(split(&harness), 0.55), "{}", split(&harness));
        harness.step();
        let value = harness.get_by_label(SPLIT).value();
        assert_eq!(value.as_deref(), Some("55% before"));
        harness.key_press_modifiers(Modifiers::SHIFT, Key::ArrowLeft);
        harness.step();
        assert!(close(split(&harness), 0.54), "{}", split(&harness));
        // Alt and an arrow belong to the history.
        harness.key_press_modifiers(Modifiers::ALT, Key::ArrowLeft);
        harness.step();
        assert!(close(split(&harness), 0.54), "{}", split(&harness));
        assert!(harness.get_by_label(SPLIT).is_focused());
        // A screen reader steps it too.
        harness.get_by_label(SPLIT).decrement_accesskit();
        harness.step();
        assert!(close(split(&harness), 0.49), "{}", split(&harness));
    }

    #[test]
    fn the_view_keys_work_under_the_pointer_but_not_while_typing() {
        let mut harness = bench(true, Settings::default());
        let full = harness.state().one_to_one(vec2(1600.0, 1200.0));
        let press = |h: &mut Harness<'_, Bench>, key| {
            h.key_press(key);
            h.step();
            h.state().view.zoom
        };
        assert_eq!(press(&mut harness, Key::Num1), full);
        assert_eq!(press(&mut harness, Key::Num0), 1.0);
        assert_eq!(press(&mut harness, Key::Plus), 1.25);
        assert_eq!(press(&mut harness, Key::Minus), 1.0);
        for _ in 0..40 {
            press(&mut harness, Key::Equals);
        }
        assert_eq!(harness.state().view.zoom, MAX_ZOOM);
        press(&mut harness, Key::Num0);
        // Away from the view and without the focus: nothing.
        harness.hover_at(pos2(20.0, 12.0));
        harness.step();
        assert_eq!(press(&mut harness, Key::Num1), 1.0);
        // With the focus: again.
        harness.get_by_label(SPLIT).focus();
        harness.step();
        assert_eq!(press(&mut harness, Key::Num1), full);
        press(&mut harness, Key::Num0);
        // A text field keeps its keys, with the pointer over the view.
        harness
            .get_by_role(egui::accesskit::Role::TextInput)
            .focus();
        harness.hover_at(harness.state().rect.center());
        harness.step();
        harness.step();
        assert!(harness.ctx.text_edit_focused());
        assert_eq!(press(&mut harness, Key::Num1), 1.0);
    }

    #[test]
    fn the_view_keys_work_on_the_edit_stage() {
        let settings = Settings {
            extend_enabled: true,
            extend_left: 0.0,
            ..Settings::default()
        };
        let mut harness = bench(false, settings);
        assert!(harness.state().view.edit_layout().is_some());
        harness.key_press(Key::Num1);
        harness.step();
        let area = EditView::fit_area(harness.state().rect).size();
        let full = one_to_one_zoom(vec2(400.0, 300.0), area, 1.0);
        assert_eq!(harness.state().view.zoom, full);
    }

    #[test]
    fn a_drag_moves_the_split_or_the_picture() {
        let mut harness = bench(true, Settings::default());
        let rect = harness.state().rect;
        // Fitted: anywhere moves the split under the pointer.
        drag(
            &mut harness,
            rect.center() + vec2(200.0, 50.0),
            vec2(20.0, 0.0),
        );
        let split = harness.state().view.split;
        let want = (rect.width() / 2.0 + 220.0) / rect.width();
        assert!((split - want).abs() < 1e-3, "{split} {want}");
        assert_eq!(harness.state().view.pan, Vec2::ZERO);
        // Zoomed in: away from the line the picture moves, and the split stays.
        harness.state_mut().view.zoom = 2.0;
        drag(
            &mut harness,
            rect.center() - vec2(100.0, 50.0),
            vec2(60.0, 40.0),
        );
        assert_eq!(harness.state().view.split, split);
        let pan = harness.state().view.pan;
        assert!(pan.x > 0.0 && pan.y > 0.0, "{pan:?}");
        // On the line: the split moves, the picture stays. A drag keeps what it began as, far
        // from the line too.
        let line = pos2(rect.left() + rect.width() * split, rect.center().y);
        drag(&mut harness, line + vec2(5.0, 0.0), vec2(-200.0, 0.0));
        assert!(harness.state().view.split < split);
        assert_eq!(harness.state().view.pan, pan);
    }

    #[test]
    fn without_a_result_a_drag_moves_the_picture() {
        let mut harness = bench(false, Settings::default());
        let centre = harness.state().rect.center();
        drag(&mut harness, centre, vec2(60.0, 0.0));
        assert!(harness.state().view.pan.x > 0.0);
        assert_eq!(harness.state().view.split, 0.5);
    }

    #[test]
    fn a_double_click_toggles_fit_and_one_to_one() {
        let mut harness = bench(true, Settings::default());
        let full = harness.state().one_to_one(vec2(1600.0, 1200.0));
        let at = harness.state().rect.center() + vec2(80.0, 60.0);
        for want in [full, 1.0] {
            for _ in 0..2 {
                harness.drag_at(at);
                harness.drop_at(at);
            }
            harness.step();
            assert_eq!(harness.state().view.zoom, want);
            // Long enough apart not to count as a triple click.
            harness.run_steps(10);
        }
    }

    #[test]
    fn the_labels_name_the_sizes_and_b_shows_the_before() {
        let has = |h: &Harness<'_, Bench>, text: &str| painted(h).iter().any(|t| t == text);
        let harness = bench(false, Settings::default());
        assert!(has(&harness, "Original · 400×300"));
        let mut harness = bench(true, Settings::default());
        assert!(has(&harness, "Before · 400×300"));
        assert!(has(&harness, "After · 1600×1200"));
        harness.key_down(Key::B);
        harness.step();
        assert!(has(&harness, "Before · 400×300"));
        assert!(!has(&harness, "After · 1600×1200"));
        assert_eq!(harness.state().view.split, 0.5);
        harness.key_up(Key::B);
        harness.step();
        assert!(has(&harness, "After · 1600×1200"));
    }

    #[test]
    fn progress_shows_over_the_picture_while_running() {
        let has = |h: &Harness<'_, Bench>| painted(h).iter().any(|t| t == "Upscaling");
        let mut harness = bench(false, Settings::default());
        harness.state_mut().progress = Some((0.4, "Upscaling"));
        harness.step();
        assert!(!has(&harness));
        harness.state_mut().running = true;
        harness.step();
        assert!(has(&harness));
        harness.state_mut().progress = None;
        harness.step();
        assert!(!has(&harness));
    }

    #[test]
    fn the_drag_keys_are_named_until_canvas_is_added() {
        let settings = Settings {
            extend_enabled: true,
            extend_left: 0.0,
            ..Settings::default()
        };
        let mut harness = bench(false, settings);
        harness.get_by_label("Drag a handle to add canvas");
        harness.get_by_label(canvas_view::DRAG_KEYS_HINT);
        // Not in a narrow view.
        harness.set_size(vec2(500.0, 600.0));
        harness.step();
        harness.step();
        harness.get_by_label("Drag a handle to add canvas");
        assert!(
            harness
                .query_by_label(canvas_view::DRAG_KEYS_HINT)
                .is_none()
        );
        harness.set_size(vec2(900.0, 600.0));
        harness.state_mut().settings.extend_left = 20.0;
        harness.step();
        harness.step();
        assert!(
            harness
                .query_by_label(canvas_view::DRAG_KEYS_HINT)
                .is_none()
        );
    }
}
