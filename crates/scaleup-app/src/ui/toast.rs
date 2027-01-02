//! Short messages stacked in the corner of the window.

use eframe::egui;

use crate::ui::theme;

/// Seconds a success message stays.
const SUCCESS_TIME: f64 = 3.0;
/// How many messages show at once; older errors are counted under them.
const MAX_VISIBLE: usize = 3;
/// The widest a message's text gets.
const TEXT_WIDTH: f32 = 310.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToastKind {
    Success,
    /// Stays until it is dismissed.
    Error,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Toast {
    pub kind: ToastKind,
    pub text: String,
}

impl Toast {
    pub fn success(text: impl Into<String>) -> Self {
        Self {
            kind: ToastKind::Success,
            text: text.into(),
        }
    }

    pub fn error(text: impl Into<String>) -> Self {
        Self {
            kind: ToastKind::Error,
            text: text.into(),
        }
    }
}

/// What the user asked of the messages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToastAction {
    OpenLog,
}

struct Active {
    toast: Toast,
    /// Seconds left on screen; `None` for an error.
    left: Option<f64>,
    /// It has been on screen. The time before that, when the window may have slept, is not its own.
    drawn: bool,
}

/// The toasts on screen, oldest first.
#[derive(Default)]
pub struct Toasts {
    active: Vec<Active>,
    /// The egui time of the last frame.
    shown_at: Option<f64>,
    /// The pointer was over them in that frame: nothing expires while someone reads.
    hovered: bool,
}

impl Toasts {
    /// Adds a message. An error already on screen is not repeated; one only counted under the
    /// others comes back as the newest.
    pub fn push(&mut self, toast: Toast) {
        if toast.kind == ToastKind::Error
            && let Some(i) = self.active.iter().position(|a| a.toast == toast)
        {
            if i + MAX_VISIBLE >= self.active.len() {
                return;
            }
            self.active.remove(i);
        }
        let left = match toast.kind {
            ToastKind::Success => Some(SUCCESS_TIME),
            ToastKind::Error => None,
        };
        self.active.push(Active {
            toast,
            left,
            drawn: false,
        });
    }

    #[cfg(test)]
    pub fn texts(&self) -> Vec<&str> {
        self.active.iter().map(|a| a.toast.text.as_str()).collect()
    }

    /// Takes the time since the last frame off the success messages and drops those that ran out.
    fn expire(&mut self, now: f64) {
        let passed = self.shown_at.map_or(0.0, |t| now - t);
        self.shown_at = Some(now);
        let hovered = self.hovered;
        self.active.retain_mut(|a| {
            let counts = std::mem::replace(&mut a.drawn, true) && !hovered;
            a.left.as_mut().is_none_or(|left| {
                if counts {
                    *left -= passed;
                }
                *left > 0.0
            })
        });
    }

    /// Draws the toasts in the bottom right corner, `bottom` points above the window's bottom edge
    /// (above the status bar, or above the history strip when it shows).
    pub fn show(&mut self, ctx: &egui::Context, bottom: f32) -> Option<ToastAction> {
        self.expire(ctx.input(|i| i.time));
        if self.active.is_empty() {
            self.hovered = false;
            return None;
        }
        if self.active.iter().any(|a| a.left.is_some()) {
            ctx.request_repaint_after(std::time::Duration::from_millis(250));
        }
        // The newest show; the errors before them are counted. Every error is in the log.
        let first = self.active.len().saturating_sub(MAX_VISIBLE);
        let more = self.active[..first]
            .iter()
            .filter(|a| a.toast.kind == ToastKind::Error)
            .count();
        let mut dismissed = None;
        let mut action = None;
        let area = egui::Area::new(egui::Id::unique("toasts"))
            .order(egui::Order::Foreground)
            .anchor(egui::Align2::RIGHT_BOTTOM, [-12.0, -bottom])
            .show(ctx, |ui| {
                ui.set_max_width(420.0);
                for (i, a) in self.active.iter().enumerate().skip(first) {
                    if message(ui, &a.toast) {
                        dismissed = Some(i);
                    }
                }
                if more > 0 {
                    let text = egui::RichText::new(format!("and {more} more in the Log"));
                    let button = egui::Button::new(text.color(egui::Color32::WHITE))
                        .fill(theme::DANGER)
                        .stroke(egui::Stroke::NONE);
                    if ui.add(button).on_hover_text("Show the log").clicked() {
                        action = Some(ToastAction::OpenLog);
                    }
                }
            });
        self.hovered = area.response.contains_pointer();
        if let Some(i) = dismissed {
            self.active.remove(i);
            ctx.request_repaint();
        }
        // The log shows them from here on.
        if action.is_some() {
            self.active.drain(..first);
            ctx.request_repaint();
        }
        action
    }
}

/// Draws one message. True when its "Dismiss" was pressed, which only an error has.
fn message(ui: &mut egui::Ui, toast: &Toast) -> bool {
    let fill = match toast.kind {
        ToastKind::Success => theme::SUCCESS,
        ToastKind::Error => theme::DANGER,
    };
    let text = egui::RichText::new(&toast.text).color(egui::Color32::WHITE);
    egui::Frame::popup(ui.style())
        .fill(fill)
        .stroke(egui::Stroke::NONE)
        .inner_margin(egui::Margin::symmetric(12, 8))
        .show(ui, |ui| {
            if toast.kind == ToastKind::Success {
                ui.add(egui::Label::new(text).wrap());
                return false;
            }
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.set_max_width(TEXT_WIDTH);
                    ui.add(egui::Label::new(text).wrap());
                });
                let dismiss = egui::RichText::new("Dismiss").color(egui::Color32::WHITE);
                let button = egui::Button::new(dismiss)
                    .fill(egui::Color32::from_black_alpha(70))
                    .stroke(egui::Stroke::NONE);
                ui.add(button).clicked()
            })
            .inner
        })
        .inner
}

#[cfg(test)]
mod tests {
    use egui_kittest::Harness;
    use egui_kittest::kittest::Queryable;

    use super::*;

    type State = (Toasts, Option<ToastAction>);

    /// A window of 800×600 with `toasts`; each step takes a quarter of a second.
    fn window(toasts: impl IntoIterator<Item = Toast>) -> Harness<'static, State> {
        let mut t = Toasts::default();
        for toast in toasts {
            t.push(toast);
        }
        let mut harness = Harness::builder()
            .with_size([800.0, 600.0])
            .with_step_dt(0.25)
            .build_ui_state(
                |ui, (toasts, action): &mut State| {
                    let ctx = ui.ctx().clone();
                    if let Some(a) = toasts.show(&ctx, 52.0) {
                        *action = Some(a);
                    }
                },
                (t, None),
            );
        harness.step();
        harness
    }

    fn wait(harness: &mut Harness<'_, State>, seconds: f32) {
        for _ in 0..(seconds / 0.25) as usize {
            harness.step();
        }
    }

    #[test]
    fn an_error_stays_until_dismissed_and_a_success_goes() {
        let mut h = window([Toast::error("It broke"), Toast::success("Saved a.png")]);
        h.check_accessibility();
        h.get_by_label("Saved a.png");
        wait(&mut h, 7.0);
        assert!(h.query_by_label("Saved a.png").is_none());
        h.get_by_label("It broke");
        h.get_by_label("Dismiss").click();
        h.step();
        h.step();
        assert!(h.query_by_label("It broke").is_none());
    }

    #[test]
    fn a_success_waits_while_the_pointer_is_on_it() {
        let mut h = window([Toast::success("Saved a.png")]);
        let at = h.get_by_label("Saved a.png").rect().center();
        h.hover_at(at);
        wait(&mut h, 6.0);
        h.get_by_label("Saved a.png");
        h.hover_at(egui::pos2(10.0, 10.0));
        wait(&mut h, 4.0);
        assert!(h.query_by_label("Saved a.png").is_none());
    }

    #[test]
    fn a_success_after_a_quiet_time_next_to_an_error_shows_its_full_time() {
        let mut toasts = Toasts::default();
        toasts.push(Toast::error("It broke"));
        toasts.expire(0.0);
        // No frame for a minute: nothing asks for one while only an error shows.
        toasts.push(Toast::success("Saved a.png"));
        toasts.expire(60.0);
        toasts.expire(62.5);
        assert_eq!(toasts.texts(), ["It broke", "Saved a.png"]);
        toasts.expire(63.5);
        assert_eq!(toasts.texts(), ["It broke"]);
    }

    #[test]
    fn three_show_and_the_rest_are_in_the_log() {
        let mut h = window((1..=5).map(|n| Toast::error(format!("Error {n}"))));
        assert_eq!(h.get_all_by_label("Dismiss").count(), 3);
        assert!(h.query_by_label("Error 2").is_none());
        h.get_by_label("Error 5");
        h.get_by_label("and 2 more in the Log").click();
        h.step();
        h.step();
        assert_eq!(h.state().1, Some(ToastAction::OpenLog));
        assert_eq!(h.state().0.texts(), ["Error 3", "Error 4", "Error 5"]);
        assert!(h.query_by_label("and 2 more in the Log").is_none());
    }

    #[test]
    fn an_error_hidden_by_newer_ones_shows_when_it_happens_again() {
        let mut toasts = Toasts::default();
        for n in [1, 2, 3, 4, 1] {
            toasts.push(Toast::error(format!("Error {n}")));
        }
        assert_eq!(toasts.texts(), ["Error 2", "Error 3", "Error 4", "Error 1"]);
    }

    #[test]
    fn the_same_error_shows_once() {
        let h = window([Toast::error("It broke"), Toast::error("It broke")]);
        h.get_by_label("It broke");
    }
}
