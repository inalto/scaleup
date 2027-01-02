//! The look every window shares: colours with one meaning each, spacing, and the few widgets
//! built from them.

use eframe::egui::{self, Color32, CornerRadius, Stroke, Theme, vec2};

/// The blue of the app icon: the primary action, selection and progress.
pub const ACCENT: Color32 = Color32::from_rgb(47, 91, 207);
/// Free to use, installed, saved. White text reads on it.
pub const SUCCESS: Color32 = Color32::from_rgb(28, 110, 60);
/// Non-commercial licences and failures. White text reads on it.
pub const DANGER: Color32 = Color32::from_rgb(180, 40, 40);

const RADIUS: u8 = 6;

/// Sets spacing and colours for the dark and the light theme. Call once, at startup.
pub fn apply(ctx: &egui::Context) {
    for theme in [Theme::Dark, Theme::Light] {
        ctx.style_mut_of(theme, |style| {
            let s = &mut style.spacing;
            s.item_spacing = vec2(8.0, 6.0);
            s.button_padding = vec2(8.0, 4.0);
            s.interact_size.y = 24.0;
            s.slider_width = 120.0;

            let dark = theme == Theme::Dark;
            let v = &mut style.visuals;
            // Secondary text keeps a readable contrast on the panels (the default fades too far).
            // The light one also reads on the darker stage (the empty-state hint).
            v.weak_text_color = Some(if dark {
                Color32::from_gray(150)
            } else {
                Color32::from_gray(88)
            });
            v.warn_fg_color = warn_text(v);
            v.error_fg_color = if dark {
                Color32::from_rgb(255, 120, 110)
            } else {
                Color32::from_rgb(176, 30, 30)
            };
            v.selection.bg_fill = if dark {
                ACCENT
            } else {
                Color32::from_rgb(196, 212, 250)
            };
            v.selection.stroke = Stroke::new(
                1.0,
                if dark {
                    Color32::WHITE
                } else {
                    Color32::from_rgb(20, 44, 120)
                },
            );
            v.hyperlink_color = if dark {
                Color32::from_rgb(140, 170, 255)
            } else {
                ACCENT
            };
            v.slider_trailing_fill = true;
            // The ring of a focused widget (and of a pressed one).
            v.widgets.active.bg_stroke = Stroke::new(
                2.0,
                if dark {
                    Color32::from_rgb(140, 170, 255)
                } else {
                    ACCENT
                },
            );
            let radius = CornerRadius::same(RADIUS);
            v.window_corner_radius = radius;
            v.menu_corner_radius = radius;
            for w in [
                &mut v.widgets.noninteractive,
                &mut v.widgets.inactive,
                &mut v.widgets.hovered,
                &mut v.widgets.active,
                &mut v.widgets.open,
            ] {
                w.corner_radius = radius;
            }
        });
    }
}

/// Warning text that reads on the panels of either theme.
pub fn warn_text(v: &egui::Visuals) -> Color32 {
    if v.dark_mode {
        Color32::from_rgb(230, 170, 60)
    } else {
        Color32::from_rgb(138, 90, 0)
    }
}

/// The background of the image area: darker than the panels, so the picture stands out.
pub fn stage_fill(visuals: &egui::Visuals) -> Color32 {
    if visuals.dark_mode {
        Color32::from_gray(16)
    } else {
        Color32::from_gray(214)
    }
}

/// The translucent dark ground of labels and chips drawn on the picture; white text reads on it.
pub const OVERLAY: Color32 = Color32::from_black_alpha(140);
/// The dark edge under white marks on the picture (split line, knob, handles, outlines): they stay
/// visible on a bright picture.
pub const ON_IMAGE_EDGE: Color32 = Color32::from_black_alpha(110);
/// The dark line under the white outline of the canvas and of the picture in the edit stage:
/// denser than [`ON_IMAGE_EDGE`], because a 1 px line over a mirrored copy of the picture has
/// nothing else to tell it apart.
pub const OUTLINE_EDGE: Color32 = Color32::from_black_alpha(170);

/// The two squares of the checkerboard that stands for transparency: close in tone, so it stays
/// quiet next to the picture.
pub fn checker_colors(visuals: &egui::Visuals) -> [Color32; 2] {
    if visuals.dark_mode {
        [Color32::from_gray(52), Color32::from_gray(68)]
    } else {
        [Color32::from_gray(222), Color32::from_gray(242)]
    }
}

/// The tint and the hatch lines of canvas that AI inpainting will fill: a faint grey over the
/// stage, so it reads as "to be made" and not as a colour.
pub fn hatch_colors(visuals: &egui::Visuals) -> (Color32, Color32) {
    if visuals.dark_mode {
        (Color32::from_white_alpha(10), Color32::from_white_alpha(26))
    } else {
        (Color32::from_black_alpha(14), Color32::from_black_alpha(30))
    }
}

/// A chip on the picture: white text on the overlay ground, or on `fill` (`DANGER` for a problem).
pub fn overlay_chip(ui: &mut egui::Ui, text: &str, fill: Color32) -> egui::Response {
    egui::Frame::new()
        .fill(fill)
        .corner_radius(CornerRadius::same(4))
        .inner_margin(egui::Margin::symmetric(6, 3))
        .show(ui, |ui| {
            ui.add(
                egui::Label::new(egui::RichText::new(text).color(Color32::WHITE)).selectable(false),
            )
        })
        .response
}

/// A chip on the picture whose text is cut short with … to fit the room left in its row. The
/// caller gives the full text as hover text.
pub fn overlay_chip_elided(ui: &mut egui::Ui, text: &str, fill: Color32) -> egui::Response {
    egui::Frame::new()
        .fill(fill)
        .corner_radius(CornerRadius::same(4))
        .inner_margin(egui::Margin::symmetric(6, 3))
        .show(ui, |ui| {
            let text = egui::RichText::new(text).color(Color32::WHITE);
            ui.add(
                egui::Label::new(text)
                    .truncate()
                    .show_tooltip_when_elided(false)
                    .selectable(false),
            )
        })
        .response
}

/// A button on the picture, in the chips' look.
pub fn overlay_button<'a>(text: &str) -> egui::Button<'a> {
    egui::Button::new(egui::RichText::new(text).color(Color32::WHITE))
        .fill(OVERLAY)
        .stroke(Stroke::NONE)
}

/// A small label on a coloured, rounded ground (licence class, "NC").
pub fn badge(ui: &mut egui::Ui, text: &str, fill: Color32) -> egui::Response {
    egui::Frame::new()
        .fill(fill)
        .corner_radius(CornerRadius::same(4))
        .inner_margin(egui::Margin::symmetric(5, 1))
        .show(ui, |ui| {
            ui.add(
                egui::Label::new(
                    egui::RichText::new(text)
                        .small()
                        .strong()
                        .color(Color32::WHITE),
                )
                .selectable(false),
            )
        })
        .response
}

/// The one action a view is for.
pub fn primary_button<'a>(text: &str) -> egui::Button<'a> {
    egui::Button::new(
        egui::RichText::new(text)
            .size(16.0)
            .strong()
            .color(Color32::WHITE),
    )
    .fill(ACCENT)
}

/// A link that is as tall as a button, so it is as easy to hit. It has no frame until the
/// pointer is over it or it has the focus.
#[allow(dead_code)] // For the views that still use `ui.link`.
pub fn link_button(ui: &mut egui::Ui, text: &str) -> egui::Response {
    let color = ui.visuals().hyperlink_color;
    let height = ui.spacing().interact_size.y;
    ui.add(
        egui::Button::new(egui::RichText::new(text).color(color))
            .frame_when_inactive(false)
            .min_size(vec2(0.0, height)),
    )
    .on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// The title of a group of controls in a side panel.
pub fn section(ui: &mut egui::Ui, title: &str) -> egui::Response {
    ui.add_space(4.0);
    ui.strong(title)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// WCAG relative luminance contrast of two opaque colours.
    fn contrast(a: Color32, b: Color32) -> f32 {
        let lum = |c: Color32| {
            let ch = |v: u8| {
                let v = f32::from(v) / 255.0;
                if v <= 0.04045 {
                    v / 12.92
                } else {
                    ((v + 0.055) / 1.055).powf(2.4)
                }
            };
            0.2126 * ch(c.r()) + 0.7152 * ch(c.g()) + 0.0722 * ch(c.b())
        };
        let (hi, lo) = (lum(a).max(lum(b)), lum(a).min(lum(b)));
        (hi + 0.05) / (lo + 0.05)
    }

    #[test]
    fn white_text_reads_on_every_coloured_ground() {
        for fill in [ACCENT, SUCCESS, DANGER] {
            assert!(contrast(Color32::WHITE, fill) >= 4.5, "{fill:?}");
        }
    }

    #[test]
    fn a_link_button_is_as_tall_as_a_button_and_clicks() {
        use egui_kittest::kittest::Queryable as _;
        let mut harness = egui_kittest::Harness::new_ui_state(
            |ui, clicks: &mut u32| {
                apply(ui.ctx());
                if link_button(ui, "Custom file…").clicked() {
                    *clicks += 1;
                }
            },
            0,
        );
        harness.run();
        let height = harness.get_by_label("Custom file…").rect().height();
        assert!(height >= 24.0, "{height}");
        harness.get_by_label("Custom file…").click();
        harness.run();
        assert_eq!(*harness.state(), 1);
    }

    #[test]
    fn secondary_and_error_text_read_on_the_panels() {
        let ctx = egui::Context::default();
        apply(&ctx);
        for theme in [Theme::Dark, Theme::Light] {
            let style = ctx.style_of(theme);
            let v = &style.visuals;
            let weak = v.weak_text_color.unwrap();
            assert!(contrast(weak, v.panel_fill) >= 4.5, "{theme:?} weak");
            let stage = stage_fill(v);
            assert!(contrast(weak, stage) >= 4.5, "{theme:?} weak on stage");
            assert!(
                contrast(v.text_color(), stage) >= 4.5,
                "{theme:?} text on stage"
            );
            assert_eq!(v.warn_fg_color, warn_text(v), "{theme:?}");
            assert!(
                contrast(v.warn_fg_color, v.panel_fill) >= 4.5,
                "{theme:?} warning"
            );
            // A focus ring is not text: 3:1 is enough.
            assert!(
                contrast(v.widgets.active.bg_stroke.color, v.panel_fill) >= 3.0,
                "{theme:?} focus ring"
            );
            assert!(
                contrast(v.error_fg_color, v.panel_fill) >= 4.5,
                "{theme:?} error"
            );
        }
    }
}
