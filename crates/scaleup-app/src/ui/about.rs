//! The "About" window: what the app is, its version and license, and who makes it.

use eframe::egui::{self, Key, KeyboardShortcut, ModifierNames, Modifiers};

const REPO_URL: &str = "https://github.com/inalto/scaleup";
const MAKER_URL: &str = "https://martini-multimedia.net";

/// The logos are 120 px tall in their files (`assets/martini-multimedia*.png`, rendered from the
/// `.svg` next to them); they show at a third, so they stay sharp up to 3 px per point.
const LOGO_SCALE: f32 = 1.0 / 3.0;
const WIDTH: f32 = 330.0;

/// What the keys do, and the keys as this system names them. Names, never symbols: the fonts do
/// not have the ones of macOS.
fn shortcuts(mac: bool) -> Vec<(&'static str, String)> {
    let keys = |m, k| KeyboardShortcut::new(m, k).format(&ModifierNames::NAMES, mac);
    let (alt, command) = (Modifiers::ALT, Modifiers::COMMAND);
    let command_shift = command | Modifiers::SHIFT;
    vec![
        ("Open image", keys(command, Key::O)),
        ("Open folder", keys(command_shift, Key::O)),
        ("Paste image", keys(command, Key::V)),
        ("Run", keys(command, Key::Enter)),
        ("Stop, or close a window", "Esc".into()),
        (
            "Previous step",
            format!("{} or {}", keys(alt, Key::ArrowLeft), keys(command, Key::Z)),
        ),
        (
            "Next step",
            format!(
                "{} or {}",
                keys(alt, Key::ArrowRight),
                keys(command_shift, Key::Z)
            ),
        ),
        ("Zoom in or out", "+ or -".into()),
        ("Fit", "0".into()),
        ("Actual size", "1".into()),
        ("Show Before", "Hold B".into()),
        ("Move a canvas handle", "Arrows (Shift: 10 px)".into()),
    ]
}

fn shortcut_list(ui: &mut egui::Ui) {
    let mac = ui.ctx().os().is_mac();
    egui::CollapsingHeader::new("Keyboard shortcuts").show(ui, |ui| {
        egui::Grid::new("shortcuts").num_columns(2).show(ui, |ui| {
            for (what, keys) in shortcuts(mac) {
                ui.label(what);
                ui.weak(keys);
                ui.end_row();
            }
        });
    });
}

#[derive(Default)]
pub struct AboutDialog {
    pub open: bool,
    /// The maker's logo for the light theme and for the dark one, decoded when first shown.
    logos: Option<[egui::TextureHandle; 2]>,
}

fn logo(ctx: &egui::Context, name: &str, png: &[u8]) -> egui::TextureHandle {
    let img = image::load_from_memory(png)
        .expect("the bundled logo is a valid PNG")
        .into_rgba8();
    let size = [img.width() as usize, img.height() as usize];
    let img = egui::ColorImage::from_rgba_unmultiplied(size, img.as_raw());
    ctx.load_texture(name, img, egui::TextureOptions::LINEAR)
}

impl AboutDialog {
    pub fn show(&mut self, ctx: &egui::Context) {
        if !self.open {
            return;
        }
        let [light, dark] = self
            .logos
            .get_or_insert_with(|| {
                [
                    logo(
                        ctx,
                        "about-logo-light",
                        include_bytes!("../../assets/martini-multimedia.png"),
                    ),
                    logo(
                        ctx,
                        "about-logo-dark",
                        include_bytes!("../../assets/martini-multimedia-white.png"),
                    ),
                ]
            })
            .clone();
        // The title bar and the margins take the rest.
        let room = (ctx.content_rect().height() - 80.0).max(160.0);
        egui::Window::new("About ScaleUP")
            .open(&mut self.open)
            .collapsible(false)
            .resizable(false)
            .pivot(egui::Align2::CENTER_CENTER)
            .default_pos(ctx.content_rect().center())
            .show(ctx, |ui| {
                // With the shortcuts open it is taller than the smallest app window.
                egui::ScrollArea::vertical()
                    .max_height(room)
                    .show(ui, |ui| {
                        ui.set_width(WIDTH);
                        ui.vertical_centered(|ui| {
                            ui.add_space(8.0);
                            ui.heading("ScaleUP");
                            ui.label(concat!("Version ", env!("CARGO_PKG_VERSION")));
                            ui.add_space(8.0);
                            ui.label("AI image upscaler and canvas extender.");
                            ui.label("Free software under the AGPL-3.0-or-later license.");
                            ui.hyperlink_to("github.com/inalto/scaleup", REPO_URL);
                        });
                        ui.add_space(6.0);
                        shortcut_list(ui);
                        ui.vertical_centered(|ui| {
                            ui.add_space(10.0);
                            ui.separator();
                            ui.add_space(10.0);
                            ui.weak("Made by");
                            ui.add_space(4.0);
                            let texture = if ui.visuals().dark_mode {
                                &dark
                            } else {
                                &light
                            };
                            let image = egui::Image::from_texture(
                                egui::load::SizedTexture::from_handle(texture),
                            )
                            .fit_to_exact_size(texture.resolution_vec2() * LOGO_SCALE)
                            .alt_text("Martini Multimedia")
                            .sense(egui::Sense::click());
                            let clicked = ui
                                .add(image)
                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                .on_hover_text(MAKER_URL)
                                .clicked();
                            if clicked {
                                ui.ctx().open_url(egui::OpenUrl::new_tab(MAKER_URL));
                            }
                            ui.hyperlink_to("martini-multimedia.net", MAKER_URL);
                            ui.add_space(8.0);
                        });
                    });
            });
    }
}

#[cfg(test)]
mod tests {
    use egui_kittest::kittest::Queryable;

    use super::*;

    #[test]
    fn the_shortcuts_open_and_fit_the_smallest_window() {
        let about = AboutDialog {
            open: true,
            ..AboutDialog::default()
        };
        let mut harness = egui_kittest::Harness::builder()
            .with_size([900.0, 600.0])
            .build_ui_state(
                |ui, about: &mut AboutDialog| {
                    let ctx = ui.ctx().clone();
                    about.show(&ctx);
                },
                about,
            );
        for _ in 0..4 {
            harness.step();
        }
        // Closed at first; what the window always said is there.
        assert!(harness.query_by_label("Open folder").is_none());
        for text in [
            concat!("Version ", env!("CARGO_PKG_VERSION")),
            "Free software under the AGPL-3.0-or-later license.",
            "Martini Multimedia",
            "martini-multimedia.net",
        ] {
            harness.get_by_label(text);
        }
        harness.get_by_label("Keyboard shortcuts").click();
        for _ in 0..8 {
            harness.step();
        }
        harness.check_accessibility();
        harness.get_by_label("Open folder");
        let window = harness
            .get_by_role_and_label(egui::Role::Window, "About ScaleUP")
            .rect();
        assert!(harness.ctx.content_rect().contains_rect(window), "{window}");
    }

    #[test]
    fn the_keys_are_named_as_the_system_names_them() {
        let text = |mac| {
            let list = shortcuts(mac).into_iter();
            list.map(|(what, keys)| format!("{what}: {keys}\n"))
                .collect::<String>()
        };
        assert!(text(false).contains("Open folder: Ctrl+Shift+O\n"));
        assert!(text(false).contains("Previous step: Alt+Left or Ctrl+Z\n"));
        assert!(text(true).contains("Cmd+Enter"));
        // The fonts have no arrows and no symbols.
        assert!(text(false).is_ascii() && text(true).is_ascii());
    }
}
