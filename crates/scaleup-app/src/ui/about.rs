//! The "About" window: what the app is, its version and license, and who makes it.

use eframe::egui;

const REPO_URL: &str = "https://github.com/inalto/scaleup";
const MAKER_URL: &str = "https://martini-multimedia.net";

/// The logos are 120 px tall in their files (`assets/martini-multimedia*.png`, rendered from the
/// `.svg` next to them); they show at a third, so they stay sharp up to 3 px per point.
const LOGO_SCALE: f32 = 1.0 / 3.0;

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
        egui::Window::new("About ScaleUP")
            .open(&mut self.open)
            .collapsible(false)
            .resizable(false)
            .pivot(egui::Align2::CENTER_CENTER)
            .default_pos(ctx.content_rect().center())
            .show(ctx, |ui| {
                ui.set_width(300.0);
                ui.vertical_centered(|ui| {
                    ui.add_space(8.0);
                    ui.heading("ScaleUP");
                    ui.label(concat!("Version ", env!("CARGO_PKG_VERSION")));
                    ui.add_space(8.0);
                    ui.label("AI image upscaler, written in Rust.");
                    ui.label("Free software under the AGPL-3.0-or-later license.");
                    ui.hyperlink_to("github.com/inalto/scaleup", REPO_URL);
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
                    let image =
                        egui::Image::from_texture(egui::load::SizedTexture::from_handle(texture))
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
    }
}
