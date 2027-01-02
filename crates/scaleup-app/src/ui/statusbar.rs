//! The bottom line: device, what is happening, progress, and the way to the results.

use eframe::egui;

use crate::state::{AppState, Status};
use crate::ui::theme;

/// Width of the progress bar.
const BAR_WIDTH: f32 = 220.0;
/// The widest the device name gets; a longer one is cut.
const DEVICE_WIDTH: f32 = 220.0;

/// What shows how far a run or a download is.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Progress {
    /// Nothing to measure.
    None,
    /// A run that has not got anywhere yet: a spinner says it is alive.
    Spinner,
    /// The bar position, `0..=1`, over the whole run or download.
    Bar(f32),
}

fn progress(st: &AppState) -> Progress {
    match st.overall_progress() {
        Some(f) if st.status.is_running() && f > 0.0 => Progress::Bar(f),
        _ if matches!(st.status, Status::Running { .. }) => Progress::Spinner,
        Some(f) => Progress::Bar(f),
        None => Progress::None,
    }
}

/// Draws the bar. Returns true when the user asked to see the output folder, which `show_folder`
/// offers once a run is done. `about_open` is set when they asked for the About window, `log_open`
/// follows the Log button and opens when they click an error. `eta` is the time left of a run.
pub fn show(
    ui: &mut egui::Ui,
    st: &AppState,
    log_open: &mut bool,
    about_open: &mut bool,
    show_folder: bool,
    eta: Option<&str>,
) -> bool {
    let mut open_folder = false;
    ui.horizontal(|ui| {
        if ui
            .add(egui::Button::new("Log").selected(*log_open))
            .on_hover_text("Show or hide the run messages")
            .clicked()
        {
            *log_open = !*log_open;
        }
        if ui
            .add(egui::Button::new("About").frame_when_inactive(false))
            .on_hover_text("Version, license and who makes ScaleUP")
            .clicked()
        {
            *about_open = true;
        }
        device(ui, &st.device_name);
        ui.separator();
        // The right end first, so that the status text gets what is left and is cut there.
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if show_folder
                && matches!(st.status, Status::Done(_))
                && ui
                    .button("Show in folder")
                    .on_hover_text("Open the folder this result was saved in")
                    .clicked()
            {
                open_folder = true;
            }
            match progress(st) {
                Progress::Bar(f) => bar(ui, f),
                Progress::Spinner => {
                    ui.spinner();
                }
                Progress::None => {}
            }
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                status_text(ui, st, log_open, eta);
            });
        });
    });
    open_folder
}

fn device(ui: &mut egui::Ui, name: &str) {
    if name.is_empty() {
        ui.weak("Detecting device…");
        return;
    }
    ui.scope(|ui| {
        ui.set_max_width(DEVICE_WIDTH.min(ui.available_width() * 0.3));
        let label = egui::Label::new(egui::RichText::new(name).weak())
            .truncate()
            .show_tooltip_when_elided(false);
        ui.add(label).on_hover_text(format!(
            "{name}\nThe device runs use. Change it under Advanced."
        ));
    });
}

/// The status in one line, cut to the room there is, with the whole text on hover. An error is
/// also a way to the log.
fn status_text(ui: &mut egui::Ui, st: &AppState, log_open: &mut bool, eta: Option<&str>) {
    let mut line = st.status_line();
    if let (Status::Running { .. }, Some(eta)) = (&st.status, eta) {
        line = format!("{line} · {eta}");
    }
    // Last, so that the time left is not what a narrow window cuts.
    if let (Status::Running { .. }, Some(size)) = (&st.status, &st.run_size) {
        line = format!("{line} · {size}");
    }
    let label = |text: egui::RichText| {
        egui::Label::new(text)
            .truncate()
            .show_tooltip_when_elided(false)
    };
    match &st.status {
        Status::Error(_) => {
            let text = egui::RichText::new(&line).color(ui.visuals().error_fg_color);
            let resp = ui
                .add(label(text).selectable(false).sense(egui::Sense::click()))
                .on_hover_cursor(egui::CursorIcon::PointingHand)
                .on_hover_text(format!("{line}\nShow the log"));
            if resp.clicked() {
                *log_open = true;
            }
        }
        Status::Done(path) => {
            ui.add(label(line.into()))
                .on_hover_text(path.display().to_string());
        }
        _ => {
            ui.add(label(line.clone().into())).on_hover_text(line);
        }
    }
}

fn bar(ui: &mut egui::Ui, f: f32) {
    // White on the accent while the bar is under the number, the text colour before.
    let color = if f > 0.16 {
        egui::Color32::WHITE
    } else {
        ui.visuals().text_color()
    };
    let percent = egui::RichText::new(format!("{:.0}%", f * 100.0)).color(color);
    ui.add(
        egui::ProgressBar::new(f)
            .text(percent)
            .desired_width(BAR_WIDTH)
            .desired_height(18.0)
            .fill(theme::ACCENT),
    );
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use egui_kittest::Harness;
    use egui_kittest::kittest::Queryable;

    use super::*;

    fn state(status: Status) -> AppState {
        AppState {
            status,
            device_name: "Test GPU".into(),
            ..AppState::default()
        }
    }

    fn running(file: usize, files: usize, percent: f32) -> Status {
        Status::Running {
            file,
            files,
            percent,
            phase: "Upscaling".into(),
        }
    }

    #[test]
    fn a_run_at_zero_spins_and_then_fills_the_bar_over_all_files() {
        assert_eq!(progress(&state(running(0, 1, 0.0))), Progress::Spinner);
        assert_eq!(progress(&state(running(0, 1, 42.0))), Progress::Bar(0.42));
        assert_eq!(progress(&state(running(1, 4, 0.0))), Progress::Bar(0.25));
        assert_eq!(progress(&state(running(1, 2, 50.0))), Progress::Bar(0.75));
        // A phase that counts again from zero keeps the bar where it got to.
        let mut st = state(running(0, 1, 0.0));
        st.progress_floor = 0.5;
        assert_eq!(progress(&st), Progress::Bar(0.5));
        let download = |done, total| state(Status::Downloading { done, total });
        assert_eq!(progress(&download(1, 4)), Progress::Bar(0.25));
        assert_eq!(progress(&download(1, 0)), Progress::None);
        assert_eq!(progress(&state(Status::Idle)), Progress::None);
    }

    struct Bar {
        st: AppState,
        log_open: bool,
        about_open: bool,
        show_folder: bool,
        opened: bool,
    }

    fn harness(status: Status, show_folder: bool) -> Harness<'static, Bar> {
        let bar = Bar {
            st: state(status),
            log_open: false,
            about_open: false,
            show_folder,
            opened: false,
        };
        Harness::builder().with_size([900.0, 40.0]).build_ui_state(
            |ui, b: &mut Bar| {
                b.opened |= show(
                    ui,
                    &b.st,
                    &mut b.log_open,
                    &mut b.about_open,
                    b.show_folder,
                    Some("about 25 s left"),
                );
            },
            bar,
        )
    }

    #[test]
    fn show_in_folder_is_offered_when_done_and_asked_for() {
        let done = || Status::Done(PathBuf::from("out/a.png"));
        let mut h = harness(done(), true);
        h.get_by_label("Show in folder").click();
        h.step();
        assert!(h.state().opened);
        assert!(
            harness(done(), false)
                .query_by_label("Show in folder")
                .is_none()
        );
        assert!(
            harness(Status::Idle, true)
                .query_by_label("Show in folder")
                .is_none()
        );
    }

    #[test]
    fn clicking_an_error_opens_the_log_and_about_still_opens() {
        let mut h = harness(Status::Error("Cannot read a.png".into()), false);
        h.get_by_label("Cannot read a.png").click();
        h.step();
        assert!(h.state().log_open);
        h.get_by_label("About").click();
        h.step();
        assert!(h.state().about_open);
    }

    #[test]
    fn the_time_left_follows_the_phase_of_a_run() {
        let h = harness(running(0, 1, 42.0), false);
        h.get_by_label("Upscaling · about 25 s left");
        let h = harness(Status::Idle, false);
        h.get_by_label("Ready");
    }

    #[test]
    fn a_long_error_leaves_the_right_end_in_the_window() {
        let long = "Cannot read the picture: unexpected end of file. ".repeat(8);
        let mut h = harness(Status::Done(PathBuf::from(format!("{long}.png"))), true);
        h.step();
        let right = h.get_by_label("Show in folder").rect().right();
        assert!(right <= 900.0, "{right}");
    }
}
