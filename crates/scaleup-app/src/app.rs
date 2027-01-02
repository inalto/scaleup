//! The eframe application shell: routes input to state, state to the worker, events back to state.

use std::path::{Path, PathBuf};

use eframe::egui;
use scaleup_core::Registry;

use crate::paste;
use crate::state::Mode;
use crate::state::{
    AppState, FillChoice, Settings, Status, Step, apply_event, eta_text, mode_from_path,
};
use crate::step_previews::{ErrorFate, PreviewFate, StepPreviews};
use crate::ui::about::AboutDialog;
use crate::ui::compare::{CompareView, StageInput};
use crate::ui::history::{self, HistoryAction, HistoryStrip};
use crate::ui::hub_dialog::{HubAction, HubDialog};
use crate::ui::models_dialog::{DialogAction, ModelsDialog};
use crate::ui::toast::{Toast, ToastAction, Toasts};
use crate::ui::{canvas_view, sidebar, statusbar, theme};
use crate::worker::{self, UiMsg, Which, WorkerEvent, WorkerHandle};

const SETTINGS_KEY: &str = "settings";
const SIDEBAR_WIDTH: f32 = 320.0;
/// Toasts sit this far above the window's bottom edge when no history strip shows.
const TOAST_GAP: f32 = 52.0;
/// The window's title while nothing runs.
const TITLE: &str = "ScaleUP";
/// Said when an image is opened, pasted or dropped during a run.
const BUSY_OPEN: &str = "A run is in progress. Stop it (Esc) or wait, then open the image.";

/// A decoded preview and the size of its file.
type Decoded = (egui::ColorImage, [u32; 2]);

/// What the buttons of the empty image area and the shortcuts open.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Open {
    Image,
    Folder,
}

/// Times the part of a run whose progress counts up without starting again: the current phase of
/// a single image, all the files of a folder.
#[derive(Default)]
struct RunClock {
    /// What is timed, when it was first seen and how far it was then.
    mark: Option<(String, f64, f32)>,
    /// The run upscales after it extends: the end of the extension is not the end of the run.
    extends_first: bool,
}

/// The settings that are typed in the sidebar. Its fields set them with every key press, so what
/// Esc goes back to has to be kept.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Numbers {
    width: u32,
    height: u32,
    sharpen: u8,
    quality: u8,
    sides: [f32; 4],
    aspect: (u32, u32),
}

impl Numbers {
    fn of(s: &Settings) -> Self {
        Self {
            width: s.width,
            height: s.height,
            sharpen: s.sharpen,
            quality: s.quality,
            sides: [s.extend_left, s.extend_top, s.extend_right, s.extend_bottom],
            aspect: s.extend_aspect,
        }
    }

    fn put_back(self, s: &mut Settings) {
        s.width = self.width;
        s.height = self.height;
        s.sharpen = self.sharpen;
        s.quality = self.quality;
        [s.extend_left, s.extend_top, s.extend_right, s.extend_bottom] = self.sides;
        s.extend_aspect = self.aspect;
    }
}

impl RunClock {
    /// The time left at `now` (in seconds), once there is enough to go by. `None` when the
    /// progress does not say when the run ends: for a fill queue, a download, or an extension
    /// that is upscaled next.
    fn eta(&mut self, now: f64, st: &AppState) -> Option<String> {
        let Status::Running {
            files,
            percent,
            phase,
            ..
        } = &st.status
        else {
            self.mark = None;
            return None;
        };
        let (key, fraction) = if *files > 1 {
            ("files", st.overall_progress()?)
        } else {
            (phase.as_str(), percent / 100.0)
        };
        if self.mark.as_ref().is_none_or(|(k, ..)| k != key) {
            self.mark = Some((key.to_owned(), now, fraction));
        }
        let (_, started, from) = self.mark.as_ref()?;
        let ends_early = *files <= 1 && self.extends_first && phase == "Extending";
        if st.stopping || st.fill_queue || ends_early || *from >= 1.0 {
            return None;
        }
        eta_text((now - started) as f32, (fraction - from) / (1.0 - from))
    }
}

pub struct App {
    pub state: AppState,
    registry: Registry,
    worker: WorkerHandle,
    toasts: Toasts,
    log_open: bool,
    compare: CompareView,
    models_dialog: ModelsDialog,
    about: AboutDialog,
    hub_dialog: HubDialog,
    strip: HistoryStrip,
    /// The history steps asked of the worker and not answered yet, and which one is wanted.
    previews: StepPreviews<Decoded>,
    /// Why the current step cannot be shown (a file of it is gone), for the empty image area.
    step_error: Option<String>,
    /// The text field that had the focus when the last frame ended, with the sidebar's numbers as
    /// they were when it got it. egui takes the focus away before this frame's code runs on Esc,
    /// so only this tells that the key belongs to the field.
    editing: Option<(egui::Id, Numbers)>,
    /// The first empty window has put the focus on its "Open image…" button.
    focus_given: bool,
    clock: RunClock,
    /// The window title as last sent.
    title: String,
    /// The outputs of the steps the worker was asked to show, for the tests to check.
    #[cfg(test)]
    asked: Vec<PathBuf>,
    /// Frames the image area asked to draw again after changing the settings (tests).
    #[cfg(test)]
    discards: usize,
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>, initial: Option<PathBuf>) -> Self {
        let settings = cc
            .storage
            .and_then(|s| s.get_string(SETTINGS_KEY))
            .and_then(|json| serde_json::from_str::<Settings>(&json).ok())
            .unwrap_or_default();
        theme::apply(&cc.egui_ctx);
        let registry = Registry::builtin();
        let worker = worker::spawn(registry.clone(), &settings.gpu);
        worker.wake_on_events(cc.egui_ctx.clone());
        let mut app = Self {
            state: AppState {
                settings,
                ..AppState::default()
            },
            registry,
            worker,
            toasts: Toasts::default(),
            log_open: false,
            compare: CompareView::default(),
            models_dialog: ModelsDialog::default(),
            about: AboutDialog::default(),
            hub_dialog: HubDialog::default(),
            strip: HistoryStrip::default(),
            previews: StepPreviews::default(),
            step_error: None,
            editing: None,
            focus_given: false,
            clock: RunClock::default(),
            title: TITLE.into(),
            #[cfg(test)]
            asked: Vec::new(),
            #[cfg(test)]
            discards: 0,
        };
        if let Some(path) = initial {
            app.select(&path);
        }
        app
    }

    fn send(&self, msg: UiMsg) {
        // The worker only goes away with the app.
        let _ = self.worker.tx.send(msg);
    }

    /// An error of the window itself: a toast, and a line in the log that stays after it.
    fn notify_error(&mut self, text: impl Into<String>) {
        let text = text.into();
        self.state.log.push(text.clone());
        self.toasts.push(Toast::error(text));
    }

    /// The name of model `id` in the catalogue; the id itself when it is not listed.
    fn model_name(&self, id: &str) -> String {
        self.registry
            .get(id)
            .map_or_else(|| id.to_owned(), |e| e.name.clone())
    }

    /// Opens `path` as the image or folder to work on. Says why, and returns false, when it cannot.
    fn select(&mut self, path: &Path) -> bool {
        if self.state.status.is_running() {
            self.notify_error(BUSY_OPEN);
            return false;
        }
        match mode_from_path(path) {
            Some(mode) => {
                self.compare.clear();
                // Another picture: answers to earlier step requests are dropped, and the strip
                // shows no step as current.
                self.previews.leave();
                self.state.history.leave();
                self.step_error = None;
                self.state.source_size = None;
                if let Mode::Single(p) = &mode {
                    self.send(UiMsg::Preview(p.clone()));
                }
                self.state.mode = Some(mode);
                self.state.status = Status::Idle;
                true
            }
            None => {
                self.notify_error(format!(
                    "{} is not a supported image or folder",
                    path.display()
                ));
                false
            }
        }
    }

    /// Asks for an image or a folder and opens it. During a run it says so instead of asking.
    fn open(&mut self, what: Open) {
        if self.state.status.is_running() {
            self.notify_error(BUSY_OPEN);
            return;
        }
        let picked = match what {
            Open::Image => sidebar::pick_image(),
            Open::Folder => rfd::FileDialog::new().pick_folder(),
        };
        if let Some(path) = picked {
            self.select(&path);
        }
    }

    /// Opens files dropped on the window: one at a time, so of several the first.
    fn open_dropped(&mut self, files: &[PathBuf]) {
        let Some(first) = files.first() else {
            return;
        };
        if self.select(first) && files.len() > 1 {
            self.toasts.push(Toast::success(format!(
                "Opened the first of {} files. Drop a folder to process several.",
                files.len()
            )));
        }
    }

    /// Opens an image that was just pasted and saved to `path`, and says where its results go.
    fn open_pasted(&mut self, path: &Path) {
        if !self.select(path) {
            return;
        }
        let results = self.state.settings.output_dir_for(path);
        if self.state.settings.output_dir.is_none() {
            // Best effort: a run creates the folder of its output too, and reports why it cannot.
            let _ = std::fs::create_dir_all(&results);
        }
        self.toasts.push(Toast::success(format!(
            "Pasted image. Results are saved in {}",
            results.display()
        )));
    }

    fn stop(&mut self) {
        self.state.request_stop();
        self.send(UiMsg::Stop);
    }

    fn start(&mut self) {
        self.start_with(self.state.settings.clone());
    }

    /// The Extend only button: the extension alone, the upscaling settings left as they are.
    fn start_extend(&mut self) {
        if let Some(why) = self.state.settings.extend_blocker(self.state.source_size) {
            self.notify_error(why);
            return;
        }
        self.start_with(self.state.settings.extend_only());
    }

    /// One run of `settings` on the selected image or folder.
    fn start_with(&mut self, settings: Settings) {
        let Some(mode) = self.state.mode.clone() else {
            return;
        };
        if self.state.status.is_running() {
            return;
        }
        // The sidebar disables Start then; the keyboard shortcut lands here.
        if let Some(why) = settings.start_blocker(self.state.source_size) {
            self.notify_error(why);
            return;
        }
        self.begin_run(&settings);
        self.clock.extends_first = settings.extend_enabled && settings.upscales();
        self.send(UiMsg::Start {
            mode,
            settings: Box::new(settings),
        });
    }

    /// Try several: each of `fills` in turn on the selected image, with the settings as they are.
    fn start_fills(&mut self, fills: Vec<FillChoice>) {
        let Some(mode) = self.state.mode.clone() else {
            return;
        };
        let running = self.state.status.is_running();
        let source = self.state.source_size;
        if let Some(why) = sidebar::try_blocker(
            &self.state.settings,
            Some(&mode),
            source,
            running,
            fills.len(),
        ) {
            self.notify_error(why);
            return;
        }
        self.begin_run(&self.state.settings.clone());
        self.state.fill_queue = true;
        self.send(UiMsg::StartFills {
            mode,
            settings: Box::new(self.state.settings.clone()),
            fills,
        });
    }

    /// What a run of `settings` does to the window the moment it starts.
    fn begin_run(&mut self, settings: &Settings) {
        let model = settings.model_scale(&self.registry);
        self.state.run_size = self
            .state
            .source_size
            .and_then(|_| self.state.size_line(settings, model)?.ok());
        self.state.status = Status::Running {
            file: 0,
            files: 1,
            percent: 0.0,
            phase: "Starting".into(),
        };
        // A step still on its way never reaches the screen: the run's previews follow its answer.
        if self.previews.waiting() {
            self.previews.leave();
            self.state.history.leave();
        }
        self.step_error = None;
        self.clock = RunClock::default();
    }

    fn drain_events(&mut self, ctx: &egui::Context) {
        while let Ok(ev) = self.worker.rx.try_recv() {
            self.handle_event(ctx, ev);
        }
    }

    fn handle_event(&mut self, ctx: &egui::Context, ev: WorkerEvent) {
        if let WorkerEvent::Error(message) = &ev {
            match self.previews.error(message) {
                // About a step no longer wanted: no toast, no status.
                ErrorFate::Drop => return,
                // The step on screen has a file that is gone or unreadable: say so where its
                // picture would be, as well as in the toast and the status line. It stays in the
                // history.
                ErrorFate::Live => {
                    self.compare.clear();
                    self.step_error = Some(message.clone());
                }
                ErrorFate::NotAStep => {}
            }
        }
        // The state knows a model by its id only; read its name while it is still listed.
        let model_text = match &ev {
            WorkerEvent::ModelDownloaded(id) => Some(format!("Downloaded {}", self.model_name(id))),
            WorkerEvent::HubRemoved(id) => Some(format!("Deleted {}", self.model_name(id))),
            _ => None,
        };
        let end_of_run = matches!(
            ev,
            WorkerEvent::AllDone { .. } | WorkerEvent::Stopped { .. }
        );
        match ev {
            WorkerEvent::Preview {
                which,
                path,
                image,
                size,
                margins,
            } => {
                if which == Which::After {
                    self.strip
                        .note_result(ctx, &self.state.history, &path, &image);
                }
                match self.previews.preview(which, &path, (image, size)) {
                    PreviewFate::Show((image, size)) => {
                        self.show_preview(ctx, which, image, size, margins);
                    }
                    // The step's "before" and "after" go in together: a "before" alone would
                    // flash the edit stage while the result decodes.
                    PreviewFate::Pair { before, after } => {
                        if let Some((image, size)) = before {
                            let none = Default::default();
                            self.show_preview(ctx, Which::Before, image, size, none);
                        }
                        let (image, size) = after;
                        self.show_preview(ctx, Which::After, image, size, margins);
                    }
                    PreviewFate::Hold | PreviewFate::Drop => {}
                }
                return;
            }
            WorkerEvent::HubCatalog(cat) => {
                self.hub_dialog.set_catalog(cat);
                return;
            }
            WorkerEvent::HubThumb { id, img } => {
                self.hub_dialog.set_thumbs(ctx, id, img);
                return;
            }
            WorkerEvent::HubInstalled(ref m) => {
                self.hub_dialog.on_installed(m.clone());
                self.reload_registry();
            }
            WorkerEvent::HubRemoved(ref id) => {
                self.hub_dialog.on_removed(id);
                self.reload_registry();
            }
            WorkerEvent::HubCatalogFailed(_) => self.hub_dialog.on_catalog_failed(),
            WorkerEvent::Error(ref why) => self.hub_dialog.on_failed(why),
            WorkerEvent::Stopped { .. } => self.hub_dialog.on_stopped(),
            _ => {}
        }
        if let Some(mut toast) = apply_event(&mut self.state, ev) {
            if let Some(text) = model_text {
                toast.text = text;
            }
            // The state logs every other error; the log must have all that a toast can say.
            if end_of_run {
                self.state.log.push(toast.text.clone());
            }
            self.toasts.push(toast);
        }
    }

    /// Puts a decoded preview in the image area. A result shows as a result: the image area stays
    /// on it until the extension is changed.
    fn show_preview(
        &mut self,
        ctx: &egui::Context,
        which: Which,
        image: egui::ColorImage,
        size: [u32; 2],
        margins: scaleup_core::Margins,
    ) {
        self.state.note_preview(which, size);
        self.compare.set(ctx, which, image, size, margins);
        if which == Which::After {
            self.compare.result_settings(&self.state.settings);
        }
    }

    /// Does what the history strip or a history shortcut asked. Nothing while a run is going.
    fn history_action(&mut self, action: HistoryAction) {
        if self.state.status.is_running() {
            return;
        }
        let history = &mut self.state.history;
        // The step actions act on the step on screen; with none, they do nothing.
        let shown = history.shown();
        match action {
            HistoryAction::Back | HistoryAction::Forward | HistoryAction::Go(_) => {
                let step = match action {
                    HistoryAction::Back => history.back(),
                    HistoryAction::Forward => history.forward(),
                    HistoryAction::Go(i) => history.go(i),
                    _ => None,
                };
                if let Some(step) = step.cloned() {
                    self.show_step(&step);
                }
            }
            HistoryAction::UseAsInput => {
                let Some(at) = shown else {
                    return;
                };
                let extended = history.steps()[at].margins != scaleup_core::Margins::default();
                let Some(path) = history.use_as_input(at).map(Path::to_path_buf) else {
                    return;
                };
                self.select(&path);
                // The picture already has its new canvas: with Extend still on, the next run
                // would add the same margins around it again.
                let selected = self.state.mode == Some(Mode::Single(path.clone()));
                if extended && selected && self.state.settings.extend_enabled {
                    self.state.settings.extend_enabled = false;
                    let name = path.file_name().unwrap_or(path.as_os_str());
                    self.toasts.push(Toast::success(format!(
                        "Using {} as the input. Extend canvas is off: it was already extended.",
                        name.to_string_lossy()
                    )));
                }
            }
            HistoryAction::RestoreSettings => {
                let Some((at, settings)) =
                    shown.and_then(|at| Some((at, self.state.restore_settings(at)?)))
                else {
                    return;
                };
                let device = settings.gpu != self.state.settings.gpu;
                self.state.settings = settings;
                if device {
                    self.send(UiMsg::ChangeDevice(self.state.settings.gpu.clone()));
                }
                // The result on screen stays a result: restoring is not editing the extension.
                self.compare.result_settings(&self.state.settings);
                self.toasts.push(Toast::success(format!(
                    "Settings of step {} restored",
                    at + 1
                )));
            }
            HistoryAction::OpenFolder => {
                if let Some(step) = shown.and_then(|at| history.steps().get(at)) {
                    let output = step.output.clone();
                    self.open_folder_of(&output);
                }
            }
            HistoryAction::Remove => {
                let Some(at) = shown else {
                    return;
                };
                history.remove(at);
                match history.current().cloned() {
                    Some(step) => self.show_step(&step),
                    // The last step went: back to the selected image on its own.
                    None => {
                        self.previews.leave();
                        if let Some(Mode::Single(path)) = self.state.mode.clone() {
                            self.select(&path);
                        }
                    }
                }
                self.toasts.push(Toast::success(
                    "Removed from the history. The file is kept.",
                ));
            }
        }
    }

    /// Shows the current history step: its input becomes the selected image (so the sidebar, the
    /// size line, the edit stage and the next run all work on the picture shown as "before"), and
    /// the worker is asked for both previews with the step's margins.
    fn show_step(&mut self, step: &Step) {
        self.state.mode = Some(Mode::Single(step.input.clone()));
        self.state.source_size = Some(step.source_size);
        if matches!(self.state.status, Status::Error(_)) {
            self.state.status = Status::Idle;
        }
        self.step_error = None;
        self.previews.ask(&step.input, &step.output);
        #[cfg(test)]
        self.asked.push(step.output.clone());
        self.send(UiMsg::show_step(step));
    }

    /// The registry reads `installed.json` when it is built: build it again after an install or
    /// a removal, so the model list shows the change.
    fn reload_registry(&mut self) {
        self.registry = Registry::with_dir(self.registry.models_dir().to_path_buf());
    }

    fn hub_action(&mut self, action: HubAction) {
        let busy = |phase: &str| Status::Running {
            file: 0,
            files: 1,
            percent: 0.0,
            phase: phase.into(),
        };
        match &action {
            HubAction::Install(id) | HubAction::Convert(id) | HubAction::Import { id, .. } => {
                self.hub_dialog.on_begun(id);
            }
            _ => {}
        }
        match action {
            HubAction::Refresh { force } => self.send(UiMsg::HubRefresh { force }),
            HubAction::Install(id) => {
                self.state.status = Status::Downloading { done: 0, total: 0 };
                self.send(UiMsg::HubInstall(id));
            }
            HubAction::Convert(id) => {
                self.state.status = busy("Preparing the conversion");
                self.send(UiMsg::HubConvert(id));
            }
            HubAction::Import { id, file } => {
                self.state.status = busy("Checking the model file");
                self.send(UiMsg::HubImport { id, file });
            }
            HubAction::Remove(id) => self.send(UiMsg::HubRemove(id)),
            HubAction::Thumbs(id) => self.send(UiMsg::HubThumbs(id)),
            HubAction::Use(id) => {
                let name = self.model_name(&id);
                self.state.settings.model_id = id;
                while self.hub_dialog.close_top() {}
                self.toasts
                    .push(Toast::success(format!("Model set to {name}")));
            }
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        use egui::{Key, Modifiers};
        let command_shift = Modifiers::COMMAND | Modifiers::SHIFT;
        let (folder, image, start, paste) = ctx.input_mut(|i| {
            (
                // Before Cmd+O: `consume_key` ignores a Shift that is held but not asked for.
                i.consume_key(command_shift, Key::O),
                i.consume_key(Modifiers::COMMAND, Key::O),
                i.consume_key(Modifiers::COMMAND, Key::Enter),
                i.events.iter().any(paste::is_paste_key_release),
            )
        });
        if folder {
            self.open(Open::Folder);
        } else if image {
            self.open(Open::Image);
        }
        if start {
            self.start();
        }
        self.handle_escape(ctx);
        // In a text field Cmd+V pastes text.
        if paste && !ctx.text_edit_focused() {
            if self.state.status.is_running() {
                self.notify_error(BUSY_OPEN);
            } else {
                match paste::paste_from_clipboard() {
                    Some(Ok(path)) => self.open_pasted(&path),
                    Some(Err(e)) => self.notify_error(e),
                    // Text or nothing on the clipboard: an ordinary paste, not for us.
                    None => {}
                }
            }
        }
        if self.history_keys_apply(ctx) {
            let nav = ctx.input_mut(|i| {
                let mut nav = None;
                i.events.retain(|e| match e {
                    egui::Event::Key {
                        key,
                        pressed: true,
                        modifiers,
                        ..
                    } => match history::nav_for(*modifiers, *key) {
                        Some(n) => {
                            nav = Some(n);
                            false
                        }
                        None => true,
                    },
                    _ => true,
                });
                nav
            });
            if let Some(nav) = nav {
                self.history_action(nav.into());
            }
        }
    }

    /// Esc stops the run, else closes the window in front. An open popup or a text field being
    /// edited has the key first: egui closes the one and leaves the other, and reads the key from
    /// the same events, so it must stay there. A number being typed goes back to what it was.
    fn handle_escape(&mut self, ctx: &egui::Context) {
        if egui::Popup::is_any_open(ctx) {
            return;
        }
        if let Some((_, before)) = self.editing {
            if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
                before.put_back(&mut self.state.settings);
            }
            return;
        }
        if !ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) {
            return;
        }
        if self.state.status.is_running() {
            self.stop();
        } else if self.hub_dialog.close_top() {
            // The model browser, or its recommendations, closed.
        } else if self.about.open {
            self.about.open = false;
        } else {
            self.models_dialog.open = false;
        }
    }

    /// The history keys work when there is a history, nothing runs, and the keys do not belong to
    /// something else: a text field keeps its own undo, a focused canvas handle its arrows.
    fn history_keys_apply(&self, ctx: &egui::Context) -> bool {
        !self.state.history.steps().is_empty()
            && !self.state.status.is_running()
            && !ctx.text_edit_focused()
            && !canvas_view::handle_focused(ctx)
    }

    fn open_output_folder(&mut self) {
        let Status::Done(path) = &self.state.status else {
            return;
        };
        let path = path.clone();
        self.open_folder_of(&path);
    }

    /// Opens the folder `path` is in, in the system's file manager.
    fn open_folder_of(&mut self, path: &Path) {
        let dir = path.parent().unwrap_or(Path::new(".")).to_path_buf();
        if let Err(e) = open::that(&dir) {
            self.notify_error(format!("Cannot open {}: {e}", dir.display()));
        }
    }
}

/// What the middle of the image area says while there is no picture to show.
struct EmptyState {
    title: String,
    hint: String,
    /// Nothing is open yet: the buttons that open something show too.
    buttons: bool,
}

/// Draws `state`, and returns what its buttons asked for. `enabled` is false during a run or a
/// download; `focus` puts the keyboard focus on "Open image…".
fn empty_state(ui: &mut egui::Ui, state: &EmptyState, enabled: bool, focus: bool) -> Option<Open> {
    const BUTTON: egui::Vec2 = egui::vec2(150.0, 36.0);
    let width = ui.available_width().min(460.0);
    let mut open = None;
    ui.vertical_centered(|ui| {
        ui.set_max_width(width);
        // Placed a little above the middle.
        let half = if state.buttons { 54.0 } else { 24.0 };
        ui.add_space((ui.available_height() * 0.42 - half).max(0.0));
        ui.label(egui::RichText::new(&state.title).size(18.0));
        ui.add_space(2.0);
        ui.weak(&state.hint);
        if !state.buttons {
            return;
        }
        ui.add_space(14.0);
        let gap = ui.spacing().item_spacing.x;
        let row = egui::vec2(2.0 * BUTTON.x + gap, BUTTON.y);
        let layout = egui::Layout::left_to_right(egui::Align::Center);
        ui.allocate_ui_with_layout(row, layout, |ui| {
            // The accent marks an action that can be taken; a disabled one stays neutral.
            let image = if enabled {
                theme::primary_button("Open image…")
            } else {
                egui::Button::new(egui::RichText::new("Open image…").size(16.0).strong())
            };
            let image = ui.add_enabled(enabled, image.min_size(BUTTON));
            if focus {
                image.request_focus();
            }
            // The ring of the button itself is the accent, which does not show on the accent.
            if image.has_focus() {
                let stroke = egui::Stroke::new(2.0, ui.visuals().selection.stroke.color);
                let ring = image.rect.expand(3.0);
                ui.painter()
                    .rect_stroke(ring, 8.0, stroke, egui::StrokeKind::Inside);
            }
            if image.clicked() {
                open = Some(Open::Image);
            }
            let folder = egui::Button::new("Open folder…").min_size(BUTTON);
            if ui.add_enabled(enabled, folder).clicked() {
                open = Some(Open::Folder);
            }
        });
    });
    open
}

/// The frame and caption shown while a file is held over the window; grey when it cannot be
/// dropped now.
fn drop_target(ui: &egui::Ui, area: egui::Rect, busy: bool) {
    let (fill, text) = if busy {
        (
            egui::Color32::from_gray(80),
            "Busy: wait for the run to finish",
        )
    } else {
        (theme::ACCENT, "Drop to open")
    };
    let painter = ui.painter_at(area);
    let frame = area.shrink(8.0);
    painter.rect_filled(frame, 8.0, fill.gamma_multiply(0.25));
    painter.rect_stroke(
        frame,
        8.0,
        egui::Stroke::new(2.0, fill),
        egui::StrokeKind::Inside,
    );
    let pos = frame.center();
    let font = egui::FontId::proportional(18.0);
    let galley = painter.layout_no_wrap(text.into(), font, egui::Color32::WHITE);
    let rect = egui::Rect::from_center_size(pos, galley.size()).expand2(egui::vec2(14.0, 8.0));
    painter.rect_filled(rect, 6.0, fill);
    painter.galley(
        rect.shrink2(egui::vec2(14.0, 8.0)).min,
        galley,
        egui::Color32::WHITE,
    );
}

impl App {
    /// What the empty image area says: the state, then what to do about it.
    fn empty_text(&self, ctx: &egui::Context) -> EmptyState {
        let state = |title: &str, hint: String| EmptyState {
            title: title.into(),
            hint,
            buttons: false,
        };
        if let Some(why) = &self.step_error {
            return state(
                "This step cannot be shown",
                format!("{why}.\nThe step stays in the history: go to another step, or remove it."),
            );
        }
        match (&self.state.mode, &self.state.status) {
            (Some(Mode::Batch(p)), _) => {
                // Each result goes where an image lying in the folder has its own.
                let results = self.state.settings.output_dir_for(&p.join("image"));
                state(
                    "Folder open",
                    format!(
                        "{}\nEvery image in it will be processed. Results go to {}.",
                        p.display(),
                        results.display()
                    ),
                )
            }
            // The size is known once the image was read: then it is the run that failed.
            (Some(Mode::Single(_)), Status::Error(why)) if self.state.source_size.is_some() => {
                state("The run failed", why.clone())
            }
            (Some(Mode::Single(_)), Status::Error(why)) => {
                state("This image could not be opened", why.clone())
            }
            (Some(Mode::Single(_)), _) => state("Loading preview…", String::new()),
            (None, _) => {
                let paste = egui::KeyboardShortcut::new(egui::Modifiers::COMMAND, egui::Key::V);
                EmptyState {
                    buttons: true,
                    ..state(
                        "Drop an image or a folder here",
                        format!("or paste an image with {}", ctx.format_shortcut(&paste)),
                    )
                }
            }
        }
    }

    /// Remembers at the end of a frame which text field has the focus, for the next one's Esc.
    fn note_editing(&mut self, ctx: &egui::Context) {
        let field = ctx
            .text_edit_focused()
            .then(|| ctx.memory(|m| m.focused()))
            .flatten();
        let numbers = Numbers::of(&self.state.settings);
        self.editing = field.map(|id| match self.editing {
            Some((same, before)) if same == id => (id, before),
            _ => (id, numbers),
        });
    }

    /// Keeps the window title on the progress of the run, for the taskbar.
    fn update_title(&mut self, ctx: &egui::Context) {
        let title = match self.state.overall_progress() {
            Some(f) if self.state.status.is_running() => format!("{:.0}% - {TITLE}", f * 100.0),
            _ => TITLE.to_owned(),
        };
        if title != self.title {
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title.clone()));
            self.title = title;
        }
    }

    /// One frame of the whole window.
    fn frame(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        self.drain_events(&ctx);
        self.handle_shortcuts(&ctx);

        let dropped: Vec<PathBuf> = ctx.input(|i| {
            let files = i.raw.dropped_files.iter();
            files.map(|f| f.path().to_path_buf()).collect()
        });
        self.open_dropped(&dropped);
        if self.state.status.is_running() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }

        let busy_now = self.state.status.is_running();
        let eta = self.clock.eta(ctx.input(|i| i.time), &self.state);
        let mut open_folder = false;
        // A result that is the step on screen has its own button in the history strip.
        let show_folder = match &self.state.status {
            Status::Done(path) => self
                .state
                .history
                .shown()
                .and_then(|at| self.state.history.steps().get(at))
                .is_none_or(|step| &step.output != path),
            _ => false,
        };
        egui::Panel::bottom("status").show(ui, |ui| {
            ui.add_space(4.0);
            open_folder = statusbar::show(
                ui,
                &self.state,
                &mut self.log_open,
                &mut self.about.open,
                show_folder,
                eta.as_deref(),
            );
            ui.add_space(4.0);
        });
        if open_folder {
            self.open_output_folder();
        }

        if self.log_open {
            egui::Panel::bottom("log")
                .resizable(true)
                .default_size(110.0)
                .max_size(ui.available_height() * 0.35)
                .show(ui, |ui| {
                    egui::ScrollArea::vertical()
                        .stick_to_bottom(true)
                        .auto_shrink(false)
                        .show(ui, |ui| {
                            if self.state.log.is_empty() {
                                ui.weak("Nothing logged yet. Messages from a run appear here.");
                            }
                            for line in &self.state.log {
                                ui.monospace(line);
                            }
                        });
                });
        }

        let side = egui::Panel::left("sidebar")
            .exact_size(SIDEBAR_WIDTH)
            .resizable(false)
            .show(ui, |ui| sidebar::show(ui, &mut self.state, &self.registry))
            .inner;
        if let Some(p) = side.picked {
            self.select(&p);
        }
        if side.device_changed {
            self.send(UiMsg::ChangeDevice(self.state.settings.gpu.clone()));
        }
        if side.open_models {
            self.models_dialog.open = true;
        }
        if side.open_hub {
            self.hub_dialog.open_with(self.registry.models_dir());
        }
        if side.extend {
            self.start_extend();
        }
        if side.start {
            self.start();
        }
        if let Some(fills) = side.try_fills {
            self.start_fills(fills);
        }
        if side.stop {
            self.stop();
        }

        // The history strip: under the image area, right of the sidebar, once there is a step.
        let mut toast_gap = TOAST_GAP;
        self.strip.forget_dropped(&self.state.history);
        if !self.state.history.steps().is_empty() {
            let running = self.state.status.is_running();
            let strip = egui::Panel::bottom("history")
                .exact_size(history::STRIP_HEIGHT)
                .resizable(false)
                .show(ui, |ui| self.strip.show(ui, &self.state.history, running));
            toast_gap = ctx.content_rect().bottom() - strip.response.rect.top() + 12.0;
            if let Some(action) = strip.inner {
                self.history_action(action);
            }
        }

        let mut open = None;
        let stage = egui::Frame::central_panel(ui.style()).fill(theme::stage_fill(ui.visuals()));
        egui::CentralPanel::default().frame(stage).show(ui, |ui| {
            let area = ui.max_rect();
            if self.compare.is_empty() {
                let empty = self.empty_text(&ctx);
                let running = self.state.status.is_running();
                let focus = empty.buttons && !running && !self.focus_given;
                open = empty_state(ui, &empty, !running, focus);
            } else {
                // The same words and the same number as in the status bar.
                let phase = self.state.status_line();
                let progress = (self.state.status.is_running())
                    .then(|| (self.state.overall_progress().unwrap_or(0.0), phase.as_str()));
                let single = matches!(self.state.mode, Some(Mode::Single(_)));
                let changed = self.compare.show(
                    ui,
                    StageInput {
                        settings: &mut self.state.settings,
                        registry: &self.registry,
                        single,
                        running: self.state.status.is_running(),
                        step: history::shown_text(&self.state.history),
                        step_settings: self
                            .state
                            .history
                            .shown()
                            .and_then(|at| self.state.history.steps().get(at))
                            .map(|step| &step.settings),
                        progress,
                    },
                );
                // The sidebar was drawn before the image area: draw the frame again, so its fields
                // show what a handle just did in the same frame.
                if changed {
                    #[cfg(test)]
                    {
                        self.discards += 1;
                    }
                    ctx.request_discard("the image area changed the extend settings");
                    ctx.request_repaint();
                }
            }
            // A file held over the window: say that letting go opens it.
            if ctx.input(|i| !i.raw.hovered_files.is_empty()) {
                drop_target(ui, area, busy_now);
            }
        });
        // Only the window as it first opens takes the focus; later it stays where the user put it.
        self.focus_given = true;
        if let Some(what) = open {
            self.open(what);
        }

        self.about.show(&ctx);
        let busy = self.state.status.is_running();
        match self.models_dialog.show(&ctx, &self.registry, busy) {
            Some(DialogAction::Download(id)) => {
                self.state.status = Status::Downloading { done: 0, total: 0 };
                self.send(UiMsg::Download(id));
            }
            Some(DialogAction::RemoveHub(id)) => self.send(UiMsg::HubRemove(id)),
            Some(DialogAction::Delete(id)) => {
                let name = self.model_name(&id);
                match self.registry.delete_local(&id) {
                    Ok(()) => self.toasts.push(Toast::success(format!("Deleted {name}"))),
                    Err(e) => self.notify_error(format!("Cannot delete {name}: {e}")),
                }
            }
            None => {}
        }
        for action in self
            .hub_dialog
            .show(&ctx, &mut self.state.settings.hub, busy)
        {
            self.hub_action(action);
        }

        if let Some(ToastAction::OpenLog) = self.toasts.show(&ctx, toast_gap) {
            self.log_open = true;
        }
        self.update_title(&ctx);
        self.note_editing(&ctx);
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.frame(ui);
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        if let Ok(json) = serde_json::to_string(&self.state.settings) {
            storage.set_string(SETTINGS_KEY, json);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::canvas_edit::Handle;
    use egui_kittest::kittest::{NodeT, Queryable};
    use scaleup_core::Margins;

    fn app(dir: &Path) -> App {
        app_with(dir, Settings::default())
    }

    fn app_with(dir: &Path, settings: Settings) -> App {
        let registry = Registry::with_dir(dir.to_path_buf());
        std::fs::write(registry.local_path(&settings.model_id), b"x").unwrap();
        App {
            state: AppState {
                settings,
                device_name: "NVIDIA GeForce GTX 1660 SUPER (DirectML)".into(),
                ..AppState::default()
            },
            worker: worker::spawn(registry.clone(), "cpu"),
            registry,
            toasts: Toasts::default(),
            log_open: false,
            compare: CompareView::default(),
            models_dialog: ModelsDialog::default(),
            about: AboutDialog::default(),
            hub_dialog: HubDialog::default(),
            strip: HistoryStrip::default(),
            previews: StepPreviews::default(),
            step_error: None,
            editing: None,
            focus_given: false,
            clock: RunClock::default(),
            title: TITLE.into(),
            asked: Vec::new(),
            discards: 0,
        }
    }

    fn render(
        app: App,
        size: [f32; 2],
        theme: egui::Theme,
        name: &str,
        prep: impl Fn(&mut App, &egui::Context),
    ) {
        render_then(app, size, theme, name, prep, |_| {});
    }

    /// Like [`render`], with something done to the window (a click, a held file) before the shot.
    fn render_then(
        app: App,
        size: [f32; 2],
        theme: egui::Theme,
        name: &str,
        prep: impl Fn(&mut App, &egui::Context),
        act: impl Fn(&mut egui_kittest::Harness<'_, App>),
    ) {
        let out = PathBuf::from(std::env::var_os("SCALEUP_RENDER_DIR").unwrap());
        // `SCALEUP_RENDER_ONLY=try-several,models` draws only the pictures whose name contains
        // one of the words.
        if let Ok(only) = std::env::var("SCALEUP_RENDER_ONLY")
            && !only.split(',').any(|word| name.contains(word))
        {
            return;
        }
        let mut harness = egui_kittest::Harness::builder()
            .with_size(size)
            .wgpu()
            .build_ui_state(|ui, app: &mut App| app.frame(ui), app);
        theme::apply(&harness.ctx);
        harness.ctx.set_theme(theme);
        let ctx = harness.ctx.clone();
        prep(harness.state_mut(), &ctx);
        for _ in 0..6 {
            harness.step();
        }
        act(&mut harness);
        for _ in 0..6 {
            harness.step();
        }
        let file = out.join(format!("{name}.png"));
        harness.render().expect("render").save(&file).unwrap();
        eprintln!("wrote {}", file.display());
    }

    fn with_images(app: &mut App, ctx: &egui::Context, after: bool) {
        let photo = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/images/photo_like_256x192.jpg");
        let img = image::open(&photo).unwrap().into_rgba8();
        let color = |i: &image::RgbaImage| {
            egui::ColorImage::from_rgba_unmultiplied(
                [i.width() as usize, i.height() as usize],
                i.as_raw(),
            )
        };
        app.state.mode = Some(Mode::Single(PathBuf::from(
            r"C:\Users\alain\Pictures\Holidays 2026\harbour at night.jpg",
        )));
        app.state.source_size = Some([256, 192]);
        let none = Margins::default();
        app.compare
            .set(ctx, Which::Before, color(&img), [256, 192], none);
        if after {
            let filter = image::imageops::FilterType::Lanczos3;
            let big = image::imageops::resize(&img, 1024, 768, filter);
            app.compare
                .set(ctx, Which::After, color(&big), [1024, 768], none);
        }
    }

    /// Every control of the window has a name a screen reader can say: the harness checks it on
    /// each run. No GPU needed.
    #[test]
    fn every_control_has_an_accessible_name() {
        let dir = tempfile::tempdir().unwrap();
        let settings = Settings {
            extend_enabled: true,
            extend_linked: false,
            ..Settings::default()
        };
        // The Models window over the sidebar, then the edit stage of an image with Extend on.
        for edit in [false, true] {
            let mut app = app_with(dir.path(), settings.clone());
            app.models_dialog.open = !edit;
            let mut harness = egui_kittest::Harness::builder()
                .with_size([1200.0, 800.0])
                .build_ui_state(|ui, app: &mut App| app.frame(ui), app);
            if edit {
                let ctx = harness.ctx.clone();
                with_images(harness.state_mut(), &ctx, false);
            }
            for _ in 0..4 {
                harness.step();
            }
            harness.check_accessibility();
            if edit {
                assert!(harness.state().compare.edit_layout().is_some());
                for handle in Handle::ALL {
                    harness.get_by_label(handle.name());
                }
            }
        }
        // The before/after view, without and with a result.
        for after in [false, true] {
            let mut harness = egui_kittest::Harness::builder()
                .with_size([1200.0, 800.0])
                .build_ui_state(|ui, app: &mut App| app.frame(ui), app(dir.path()));
            let ctx = harness.ctx.clone();
            with_images(harness.state_mut(), &ctx, after);
            for _ in 0..4 {
                harness.step();
            }
            harness.check_accessibility();
            let name = if after {
                "Before and after split"
            } else {
                "Image preview"
            };
            harness.get_by_label(name);
        }
        // The Try several list, open, with a model not downloaded and one that is.
        let mut app = app_with(dir.path(), settings.clone());
        std::fs::write(app.registry.local_path("lama-512"), b"x").unwrap();
        app.state.try_several.open = true;
        app.state.mode = Some(Mode::Single(PathBuf::from("a.png")));
        app.state.source_size = Some([256, 192]);
        let mut harness = egui_kittest::Harness::builder()
            .with_size([1200.0, 800.0])
            .build_ui_state(|ui, app: &mut App| app.frame(ui), app);
        for _ in 0..4 {
            harness.step();
        }
        harness.check_accessibility();
        for name in [
            "Try several fills",
            "LaMa (512)",
            "MI-GAN Places2 (512, fast)",
            "LaMa Manga (illustrations)",
            "Mirror",
            "Edge pixels",
            "Try 1 fill",
        ] {
            harness.get_by_label(name);
        }
        // The history strip, with the middle of three steps current.
        let steps = three_steps(dir.path());
        let mut harness = history_harness(dir.path(), settings, &steps, 1);
        harness.step();
        harness.check_accessibility();
        for name in [
            "Back",
            "Forward",
            "Use as input",
            "Restore settings",
            "Show in folder",
            "Remove",
        ] {
            harness.get_by_label(name);
        }
        for (i, s) in steps.iter().enumerate() {
            harness.get_by_label(&history::step_name(i, s));
        }
    }

    /// A download the core refuses is told in the toast, the log and the status line, whole.
    #[test]
    fn a_refused_download_says_why_everywhere() {
        let dir = tempfile::tempdir().unwrap();
        let mut harness = egui_kittest::Harness::builder()
            .with_size([900.0, 600.0])
            .build_ui_state(|ui, app: &mut App| app.frame(ui), app(dir.path()));
        let why = format!(
            "'4x-Some-Model' cannot run in ScaleUP: its input size is fixed (height 256, width \
             256), and tiles need any size{}",
            worker::PYTORCH_HINT
        );
        let ctx = harness.ctx.clone();
        let app = harness.state_mut();
        app.log_open = true;
        app.hub_dialog.on_begun("4x-Some-Model");
        app.handle_event(&ctx, WorkerEvent::Error(why.clone()));
        assert_eq!(app.toasts.texts(), [why.as_str()]);
        assert_eq!(app.state.log, std::slice::from_ref(&why));
        assert_eq!(app.state.status, Status::Error(why.clone()));
        for _ in 0..3 {
            harness.step();
        }
        // The toast, the log and the status line. The toast wraps, and is inside the window.
        let rects: Vec<_> = harness.get_all_by_label(&why).map(|n| n.rect()).collect();
        assert_eq!(rects.len(), 3, "{rects:?}");
        let window = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(900.0, 600.0));
        assert!(
            rects
                .iter()
                .any(|r| r.height() > 40.0 && r.width() <= 311.0 && window.contains_rect(*r)),
            "{rects:?}"
        );
    }

    /// The status line of a run says the sizes, until the run ends.
    #[test]
    fn a_run_says_the_size_it_makes() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = app(dir.path());
        let settings = Settings {
            scale: Some(2),
            ..Settings::default()
        };
        app.state.mode = Some(Mode::Single(PathBuf::from("a.png")));
        app.state.source_size = Some([100, 50]);
        app.begin_run(&settings);
        let mut harness = egui_kittest::Harness::builder()
            .with_size([1200.0, 800.0])
            .build_ui_state(|ui, app: &mut App| app.frame(ui), app);
        harness.step();
        harness.get_by_label("Starting · 100×50 to 200×100 · model 4×, resampled");
        let ctx = harness.ctx.clone();
        let app = harness.state_mut();
        app.handle_event(&ctx, WorkerEvent::AllDone { done: 0, failed: 1 });
        assert_eq!(app.state.run_size, None);
        // A folder has no one size to say.
        app.state.mode = Some(Mode::Batch(PathBuf::from("dir")));
        app.state.source_size = None;
        app.begin_run(&settings);
        assert_eq!(app.state.run_size, None);
    }

    /// A window on a 16×16 photo with a 4 px extension filled by LaMa, the three fixture
    /// inpainting models installed under the catalogue's ids, and the Try several list open. The
    /// worker is the real one, on the CPU.
    fn try_harness(dir: &Path) -> egui_kittest::Harness<'static, App> {
        let photo = dir.join("photo.png");
        png(&photo, [16, 16], [90, 120, 60]);
        let settings = Settings {
            extend_enabled: true,
            extend_left: 4.0,
            extend_fill: "ai".into(),
            scale: None,
            gpu: "cpu".into(),
            output_dir: Some(dir.join("out")),
            ..Settings::default()
        };
        let mut app = app_with(dir, settings);
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        for (id, file) in [
            ("lama-512", "inpaint_mean_lama.onnx"),
            ("migan-512-places2", "inpaint_mean_migan.onnx"),
            ("lama-manga", "inpaint_mean_lama_manga.onnx"),
        ] {
            std::fs::copy(fixtures.join(file), app.registry.local_path(id)).unwrap();
        }
        app.state.mode = Some(Mode::Single(photo));
        app.state.source_size = Some([16, 16]);
        app.state.try_several.open = true;
        // Tall enough to show the whole sidebar: the list sits low in it.
        let mut harness = egui_kittest::Harness::builder()
            .with_size([1200.0, 1300.0])
            .build_ui_state(|ui, app: &mut App| app.frame(ui), app);
        harness.step();
        harness
    }

    /// Presses the control called `label`, and lets the window answer.
    fn click(harness: &mut egui_kittest::Harness<'_, App>, label: &str) {
        harness.get_by_label(label).click();
        harness.step();
        harness.step();
    }

    fn disabled(harness: &egui_kittest::Harness<'_, App>, label: &str) -> bool {
        harness.get_by_label(label).accesskit_node().is_disabled()
    }

    #[test]
    fn try_several_runs_the_ticked_fills_and_each_is_a_history_step() {
        let dir = tempfile::tempdir().unwrap();
        let mut harness = try_harness(dir.path());
        // The current fill is ticked; one fill is not enough.
        assert!(disabled(&harness, "Try 1 fill"));
        click(&mut harness, "MI-GAN Places2 (512, fast)");
        assert!(!disabled(&harness, "Try 2 fills"));
        click(&mut harness, "Try 2 fills");
        assert!(wait_for(&mut harness, |a| {
            !a.state.status.is_running() && a.state.history.steps().len() == 2
        }));
        let state = &harness.state().state;
        let labels: Vec<&str> = state
            .history
            .steps()
            .iter()
            .map(|s| s.label.as_str())
            .collect();
        assert_eq!(
            labels,
            [
                "Extend +4 px · LaMa (512)",
                "Extend +4 px · MI-GAN Places2 (512, fast)"
            ]
        );
        assert!(state.history.steps().iter().all(|s| s.output.is_file()));
        assert!(
            matches!(state.status, Status::Done(_)),
            "{:?}",
            state.status
        );
        assert!(!state.fill_queue);
        // The list keeps its ticks for the next try.
        assert!(!disabled(&harness, "Try 2 fills"));
    }

    /// After a Try several queue, "Adjust canvas" on an earlier step edits that step's fill, not
    /// the one still in the sidebar.
    #[test]
    fn adjust_canvas_on_a_step_puts_its_fill_back() {
        let dir = tempfile::tempdir().unwrap();
        let mut harness = try_harness(dir.path());
        // Mirror and Edge pixels, not the LaMa fill of the sidebar.
        click(&mut harness, "LaMa (512)");
        click(&mut harness, "Mirror");
        click(&mut harness, "Edge pixels");
        click(&mut harness, "Try 2 fills");
        assert!(wait_for(&mut harness, |a| {
            !a.state.status.is_running() && a.state.history.steps().len() == 2
        }));
        assert_eq!(harness.state().state.settings.extend_fill, "ai");
        harness.get_by_label("Back").click();
        settle(&mut harness);
        assert_eq!(harness.state().state.history.shown(), Some(0));
        click(&mut harness, "Adjust canvas");
        assert!(harness.state().compare.edit_layout().is_some());
        let s = &harness.state().state.settings;
        assert_eq!(s.extend_fill, "mirror");
        assert_eq!(s.extend_left, 4.0);
        assert_eq!(s.scale, None);
        let fill = harness.get_by_label("Fill").value().unwrap_or_default();
        assert_eq!(fill, "Mirror");
    }

    /// With a fill the list does not offer and nothing ticked, the button and the list's header
    /// still have names of their own, so a screen reader can tell them apart.
    #[test]
    fn the_try_button_and_its_header_never_share_a_name() {
        let dir = tempfile::tempdir().unwrap();
        let mut harness = try_harness(dir.path());
        harness.state_mut().state.settings.extend_fill = "#ffffff".into();
        harness.step();
        harness.step();
        harness.get_by_label("Try several fills");
        assert!(disabled(&harness, "Try fills"));
    }

    #[test]
    fn try_several_needs_two_fills_a_single_image_and_no_run_in_progress() {
        let dir = tempfile::tempdir().unwrap();
        let mut harness = try_harness(dir.path());
        click(&mut harness, "Mirror");
        assert!(!disabled(&harness, "Try 2 fills"));
        // Untick one: disabled again, and pressing it does nothing.
        click(&mut harness, "Mirror");
        assert!(disabled(&harness, "Try 1 fill"));
        click(&mut harness, "Try 1 fill");
        assert!(!harness.state().state.status.is_running());
        // A folder cannot be tried.
        click(&mut harness, "Mirror");
        let folder = Mode::Batch(dir.path().to_path_buf());
        harness.state_mut().state.mode = Some(folder);
        harness.step();
        assert!(disabled(&harness, "Try 2 fills"));
        click(&mut harness, "Try 2 fills");
        assert!(!harness.state().state.status.is_running());
        assert!(harness.state().state.history.steps().is_empty());
        // So is a run in progress; the whole sidebar waits.
        let single = Mode::Single(dir.path().join("photo.png"));
        harness.state_mut().state.mode = Some(single);
        harness.step();
        assert!(!disabled(&harness, "Try 2 fills"));
        harness.state_mut().state.status = Status::Running {
            file: 0,
            files: 1,
            percent: 10.0,
            phase: "Fill 1 of 2: Extending".into(),
        };
        harness.step();
        assert!(disabled(&harness, "Try 2 fills"));
    }

    /// Extend on, mirror fill, 32 px on every side (not linked).
    fn edit_settings() -> Settings {
        Settings {
            extend_enabled: true,
            extend_linked: false,
            extend_left: 32.0,
            extend_top: 32.0,
            extend_right: 32.0,
            extend_bottom: 32.0,
            extend_fill: "mirror".into(),
            ..Settings::default()
        }
    }

    /// An app on the edit stage of the fixture photo (256×192) with 32 px on every side.
    fn edit_harness(dir: &Path) -> egui_kittest::Harness<'static, App> {
        edit_harness_with(dir, edit_settings())
    }

    /// An app on the edit stage of the fixture photo with `settings`.
    fn edit_harness_with(dir: &Path, settings: Settings) -> egui_kittest::Harness<'static, App> {
        let app = app_with(dir, settings);
        let mut harness = egui_kittest::Harness::builder()
            .with_size([1200.0, 800.0])
            .build_ui_state(|ui, app: &mut App| app.frame(ui), app);
        let ctx = harness.ctx.clone();
        with_images(harness.state_mut(), &ctx, false);
        for _ in 0..3 {
            harness.step();
        }
        harness
    }

    fn sides(s: &Settings) -> [f32; 4] {
        [s.extend_left, s.extend_top, s.extend_right, s.extend_bottom]
    }

    #[test]
    fn dragging_the_right_handle_adds_canvas_on_the_right() {
        let dir = tempfile::tempdir().unwrap();
        let mut harness = edit_harness(dir.path());
        let layout = harness.state().compare.edit_layout().unwrap();
        let at = Handle::Right.position(layout.canvas);
        let to = at + egui::vec2(40.0, 0.0);
        harness.hover_at(at);
        harness.drag_at(at);
        harness.hover_at(to);
        harness.step();
        let grown = 32.0 + (40.0 / layout.scale).round();
        // Mid-drag the sidebar already shows the new value: it was drawn again in the same frame.
        let s = &harness.state().state.settings;
        assert_eq!(sides(s), [32.0, 32.0, grown, 32.0]);
        let field = harness.get_by_label("Right").value().unwrap_or_default();
        assert!(field.contains(&format!("{grown}")), "{field}");
        // With the scale frozen, the edge is under the pointer.
        let mid = harness.state().compare.edit_layout().unwrap();
        assert!((mid.canvas.max.x - to.x).abs() <= layout.scale / 2.0 + 0.01);
        harness.drop_at(to);
        harness.step();
        let s = &harness.state().state.settings;
        assert_eq!(sides(s), [32.0, 32.0, grown, 32.0]);
        assert!(!s.extend_linked);
        assert_eq!(s.extend_mode, crate::state::ExtendMode::Pixels);
        // Released: the wider canvas is fitted again, so it is drawn smaller.
        let after = harness.state().compare.edit_layout().unwrap();
        assert!(after.scale < layout.scale);
    }

    #[test]
    fn a_focused_handle_moves_with_the_arrow_keys() {
        let dir = tempfile::tempdir().unwrap();
        let mut harness = edit_harness(dir.path());
        harness.get_by_label("Right edge").focus();
        harness.step();
        harness.key_press(egui::Key::ArrowRight);
        harness.step();
        assert_eq!(
            sides(&harness.state().state.settings),
            [32.0, 32.0, 33.0, 32.0]
        );
        harness.key_press_modifiers(egui::Modifiers::SHIFT, egui::Key::ArrowLeft);
        harness.step();
        assert_eq!(
            sides(&harness.state().state.settings),
            [32.0, 32.0, 23.0, 32.0]
        );
        // Up and down are across the right edge: nothing moves, and focus stays.
        harness.key_press(egui::Key::ArrowUp);
        harness.step();
        assert_eq!(
            sides(&harness.state().state.settings),
            [32.0, 32.0, 23.0, 32.0]
        );
        assert!(harness.get_by_label("Right edge").is_focused());
    }

    #[test]
    fn the_chips_switch_between_result_and_edit() {
        let dir = tempfile::tempdir().unwrap();
        // Extend off, an image loaded: a quiet offer to extend, which opens the edit stage.
        let mut harness = egui_kittest::Harness::builder()
            .with_size([1200.0, 800.0])
            .build_ui_state(|ui, app: &mut App| app.frame(ui), app(dir.path()));
        let ctx = harness.ctx.clone();
        with_images(harness.state_mut(), &ctx, true);
        harness.step();
        assert!(harness.query_by_label("Adjust canvas").is_none());
        harness.get_by_label("Extend canvas…").click();
        harness.step();
        harness.step();
        assert!(harness.state().state.settings.extend_enabled);
        assert!(harness.state().compare.edit_layout().is_some());
        assert!(harness.query_by_label("Extend canvas…").is_none());
        // A new result shows as a result, with the way back to Edit.
        let photo = egui::ColorImage::filled([4, 3], egui::Color32::GRAY);
        let none = scaleup_core::Margins::default();
        harness
            .state_mut()
            .compare
            .set(&ctx, Which::After, photo, [4, 3], none);
        harness.step();
        assert!(harness.state().compare.edit_layout().is_none());
        harness.get_by_label("Adjust canvas").click();
        harness.step();
        harness.step();
        assert!(harness.state().compare.edit_layout().is_some());
    }

    #[test]
    fn no_offer_to_extend_a_folder() {
        let dir = tempfile::tempdir().unwrap();
        let mut harness = egui_kittest::Harness::builder()
            .with_size([1200.0, 800.0])
            .build_ui_state(|ui, app: &mut App| app.frame(ui), app(dir.path()));
        harness.state_mut().state.mode = Some(Mode::Batch(dir.path().to_path_buf()));
        harness.step();
        assert!(harness.query_by_label("Extend canvas…").is_none());
    }

    /// Shows a result of the edit settings for the fixture photo, as a finished run does.
    fn give_result(harness: &mut egui_kittest::Harness<'static, App>) {
        let ctx = harness.ctx.clone();
        let image = egui::ColorImage::filled([320, 256], egui::Color32::GRAY);
        let m = Margins {
            left: 32,
            top: 32,
            right: 32,
            bottom: 32,
        };
        harness
            .state_mut()
            .show_preview(&ctx, Which::After, image, [320, 256], m);
        harness.step();
    }

    fn on_edit(harness: &egui_kittest::Harness<'static, App>) -> bool {
        harness.state().compare.edit_layout().is_some()
    }

    #[test]
    fn a_screen_reader_steps_a_handle_and_hears_its_margin() {
        let dir = tempfile::tempdir().unwrap();
        let mut harness = edit_harness(dir.path());
        let value = |h: &egui_kittest::Harness<'static, App>, name: &str| {
            h.get_by_label(name).value().unwrap_or_default()
        };
        assert_eq!(value(&harness, "Right edge"), "32 px");
        assert_eq!(value(&harness, "Top-left corner"), "left 32 px, top 32 px");
        harness.get_by_label("Right edge").increment_accesskit();
        harness.step();
        assert_eq!(
            sides(&harness.state().state.settings),
            [32.0, 32.0, 33.0, 32.0]
        );
        assert_eq!(value(&harness, "Right edge"), "33 px");
        harness
            .get_by_label("Top-left corner")
            .decrement_accesskit();
        harness.step();
        assert_eq!(
            sides(&harness.state().state.settings),
            [31.0, 31.0, 33.0, 32.0]
        );
    }

    #[test]
    fn changing_the_extension_after_a_result_goes_back_to_edit_and_stays() {
        let dir = tempfile::tempdir().unwrap();
        let mut harness = edit_harness(dir.path());
        give_result(&mut harness);
        assert!(!on_edit(&harness));
        // Not a change of the output: "Same on every side" over four equal values.
        harness.state_mut().state.settings.extend_linked = true;
        harness.step();
        assert!(!on_edit(&harness));
        harness.state_mut().state.settings.extend_left = 40.0;
        harness.step();
        assert!(on_edit(&harness));
        // Back to what the result was made with: still editing until asked otherwise.
        harness.state_mut().state.settings.extend_left = 32.0;
        harness.step();
        assert!(on_edit(&harness));
        // "Show result" goes back to the result without a run; the next change returns.
        harness.get_by_label("Show result").click();
        harness.step();
        harness.step();
        assert!(!on_edit(&harness));
        assert!(harness.query_by_label("Show result").is_none());
        harness.state_mut().state.settings.extend_fill = "edge".into();
        harness.step();
        assert!(on_edit(&harness));
    }

    #[test]
    fn selecting_another_image_forgets_the_edit() {
        let dir = tempfile::tempdir().unwrap();
        let mut harness = edit_harness(dir.path());
        give_result(&mut harness);
        harness.state_mut().state.settings.extend_left = 40.0;
        harness.step();
        assert!(harness.state().compare.editing());
        let photo = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/images/photo_like_256x192.jpg");
        harness.state_mut().select(&photo);
        assert!(!harness.state().compare.editing());
        // The worker decodes the new "before"; then a result of it shows as a result.
        wait_for(&mut harness, |a| a.compare.sizes()[0].is_some());
        assert_eq!(harness.state().compare.sizes()[0], Some([256, 192]));
        give_result(&mut harness);
        assert!(!on_edit(&harness));
    }

    #[test]
    fn a_run_that_starts_mid_drag_ends_the_drag_and_a_failed_run_returns_to_edit() {
        let dir = tempfile::tempdir().unwrap();
        let mut harness = edit_harness(dir.path());
        let layout = harness.state().compare.edit_layout().unwrap();
        let at = Handle::Right.position(layout.canvas);
        harness.hover_at(at);
        harness.drag_at(at);
        harness.hover_at(at + egui::vec2(20.0, 0.0));
        harness.step();
        let mid = sides(&harness.state().state.settings);
        assert!(mid[2] > 32.0);
        // A run starts (the shortcut works while the button is held): the stage is Result, and
        // the pointer no longer moves the margin.
        harness.state_mut().state.status = Status::Running {
            file: 0,
            files: 1,
            percent: 0.0,
            phase: "Starting".into(),
        };
        harness.hover_at(at + egui::vec2(60.0, 0.0));
        harness.step();
        assert!(!on_edit(&harness));
        assert_eq!(sides(&harness.state().state.settings), mid);
        // It fails before a result: back to Edit, the button still held, nothing dragged.
        harness.state_mut().state.status = Status::Error("the model could not be loaded".into());
        harness.step();
        assert!(on_edit(&harness));
        harness.hover_at(at + egui::vec2(90.0, 0.0));
        harness.step();
        assert_eq!(sides(&harness.state().state.settings), mid);
        harness.drop_at(at + egui::vec2(90.0, 0.0));
        harness.step();
        assert_eq!(sides(&harness.state().state.settings), mid);
        // The canvas is fitted again, inside the image area.
        let now = harness.state().compare.edit_layout().unwrap();
        assert!(now.canvas.max.x < 1200.0 && now.scale < layout.scale);
    }

    #[test]
    fn a_percent_drag_settles_with_one_write_per_pointer_move() {
        let dir = tempfile::tempdir().unwrap();
        // 12.5% of 256 x 192 is 32 by 24 px.
        let settings = Settings {
            extend_mode: crate::state::ExtendMode::Percent,
            extend_left: 12.5,
            extend_top: 12.5,
            extend_right: 12.5,
            extend_bottom: 12.5,
            ..edit_settings()
        };
        let mut harness = edit_harness_with(dir.path(), settings);
        let layout = harness.state().compare.edit_layout().unwrap();
        let at = Handle::Right.position(layout.canvas);
        harness.hover_at(at);
        harness.drag_at(at);
        harness.step();
        assert_eq!(harness.state().discards, 0);
        let mut last = harness.state().state.settings.clone();
        for (i, dx) in [37.0, 50.0, 23.0].into_iter().enumerate() {
            harness.hover_at(at + egui::vec2(dx, 0.0));
            harness.step();
            assert_eq!(harness.state().discards, i + 1, "move {i}");
            let now = harness.state().state.settings.clone();
            assert_ne!(now, last);
            // The pointer stays put: nothing more is written or drawn again.
            for _ in 0..5 {
                harness.step();
            }
            assert_eq!(harness.state().discards, i + 1, "still after move {i}");
            assert_eq!(harness.state().state.settings, now);
            last = now;
            let right = crate::ui::canvas_edit::current_margins(&last, [256, 192])
                .unwrap()
                .right;
            assert_eq!(right, 32 + (dx / layout.scale).round() as u32, "move {i}");
        }
        harness.drop_at(at + egui::vec2(23.0, 0.0));
        harness.step();
        let s = &harness.state().state.settings;
        assert_eq!(s.extend_mode, crate::state::ExtendMode::Percent);
        assert_eq!(s.extend_left, 12.5);
    }

    #[test]
    fn pressing_a_handle_focuses_it() {
        let dir = tempfile::tempdir().unwrap();
        let mut harness = edit_harness(dir.path());
        let layout = harness.state().compare.edit_layout().unwrap();
        let at = Handle::Bottom.position(layout.canvas);
        harness.hover_at(at);
        harness.drag_at(at);
        harness.drop_at(at);
        harness.step();
        assert!(harness.get_by_label("Bottom edge").is_focused());
        assert_eq!(sides(&harness.state().state.settings), [32.0; 4]);
        assert_eq!(harness.state().discards, 0);
        // And the arrows move it from there.
        harness.key_press(egui::Key::ArrowDown);
        harness.step();
        assert_eq!(
            sides(&harness.state().state.settings),
            [32.0, 32.0, 32.0, 33.0]
        );
    }

    /// Writes a `w`×`h` PNG of one colour.
    fn png(path: &Path, [w, h]: [u32; 2], rgb: [u8; 3]) {
        let [r, g, b] = rgb;
        image::RgbaImage::from_pixel(w, h, image::Rgba([r, g, b, 255]))
            .save(path)
            .unwrap();
    }

    /// Three steps with real files in `dir`, each input and output of its own size, run with
    /// scale 2, 3 and 4. The middle one is current.
    fn three_steps(dir: &Path) -> Vec<Step> {
        (0..3u32)
            .map(|n| {
                let input = dir.join(format!("in{n}.png"));
                let output = dir.join(format!("out{n}.png"));
                let source_size = [8 + n, 6];
                let result_size = [16 + 2 * n, 12];
                png(&input, source_size, [40, 40, 40]);
                png(&output, result_size, [200, 60 * n as u8, 40]);
                Step {
                    input,
                    output,
                    settings: Settings {
                        scale: Some(2 + n),
                        ..Settings::default()
                    },
                    source_size,
                    result_size,
                    margins: Margins::default(),
                    label: format!("Upscale {}× · step {n}", 2 + n),
                }
            })
            .collect()
    }

    /// A window with `steps` in its history and step `at` current, its previews not asked for.
    fn history_harness(
        dir: &Path,
        settings: Settings,
        steps: &[Step],
        at: usize,
    ) -> egui_kittest::Harness<'static, App> {
        let mut app = app_with(dir, settings);
        for s in steps {
            app.state.history.push(s.clone());
        }
        app.state.history.go(at);
        app.state.mode = Some(Mode::Single(steps[at].input.clone()));
        let mut harness = egui_kittest::Harness::builder()
            .with_size([1200.0, 800.0])
            .build_ui_state(|ui, app: &mut App| app.frame(ui), app);
        harness.step();
        harness
    }

    /// Steps the window until the previews of the step asked for have arrived.
    fn settle(harness: &mut egui_kittest::Harness<'_, App>) {
        assert!(
            wait_for(harness, |a| !a.previews.waiting()),
            "the worker did not send the step's previews"
        );
        harness.step();
    }

    /// Step `at` of `steps` is current and on screen.
    fn assert_shows(app: &App, steps: &[Step], at: usize) {
        assert_eq!(app.state.history.at(), Some(at));
        assert_on_screen(app, &steps[at]);
    }

    /// `s` is on screen: its input is the selected image, its pair is shown.
    fn assert_on_screen(app: &App, s: &Step) {
        assert_eq!(app.state.mode, Some(Mode::Single(s.input.clone())));
        assert_eq!(app.state.source_size, Some(s.source_size));
        assert_eq!(
            app.compare.sizes(),
            [Some(s.source_size), Some(s.result_size)]
        );
    }

    /// The outputs of the steps the worker was asked to show, in order.
    fn asked(app: &App) -> Vec<PathBuf> {
        app.asked.clone()
    }

    #[test]
    fn back_forward_and_a_click_walk_the_history() {
        let dir = tempfile::tempdir().unwrap();
        let steps = three_steps(dir.path());
        let mut harness = history_harness(dir.path(), Settings::default(), &steps, 1);
        assert_eq!(harness.state().strip.thumb_count(), 0);

        harness.get_by_label("Back").click();
        harness.step();
        assert_eq!(asked(harness.state()), [steps[0].output.clone()]);
        settle(&mut harness);
        assert_shows(harness.state(), &steps, 0);
        // The result preview made the step's thumbnail.
        assert_eq!(harness.state().strip.thumb_count(), 1);
        // At the first step Back is disabled.
        harness.get_by_label("Back").click();
        harness.step();
        assert_eq!(harness.state().state.history.at(), Some(0));
        assert_eq!(asked(harness.state()).len(), 1);

        harness.get_by_label("Forward").click();
        harness.step();
        harness.get_by_label("Forward").click();
        harness.step();
        let want = [0, 1, 2].map(|i| steps[i].output.clone());
        assert_eq!(asked(harness.state()), want);
        settle(&mut harness);
        assert_shows(harness.state(), &steps, 2);

        harness.get_by_label("Step 2: Upscale 3× · step 1").click();
        harness.step();
        assert_eq!(asked(harness.state()).last(), Some(&steps[1].output));
        settle(&mut harness);
        assert_shows(harness.state(), &steps, 1);
        assert!(harness.query_by_label("2 of 3").is_some());
    }

    #[test]
    fn a_run_started_after_going_back_reads_the_steps_input() {
        let dir = tempfile::tempdir().unwrap();
        let steps = three_steps(dir.path());
        let mut harness = history_harness(dir.path(), Settings::default(), &steps, 2);
        // An unrelated image is selected: no step is on screen. Back shows the cursor's step
        // again, then the one before; each makes the step's input the image.
        let other = dir.path().join("other.png");
        png(&other, [5, 5], [0, 0, 0]);
        harness.state_mut().select(&other);
        harness.step();
        assert_eq!(harness.state().state.history.shown(), None);
        harness.key_press_modifiers(egui::Modifiers::ALT, egui::Key::ArrowLeft);
        settle(&mut harness);
        assert_shows(harness.state(), &steps, 2);
        harness.key_press_modifiers(egui::Modifiers::ALT, egui::Key::ArrowLeft);
        settle(&mut harness);
        assert_shows(harness.state(), &steps, 1);
        // The size line and Start see the step's input, and a result shows as a result.
        assert!(harness.state().compare.edit_layout().is_none());
        harness.state_mut().start();
        let Some(Mode::Single(p)) = &harness.state().state.mode else {
            panic!("no image")
        };
        assert_eq!(*p, steps[1].input);
        assert!(harness.state().state.status.is_running());
    }

    #[test]
    fn remove_takes_the_step_out_and_keeps_its_file() {
        let dir = tempfile::tempdir().unwrap();
        let steps = three_steps(dir.path());
        let mut harness = history_harness(dir.path(), Settings::default(), &steps, 1);
        harness.get_by_label("Remove").click();
        harness.step();
        let h = &harness.state().state.history;
        assert_eq!(h.steps().len(), 2);
        assert_eq!(h.at(), Some(1));
        assert_eq!(h.current().unwrap().output, steps[2].output);
        assert!(steps[1].output.is_file());
        // The view moves to the step the cursor moved to.
        settle(&mut harness);
        assert_on_screen(harness.state(), &steps[2]);
        assert_eq!(harness.state().asked.last(), Some(&steps[2].output));
        // The last ones go too: the strip goes, the selected image stays on screen alone.
        harness.get_by_label("Remove").click();
        harness.step();
        harness.get_by_label("Remove").click();
        harness.step();
        harness.step();
        assert!(harness.state().state.history.steps().is_empty());
        assert!(harness.query_by_label("Back").is_none());
        assert_eq!(harness.state().strip.thumb_count(), 0);
        let mode = harness.state().state.mode.clone();
        assert_eq!(mode, Some(Mode::Single(steps[0].input.clone())));
        wait_for(&mut harness, |a| a.compare.sizes()[0].is_some());
        assert_eq!(
            harness.state().compare.sizes(),
            [Some(steps[0].source_size), None]
        );
    }

    #[test]
    fn use_as_input_selects_the_result_and_restore_brings_its_settings_back() {
        let dir = tempfile::tempdir().unwrap();
        let steps = three_steps(dir.path());
        let mut harness = history_harness(dir.path(), Settings::default(), &steps, 1);
        harness.get_by_label("Restore settings").click();
        harness.step();
        assert_eq!(harness.state().state.settings.scale, Some(3));

        harness.get_by_label("Use as input").click();
        harness.step();
        let mode = harness.state().state.mode.clone();
        assert_eq!(mode, Some(Mode::Single(steps[1].output.clone())));
        wait_for(&mut harness, |a| a.state.source_size.is_some());
        harness.step();
        // The result is now the image: alone, as a new image, with its size in the sidebar.
        assert_eq!(
            harness.state().compare.sizes(),
            [Some(steps[1].result_size), None]
        );
        assert_eq!(
            harness.state().state.source_size,
            Some(steps[1].result_size)
        );
        // The history is unchanged, but its step is no longer on screen: no accent, the step
        // actions do nothing, the count says how many steps there are.
        let h = &harness.state().state.history;
        assert_eq!((h.steps().len(), h.at(), h.shown()), (3, Some(1), None));
        assert!(harness.query_by_label("3 steps").is_some());
        harness.get_by_label("Remove").click();
        harness.step();
        assert_eq!(harness.state().state.history.steps().len(), 3);
        // Back shows that same step again, as it was.
        harness.get_by_label("Back").click();
        settle(&mut harness);
        assert_shows(harness.state(), &steps, 1);
        assert!(harness.query_by_label("2 of 3").is_some());
    }

    /// Extend, then Use as input, then an upscale: the chained run upscales the extended picture
    /// and does not extend it a second time. The worker and the models are real.
    #[test]
    fn use_as_input_after_an_extension_turns_extend_off() {
        let dir = tempfile::tempdir().unwrap();
        let photo = dir.path().join("photo.png");
        png(&photo, [16, 16], [90, 120, 60]);
        let settings = Settings {
            extend_enabled: true,
            extend_left: 4.0,
            extend_fill: "mirror".into(),
            scale: None,
            gpu: "cpu".into(),
            tile: 32,
            output_dir: Some(dir.path().join("out")),
            ..Settings::default()
        };
        let mut app = app_with(dir.path(), settings);
        app.state.mode = Some(Mode::Single(photo));
        app.state.source_size = Some([16, 16]);
        let mut harness = egui_kittest::Harness::builder()
            .with_size([1200.0, 800.0])
            .build_ui_state(|ui, app: &mut App| app.frame(ui), app);
        harness.step();
        harness.state_mut().start();
        assert!(wait_for(&mut harness, |a| {
            !a.state.status.is_running() && a.state.history.steps().len() == 1
        }));
        let extended = harness.state().state.history.steps()[0].output.clone();
        assert_eq!(image::image_dimensions(&extended).unwrap(), (24, 24));

        harness.get_by_label("Use as input").click();
        harness.step();
        assert!(!harness.state().state.settings.extend_enabled);
        let name = extended.file_name().unwrap().to_string_lossy().into_owned();
        let toast =
            format!("Using {name} as the input. Extend canvas is off: it was already extended.");
        assert!(harness.query_by_label(&toast).is_some(), "{toast}");
        assert!(wait_for(&mut harness, |a| a.state.source_size == Some([24, 24])));

        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/nearest2x.onnx");
        let s = &mut harness.state_mut().state.settings;
        s.model_id = fixture.to_string_lossy().into_owned();
        s.scale = Some(2);
        harness.step();
        harness.state_mut().start();
        assert!(wait_for(&mut harness, |a| {
            !a.state.status.is_running() && a.state.history.steps().len() == 2
        }));
        let state = &harness.state().state;
        assert!(
            matches!(state.status, Status::Done(_)),
            "{:?}",
            state.status
        );
        let chained = &state.history.steps()[1].output;
        assert_eq!(image::image_dimensions(chained).unwrap(), (48, 48));
        let name = chained.file_name().unwrap().to_string_lossy();
        assert_eq!(name.matches("_ext_").count(), 1, "{name}");
    }

    /// A step that only upscaled leaves the extension settings as they are when it is used as
    /// the input.
    #[test]
    fn use_as_input_after_an_upscale_keeps_extend() {
        let dir = tempfile::tempdir().unwrap();
        let steps = three_steps(dir.path());
        let settings = Settings {
            extend_enabled: true,
            ..Settings::default()
        };
        let mut harness = history_harness(dir.path(), settings.clone(), &steps, 1);
        harness.get_by_label("Use as input").click();
        harness.step();
        assert_eq!(harness.state().state.settings, settings);
        assert!(
            harness
                .query_by_label_contains("Extend canvas is off")
                .is_none()
        );
    }

    /// Steps the window until `done` holds, and says whether it did within 30 s. It returns as
    /// soon as `done` holds; the long limit is for a loaded test machine, where the real worker
    /// can take far longer than usual.
    fn wait_for(harness: &mut egui_kittest::Harness<'_, App>, done: impl Fn(&App) -> bool) -> bool {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            harness.step();
            if done(harness.state()) {
                return true;
            }
            if std::time::Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }

    /// Steps the window for a moment, so late worker events would have arrived.
    fn linger(harness: &mut egui_kittest::Harness<'_, App>) {
        for _ in 0..30 {
            harness.step();
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }

    #[test]
    fn a_step_left_for_another_image_never_reaches_the_view() {
        let dir = tempfile::tempdir().unwrap();
        let steps = three_steps(dir.path());
        let mut harness = history_harness(dir.path(), Settings::default(), &steps, 1);
        let other = dir.path().join("other.png");
        png(&other, [5, 5], [0, 0, 0]);
        // Back, then another image before the worker answered.
        harness.state_mut().history_action(HistoryAction::Back);
        harness.state_mut().select(&other);
        assert!(wait_for(&mut harness, |a| a.compare.sizes()[0].is_some()));
        linger(&mut harness);
        let app = harness.state();
        assert_eq!(app.compare.sizes(), [Some([5, 5]), None]);
        assert_eq!(app.state.source_size, Some([5, 5]));
        assert_eq!(app.state.mode, Some(Mode::Single(other.clone())));
        assert_eq!(app.state.history.shown(), None);
        assert!(harness.query_by_label("3 steps").is_some());
        // The same with a step whose file is gone: its error makes no report.
        std::fs::remove_file(&steps[2].output).unwrap();
        harness.state_mut().history_action(HistoryAction::Go(2));
        harness.state_mut().select(&other);
        assert!(wait_for(&mut harness, |a| a.compare.sizes()[0].is_some()));
        linger(&mut harness);
        let app = harness.state();
        assert_eq!(app.step_error, None);
        assert_eq!(app.state.status, Status::Idle);
        assert!(
            app.state
                .log
                .iter()
                .all(|l| !l.contains("no longer exists"))
        );
        // And when the image picked cannot be decoded, the step's pair does not stay behind.
        let broken = dir.path().join("broken.png");
        std::fs::write(&broken, b"not a png").unwrap();
        harness.state_mut().history_action(HistoryAction::Go(0));
        harness.state_mut().select(&broken);
        assert!(wait_for(&mut harness, |a| matches!(
            a.state.status,
            Status::Error(_)
        )));
        linger(&mut harness);
        assert_eq!(harness.state().compare.sizes(), [None, None]);
        assert_eq!(harness.state().state.source_size, None);
    }

    #[test]
    fn a_run_started_before_the_step_arrived_drops_it() {
        let dir = tempfile::tempdir().unwrap();
        let steps = three_steps(dir.path());
        let mut harness = history_harness(dir.path(), Settings::default(), &steps, 1);
        harness.state_mut().history_action(HistoryAction::Back);
        harness.state_mut().start();
        assert!(harness.state().state.status.is_running());
        assert_eq!(harness.state().state.history.shown(), None);
        // The run reads the step's input; its model file is not a model, so it fails.
        assert!(wait_for(&mut harness, |a| !a.state.status.is_running()));
        linger(&mut harness);
        let app = harness.state();
        assert_eq!(app.compare.sizes(), [None, None]);
        assert_eq!(app.step_error, None);
        assert!(matches!(app.state.status, Status::Error(_)));
    }

    #[test]
    fn history_keys_walk_but_not_in_a_text_field_or_while_running() {
        let dir = tempfile::tempdir().unwrap();
        let steps = three_steps(dir.path());
        let settings = Settings {
            extend_enabled: true,
            extend_linked: false,
            ..Settings::default()
        };
        let mut harness = history_harness(dir.path(), settings, &steps, 1);
        let at = |h: &egui_kittest::Harness<'_, App>| h.state().state.history.at();
        let cmd = egui::Modifiers::COMMAND;
        let shift = egui::Modifiers::SHIFT;
        let keys = [
            (egui::Modifiers::ALT, egui::Key::ArrowLeft, 0),
            (egui::Modifiers::ALT, egui::Key::ArrowRight, 1),
            (cmd, egui::Key::Y, 2),
            (cmd, egui::Key::Z, 1),
            (cmd | shift, egui::Key::Z, 2),
        ];
        for (modifiers, key, want) in keys {
            harness.key_press_modifiers(modifiers, key);
            harness.step();
            assert_eq!(at(&harness), Some(want), "{modifiers:?} {key:?}");
        }
        settle(&mut harness);

        // A text field keeps its own undo.
        harness.get_by_label("Right").click();
        harness.step();
        harness.step();
        assert!(harness.ctx.text_edit_focused());
        harness.key_press_modifiers(cmd, egui::Key::Z);
        harness.step();
        harness.key_press_modifiers(egui::Modifiers::ALT, egui::Key::ArrowLeft);
        harness.step();
        assert_eq!(at(&harness), Some(2));
        assert_eq!(asked(harness.state()).len(), keys.len());
        harness.ctx.memory_mut(|m| {
            if let Some(id) = m.focused() {
                m.surrender_focus(id);
            }
        });
        harness.step();
        assert!(!harness.ctx.text_edit_focused());

        // While a run goes, neither the keys nor the strip move.
        harness.state_mut().state.status = Status::Running {
            file: 0,
            files: 1,
            percent: 10.0,
            phase: "Upscaling".into(),
        };
        harness.step();
        harness.key_press_modifiers(cmd, egui::Key::Z);
        harness.step();
        harness.get_by_label("Back").click();
        harness.step();
        harness.get_by_label("Step 1: Upscale 2× · step 0").click();
        harness.step();
        assert_eq!(at(&harness), Some(2));
    }

    #[test]
    fn a_focused_canvas_handle_keeps_its_keys() {
        let dir = tempfile::tempdir().unwrap();
        let mut harness = edit_harness(dir.path());
        let steps = three_steps(dir.path());
        for s in &steps {
            harness.state_mut().state.history.push(s.clone());
        }
        harness.step();
        harness.get_by_label("Right edge").focus();
        harness.step();
        harness.key_press_modifiers(egui::Modifiers::ALT, egui::Key::ArrowLeft);
        harness.step();
        harness.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::Z);
        harness.step();
        assert_eq!(harness.state().state.history.at(), Some(2));
        assert!(harness.get_by_label("Right edge").is_focused());
    }

    #[test]
    fn a_step_whose_file_is_gone_stays_and_says_so() {
        let dir = tempfile::tempdir().unwrap();
        let steps = three_steps(dir.path());
        std::fs::remove_file(&steps[0].output).unwrap();
        let mut harness = history_harness(dir.path(), Settings::default(), &steps, 1);
        harness.get_by_label("Back").click();
        settle(&mut harness);
        let app = harness.state();
        assert_eq!(app.state.history.steps().len(), 3);
        assert_eq!(app.state.history.at(), Some(0));
        let why = app.step_error.clone().unwrap();
        assert!(why.ends_with("no longer exists"), "{why}");
        assert!(
            harness
                .query_by_label("This step cannot be shown")
                .is_some()
        );
        // Another step shows again.
        harness.get_by_label("Forward").click();
        settle(&mut harness);
        assert_shows(harness.state(), &steps, 1);
        assert!(harness.state().step_error.is_none());
        // Back to the broken step, then a run: the message goes and cannot come back for
        // another picture.
        harness.get_by_label("Back").click();
        settle(&mut harness);
        assert!(harness.state().step_error.is_some());
        harness.state_mut().start();
        harness.step();
        assert!(harness.state().step_error.is_none());
        assert!(
            harness
                .query_by_label("This step cannot be shown")
                .is_none()
        );
    }

    /// A window of 1200×1000 on `app`, stepped once.
    fn shell(app: App) -> egui_kittest::Harness<'static, App> {
        let mut harness = egui_kittest::Harness::builder()
            .with_size([1200.0, 1000.0])
            .build_ui_state(|ui, app: &mut App| app.frame(ui), app);
        harness.step();
        harness
    }

    fn running(percent: f32, phase: &str) -> Status {
        Status::Running {
            file: 0,
            files: 1,
            percent,
            phase: phase.into(),
        }
    }

    fn press(harness: &mut egui_kittest::Harness<'_, App>, key: egui::Key) {
        harness.key_press(key);
        harness.step();
        harness.step();
    }

    #[test]
    fn esc_closes_an_open_list_and_nothing_else() {
        let dir = tempfile::tempdir().unwrap();
        for run in [false, true] {
            let mut harness = shell(app(dir.path()));
            harness.state_mut().about.open = true;
            click(&mut harness, "Format");
            assert!(egui::Popup::is_any_open(&harness.ctx));
            if run {
                // A run that starts under the open list: the first Esc is still the list's.
                harness.state_mut().state.status = running(10.0, "Upscaling");
            }
            press(&mut harness, egui::Key::Escape);
            assert!(!egui::Popup::is_any_open(&harness.ctx));
            assert!(!harness.state().state.stopping);
            assert!(harness.state().about.open);
            assert_eq!(harness.state().state.status.is_running(), run);
        }
    }

    #[test]
    fn esc_in_a_number_field_takes_the_edit_back() {
        let dir = tempfile::tempdir().unwrap();
        let settings = Settings {
            extend_enabled: true,
            extend_linked: false,
            extend_right: 8.0,
            ..Settings::default()
        };
        let mut harness = shell(app_with(dir.path(), settings));
        harness.state_mut().about.open = true;
        let right = |h: &egui_kittest::Harness<'_, App>| h.state().state.settings.extend_right;
        // Enter keeps what was typed, so the field takes text here; Esc does not.
        for (key, typed, want) in [
            (egui::Key::Enter, "77", 77.0),
            (egui::Key::Escape, "55", 77.0),
        ] {
            click(&mut harness, "Right");
            assert!(harness.ctx.text_edit_focused());
            harness.event(egui::Event::Text(typed.into()));
            harness.step();
            press(&mut harness, key);
            assert!(!harness.ctx.text_edit_focused());
            assert_eq!(right(&harness), want);
        }
        // The field had that Esc; the next one closes the window.
        assert!(harness.state().about.open);
        press(&mut harness, egui::Key::Escape);
        assert!(!harness.state().about.open);
    }

    #[test]
    fn esc_stops_the_run_before_it_closes_a_window() {
        let dir = tempfile::tempdir().unwrap();
        let mut harness = shell(app(dir.path()));
        harness.state_mut().about.open = true;
        harness.state_mut().models_dialog.open = true;
        harness.state_mut().state.status = running(10.0, "Upscaling");
        press(&mut harness, egui::Key::Escape);
        assert!(harness.state().state.stopping);
        assert!(harness.state().about.open);
        // Nothing runs any more: one window per press.
        harness.state_mut().state.status = Status::Idle;
        harness.state_mut().state.stopping = false;
        press(&mut harness, egui::Key::Escape);
        assert!(!harness.state().about.open && harness.state().models_dialog.open);
        press(&mut harness, egui::Key::Escape);
        assert!(!harness.state().models_dialog.open);
        assert!(!harness.state().state.stopping);
    }

    #[test]
    fn opening_during_a_run_says_why_it_cannot() {
        let dir = tempfile::tempdir().unwrap();
        let photo = dir.path().join("a.png");
        png(&photo, [4, 4], [0, 0, 0]);
        let mut harness = shell(app(dir.path()));
        harness.state_mut().state.status = running(10.0, "Upscaling");
        harness.state_mut().select(&photo);
        assert_eq!(harness.state().state.mode, None);
        assert_eq!(harness.state().toasts.texts(), [BUSY_OPEN]);
        assert_eq!(harness.state().state.log, [BUSY_OPEN]);
        // The shortcuts say the same and open no file dialog, which would hang here.
        let command = egui::Modifiers::COMMAND;
        for (i, modifiers) in [command, command | egui::Modifiers::SHIFT]
            .into_iter()
            .enumerate()
        {
            harness.key_press_modifiers(modifiers, egui::Key::O);
            harness.step();
            assert_eq!(harness.state().state.log.len(), i + 2);
        }
        assert_eq!(harness.state().toasts.texts(), [BUSY_OPEN]);
        assert_eq!(harness.state().state.mode, None);
    }

    #[derive(Debug)]
    struct Dropped(PathBuf);

    impl egui::DroppedFile for Dropped {
        fn path(&self) -> &Path {
            &self.0
        }

        fn bytes(&self) -> Result<Vec<u8>, String> {
            std::fs::read(&self.0).map_err(|e| e.to_string())
        }
    }

    #[test]
    fn of_several_dropped_files_the_first_opens() {
        let dir = tempfile::tempdir().unwrap();
        let mut harness = shell(app(dir.path()));
        let drop = |h: &mut egui_kittest::Harness<'_, App>, names: &[&str]| {
            for name in names {
                let path = dir.path().join(name);
                png(&path, [4, 4], [0, 0, 0]);
                let file = std::sync::Arc::new(Dropped(path));
                h.input_mut().dropped_files.push(file);
            }
            h.step();
        };
        drop(&mut harness, &["a.png"]);
        assert!(harness.state().toasts.texts().is_empty());
        drop(&mut harness, &["b.png", "c.png"]);
        let b = Mode::Single(dir.path().join("b.png"));
        assert_eq!(harness.state().state.mode, Some(b));
        assert_eq!(
            harness.state().toasts.texts(),
            ["Opened the first of 2 files. Drop a folder to process several."]
        );
    }

    #[test]
    fn a_pasted_image_opens_and_says_where_its_results_go() {
        let dir = tempfile::tempdir().unwrap();
        // With a folder of its own, so the test makes none in the user's pictures.
        let settings = Settings {
            output_dir: Some(dir.path().join("out")),
            ..Settings::default()
        };
        let mut harness = shell(app_with(dir.path(), settings));
        let pasted = dir.path().join("scaleup-paste-1.png");
        png(&pasted, [4, 4], [0, 0, 0]);
        harness.state_mut().open_pasted(&pasted);
        assert_eq!(harness.state().state.mode, Some(Mode::Single(pasted)));
        let want = format!(
            "Pasted image. Results are saved in {}",
            dir.path().join("out").display()
        );
        assert_eq!(harness.state().toasts.texts(), [want]);
    }

    #[test]
    fn the_empty_window_offers_to_open_something() {
        let dir = tempfile::tempdir().unwrap();
        let mut harness = shell(app(dir.path()));
        harness.step();
        harness.check_accessibility();
        for label in ["Open image…", "Open folder…"] {
            // In the sidebar and in the image area.
            assert_eq!(harness.get_all_by_label(label).count(), 2, "{label}");
        }
        let focused = harness
            .get_all_by_label("Open image…")
            .filter(|n| n.is_focused())
            .count();
        assert_eq!(focused, 1);
        // During a download both wait.
        harness.state_mut().state.status = Status::Downloading { done: 0, total: 0 };
        harness.step();
        assert!(
            harness
                .get_all_by_label("Open image…")
                .all(|n| n.accesskit_node().is_disabled())
        );
        // A folder: no buttons in the image area, and where the results go.
        harness.state_mut().state.status = Status::Idle;
        harness.state_mut().state.mode = Some(Mode::Batch(dir.path().to_path_buf()));
        harness.step();
        harness.get_by_label("Folder open");
        assert_eq!(harness.get_all_by_label("Open image…").count(), 1);
        let hint = harness.state().empty_text(&harness.ctx).hint;
        let to = format!("Results go to {}.", dir.path().display());
        assert!(hint.ends_with(&to), "{hint}");
        // An image that cannot be read: the reason itself.
        harness.state_mut().state.mode = Some(Mode::Single("a.png".into()));
        harness.state_mut().state.status = Status::Error("unexpected end of file".into());
        let text = harness.state().empty_text(&harness.ctx);
        assert_eq!(text.title, "This image could not be opened");
        assert_eq!(text.hint, "unexpected end of file");
        harness.state_mut().state.source_size = Some([4, 4]);
        let text = harness.state().empty_text(&harness.ctx);
        assert_eq!(text.title, "The run failed");
    }

    #[test]
    fn use_this_model_sets_it_and_closes_the_browser() {
        let dir = tempfile::tempdir().unwrap();
        let mut harness = shell(app(dir.path()));
        let app = harness.state_mut();
        let entry = app.registry.upscalers().last().unwrap().clone();
        assert_ne!(app.state.settings.model_id, entry.id);
        app.hub_dialog.open = true;
        app.hub_action(HubAction::Use(entry.id.clone()));
        assert_eq!(app.state.settings.model_id, entry.id);
        assert!(!app.hub_dialog.open);
        assert_eq!(app.toasts.texts(), [format!("Model set to {}", entry.name)]);
    }

    #[test]
    fn model_toasts_say_the_name_not_the_id() {
        let dir = tempfile::tempdir().unwrap();
        let mut harness = shell(app(dir.path()));
        let ctx = harness.ctx.clone();
        let app = harness.state_mut();
        app.handle_event(&ctx, WorkerEvent::ModelDownloaded("lama-512".into()));
        app.handle_event(&ctx, WorkerEvent::HubRemoved("lama-512".into()));
        app.handle_event(&ctx, WorkerEvent::HubRemoved("gone".into()));
        assert_eq!(
            app.toasts.texts(),
            [
                "Downloaded LaMa (512)",
                "Deleted LaMa (512)",
                "Deleted gone"
            ]
        );
    }

    #[test]
    fn a_batch_result_keeps_its_folder_button_and_a_shown_step_has_one_only() {
        let dir = tempfile::tempdir().unwrap();
        let steps = three_steps(dir.path());
        let mut harness = history_harness(dir.path(), Settings::default(), &steps, 1);
        for (path, buttons) in [
            (steps[1].output.clone(), 1),
            (dir.path().join("batch.png"), 2),
        ] {
            harness.state_mut().state.status = Status::Done(path);
            harness.step();
            let found = harness.get_all_by_label("Show in folder").count();
            assert_eq!(found, buttons);
        }
    }

    fn titles(harness: &egui_kittest::Harness<'_, App>) -> Vec<String> {
        let viewports = harness.output().viewport_output.values();
        viewports
            .flat_map(|v| &v.commands)
            .filter_map(|c| match c {
                egui::ViewportCommand::Title(t) => Some(t.clone()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn the_title_follows_the_run_and_is_sent_when_it_changes() {
        let dir = tempfile::tempdir().unwrap();
        let mut harness = shell(app(dir.path()));
        assert!(titles(&harness).is_empty());
        for (status, sent) in [
            (running(41.8, "Upscaling"), vec!["42% - ScaleUP"]),
            (running(42.1, "Upscaling"), vec![]),
            (running(43.0, "Upscaling"), vec!["43% - ScaleUP"]),
            (Status::Idle, vec!["ScaleUP"]),
            (Status::Idle, vec![]),
        ] {
            harness.state_mut().state.status = status;
            harness.step();
            assert_eq!(titles(&harness), sent);
        }
    }

    #[test]
    fn the_time_left_counts_from_the_start_of_the_phase() {
        let state = |percent, phase: &str| AppState {
            status: running(percent, phase),
            ..AppState::default()
        };
        let mut clock = RunClock::default();
        assert_eq!(clock.eta(100.0, &state(0.0, "Loading model")), None);
        // A minute of loading does not count for the upscaling.
        assert_eq!(clock.eta(160.0, &state(0.0, "Upscaling")), None);
        let eta = clock.eta(170.0, &state(50.0, "Upscaling"));
        assert_eq!(eta.as_deref(), Some("about 10 s left"));
        // First seen at 50%: only what was done since tells the speed.
        let mut late = RunClock::default();
        assert_eq!(late.eta(0.0, &state(50.0, "Upscaling")), None);
        let eta = late.eta(10.0, &state(75.0, "Upscaling"));
        assert_eq!(eta.as_deref(), Some("about 10 s left"));
        // Saving starts at 100%: nothing to measure.
        assert_eq!(late.eta(20.0, &state(100.0, "Saving")), None);
        assert_eq!(late.eta(30.0, &state(100.0, "Saving")), None);
        // An extension that is upscaled next is not the end of the run.
        for extends_first in [false, true] {
            let mut clock = RunClock {
                extends_first,
                ..RunClock::default()
            };
            clock.eta(0.0, &state(0.0, "Extending"));
            let eta = clock.eta(10.0, &state(50.0, "Extending"));
            assert_eq!(eta.is_none(), extends_first);
        }
        // A folder is timed as a whole, over the phases of its files.
        let folder = |file, percent, phase: &str| AppState {
            status: Status::Running {
                file,
                files: 4,
                percent,
                phase: phase.into(),
            },
            ..AppState::default()
        };
        let mut clock = RunClock::default();
        clock.eta(0.0, &folder(0, 0.0, "Loading image"));
        let eta = clock.eta(20.0, &folder(2, 0.0, "Upscaling"));
        assert_eq!(eta.as_deref(), Some("about 20 s left"));
    }

    /// `n` steps made from the fixture photo, written to `dir`: upscales, extensions and a grey
    /// version in turn, so the thumbnails differ in shape and tone.
    fn photo_steps(dir: &Path, n: usize) -> Vec<Step> {
        let photo = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/images/photo_like_256x192.jpg");
        let img = image::open(&photo).unwrap().into_rgba8();
        let input = dir.join("harbour at night.png");
        img.save(&input).unwrap();
        let filter = image::imageops::FilterType::Triangle;
        (0..n)
            .map(|i| {
                let (out, label, margins): (image::RgbaImage, &str, Margins) = match i % 3 {
                    0 => (
                        image::imageops::resize(&img, 512, 384, filter),
                        "Upscale 2× · Real-ESRGAN General v3 (fast)",
                        Margins::default(),
                    ),
                    1 => {
                        let ground = image::Rgba([96, 104, 120, 255]);
                        let mut wide = image::RgbaImage::from_pixel(384, 192, ground);
                        image::imageops::overlay(&mut wide, &img, 64, 0);
                        let m = Margins {
                            left: 64,
                            top: 0,
                            right: 64,
                            bottom: 0,
                        };
                        (wide, "Extend +64 px · LaMa (512)", m)
                    }
                    _ => {
                        let big = image::imageops::resize(&img, 1024, 768, filter);
                        let grey = image::DynamicImage::ImageRgba8(big).grayscale();
                        (
                            grey.into_rgba8(),
                            "Upscale 4× · Real-ESRGAN General v3 (fast)",
                            Margins::default(),
                        )
                    }
                };
                let output = dir.join(format!("harbour at night_scaleup_{i}.png"));
                out.save(&output).unwrap();
                Step {
                    input: input.clone(),
                    output,
                    settings: Settings::default(),
                    source_size: [256, 192],
                    result_size: [out.width(), out.height()],
                    margins,
                    label: label.into(),
                }
            })
            .collect()
    }

    /// Puts `steps` in the history with their thumbnails, made from the files as a run makes
    /// them, then goes to step `at` (the worker sends its previews).
    fn with_history(app: &mut App, ctx: &egui::Context, steps: &[Step], at: usize) {
        for s in steps {
            app.state.history.push(s.clone());
            let img = image::open(&s.output).unwrap().into_rgba8();
            let size = [img.width() as usize, img.height() as usize];
            let color = egui::ColorImage::from_rgba_unmultiplied(size, img.as_raw());
            app.strip
                .note_result(ctx, &app.state.history, &s.output, &color);
        }
        app.history_action(HistoryAction::Go(at));
    }

    fn mirror_settings() -> Settings {
        Settings {
            extend_enabled: true,
            extend_linked: false,
            extend_left: 64.0,
            extend_right: 64.0,
            extend_fill: "mirror".into(),
            ..Settings::default()
        }
    }

    /// Draws the whole window in its main states, dark and light, into `$SCALEUP_RENDER_DIR/*.png`
    /// for a person to look at. Run with `-- --ignored`; skipped when the variable is unset.
    #[test]
    #[ignore = "writes PNG files for a manual look; needs SCALEUP_RENDER_DIR and a GPU adapter"]
    fn window_renders() {
        if std::env::var_os("SCALEUP_RENDER_DIR").is_none() {
            eprintln!("skipped: SCALEUP_RENDER_DIR is not set");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let big = [1200.0, 800.0];
        let folder = |a: &mut App, _: &egui::Context| {
            a.state.mode = Some(Mode::Batch(PathBuf::from(r"C:\Users\alain\Pictures\Scans")));
        };
        for (theme, t) in [(egui::Theme::Dark, "dark"), (egui::Theme::Light, "light")] {
            let new = || app(dir.path());
            render(new(), big, theme, &format!("empty-{t}"), |_, _| {});
            render(new(), big, theme, &format!("folder-{t}"), folder);
            render(new(), big, theme, &format!("loaded-{t}"), |a, c| {
                with_images(a, c, false);
            });
            render(new(), big, theme, &format!("running-{t}"), |a, c| {
                with_images(a, c, false);
                a.state.status = Status::Running {
                    file: 0,
                    files: 1,
                    percent: 42.0,
                    phase: "Upscaling".into(),
                };
            });
            render(new(), big, theme, &format!("done-{t}"), |a, c| {
                with_images(a, c, true);
                a.state.status = Status::Done(PathBuf::from(r"C:\out\harbour at night_4x.png"));
                a.toasts
                    .push(Toast::success("Saved harbour at night_4x.png"));
            });
            let mut size = Settings {
                sharpen: 25,
                ..Settings::default()
            };
            size.set_size(crate::state::SizeChoice::Scale(2));
            let sized = app_with(dir.path(), size.clone());
            render(sized, big, theme, &format!("size-{t}"), |a, c| {
                with_images(a, c, false);
            });
            size.set_size(crate::state::SizeChoice::Height(1080));
            let sized = app_with(dir.path(), size);
            let window = [900.0, 600.0];
            render(sized, window, theme, &format!("size-height-{t}"), |a, c| {
                with_images(a, c, false);
            });
            let extend = Settings {
                extend_enabled: true,
                extend_left: 128.0,
                ..Settings::default()
            };
            let open = app_with(dir.path(), extend.clone());
            render(open, big, theme, &format!("extend-{t}"), |a, c| {
                with_images(a, c, false);
            });
            let small = app_with(dir.path(), extend);
            render(
                small,
                [900.0, 600.0],
                theme,
                &format!("small-{t}"),
                |a, c| {
                    with_images(a, c, false);
                    a.state.status = Status::Error(
                        "Cannot read harbour at night.jpg: unexpected end of file".into(),
                    );
                    a.log_open = true;
                    a.state.log = (0..6).map(|i| format!("tile {i}/24 done")).collect();
                },
            );
            // The edit stage with each fill, 96 px on every side.
            for (fill, name) in [
                ("ai", "ai"),
                ("mirror", "mirror"),
                ("edge", "edge"),
                ("#d8c8a8", "colour"),
                ("transparent", "transparent"),
            ] {
                let s = Settings {
                    extend_enabled: true,
                    extend_left: 96.0,
                    extend_fill: fill.into(),
                    ..Settings::default()
                };
                render(
                    app_with(dir.path(), s),
                    big,
                    theme,
                    &format!("edit-{name}-{t}"),
                    |a, c| with_images(a, c, false),
                );
            }
            let uneven = Settings {
                extend_enabled: true,
                extend_linked: false,
                extend_left: 160.0,
                extend_top: 24.0,
                extend_right: 48.0,
                extend_bottom: 96.0,
                ..Settings::default()
            };
            render(
                app_with(dir.path(), uneven.clone()),
                big,
                theme,
                &format!("edit-uneven-{t}"),
                |a, c| with_images(a, c, false),
            );
            let mirror = Settings {
                extend_fill: "mirror".into(),
                ..uneven.clone()
            };
            render(
                app_with(dir.path(), mirror.clone()),
                [900.0, 600.0],
                theme,
                &format!("edit-small-{t}"),
                |a, c| with_images(a, c, false),
            );
            render_then(
                app_with(dir.path(), mirror.clone()),
                big,
                theme,
                &format!("edit-hover-{t}"),
                |a, c| with_images(a, c, false),
                |h| {
                    let l = h.state().compare.edit_layout().unwrap();
                    h.hover_at(Handle::Right.position(l.canvas));
                },
            );
            let invalid = Settings {
                extend_left: 2000.0,
                ..mirror.clone()
            };
            render(
                app_with(dir.path(), invalid),
                big,
                theme,
                &format!("edit-invalid-{t}"),
                |a, c| with_images(a, c, false),
            );
            let aspect = Settings {
                extend_mode: crate::state::ExtendMode::Aspect,
                extend_aspect: (16, 9),
                ..mirror.clone()
            };
            render(
                app_with(dir.path(), aspect),
                big,
                theme,
                &format!("edit-aspect-{t}"),
                |a, c| with_images(a, c, false),
            );
            render(
                app_with(dir.path(), mirror),
                big,
                theme,
                &format!("result-adjust-{t}"),
                |a, c| {
                    with_images(a, c, true);
                    a.state.status = Status::Done(PathBuf::from(r"C:\out\harbour at night_4x.png"));
                },
            );
            render(new(), big, theme, &format!("about-{t}"), |a, c| {
                with_images(a, c, false);
                a.about.open = true;
            });
            render_then(
                new(),
                [900.0, 600.0],
                theme,
                &format!("about-keys-small-{t}"),
                |a, _| a.about.open = true,
                |h| h.get_by_label("Keyboard shortcuts").click(),
            );
            render(new(), big, theme, &format!("toasts-{t}"), |a, _| {
                for n in 1..=5 {
                    a.notify_error(format!(
                        "photo {n}.jpg: the image is larger than this device can take in one piece"
                    ));
                }
                a.toasts.push(Toast::success("Saved 2 images"));
            });
            render(new(), big, theme, &format!("models-{t}"), |a, c| {
                with_images(a, c, false);
                a.models_dialog.open = true;
            });
            // The Models window scrolled to its inpainting rows.
            render_then(
                new(),
                big,
                theme,
                &format!("models-inpaint-{t}"),
                |a, c| {
                    with_images(a, c, false);
                    a.models_dialog.open = true;
                },
                |h| {
                    h.get_by_label("LaMa Manga (illustrations)").scroll_to_me();
                    h.step();
                },
            );
            // The Try several list open with three fills ticked: LaMa (installed, the current
            // fill), MI-GAN (not downloaded) and Mirror. Large, then the smallest window.
            for (size, name) in [(big, "try-several"), ([900.0, 600.0], "try-several-small")] {
                let settings = Settings {
                    extend_enabled: true,
                    extend_left: 128.0,
                    ..Settings::default()
                };
                let app = app_with(dir.path(), settings);
                std::fs::write(app.registry.local_path("lama-512"), b"x").unwrap();
                render_then(
                    app,
                    size,
                    theme,
                    &format!("{name}-{t}"),
                    |a, c| {
                        with_images(a, c, false);
                        a.state.try_several.open = true;
                        let s = a.state.settings.clone();
                        for fill in [
                            FillChoice::Ai("migan-512-places2".into()),
                            FillChoice::Plain(scaleup_core::Fill::Mirror),
                        ] {
                            a.state.try_several.set(&fill, true, &s);
                        }
                    },
                    |h| h.get_by_label("Try several fills").scroll_to_me(),
                );
            }
            // The picker of the single fill, with what the model suits under it.
            let ai = Settings {
                extend_enabled: true,
                extend_left: 128.0,
                ..Settings::default()
            };
            render_then(
                app_with(dir.path(), ai),
                big,
                theme,
                &format!("inpaint-picker-{t}"),
                |a, c| with_images(a, c, false),
                |h| h.get_all_by_label("Model").nth(1).unwrap().click(),
            );
            render_then(
                new(),
                big,
                theme,
                &format!("advanced-{t}"),
                |a, c| {
                    with_images(a, c, false);
                    a.state.status = Status::Stopped { done: 3, total: 12 };
                    a.toasts.push(Toast::error(
                        "Cannot open C:\\out: the folder does not exist",
                    ));
                },
                |h| h.get_by_label("Advanced").click(),
            );
            render_then(
                new(),
                big,
                theme,
                &format!("picker-{t}"),
                |a, c| with_images(a, c, false),
                |h| h.get_by_label("Model").click(),
            );
            render(new(), big, theme, &format!("download-{t}"), |a, c| {
                with_images(a, c, false);
                a.state.status = Status::Downloading {
                    done: 21 << 20,
                    total: 64 << 20,
                };
            });
            render_then(
                new(),
                big,
                theme,
                &format!("license-{t}"),
                |a, _| a.models_dialog.open = true,
                |h| h.get_all_by_label("Show license").next().unwrap().click(),
            );
            render_then(
                new(),
                big,
                theme,
                &format!("drop-{t}"),
                |a, c| with_images(a, c, false),
                |h| {
                    h.input_mut().hovered_files.push(egui::HoveredFile {
                        path: Some(PathBuf::from("a.png")),
                        mime: String::new(),
                    });
                },
            );
            // The history strip: three steps with the middle one current; twelve, scrolled to the
            // current one; while running; at the smallest window with the log open.
            let three = photo_steps(dir.path(), 3);
            let twelve = photo_steps(dir.path(), 12);
            let running = |a: &mut App| {
                a.state.status = Status::Running {
                    file: 0,
                    files: 1,
                    percent: 42.0,
                    phase: "Upscaling".into(),
                };
            };
            // Name, window size, steps, current step, running, log open.
            type Case<'a> = (&'a str, [f32; 2], &'a [Step], usize, bool, bool);
            let cases: [Case<'_>; 4] = [
                ("history", big, &three, 1, false, false),
                ("history-many", big, &twelve, 10, false, false),
                ("history-running", big, &three, 1, true, false),
                ("history-small", [900.0, 600.0], &twelve, 3, false, true),
            ];
            for (name, size, steps, at, run, log) in cases {
                render_then(
                    new(),
                    size,
                    theme,
                    &format!("{name}-{t}"),
                    |a, c| {
                        with_history(a, c, steps, at);
                        a.log_open = log;
                        a.state.log = (0..6).map(|i| format!("tile {i}/24 done")).collect();
                    },
                    |h| {
                        settle(h);
                        if run {
                            running(h.state_mut());
                        }
                    },
                );
            }
            // Use as input on an extension, at the smallest window: the edit stage of the result.
            render_then(
                app_with(dir.path(), mirror_settings()),
                [900.0, 600.0],
                theme,
                &format!("history-edit-small-{t}"),
                |a, c| {
                    with_history(a, c, &three, 2);
                    a.log_open = true;
                },
                |h| {
                    settle(h);
                    h.get_by_label("Use as input").click();
                    wait_for(h, |a| a.compare.edit_layout().is_some());
                },
            );
            // Use as input with Extend off: no step on screen, the result alone as the image.
            render_then(
                new(),
                big,
                theme,
                &format!("history-left-{t}"),
                |a, c| with_history(a, c, &three, 1),
                |h| {
                    settle(h);
                    h.get_by_label("Use as input").click();
                    wait_for(h, |a| a.compare.sizes()[0].is_some());
                },
            );
        }
    }
}
