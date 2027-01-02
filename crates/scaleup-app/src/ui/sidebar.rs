//! The left column: input, model, output options and the Upscale / Stop button.

use std::path::{Path, PathBuf};

use eframe::egui;
use scaleup_core::registry::SOURCE_HUB;
use scaleup_core::{DeviceInfo, DeviceKind, Fill, ModelEntry, ModelKind, Registry};

use crate::state::{AppState, ExtendMode, FillChoice, Mode, Settings, SizeChoice, TrySeveral};
use crate::ui::theme;

/// What the user asked for this frame.
#[derive(Default)]
pub struct SidebarOutput {
    pub picked: Option<PathBuf>,
    pub start: bool,
    /// The Extend only button: the extension alone, whatever the scale.
    pub extend: bool,
    /// The fills the Try several button runs, in list order.
    pub try_fills: Option<Vec<FillChoice>>,
    pub stop: bool,
    pub device_changed: bool,
    pub open_models: bool,
    pub open_hub: bool,
}

/// Text for a path that must fit `max` characters: keeps both ends.
pub fn elide_middle(s: &str, max: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max || max < 3 {
        return s.to_string();
    }
    let tail = (max - 1) / 2;
    let head = max - 1 - tail;
    chars[..head]
        .iter()
        .chain(std::iter::once(&'…'))
        .chain(&chars[chars.len() - tail..])
        .collect()
}

/// The native "open image" dialog.
pub fn pick_image() -> Option<PathBuf> {
    rfd::FileDialog::new()
        .add_filter(
            "Images",
            &["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"],
        )
        .pick_file()
}

fn nc_badge(ui: &mut egui::Ui) {
    theme::badge(ui, "NC", theme::DANGER).on_hover_text("Not for commercial use");
}

/// The label of a control row: every row's control starts at the same place.
fn row_label(ui: &mut egui::Ui, text: &str) -> egui::Response {
    ui.add_sized(
        [LABEL_WIDTH, ui.spacing().interact_size.y],
        egui::Label::new(text).halign(egui::Align::Min),
    )
}

const LABEL_WIDTH: f32 = 56.0;
/// Space between two groups of controls; rows inside a group sit closer.
const SECTION_GAP: f32 = 10.0;

/// The name shown for an output format.
fn format_label(format: &str) -> &'static str {
    match format {
        "jpg" => "JPEG",
        "webp" => "WebP",
        _ => "PNG",
    }
}

/// One model of a picker: the name, the NC badge when it is not for commercial use, then the
/// scale of an upscaler, the licence and the size of a model not yet downloaded.
/// Returns the response of the name, for a hover text.
fn model_row(
    ui: &mut egui::Ui,
    selected: &mut String,
    entry: &ModelEntry,
    registry: &Registry,
) -> egui::Response {
    ui.horizontal(|ui| {
        let name = ui.selectable_value(selected, entry.id.clone(), &entry.name);
        if !entry.commercial {
            nc_badge(ui);
        }
        ui.weak(model_detail(entry, registry.is_downloaded(&entry.id)));
        name
    })
    .inner
}

/// A [`model_row`] that says on hover what the upscaler is good for, when the catalogue knows.
fn upscaler_row(ui: &mut egui::Ui, selected: &mut String, entry: &ModelEntry, registry: &Registry) {
    let name = model_row(ui, selected, entry, registry);
    if !entry.good_for.is_empty() {
        name.on_hover_text(&entry.good_for);
    }
}

/// `4× · MIT · 5 MB`: the size only while the model is not downloaded, no scale for a fill.
fn model_detail(e: &ModelEntry, downloaded: bool) -> String {
    let mut parts = Vec::new();
    if e.kind == ModelKind::Upscale {
        parts.push(format!("{}×", e.scale));
    }
    parts.push(e.license.clone());
    if !downloaded {
        parts.push(format!("{:.0} MB", megabytes(e)));
    }
    parts.join(" · ")
}

fn megabytes(e: &ModelEntry) -> f64 {
    e.size_bytes as f64 / (1024.0 * 1024.0)
}

/// The name shown for the selected model: catalogue name, or a custom file name.
fn model_title(model_id: &str, entries: &[ModelEntry]) -> String {
    match entries.iter().find(|e| e.id == model_id) {
        Some(e) => e.name.clone(),
        None => Path::new(model_id)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| model_id.to_string()),
    }
}

/// The model list in its three groups: free for any use, non-commercial (both built in or
/// imported), and installed from OpenModelDB.
fn groups(entries: &[ModelEntry]) -> [Vec<&ModelEntry>; 3] {
    let mut out = [Vec::new(), Vec::new(), Vec::new()];
    for e in entries {
        let group = if e.source == SOURCE_HUB {
            2
        } else if e.commercial {
            0
        } else {
            1
        };
        out[group].push(e);
    }
    out
}

/// A combo box as wide as the space left in the row.
fn fill_width(ui: &egui::Ui) -> f32 {
    ui.available_width() - 2.0 * ui.spacing().button_padding.x
}

fn model_picker(
    ui: &mut egui::Ui,
    st: &mut AppState,
    registry: &Registry,
    entries: &[ModelEntry],
    out: &mut SidebarOutput,
) {
    let s = &mut st.settings;
    ui.add_space(4.0);
    let title = ui
        .horizontal(|ui| {
            let title = ui.strong("Model");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if theme::link_button(ui, "Manage models…")
                    .on_hover_text("Download or delete the models of the catalogue")
                    .clicked()
                {
                    out.open_models = true;
                }
            });
            title
        })
        .inner;
    egui::ComboBox::from_id_salt("model")
        .width(fill_width(ui))
        .selected_text(model_title(&s.model_id, entries))
        .height(420.0)
        .truncate()
        .show_ui(ui, |ui| {
            ui.set_min_width(330.0);
            let [free, nc_models, hub] = groups(entries);
            ui.weak("Free for any use");
            for e in free {
                upscaler_row(ui, &mut s.model_id, e, registry);
            }
            ui.separator();
            let nc = egui::CollapsingHeader::new("Non-commercial")
                .open(Some(s.show_nc_models))
                .show(ui, |ui| {
                    ui.weak("These licenses forbid commercial use of the results.");
                    for e in nc_models {
                        upscaler_row(ui, &mut s.model_id, e, registry);
                    }
                });
            if nc.header_response.clicked() {
                s.show_nc_models = !s.show_nc_models;
            }
            if !hub.is_empty() {
                ui.separator();
                ui.weak("From OpenModelDB");
                for e in hub {
                    upscaler_row(ui, &mut s.model_id, e, registry);
                }
            }
        })
        .response
        .labelled_by(title.id);
    if let Some(e) = entries.iter().find(|e| e.id == s.model_id) {
        model_notes(ui, e, registry);
    }
    ui.horizontal_wrapped(|ui| {
        if theme::link_button(ui, "Browse OpenModelDB…").clicked() {
            out.open_hub = true;
        }
        if theme::link_button(ui, "Custom file…")
            .on_hover_text(
                "Use a model file from this computer (.onnx, .param, .pth or .safetensors)",
            )
            .clicked()
            && let Some(p) = rfd::FileDialog::new()
                .add_filter("Model", &["onnx", "param", "pth", "safetensors"])
                .pick_file()
        {
            s.model_id = p.to_string_lossy().into_owned();
        }
    });
    if let Some(e) = entries.iter().find(|e| e.id == s.model_id)
        && !e.commercial
    {
        ui.horizontal(|ui| {
            nc_badge(ui);
            ui.small(format!("{}: not for commercial use", e.license));
        });
    }
}

/// The "Size" row: a scale, the model's own, a width or a height of your own, or no upscaling at
/// all. Two lines of chips, as one does not hold them. `model` is the scale of the selected model,
/// when known.
fn size_row(ui: &mut egui::Ui, s: &mut Settings, model: Option<u32>) {
    fn chip(ui: &mut egui::Ui, s: &mut Settings, size: SizeChoice, text: &str) -> egui::Response {
        let on = s.size_choice() == size;
        let resp = ui.add(egui::Button::selectable(on, text).frame_when_inactive(true));
        if resp.clicked() {
            s.set_size(size);
        }
        resp
    }
    let label = ui
        .horizontal_top(|ui| {
            let label = row_label(ui, "Size");
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
                ui.horizontal(|ui| {
                    for v in [2, 3, 4] {
                        chip(ui, s, SizeChoice::Scale(v), &format!("{v}×"));
                    }
                    let own = chip(ui, s, SizeChoice::Model, "Model").on_hover_text(
                        "Keep the size the model produces: 4× with a 4× model, the size of the \
                         image (1×) with a clean-up model.",
                    );
                    // "Model" alone is the name of the model list.
                    ui.ctx()
                        .accesskit_node_builder(own.id, |node| node.set_label(MODEL_SCALE));
                });
                ui.horizontal(|ui| {
                    let (width, height) = (s.width, s.height);
                    chip(ui, s, SizeChoice::Width(width), "Width");
                    chip(ui, s, SizeChoice::Height(height), "Height");
                    chip(ui, s, SizeChoice::None, "None")
                        .on_hover_text("Only extend the canvas: nothing is upscaled.");
                });
            });
            label
        })
        .inner;
    let field = match s.size_choice() {
        SizeChoice::Width(_) => Some((
            &mut s.width,
            "Output width, 16 to 32768 px. The height follows the image.",
        )),
        SizeChoice::Height(_) => Some((
            &mut s.height,
            "Output height, 16 to 32768 px. The width follows the image.",
        )),
        _ => None,
    };
    if let Some((value, hover)) = field {
        ui.horizontal(|ui| {
            ui.add_space(LABEL_WIDTH + ui.spacing().item_spacing.x);
            let value = egui::DragValue::new(value).range(16..=32768).suffix(" px");
            ui.add(value).labelled_by(label.id).on_hover_text(hover);
        });
    }
    let own_size = matches!(s.size_choice(), SizeChoice::Model | SizeChoice::None);
    if model == Some(1) && !own_size {
        ui.weak(ONE_X_NOTE);
    }
}

/// The name of the "Model" chip for screen readers.
const MODEL_SCALE: &str = "Model scale";

/// Under the Size row, for a clean-up model with another size than its own.
const ONE_X_NOTE: &str = "This 1× model does not enlarge: its result is only resampled to this \
                          size. Choose Model to keep the size of the image.";

/// The "Sharpen" row. Sharpening is part of the upscaling: an extension alone is not sharpened.
fn sharpen_row(ui: &mut egui::Ui, s: &mut Settings) {
    ui.horizontal(|ui| {
        let label = row_label(ui, "Sharpen");
        let enabled = s.upscales();
        let slider = egui::Slider::new(&mut s.sharpen, 0..=100);
        ui.add_enabled(enabled, slider)
            .labelled_by(label.id)
            .on_hover_text(
                "Sharpens the finished image. 0 is off; high values can leave bright or dark \
                 edges around details.",
            )
            .on_disabled_hover_text("Only an upscaled image is sharpened.");
    });
}

/// Whether `input` is a pasted image: a `scaleup-paste-*` file lying in the temp folder.
fn is_pasted(input: &Path) -> bool {
    input.parent() == Some(std::env::temp_dir().as_path())
        && input
            .file_name()
            .is_some_and(|n| n.to_string_lossy().starts_with("scaleup-paste-"))
}

/// Where the results go: the chosen folder, else the one beside the input.
fn save_to(ui: &mut egui::Ui, st: &mut AppState) {
    // The results of an image in the temp folder (a pasted one) go elsewhere: say where.
    let beside = match &st.mode {
        Some(Mode::Single(p)) => p.parent().map(Path::to_path_buf),
        Some(Mode::Batch(p)) => Some(p.clone()),
        None => None,
    };
    let elsewhere = beside
        .map(|dir| (st.settings.output_dir_for(&dir.join("image")), dir))
        .and_then(|(results, dir)| (results != dir).then_some(results));
    let s = &mut st.settings;
    ui.horizontal(|ui| {
        row_label(ui, "Save to");
        if ui.button("Choose…").clicked()
            && let Some(d) = rfd::FileDialog::new().pick_folder()
        {
            s.output_dir = Some(d);
        }
        if s.output_dir.is_some()
            && theme::link_button(ui, "Use input folder")
                .on_hover_text("Save next to the input again")
                .clicked()
        {
            s.output_dir = None;
        }
    });
    match s.output_dir.as_ref().or(elsewhere.as_ref()) {
        Some(d) => {
            let full = d.to_string_lossy();
            ui.label(elide_middle(&full, 36))
                .on_hover_text(full.as_ref());
        }
        None => {
            ui.weak("Same folder as the input");
        }
    }
}

fn output_options(ui: &mut egui::Ui, st: &mut AppState, registry: &Registry) {
    theme::section(ui, "Output");
    let s = &mut st.settings;
    let model = s.model_scale(registry);
    size_row(ui, s, model);
    sharpen_row(ui, s);
    ui.horizontal(|ui| {
        let label = row_label(ui, "Format");
        egui::ComboBox::from_id_salt("format")
            .selected_text(format_label(&s.format))
            .show_ui(ui, |ui| {
                for f in ["png", "jpg", "webp"] {
                    ui.selectable_value(&mut s.format, f.to_string(), format_label(f));
                }
            })
            .response
            .labelled_by(label.id);
    });
    // One setting, two meanings: PNG loses nothing, so there it is how hard to compress.
    let (name, hover) = if format_label(&s.format) == "PNG" {
        (
            "Effort",
            "PNG is lossless. Higher effort gives a smaller file and takes longer.",
        )
    } else {
        (
            "Quality",
            "Higher keeps more detail and gives a larger file.",
        )
    };
    ui.horizontal(|ui| {
        let label = row_label(ui, name);
        ui.add(egui::Slider::new(&mut s.quality, 1..=100))
            .labelled_by(label.id)
            .on_hover_text(hover);
    });
    save_to(ui, st);
}

fn gpu_label(gpu: &str, devices: &[DeviceInfo]) -> String {
    match gpu {
        "auto" => "Auto".into(),
        "cpu" => "CPU".into(),
        other => devices
            .iter()
            .find(|d| d.kind.is_gpu() && gpu_value(d) == other)
            .map_or_else(|| format!("GPU {other}"), |d| d.name.clone()),
    }
}

/// The settings value that selects device `d`.
fn gpu_value(d: &DeviceInfo) -> String {
    if d.kind == DeviceKind::Vulkan {
        format!("vk:{}", d.index)
    } else {
        d.index.to_string()
    }
}

fn advanced(ui: &mut egui::Ui, st: &mut AppState, out: &mut SidebarOutput) {
    let devices = st.devices.clone();
    let s = &mut st.settings;
    egui::CollapsingHeader::new(egui::RichText::new("Advanced").strong()).show(ui, |ui| {
        ui.horizontal(|ui| {
            let label = row_label(ui, "Tile size");
            egui::ComboBox::from_id_salt("tile")
                .selected_text(if s.tile == 0 {
                    "Auto".to_string()
                } else {
                    format!("{} px", s.tile)
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut s.tile, 0, "Auto");
                    for t in [128, 256, 512, 1024] {
                        ui.selectable_value(&mut s.tile, t, format!("{t} px"));
                    }
                })
                .response
                .labelled_by(label.id)
                .on_hover_text("Smaller tiles need less GPU memory and run slower.");
        });
        ui.horizontal(|ui| {
            let label = row_label(ui, "Device");
            let before = s.gpu.clone();
            egui::ComboBox::from_id_salt("gpu")
                .width(fill_width(ui))
                .selected_text(gpu_label(&s.gpu, &devices))
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut s.gpu, "auto".to_string(), "Auto");
                    ui.selectable_value(&mut s.gpu, "cpu".to_string(), "CPU");
                    for d in devices.iter().filter(|d| d.kind.is_gpu()) {
                        ui.selectable_value(&mut s.gpu, gpu_value(d), &d.name);
                    }
                })
                .response
                .labelled_by(label.id)
                .on_hover_text("Where the model runs. Auto picks the fastest device found.");
            out.device_changed = s.gpu != before;
        });
        ui.checkbox(&mut s.tta, "Test-time augmentation (8× slower)")
            .on_hover_text("Runs the model on eight flipped and rotated copies and averages them.");
        ui.checkbox(&mut s.double, "Double upscale")
            .on_hover_text("Runs the model twice: a 4× model gives 16×.");
        ui.checkbox(&mut s.overwrite, "Overwrite existing files")
            .on_hover_text(
                "Off: a single image gets a number added to its name, and a folder run skips \
                 files already done.",
            );
    });
}

/// What the Start button does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartKind {
    Upscale,
    Extend,
    ExtendUpscale,
    DownloadUpscale,
    DownloadExtend,
    DownloadExtendUpscale,
}

impl StartKind {
    pub fn text(self) -> &'static str {
        match self {
            Self::Upscale => "Upscale",
            Self::Extend => "Extend",
            Self::ExtendUpscale => "Extend and upscale",
            Self::DownloadUpscale => "Download and upscale",
            Self::DownloadExtend => "Download and extend",
            Self::DownloadExtendUpscale => "Download, extend and upscale",
        }
    }
}

/// The Start button's action: extending, upscaling or both, and whether the run downloads a model
/// first.
pub fn start_label(s: &Settings, registry: &Registry) -> StartKind {
    let missing = |id: &str| registry.get(id).is_some() && !registry.is_downloaded(id);
    let ai = s.extend_enabled && Fill::parse(&s.extend_fill) == Ok(Fill::Ai);
    let download = (s.upscales() && missing(&s.model_id)) || (ai && missing(&s.extend_model));
    match (s.upscales(), s.extend_enabled, download) {
        (false, _, false) => StartKind::Extend,
        (false, _, true) => StartKind::DownloadExtend,
        (true, false, false) => StartKind::Upscale,
        (true, false, true) => StartKind::DownloadUpscale,
        (true, true, false) => StartKind::ExtendUpscale,
        (true, true, true) => StartKind::DownloadExtendUpscale,
    }
}

/// The Extend only button's text. It never reads as the Start button does, which says `Extend`
/// with the size "None".
pub fn extend_label(s: &Settings, registry: &Registry) -> &'static str {
    match start_label(&s.extend_only(), registry) {
        StartKind::DownloadExtend => "Download and extend only",
        _ => "Extend only",
    }
}

/// One row of the Try several list.
#[derive(Clone, Debug, PartialEq)]
pub struct FillOffer {
    pub choice: FillChoice,
    pub name: String,
    /// The catalogue entry of an AI fill: its licence, what it suits and its size.
    pub entry: Option<ModelEntry>,
}

/// The fills Try several offers: every inpainting model of the catalogue, then Mirror and Edge
/// pixels. The list has no colour or transparent fill: they have one look only.
pub fn offered_fills(registry: &Registry) -> Vec<FillOffer> {
    let models = registry.inpainters().map(|e| FillOffer {
        choice: FillChoice::Ai(e.id.clone()),
        name: e.name.clone(),
        entry: Some(e.clone()),
    });
    let plain = [Fill::Mirror, Fill::Edge].map(|fill| {
        let choice = FillChoice::Plain(fill);
        FillOffer {
            name: choice.title(registry),
            choice,
            entry: None,
        }
    });
    models.chain(plain).collect()
}

/// The Try several button's text: `Try 3 fills` (`Try fills` with none ticked), and it says when
/// a ticked model, or the upscaling model, is downloaded first, as the Start button does.
pub fn try_label(s: &Settings, fills: &[FillChoice], registry: &Registry) -> String {
    let missing = |id: &str| registry.get(id).is_some() && !registry.is_downloaded(id);
    let download = fills
        .iter()
        .any(|f| matches!(f, FillChoice::Ai(id) if missing(id)))
        || (s.upscales() && missing(&s.model_id));
    let n = fills.len();
    let fills = match n {
        // "Try several fills" is the list's header: the button needs a name of its own.
        0 => "fills".into(),
        1 => "1 fill".into(),
        n => format!("{n} fills"),
    };
    if download {
        format!("Download and try {fills}")
    } else {
        format!("Try {fills}")
    }
}

/// Why Try several cannot run, `None` when it can. `ticked` is how many fills are ticked.
pub fn try_blocker(
    s: &Settings,
    mode: Option<&Mode>,
    source: Option<[u32; 2]>,
    running: bool,
    ticked: usize,
) -> Option<String> {
    if running {
        return Some("A run is in progress".into());
    }
    if !matches!(mode, Some(Mode::Single(_))) {
        return Some("Try several needs a single image".into());
    }
    if !s.extend_enabled {
        return Some("Turn on Extend canvas to try fills".into());
    }
    if let Some(why) = s.start_blocker(source) {
        return Some(why);
    }
    (ticked < 2).then(|| "Tick at least two fills".into())
}

/// The fill choices of the Extend section: label, and the settings value it selects.
const FILLS: [(&str, &str); 5] = [
    ("AI (inpainting)", "ai"),
    ("Mirror", "mirror"),
    ("Edge pixels", "edge"),
    ("Colour", "#ffffff"),
    ("Transparent", "transparent"),
];

/// The entry of [`FILLS`] that `fill` is: by what it means, and any colour is "Colour".
fn fill_index(fill: &str) -> Option<usize> {
    let fill = Fill::parse(fill).ok()?;
    FILLS
        .iter()
        .position(|(_, value)| match Fill::parse(value) {
            Ok(Fill::Color(_)) => matches!(fill, Fill::Color(_)),
            value => value.as_ref() == Ok(&fill),
        })
}

fn fill_label(fill: &str) -> &'static str {
    fill_index(fill).map_or("?", |i| FILLS[i].0)
}

fn side_value(ui: &mut egui::Ui, name: &str, v: &mut f32, mode: ExtendMode) {
    let label = ui.label(name);
    let drag = match mode {
        ExtendMode::Percent => egui::DragValue::new(v)
            .range(0.0..=400.0)
            .speed(0.5)
            .max_decimals(1)
            .suffix(" %"),
        _ => egui::DragValue::new(v)
            .range(0.0..=16384.0)
            .speed(1.0)
            .fixed_decimals(0)
            .suffix(" px"),
    };
    ui.add(drag).labelled_by(label.id);
}

const ASPECTS: [(u32, u32); 5] = [(1, 1), (4, 3), (3, 2), (16, 9), (9, 16)];

/// One number of the custom aspect ratio, with a name of its own for screen readers.
fn ratio_value(ui: &mut egui::Ui, name: &str, v: &mut u32) {
    let resp = ui.add(egui::DragValue::new(v).range(1..=100));
    let (enabled, value) = (resp.enabled(), f64::from(*v));
    resp.widget_info(|| {
        let mut info = egui::WidgetInfo::drag_value(enabled, value);
        info.label = Some(name.into());
        info
    });
}

fn extend_section(
    ui: &mut egui::Ui,
    st: &mut AppState,
    registry: &Registry,
    out: &mut SidebarOutput,
) {
    let source = st.source_size;
    let running = st.status.is_running();
    let mode = st.mode.clone();
    let try_several_state = &mut st.try_several;
    let s = &mut st.settings;
    ui.checkbox(
        &mut s.extend_enabled,
        egui::RichText::new("Extend canvas").strong(),
    );
    if !s.extend_enabled {
        ui.weak("Adds canvas around the image before upscaling.");
        return;
    }
    ui.horizontal(|ui| {
        ui.radio_value(&mut s.extend_mode, ExtendMode::Pixels, "Pixels");
        ui.radio_value(&mut s.extend_mode, ExtendMode::Percent, "Percent");
        ui.radio_value(&mut s.extend_mode, ExtendMode::Aspect, "Aspect");
    });
    if s.extend_mode == ExtendMode::Aspect {
        ui.horizontal_wrapped(|ui| {
            for (w, h) in ASPECTS {
                ui.selectable_value(&mut s.extend_aspect, (w, h), format!("{w}:{h}"));
            }
        });
        ui.horizontal(|ui| {
            row_label(ui, "Custom");
            ratio_value(ui, "Ratio width", &mut s.extend_aspect.0);
            ui.label(":");
            ratio_value(ui, "Ratio height", &mut s.extend_aspect.1);
        });
    } else {
        ui.checkbox(&mut s.extend_linked, "Same on every side");
        let mode = s.extend_mode;
        if s.extend_linked {
            ui.horizontal(|ui| {
                side_value(ui, "Each side", &mut s.extend_left, mode);
            });
        } else {
            egui::Grid::new("extend_sides").show(ui, |ui| {
                side_value(ui, "Left", &mut s.extend_left, mode);
                side_value(ui, "Top", &mut s.extend_top, mode);
                ui.end_row();
                side_value(ui, "Right", &mut s.extend_right, mode);
                side_value(ui, "Bottom", &mut s.extend_bottom, mode);
                ui.end_row();
            });
        }
    }
    ui.horizontal(|ui| {
        let label = row_label(ui, "Fill");
        egui::ComboBox::from_id_salt("extend_fill")
            .selected_text(fill_label(&s.extend_fill))
            .show_ui(ui, |ui| {
                let current = fill_index(&s.extend_fill);
                for (i, (label, value)) in FILLS.into_iter().enumerate() {
                    let on = current == Some(i);
                    if ui.selectable_label(on, label).clicked() && !on {
                        s.extend_fill = value.into();
                    }
                }
            })
            .response
            .labelled_by(label.id);
        if let Ok(Fill::Color(mut rgb)) = Fill::parse(&s.extend_fill)
            && ui.color_edit_button_srgb(&mut rgb).changed()
        {
            let [r, g, b] = rgb;
            s.extend_fill = format!("#{r:02x}{g:02x}{b:02x}");
        }
    });
    if Fill::parse(&s.extend_fill) == Ok(Fill::Ai) {
        inpainter_picker(ui, &mut s.extend_model, registry);
    }
    let blocker = if running {
        Some("A run is in progress".to_string())
    } else if mode.is_none() {
        Some(NOTHING_OPEN.to_string())
    } else {
        s.extend_blocker(source)
    };
    let size = egui::vec2(ui.available_width(), 28.0);
    let button = egui::Button::new(extend_label(s, registry));
    let resp = ui.add_enabled(blocker.is_none(), |ui: &mut egui::Ui| {
        ui.add_sized(size, button)
    });
    if resp
        .on_hover_text("Extends the canvas without upscaling.")
        .on_disabled_hover_text(blocker.unwrap_or_default())
        .clicked()
    {
        out.extend = true;
    }
    try_several(
        ui,
        s,
        try_several_state,
        registry,
        TryContext {
            mode: mode.as_ref(),
            source,
            running,
        },
        out,
    );
    // The sizes are on the status line above the Start button; what is wrong also shows here.
    if let Some(Err(e)) = s.extend_summary(source, None) {
        ui.colored_label(ui.visuals().error_fg_color, e);
    }
}

fn inpainter_picker(ui: &mut egui::Ui, selected: &mut String, registry: &Registry) {
    let entry = registry.get(selected);
    ui.horizontal(|ui| {
        let label = row_label(ui, "Model");
        egui::ComboBox::from_id_salt("extend_model")
            .width(fill_width(ui))
            .selected_text(entry.map_or(selected.as_str(), |e| e.name.as_str()))
            .truncate()
            .show_ui(ui, |ui| {
                for e in registry.inpainters() {
                    model_row(ui, selected, e, registry).on_hover_text(&e.notes);
                }
            })
            .response
            .labelled_by(label.id);
    });
    if let Some(e) = entry {
        model_notes(ui, e, registry);
    }
}

/// Under a model picker: what the selected model is good for, and the download it still needs.
fn model_notes(ui: &mut egui::Ui, e: &ModelEntry, registry: &Registry) {
    if !e.good_for.is_empty() {
        ui.weak(&e.good_for);
    }
    if !registry.is_downloaded(&e.id) {
        ui.weak(download_note(e));
    }
}

/// `Downloads 196 MB on first use.`
fn download_note(e: &ModelEntry) -> String {
    format!("Downloads {:.0} MB on first use.", megabytes(e))
}

/// What the Try several button needs to know besides the settings.
struct TryContext<'a> {
    mode: Option<&'a Mode>,
    source: Option<[u32; 2]>,
    running: bool,
}

/// The Try several list, a collapsing area under the Fill rows (a popup would cover the controls
/// it belongs to and close on every stray click): one row with a checkbox per fill, and the button
/// that runs the ticked ones on the same extension.
fn try_several(
    ui: &mut egui::Ui,
    s: &Settings,
    state: &mut TrySeveral,
    registry: &Registry,
    cx: TryContext<'_>,
    out: &mut SidebarOutput,
) {
    let offers = offered_fills(registry);
    let open = state.open;
    let list = egui::CollapsingHeader::new("Try several fills")
        .open(Some(open))
        .show(ui, |ui| {
            ui.weak("Runs each ticked fill on this extension.");
            for offer in &offers {
                let mut on = state.is_ticked(&offer.choice, s);
                if fill_row(ui, offer, &mut on, registry) {
                    state.set(&offer.choice, on, s);
                }
            }
            let fills: Vec<FillChoice> = offers
                .iter()
                .filter(|o| state.is_ticked(&o.choice, s))
                .map(|o| o.choice.clone())
                .collect();
            let blocker = try_blocker(s, cx.mode, cx.source, cx.running, fills.len());
            let size = egui::vec2(ui.available_width(), 28.0);
            let button = egui::Button::new(try_label(s, &fills, registry));
            let resp = ui.add_enabled(blocker.is_none(), |ui: &mut egui::Ui| {
                ui.add_sized(size, button)
            });
            if resp
                .on_disabled_hover_text(blocker.unwrap_or_default())
                .clicked()
            {
                out.try_fills = Some(fills);
            }
        });
    if list.header_response.clicked() {
        state.open = !open;
        // The list is long and the Extend section low in the sidebar: bring it up to the top.
        if state.open {
            list.header_response.scroll_to_me(Some(egui::Align::TOP));
        }
    }
}

/// One fill of the list: a checkbox with its name and licence, and under it, weak, what a model
/// suits and the download it needs. True when the checkbox was clicked.
fn fill_row(ui: &mut egui::Ui, offer: &FillOffer, on: &mut bool, registry: &Registry) -> bool {
    let changed = ui
        .horizontal(|ui| {
            let changed = ui.checkbox(on, &offer.name).changed();
            if let Some(e) = &offer.entry {
                if !e.commercial {
                    nc_badge(ui);
                }
                ui.weak(&e.license);
            }
            changed
        })
        .inner;
    if let Some(e) = &offer.entry {
        let mut detail = e.good_for.clone();
        if !registry.is_downloaded(&e.id) {
            let note = download_note(e);
            detail = if detail.is_empty() {
                note
            } else {
                format!("{detail} {note}")
            };
        }
        if !detail.is_empty() {
            // Level with the name, not with the box.
            let indent = ui.spacing().icon_width + ui.spacing().icon_spacing;
            ui.horizontal_top(|ui| {
                ui.add_space(indent);
                ui.add(egui::Label::new(egui::RichText::new(detail).weak()).wrap());
            });
        }
    }
    changed
}

/// Shown, and said on the disabled buttons, while there is nothing to work on.
const NOTHING_OPEN: &str = "Open an image or a folder first";

/// The line above the Start button.
enum Note {
    /// Why Start cannot be pressed, the run in progress, or what it will make.
    Plain(String),
    /// What the run will make, and the sentence that explains it, for the hover.
    Explained(String, String),
    Error(String),
}

/// What the line above the Start button says: the run's progress, else why Start cannot be
/// pressed, else the size and format of the result, and whether it is resampled to that size.
/// `model` is the scale of the selected model, when known.
fn note(st: &AppState, invalid: Option<&str>, model: Option<u32>) -> Note {
    if st.status.is_running() {
        return Note::Plain(st.status_line());
    }
    let s = &st.settings;
    let summary = s.output_summary(st.source_size, model);
    // A summary that cannot be made is worth more than "open an image".
    if let Some(Err(e)) = &summary {
        return Note::Error(invalid.map_or_else(|| e.clone(), str::to_owned));
    }
    if let Some(why) = invalid {
        return Note::Plain(why.to_owned());
    }
    if st.mode.is_none() {
        return Note::Plain(NOTHING_OPEN.into());
    }
    let format = format_label(&s.format);
    // A single image whose size is not known yet must not read as a folder ("Each image").
    let unsized_image =
        matches!(st.mode, Some(Mode::Single(_))) && st.source_size.is_none() && !s.extend_enabled;
    match summary {
        // The note comes last: it is the part the hover repeats when the line is cut.
        Some(Ok(size)) if !unsized_image => match s.resample_note(st.source_size, model) {
            Some((note, why)) => Note::Explained(format!("{size} · {format} · {note}"), why),
            None => Note::Plain(format!("{size} · {format}")),
        },
        _ => Note::Plain(format.into()),
    }
}

fn shortcut(ctx: &egui::Context, modifiers: egui::Modifiers, key: egui::Key) -> String {
    ctx.format_shortcut(&egui::KeyboardShortcut::new(modifiers, key))
}

/// The Start button, or Stop while a run is in progress, under the line that says what it does.
fn actions(ui: &mut egui::Ui, st: &AppState, registry: &Registry, out: &mut SidebarOutput) {
    let invalid = st.settings.start_blocker(st.source_size);
    ui.add_space(8.0);
    // One line, always there, so the button never moves.
    let model = st.settings.model_scale(registry);
    let line = |text: egui::RichText| egui::Label::new(text).truncate();
    match note(st, invalid.as_deref(), model) {
        Note::Plain(text) => ui.add(line(egui::RichText::new(text).weak())),
        Note::Explained(text, why) => ui
            .add(line(egui::RichText::new(&text).weak()).show_tooltip_when_elided(false))
            .on_hover_text(format!("{text}\n{why}")),
        Note::Error(text) => ui.add(line(
            egui::RichText::new(text).color(ui.visuals().error_fg_color),
        )),
    };
    let size = egui::vec2(ui.available_width(), 40.0);
    if st.status.is_running() {
        let text = match st.overall_progress() {
            _ if st.stopping => "Stopping…".to_string(),
            Some(f) => format!("Stop · {:.0}%", f * 100.0),
            None => "Stop".to_string(),
        };
        let button = egui::Button::new(egui::RichText::new(text).size(16.0).strong());
        if ui
            .add_enabled(!st.stopping, |ui: &mut egui::Ui| ui.add_sized(size, button))
            .on_hover_text("Stop the run (Esc)")
            .clicked()
        {
            out.stop = true;
        }
    } else {
        let label = start_label(&st.settings, registry).text();
        let enabled = st.mode.is_some() && invalid.is_none();
        // The accent marks an action that can be taken; a disabled one stays neutral.
        let button = if enabled {
            theme::primary_button(label)
        } else {
            egui::Button::new(egui::RichText::new(label).size(16.0).strong())
        };
        let resp = ui.add_enabled(enabled, |ui: &mut egui::Ui| ui.add_sized(size, button));
        let key = shortcut(ui.ctx(), egui::Modifiers::COMMAND, egui::Key::Enter);
        let why = invalid.unwrap_or_else(|| NOTHING_OPEN.into());
        if resp
            .on_hover_text(format!("{label} ({key})"))
            .on_disabled_hover_text(why)
            .clicked()
        {
            out.start = true;
        }
    }
    ui.add_space(8.0);
}

/// The two Open buttons and what is open.
fn image_section(ui: &mut egui::Ui, st: &AppState, out: &mut SidebarOutput) {
    theme::section(ui, "Image");
    let command = egui::Modifiers::COMMAND;
    let open = shortcut(ui.ctx(), command, egui::Key::O);
    let folder = shortcut(ui.ctx(), command | egui::Modifiers::SHIFT, egui::Key::O);
    ui.columns(2, |cols| {
        let size = egui::vec2(cols[0].available_width(), 28.0);
        if cols[0]
            .add_sized(size, egui::Button::new("Open image…"))
            .on_hover_text(format!("Open an image ({open})"))
            .clicked()
            && let Some(p) = pick_image()
        {
            out.picked = Some(p);
        }
        if cols[1]
            .add_sized(size, egui::Button::new("Open folder…"))
            .on_hover_text(format!("Open a folder of images ({folder})"))
            .clicked()
            && let Some(p) = rfd::FileDialog::new().pick_folder()
        {
            out.picked = Some(p);
        }
    });
    match &st.mode {
        Some(Mode::Single(p)) | Some(Mode::Batch(p)) => {
            let full = p.to_string_lossy();
            let shown = if is_pasted(p) {
                "Pasted image".to_string()
            } else {
                elide_middle(&full, 40)
            };
            ui.label(shown).on_hover_text(full.as_ref());
        }
        None => {
            ui.weak("No image open");
        }
    }
}

pub fn show(ui: &mut egui::Ui, st: &mut AppState, registry: &Registry) -> SidebarOutput {
    let mut out = SidebarOutput::default();
    let running = st.status.is_running();
    let entries: Vec<ModelEntry> = registry.upscalers().cloned().collect();

    egui::Panel::bottom("sidebar_actions")
        .show_separator_line(false)
        .show(ui, |ui| actions(ui, st, registry, &mut out));

    egui::CentralPanel::default().show(ui, |ui| {
        egui::ScrollArea::vertical().show(ui, |ui| {
            if running {
                ui.weak("Settings are locked while a run is in progress.");
            }
            ui.add_enabled_ui(!running, |ui| {
                image_section(ui, st, &mut out);
                ui.add_space(SECTION_GAP);
                model_picker(ui, st, registry, &entries, &mut out);
                ui.add_space(SECTION_GAP);
                output_options(ui, st, registry);
                ui.add_space(SECTION_GAP);
                ui.separator();
                extend_section(ui, st, registry, &mut out);
                ui.separator();
                advanced(ui, st, &mut out);
            });
        });
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_value_uses_the_vk_prefix_for_vulkan_devices() {
        let d = |kind, index| DeviceInfo {
            kind,
            index,
            name: "x".into(),
        };
        assert_eq!(gpu_value(&d(DeviceKind::Vulkan, 1)), "vk:1");
        assert_eq!(gpu_value(&d(DeviceKind::DirectMl, 0)), "0");
    }

    #[test]
    fn hub_models_get_their_own_group() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("hub").join("h").join("m.onnx");
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(&file, b"x").unwrap();
        let hub_model = |id: &str, license: &str| scaleup_core::hub::InstalledModel {
            id: id.into(),
            name: id.into(),
            arch: "span".into(),
            scale: 4,
            license: Some(license.into()),
            format: "onnx".into(),
            file: file.clone(),
            sha256: None,
            verified: true,
            source_url: String::new(),
            installed_at: String::new(),
        };
        scaleup_core::hub::Installed {
            models: vec![
                hub_model("h-free", "MIT"),
                hub_model("h-nc", "CC-BY-NC-4.0"),
            ],
        }
        .save(dir.path())
        .unwrap();
        let reg = scaleup_core::Registry::with_dir(dir.path().to_path_buf());
        // The picker lists the upscalers, as the app passes them.
        let upscalers: Vec<ModelEntry> = reg.upscalers().cloned().collect();
        let [free, nc, hub] = groups(&upscalers);
        let ids = |g: &[&ModelEntry]| g.iter().map(|e| e.id.clone()).collect::<Vec<_>>();
        assert_eq!(ids(&hub), ["h-free", "h-nc"]);
        assert!(free.iter().chain(&nc).all(|e| e.source != SOURCE_HUB));
        assert!(free.iter().all(|e| e.commercial) && nc.iter().all(|e| !e.commercial));
        assert_eq!(free.len() + nc.len(), upscalers.len() - 2);
        assert!(reg.inpainters().count() > 0);
        assert!(
            free.iter()
                .chain(&nc)
                .all(|e| e.kind == scaleup_core::ModelKind::Upscale)
        );
    }

    #[test]
    fn start_says_when_a_model_will_be_downloaded_first() {
        let dir = tempfile::tempdir().unwrap();
        let reg = Registry::with_dir(dir.path().to_path_buf());
        let mut s = Settings::default();
        assert_eq!(start_label(&s, &reg), StartKind::DownloadUpscale);
        s.model_id = dir.path().join("mine.onnx").to_string_lossy().into_owned();
        assert_eq!(start_label(&s, &reg), StartKind::Upscale);
        s.extend_enabled = true;
        assert_eq!(s.extend_fill, "ai");
        assert_eq!(start_label(&s, &reg), StartKind::DownloadExtendUpscale);
        s.extend_fill = "mirror".into();
        assert_eq!(start_label(&s, &reg), StartKind::ExtendUpscale);
        s.extend_fill = "ai".into();
        std::fs::write(reg.local_path("lama-512"), b"x").unwrap();
        assert_eq!(s.scale, Some(4));
        assert_eq!(start_label(&s, &reg), StartKind::ExtendUpscale);
        s.extend_model = "migan-512-places2".into();
        assert_eq!(start_label(&s, &reg), StartKind::DownloadExtendUpscale);
    }

    #[test]
    fn extend_only_has_its_own_name_and_ignores_the_upscaling_model() {
        let dir = tempfile::tempdir().unwrap();
        let reg = Registry::with_dir(dir.path().to_path_buf());
        // Scale 4 with its model missing: Start downloads it, Extend only does not need it.
        let mut s = Settings {
            extend_enabled: true,
            ..Settings::default()
        };
        assert_eq!(start_label(&s, &reg), StartKind::DownloadExtendUpscale);
        assert_eq!(extend_label(&s, &reg), "Download and extend only");
        std::fs::write(reg.local_path("lama-512"), b"x").unwrap();
        assert_eq!(extend_label(&s, &reg), "Extend only");
        // With the size "None" Start says "Extend": the two buttons still differ.
        s.scale = None;
        assert_ne!(start_label(&s, &reg).text(), extend_label(&s, &reg));
    }

    #[test]
    fn start_says_extend_when_nothing_is_upscaled() {
        let dir = tempfile::tempdir().unwrap();
        let reg = Registry::with_dir(dir.path().to_path_buf());
        // The upscaling model is missing too, but an extend-only run never loads it.
        let mut s = Settings {
            scale: None,
            extend_enabled: true,
            ..Settings::default()
        };
        assert_eq!(start_label(&s, &reg), StartKind::DownloadExtend);
        std::fs::write(reg.local_path("lama-512"), b"x").unwrap();
        assert_eq!(start_label(&s, &reg), StartKind::Extend);
        s.extend_fill = "mirror".into();
        s.extend_model = "migan-512-places2".into();
        assert_eq!(start_label(&s, &reg), StartKind::Extend);
        // A custom width upscales: the model is needed again.
        s.use_width = true;
        assert_eq!(start_label(&s, &reg), StartKind::DownloadExtendUpscale);
    }

    #[test]
    fn try_several_offers_every_inpainting_model_then_the_plain_fills() {
        let dir = tempfile::tempdir().unwrap();
        let reg = Registry::with_dir(dir.path().to_path_buf());
        let offers = offered_fills(&reg);
        let models: Vec<&str> = reg.inpainters().map(|e| e.id.as_str()).collect();
        assert_eq!(models, ["lama-512", "migan-512-places2", "lama-manga"]);
        let choices: Vec<FillChoice> = offers.iter().map(|o| o.choice.clone()).collect();
        let mut expected: Vec<FillChoice> = models
            .iter()
            .map(|id| FillChoice::Ai((*id).into()))
            .collect();
        expected.extend([
            FillChoice::Plain(Fill::Mirror),
            FillChoice::Plain(Fill::Edge),
        ]);
        assert_eq!(choices, expected);
        let names: Vec<&str> = offers.iter().map(|o| o.name.as_str()).collect();
        assert_eq!(names[0], "LaMa (512)");
        assert_eq!(&names[3..], ["Mirror", "Edge pixels"]);
        assert!(offers[..3].iter().all(|o| o.entry.is_some()));
        assert!(offers[3..].iter().all(|o| o.entry.is_none()));
    }

    #[test]
    fn the_try_button_counts_the_fills_and_says_when_it_downloads() {
        let dir = tempfile::tempdir().unwrap();
        let reg = Registry::with_dir(dir.path().to_path_buf());
        let mirror = FillChoice::Plain(Fill::Mirror);
        let edge = FillChoice::Plain(Fill::Edge);
        let lama = FillChoice::Ai("lama-512".into());
        let migan = FillChoice::Ai("migan-512-places2".into());
        // Extend only: the upscaling model is not needed.
        let s = Settings {
            scale: None,
            extend_enabled: true,
            ..Settings::default()
        };
        // Not "Try several fills": that is the name of the list's header.
        assert_eq!(try_label(&s, &[], &reg), "Try fills");
        assert_eq!(
            try_label(&s, std::slice::from_ref(&mirror), &reg),
            "Try 1 fill"
        );
        assert_eq!(
            try_label(&s, &[mirror.clone(), edge.clone()], &reg),
            "Try 2 fills"
        );
        assert_eq!(
            try_label(&s, &[mirror.clone(), lama.clone(), edge.clone()], &reg),
            "Download and try 3 fills"
        );
        std::fs::write(reg.local_path("lama-512"), b"x").unwrap();
        assert_eq!(
            try_label(&s, &[mirror.clone(), lama.clone(), edge.clone()], &reg),
            "Try 3 fills"
        );
        assert_eq!(
            try_label(&s, &[lama.clone(), migan], &reg),
            "Download and try 2 fills"
        );
        // With an upscale the model of the upscale is downloaded first too.
        let up = Settings {
            scale: Some(2),
            ..s
        };
        assert_eq!(
            try_label(&up, &[mirror, edge], &reg),
            "Download and try 2 fills"
        );
    }

    #[test]
    fn the_try_button_says_why_it_is_disabled() {
        let single = Mode::Single(PathBuf::from("a.png"));
        let s = Settings {
            extend_enabled: true,
            ..Settings::default()
        };
        let why = |s: &Settings, mode: Option<&Mode>, running, n| {
            try_blocker(s, mode, Some([100, 100]), running, n)
        };
        assert_eq!(why(&s, Some(&single), false, 2), None);
        assert_eq!(why(&s, Some(&single), false, 5), None);
        assert_eq!(
            why(&s, Some(&single), false, 1).as_deref(),
            Some("Tick at least two fills")
        );
        assert_eq!(
            why(&s, Some(&single), false, 0).as_deref(),
            Some("Tick at least two fills")
        );
        let folder = Mode::Batch(PathBuf::from("dir"));
        for mode in [Some(&folder), None] {
            assert_eq!(
                why(&s, mode, false, 3).as_deref(),
                Some("Try several needs a single image")
            );
        }
        assert_eq!(
            why(&s, Some(&single), true, 3).as_deref(),
            Some("A run is in progress")
        );
        let off = Settings {
            extend_enabled: false,
            ..s.clone()
        };
        assert_eq!(
            why(&off, Some(&single), false, 3).as_deref(),
            Some("Turn on Extend canvas to try fills")
        );
        // An extension that cannot be made gives the reason Start gives.
        let wide = Settings {
            extend_left: 5000.0,
            extend_linked: false,
            ..s
        };
        let reason = wide.start_blocker(Some([100, 100])).unwrap();
        assert_eq!(why(&wide, Some(&single), false, 3), Some(reason));
    }

    #[test]
    fn fill_labels_name_every_choice() {
        for (label, value) in FILLS {
            assert_eq!(fill_label(value), label);
        }
        assert_eq!(fill_label("#102030"), "Colour");
        assert_eq!(fill_label("AI"), "AI (inpainting)");
        assert_eq!(fill_label(" Mirror "), "Mirror");
        assert_eq!(fill_index("nonsense"), None);
    }

    /// Draws the sidebar with the Extend section open and the compare view of an extended result
    /// headless (egui_kittest + wgpu) into `$SCALEUP_RENDER_DIR/*.png` for a person to look at.
    /// The result is real: the fixture photo extended by 128 px on each side with the mirror fill
    /// and upscaled 4× through the nearest-neighbour fixture model on the CPU. Run with
    /// `-- --ignored`; skipped when the variable is unset.
    #[test]
    #[ignore = "writes PNG files for a manual look; needs SCALEUP_RENDER_DIR and a GPU adapter"]
    fn extend_renders() {
        use crate::ui::compare::CompareView;
        use crate::worker::Which;
        use scaleup_core::{
            CancelToken, DevicePreference, ExtendOptions, FileJob, MarginSpec, Margins,
            OutputFormat, Upscaler,
        };

        let Some(out) = std::env::var_os("SCALEUP_RENDER_DIR").map(PathBuf::from) else {
            eprintln!("skipped: SCALEUP_RENDER_DIR is not set");
            return;
        };
        std::fs::create_dir_all(&out).unwrap();
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        let photo = root.join("images/photo_like_256x192.jpg");
        let dir = tempfile::tempdir().unwrap();
        let reg = Registry::with_dir(dir.path().to_path_buf());

        let settings = Settings {
            extend_enabled: true,
            extend_left: 128.0,
            ..Settings::default()
        };
        let mut st = AppState {
            settings,
            mode: Some(Mode::Single(photo.clone())),
            source_size: Some([256, 192]),
            ..AppState::default()
        };
        let mut harness = egui_kittest::Harness::builder()
            .with_size([320.0, 760.0])
            .wgpu()
            .build_ui_state(
                |ui, (st, reg): &mut (AppState, Registry)| {
                    show(ui, st, reg);
                },
                (st.clone(), reg.clone()),
            );
        for _ in 0..4 {
            harness.step();
        }
        let file = out.join("extend-sidebar.png");
        harness.render().expect("render").save(&file).unwrap();
        eprintln!("wrote {}", file.display());

        // The over-the-limit case: the reason in red and Start disabled.
        st.settings.extend_left = 2000.0;
        let mut harness = egui_kittest::Harness::builder()
            .with_size([320.0, 760.0])
            .wgpu()
            .build_ui_state(
                |ui, (st, reg): &mut (AppState, Registry)| {
                    show(ui, st, reg);
                },
                (st, reg),
            );
        for _ in 0..4 {
            harness.step();
        }
        let file = out.join("extend-sidebar-invalid.png");
        harness.render().expect("render").save(&file).unwrap();
        eprintln!("wrote {}", file.display());

        let up = Upscaler::new(
            DevicePreference::Cpu,
            Registry::with_dir(dir.path().to_path_buf()),
        )
        .unwrap();
        let model = up
            .load(
                root.join("nearest2x.onnx").to_str().unwrap(),
                &mut |_, _| {},
            )
            .unwrap();
        let spec = MarginSpec::Pixels(Margins {
            left: 128,
            top: 128,
            right: 128,
            bottom: 128,
        });
        let job = FileJob {
            input: photo.clone(),
            output: dir.path().join("extended.png"),
            format: OutputFormat::Png,
            quality: 90,
            overwrite: true,
            double: false,
            extend: Some(ExtendOptions {
                margins: spec.clone(),
                fill: Fill::Mirror,
            }),
        };
        let opts = scaleup_core::UpscaleOptions {
            output_scale: Some(4),
            ..Default::default()
        };
        let result = up
            .run_file(
                Some(model.as_ref()),
                None,
                &job,
                &opts,
                &mut |_| {},
                &CancelToken::new(),
            )
            .unwrap();
        let margins = spec.resolve(256, 192).unwrap();
        let color = |p: &Path| {
            let img = scaleup_core::load_image(p).unwrap();
            let size = [img.width(), img.height()];
            let dims = [size[0] as usize, size[1] as usize];
            (
                egui::ColorImage::from_rgba_unmultiplied(dims, img.as_raw()),
                size,
            )
        };
        let (before, before_size) = color(&photo);
        let (after, after_size) = color(&result);
        assert_eq!(after_size, [(256 + 256) * 4, (192 + 256) * 4]);
        let settings = Settings {
            extend_enabled: true,
            extend_left: 128.0,
            extend_fill: "mirror".into(),
            ..Settings::default()
        };
        let registry = Registry::with_dir(dir.path().to_path_buf());
        let mut harness = egui_kittest::Harness::builder()
            .with_size([900.0, 700.0])
            .wgpu()
            .build_ui_state(
                |ui, (view, settings): &mut (CompareView, Settings)| {
                    view.show(
                        ui,
                        crate::ui::compare::StageInput {
                            settings,
                            registry: &registry,
                            single: true,
                            running: false,
                            step: None,
                            step_settings: None,
                            progress: None,
                        },
                    );
                },
                (CompareView::default(), settings),
            );
        let ctx = harness.ctx.clone();
        harness
            .state_mut()
            .0
            .set(&ctx, Which::Before, before, before_size, Margins::default());
        harness
            .state_mut()
            .0
            .set(&ctx, Which::After, after, after_size, margins);
        for _ in 0..4 {
            harness.step();
        }
        let file = out.join("extend-compare.png");
        harness.render().expect("render").save(&file).unwrap();
        eprintln!("wrote {}", file.display());
    }

    #[test]
    fn every_start_has_its_own_words() {
        use StartKind::*;
        let texts = [
            Upscale,
            Extend,
            ExtendUpscale,
            DownloadUpscale,
            DownloadExtend,
            DownloadExtendUpscale,
        ]
        .map(StartKind::text);
        assert_eq!(
            texts,
            [
                "Upscale",
                "Extend",
                "Extend and upscale",
                "Download and upscale",
                "Download and extend",
                "Download, extend and upscale",
            ]
        );
    }

    type Sidebar = egui_kittest::Harness<'static, (AppState, Registry)>;

    /// The sidebar alone, tall enough to show all of it. The registry's folder does not exist, so
    /// no model counts as downloaded.
    fn sidebar(st: AppState) -> Sidebar {
        let reg = Registry::with_dir(std::env::temp_dir().join("scaleup-no-models-here"));
        let mut harness = egui_kittest::Harness::builder()
            .with_size([320.0, 1400.0])
            .build_ui_state(
                |ui, (st, reg): &mut (AppState, Registry)| {
                    show(ui, st, reg);
                },
                (st, reg),
            );
        harness.run_steps(3);
        harness
    }

    fn opened(settings: Settings) -> AppState {
        AppState {
            settings,
            mode: Some(Mode::Single(PathBuf::from("a.png"))),
            source_size: Some([100, 50]),
            ..AppState::default()
        }
    }

    use egui::accesskit::Role;
    use egui_kittest::kittest::{NodeT as _, Queryable as _};

    #[test]
    fn the_line_above_the_button_says_why_it_is_disabled_or_what_comes_out() {
        let mut harness = sidebar(AppState::default());
        harness.get_by_label("Open an image or a folder first");
        harness.get_by_label("No image open");
        harness.get_by_label("Open image…");
        harness.get_by_label("Open folder…");
        *harness.state_mut() = (opened(Settings::default()), harness.state().1.clone());
        harness.run_steps(2);
        harness.get_by_label("100×50 to 400×200 · PNG");
        assert!(
            harness
                .query_by_label("Open an image or a folder first")
                .is_none()
        );
        harness.state_mut().0.settings.scale = None;
        harness.state_mut().0.settings.format = "jpg".into();
        harness.run_steps(2);
        harness.get_by_label("Turn on Extend canvas or choose a scale");
        // An extension that cannot be made: the line says so, the section says it too.
        harness.state_mut().0.settings = Settings {
            extend_enabled: true,
            extend_left: 5000.0,
            ..Settings::default()
        };
        harness.run_steps(2);
        let why = harness.state().0.settings.start_blocker(Some([100, 50]));
        harness.get_by_label(&why.unwrap());
    }

    #[test]
    fn the_size_line_of_a_folder_and_of_an_image_not_yet_read() {
        let line = |st: &AppState| match note(st, None, Some(4)) {
            Note::Plain(text) | Note::Explained(text, _) | Note::Error(text) => text,
        };
        let mut st = opened(Settings::default());
        st.source_size = None;
        assert_eq!(line(&st), "PNG");
        st.mode = Some(Mode::Batch(PathBuf::from("dir")));
        st.settings.format = "webp".into();
        assert_eq!(line(&st), "Each image 4× · WebP");
    }

    #[test]
    fn a_run_shows_its_progress_and_says_the_settings_are_locked() {
        let mut st = opened(Settings::default());
        let locked = "Settings are locked while a run is in progress.";
        assert!(sidebar(st.clone()).query_by_label(locked).is_none());
        st.status = crate::state::Status::Running {
            file: 0,
            files: 1,
            percent: 42.0,
            phase: "Upscaling".into(),
        };
        let mut harness = sidebar(st);
        harness.get_by_label(locked);
        harness.get_by_label("Upscaling");
        harness.get_by_label("Stop · 42%");
        harness.state_mut().0.stopping = true;
        harness.run_steps(2);
        // The line above the button and the button itself, which waits for the worker.
        let stopping: Vec<_> = harness.get_all_by_label("Stopping…").collect();
        assert_eq!(stopping.len(), 2);
        assert!(stopping.iter().any(|n| n.accesskit_node().is_disabled()));
    }

    #[test]
    fn one_size_row_picks_a_scale_a_width_or_nothing() {
        let mut harness = sidebar(opened(Settings::default()));
        let size = |h: &Sidebar| {
            let s = &h.state().0.settings;
            (s.use_width, s.scale)
        };
        // The width field, named by the row, shows only while "Width" is the choice.
        let field = |h: &Sidebar| h.get_by_label("Size").accesskit_node().role();
        assert_eq!(field(&harness), Role::Label);
        harness.get_by_label("Width").click();
        harness.run_steps(2);
        assert!(size(&harness).0);
        assert_eq!(field(&harness), Role::SpinButton);
        harness.get_by_label("2×").click();
        harness.run_steps(2);
        assert_eq!(size(&harness), (false, Some(2)));
        assert_eq!(field(&harness), Role::Label);
        harness.get_by_label("None").click();
        harness.run_steps(2);
        assert_eq!(size(&harness), (false, None));
        harness.get_by_label("Height").click();
        harness.run_steps(2);
        let choice = |h: &Sidebar| h.state().0.settings.size_choice();
        assert_eq!(choice(&harness), SizeChoice::Height(1080));
        assert_eq!(field(&harness), Role::SpinButton);
        let value = harness
            .get_by_label("Size")
            .accesskit_node()
            .numeric_value();
        assert_eq!(value, Some(1080.0));
        harness.get_by_label(MODEL_SCALE).click();
        harness.run_steps(2);
        assert_eq!(choice(&harness), SizeChoice::Model);
        assert_eq!(field(&harness), Role::Label);
        harness.check_accessibility();
    }

    /// Every chip is inside the sidebar, and the two lines do not run into each other.
    #[test]
    fn the_size_chips_fit_the_sidebar() {
        let harness = sidebar(opened(Settings::default()));
        let rect = |name: &str| harness.get_by_label(name).rect();
        let first = ["2×", "3×", "4×", MODEL_SCALE].map(rect);
        let second = ["Width", "Height", "None"].map(rect);
        for line in [&first[..], &second[..]] {
            for pair in line.windows(2) {
                assert!(pair[0].right() < pair[1].left(), "{line:?}");
                assert_eq!(pair[0].top(), pair[1].top(), "{line:?}");
            }
            assert!(line.last().unwrap().right() <= 320.0, "{line:?}");
        }
        assert_eq!(first[0].left(), second[0].left());
        assert!(first[0].bottom() < second[0].top());
    }

    /// A window on a catalogue with one 1× and one 4× model.
    fn with_clean_up_model(settings: Settings) -> Sidebar {
        let mut entries = vec![
            Registry::with_dir(PathBuf::from("none"))
                .get("realesr-general-x4v3")
                .unwrap()
                .clone(),
        ];
        let clean = ModelEntry {
            id: "dejpg".into(),
            name: "DeJPG".into(),
            scale: 1,
            good_for: "Tests.".into(),
            ..entries[0].clone()
        };
        entries.push(clean);
        let mut harness = sidebar(opened(settings));
        harness.state_mut().1 = Registry::from_entries(entries, PathBuf::from("none"));
        harness.run_steps(2);
        harness
    }

    #[test]
    fn a_clean_up_model_says_that_another_size_is_resampled() {
        let mut harness = with_clean_up_model(Settings {
            model_id: "dejpg".into(),
            ..Settings::default()
        });
        harness.get_by_label(ONE_X_NOTE);
        harness.get_by_label("100×50 to 400×200 · PNG · model 1×, resampled");
        // Its own scale: the size of the image, and nothing to explain.
        harness.get_by_label(MODEL_SCALE).click();
        harness.run_steps(2);
        assert!(harness.query_by_label(ONE_X_NOTE).is_none());
        harness.get_by_label("100×50 to 100×50 · PNG");
        // A 4× model at 2× is resampled too, which is no reason for a warning.
        let s = &mut harness.state_mut().0.settings;
        s.model_id = "realesr-general-x4v3".into();
        s.set_size(SizeChoice::Scale(2));
        harness.run_steps(2);
        assert!(harness.query_by_label(ONE_X_NOTE).is_none());
        harness.get_by_label("100×50 to 200×100 · PNG · model 4×, resampled");
    }

    /// The line is cut, not wrapped: the button under it never moves.
    #[test]
    fn a_long_size_line_stays_one_line() {
        let mut harness = with_clean_up_model(Settings::default());
        let top = |h: &Sidebar| h.get_by_label("Download and upscale").rect().top();
        let before = top(&harness);
        harness.state_mut().0.source_size = Some([12000, 9000]);
        harness
            .state_mut()
            .0
            .settings
            .set_size(SizeChoice::Scale(2));
        harness.run_steps(2);
        let line = "12000×9000 to 24000×18000 · PNG · model 4×, resampled";
        assert!(harness.get_by_label(line).rect().right() <= 320.0);
        assert_eq!(top(&harness), before);
        // The hover has all of it, and the sizes.
        harness.get_by_label(line).hover();
        harness.run_steps(60);
        harness.get_by_label_contains("The model produces 4× (48000×36000)");
    }

    #[test]
    fn the_sharpen_slider_is_named_and_off_without_an_upscale() {
        let mut harness = sidebar(opened(Settings {
            sharpen: 40,
            ..Settings::default()
        }));
        let slider = |h: &Sidebar| {
            let all: Vec<_> = h.get_all_by_label("Sharpen").collect();
            let node = all
                .iter()
                .map(|n| n.accesskit_node())
                .find(|n| n.role() == Role::Slider)
                .expect("a slider");
            (node.numeric_value(), node.is_disabled())
        };
        assert_eq!(slider(&harness), (Some(40.0), false));
        harness.state_mut().0.settings.set_size(SizeChoice::None);
        harness.run_steps(2);
        assert_eq!(slider(&harness), (Some(40.0), true));
        harness.check_accessibility();
    }

    #[test]
    fn the_picker_says_what_the_model_is_good_for() {
        let mut harness = sidebar(opened(Settings::default()));
        let line = |h: &Sidebar, id: &str| h.state().1.get(id).unwrap().good_for.clone();
        let fast = line(&harness, "realesr-general-x4v3");
        harness.get_by_label(&fast);
        let x4 = line(&harness, "realesrgan-x4plus");
        assert!(harness.query_by_label(&x4).is_none());
        // In the open list, on hover.
        let combo = harness
            .get_all_by_label("Model")
            .find(|n| n.accesskit_node().role() == Role::ComboBox)
            .unwrap();
        combo.click();
        harness.run_steps(3);
        harness.get_by_label("Real-ESRGAN x4plus").hover();
        harness.run_steps(60);
        harness.get_by_label(&x4);
        harness.get_by_label("Real-ESRGAN x4plus").click();
        harness.run_steps(3);
        assert_eq!(harness.state().0.settings.model_id, "realesrgan-x4plus");
        assert!(harness.query_by_label(&fast).is_none());
    }

    #[test]
    fn save_to_is_in_output_and_the_quality_row_is_named_for_the_format() {
        let mut harness = sidebar(opened(Settings::default()));
        // Nothing under Advanced needs opening to find it.
        harness.get_by_label("Same folder as the input");
        assert!(harness.query_by_label("Use input folder").is_none());
        assert!(harness.query_by_label("Quality").is_none());
        harness.get_all_by_label("Effort").next().unwrap();
        harness.state_mut().0.settings.format = "jpg".into();
        harness.state_mut().0.settings.output_dir = Some(PathBuf::from("out"));
        harness.run_steps(2);
        harness.get_all_by_label("Quality").next().unwrap();
        harness.get_by_label("Use input folder").click();
        harness.run_steps(2);
        assert_eq!(harness.state().0.settings.output_dir, None);
    }

    #[test]
    fn a_pasted_image_is_named_so_and_shows_where_it_is_saved() {
        let mut st = opened(Settings::default());
        let pasted = std::env::temp_dir().join("scaleup-paste-1.png");
        let dir = st.settings.output_dir_for(&pasted);
        st.mode = Some(Mode::Single(pasted));
        let harness = sidebar(st);
        harness.get_by_label("Pasted image");
        harness.get_by_label(&elide_middle(&dir.to_string_lossy(), 36));
        assert!(harness.query_by_label("Same folder as the input").is_none());
    }

    #[test]
    fn save_to_names_the_folder_for_anything_in_the_temp_folder() {
        let temp = std::env::temp_dir();
        for mode in [Mode::Single(temp.join("photo.png")), Mode::Batch(temp)] {
            let mut st = opened(Settings::default());
            st.mode = Some(mode);
            let harness = sidebar(st);
            let dir = crate::paste::results_dir();
            harness.get_by_label(&elide_middle(&dir.to_string_lossy(), 36));
            assert!(harness.query_by_label("Same folder as the input").is_none());
            assert!(harness.query_by_label("Pasted image").is_none());
        }
    }

    #[test]
    fn a_model_not_yet_downloaded_says_so_under_the_picker() {
        let harness = sidebar(opened(Settings::default()));
        let reg = &harness.state().1;
        let entry = reg.get("realesr-general-x4v3").unwrap();
        harness.get_by_label(&download_note(entry));
        harness.get_by_label("Manage models…");
        harness.get_by_label("Custom file…");
        assert_eq!(
            model_detail(entry, true),
            format!("{}× · {}", entry.scale, entry.license)
        );
        assert!(model_detail(entry, false).ends_with(" MB"));
        let fill = reg.get("lama-512").unwrap();
        assert!(model_detail(fill, true).starts_with(&fill.license));
    }

    #[test]
    fn the_aspect_fields_have_names_of_their_own() {
        let harness = sidebar(opened(Settings {
            extend_enabled: true,
            extend_mode: ExtendMode::Aspect,
            ..Settings::default()
        }));
        for (name, value) in [("Ratio width", 16.0), ("Ratio height", 9.0)] {
            let node = harness.get_by_label(name);
            let node = node.accesskit_node();
            assert_eq!(node.role(), Role::SpinButton);
            assert_eq!(node.numeric_value(), Some(value));
        }
    }

    /// The Extend canvas controls come and go with its checkbox, and with the chip on the stage,
    /// which only turns the setting on.
    #[test]
    fn extend_canvas_shows_its_controls_when_it_is_on() {
        use crate::ui::compare::{CompareView, StageInput};
        use crate::worker::Which;

        let dir = tempfile::tempdir().unwrap();
        let reg = Registry::with_dir(dir.path().to_path_buf());
        let mut harness = egui_kittest::Harness::builder()
            .with_size([1200.0, 900.0])
            .build_ui_state(
                |ui, (view, st, reg): &mut (CompareView, AppState, Registry)| {
                    egui::Panel::left("side").exact_size(320.0).show(ui, |ui| {
                        show(ui, st, reg);
                    });
                    egui::CentralPanel::default().show(ui, |ui| {
                        view.show(
                            ui,
                            StageInput {
                                settings: &mut st.settings,
                                registry: reg,
                                single: true,
                                running: false,
                                step: None,
                                step_settings: None,
                                progress: None,
                            },
                        );
                    });
                },
                (CompareView::default(), opened(Settings::default()), reg),
            );
        let ctx = harness.ctx.clone();
        let image = egui::ColorImage::filled([100, 50], egui::Color32::GRAY);
        let none = scaleup_core::Margins::default();
        harness
            .state_mut()
            .0
            .set(&ctx, Which::Before, image, [100, 50], none);
        harness.run_steps(3);
        let off = "Adds canvas around the image before upscaling.";
        harness.get_by_label(off);
        assert!(harness.query_by_label("Fill").is_none());
        harness.get_by_label("Extend canvas").click();
        harness.run_steps(3);
        harness.get_by_label("Fill");
        harness.get_by_label("Extend canvas").click();
        harness.run_steps(3);
        assert!(harness.query_by_label("Fill").is_none());
        harness.get_by_label("Extend canvas…").click();
        harness.run_steps(3);
        harness.get_by_label("Fill");
        assert!(harness.query_by_label(off).is_none());
    }

    #[test]
    fn elide_middle_keeps_both_ends() {
        assert_eq!(elide_middle("short", 10), "short");
        assert_eq!(elide_middle("abcdefghij", 5), "ab…ij");
    }
}
