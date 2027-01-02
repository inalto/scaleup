//! Everything the UI remembers: persisted [`Settings`] and the transient [`AppState`].

use std::path::{Path, PathBuf};

use scaleup_core::io::is_supported_input;
use scaleup_core::{
    ExtendOptions, Fill, MarginSpec, Margins, Registry, ScaleUpError, SizePlan, UpscaleOptions,
    size_plan,
};
use serde::{Deserialize, Serialize};

use crate::paste;
use crate::ui::toast::Toast;
use crate::worker::{Which, WorkerEvent};

/// How the four side values of the "Extend canvas" section are read.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum ExtendMode {
    #[default]
    Pixels,
    /// Of the side each margin extends.
    Percent,
    /// Grow, centred, to `extend_aspect`.
    Aspect,
}

/// What decides the size of the result: the chips of the Size row. New users start with
/// `Scale(4)`, as before this choice had the others, so an update changes nobody's results.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SizeChoice {
    /// 2, 3 or 4 times the image, whatever the model's own scale is.
    Scale(u32),
    /// The size the model produces: 1× for a clean-up model.
    Model,
    /// This many pixels wide; the height follows.
    Width(u32),
    /// This many pixels high; the width follows.
    Height(u32),
    /// Nothing is upscaled: the run only extends the canvas.
    None,
}

/// Every setting visible in the sidebar; survives restarts. The size is four fields, kept apart so
/// that older settings files still load: read it with [`Settings::size_choice`].
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default)]
pub struct Settings {
    /// Catalogue id, or a path to a model file.
    pub model_id: String,
    /// Upscale factor; `None` only extends the canvas (no model is loaded). Older settings files
    /// hold a plain number, which reads as `Some`.
    pub scale: Option<u32>,
    /// The result is `width` pixels wide. Overrides the three other size fields.
    pub use_width: bool,
    pub width: u32,
    /// The result is `height` pixels high. Overrides `use_model_scale` and `scale`.
    pub use_height: bool,
    pub height: u32,
    /// The result keeps the size the model produces. Overrides `scale`.
    pub use_model_scale: bool,
    /// Sharpening of the finished image in percent; 0 is off.
    pub sharpen: u8,
    pub format: String,
    pub quality: u8,
    /// 0 = automatic.
    pub tile: u32,
    /// `auto`, `cpu` or a GPU index.
    pub gpu: String,
    pub tta: bool,
    pub double: bool,
    pub overwrite: bool,
    pub output_dir: Option<PathBuf>,
    pub show_nc_models: bool,
    /// Add canvas around the image before upscaling.
    pub extend_enabled: bool,
    pub extend_mode: ExtendMode,
    /// Side values in pixels or percent, as `extend_mode` says.
    pub extend_left: f32,
    pub extend_top: f32,
    pub extend_right: f32,
    pub extend_bottom: f32,
    /// Every side takes `extend_left`.
    pub extend_linked: bool,
    /// Target ratio for [`ExtendMode::Aspect`], width:height.
    pub extend_aspect: (u32, u32),
    /// `ai`, `mirror`, `edge`, `transparent` or `#rrggbb`, as [`Fill::parse`] reads it.
    pub extend_fill: String,
    /// Inpainting model of the AI fill (catalogue id).
    pub extend_model: String,
    /// The filter toggles of the OpenModelDB window (its search text is not kept).
    pub hub: HubFilters,
}

/// Filters of the "Browse OpenModelDB" window.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq, Hash)]
#[serde(default)]
pub struct HubFilters {
    /// Any of these scales; every scale when empty.
    pub scales: Vec<u32>,
    /// Any of these content tags; every model when empty.
    pub content: Vec<String>,
    /// Only licenses that clearly allow commercial use. On by default, so NonCommercial and
    /// Unknown licenses are never pre-selected.
    pub commercial_only: bool,
    /// Only models that are installed or run here without conversion.
    pub runnable_only: bool,
    pub arch: Option<String>,
}

impl Default for HubFilters {
    fn default() -> Self {
        Self {
            scales: Vec::new(),
            content: Vec::new(),
            commercial_only: true,
            runnable_only: true,
            arch: None,
        }
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            model_id: "realesr-general-x4v3".into(),
            scale: Some(4),
            use_width: false,
            width: 1920,
            use_height: false,
            height: 1080,
            use_model_scale: false,
            sharpen: 0,
            format: "png".into(),
            quality: 90,
            tile: 0,
            gpu: "auto".into(),
            tta: false,
            double: false,
            overwrite: false,
            output_dir: None,
            show_nc_models: false,
            extend_enabled: false,
            extend_mode: ExtendMode::Pixels,
            extend_left: 64.0,
            extend_top: 64.0,
            extend_right: 64.0,
            extend_bottom: 64.0,
            extend_linked: true,
            extend_aspect: (16, 9),
            extend_fill: "ai".into(),
            extend_model: "lama-512".into(),
            hub: HubFilters::default(),
        }
    }
}

impl Settings {
    /// What decides the size of the result.
    pub fn size_choice(&self) -> SizeChoice {
        match self.scale {
            _ if self.use_width => SizeChoice::Width(self.width),
            _ if self.use_height => SizeChoice::Height(self.height),
            _ if self.use_model_scale => SizeChoice::Model,
            Some(s) => SizeChoice::Scale(s),
            None => SizeChoice::None,
        }
    }

    /// Makes `size` the one choice. The width and the height typed before are kept.
    pub fn set_size(&mut self, size: SizeChoice) {
        self.use_width = matches!(size, SizeChoice::Width(_));
        self.use_height = matches!(size, SizeChoice::Height(_));
        self.use_model_scale = size == SizeChoice::Model;
        match size {
            SizeChoice::Scale(s) => self.scale = Some(s),
            SizeChoice::None => self.scale = None,
            SizeChoice::Width(w) => self.width = w,
            SizeChoice::Height(h) => self.height = h,
            SizeChoice::Model => {}
        }
    }

    /// The core options these settings stand for.
    pub fn to_options(&self) -> UpscaleOptions {
        let mut opts = UpscaleOptions {
            tile_size: self.tile,
            tta: self.tta,
            sharpen: self.sharpen.min(100),
            ..UpscaleOptions::default()
        };
        match self.size_choice() {
            SizeChoice::Scale(s) => opts.output_scale = Some(s),
            SizeChoice::Width(w) => opts.output_width = Some(w),
            SizeChoice::Height(h) => opts.output_height = Some(h),
            // With no size asked for, the core keeps the model's own.
            SizeChoice::Model | SizeChoice::None => {}
        }
        opts
    }

    /// Whether a run loads the upscaling model: with every size but "None".
    pub fn upscales(&self) -> bool {
        self.size_choice() != SizeChoice::None
    }

    /// The scale of the selected model; `None` for a model file, which has to be loaded to know.
    pub fn model_scale(&self, registry: &Registry) -> Option<u32> {
        registry.get(&self.model_id).map(|e| e.scale)
    }

    /// The factor of the whole run for one pass of `scale`: squared with "Double upscale".
    fn passes(&self, scale: u32) -> u32 {
        if self.double { scale * scale } else { scale }
    }

    /// The size asked for, in words that follow "then" or "Each image": `4×`, `1920 px wide`, or
    /// `at the model's scale` when that is not known. `None` when nothing is upscaled.
    fn size_rule(&self, model: Option<u32>) -> Option<String> {
        Some(match (self.size_choice(), model) {
            (SizeChoice::None, _) => return None,
            (SizeChoice::Scale(s), _) | (SizeChoice::Model, Some(s)) => {
                format!("{}×", self.passes(s))
            }
            (SizeChoice::Model, None) => "at the model's scale".into(),
            (SizeChoice::Width(w), _) => format!("{w} px wide"),
            (SizeChoice::Height(h), _) => format!("{h} px high"),
        })
    }

    /// What the upscaling makes of a `w`×`h` canvas. `Ok(None)` when it cannot be told: the size
    /// is the model's own and `model`, its scale, is not known. Not for the size "None".
    fn plan(&self, w: u32, h: u32, model: Option<u32>) -> Result<Option<SizePlan>, ScaleUpError> {
        if self.size_choice() == SizeChoice::Model && model.is_none() {
            return Ok(None);
        }
        // The size of the result does not depend on the model with any other choice.
        size_plan(w, h, model.unwrap_or(1), self.double, &self.to_options()).map(Some)
    }

    /// ` to 4000×3200`: the end of a size line whose canvas is `w`×`h`.
    fn result_size(&self, w: u32, h: u32, model: Option<u32>) -> Result<String, ScaleUpError> {
        Ok(match self.plan(w, h, model)? {
            Some(plan) => format!(" to {}×{}", plan.size.0, plan.size.1),
            None => " at the model's scale".into(),
        })
    }

    /// When the model's own factor is not the size asked for: the short note of the size line,
    /// `model 4×, resampled`, and the sentence that explains it. `None` when the result is
    /// what the model produces, or that is not known. `source` as for
    /// [`Settings::output_summary`].
    pub fn resample_note(
        &self,
        source: Option<[u32; 2]>,
        model: Option<u32>,
    ) -> Option<(String, String)> {
        let factor = self.passes(model?);
        let size = self.size_choice();
        let explained = match source {
            _ if matches!(size, SizeChoice::Model | SizeChoice::None) => return None,
            Some([w, h]) => {
                let m = match self.to_extend_options().ok()? {
                    Some(ext) => ext.margins.resolve(w, h).ok()?,
                    None => Margins::default(),
                };
                let (w, h) = (w + m.left + m.right, h + m.top + m.bottom);
                let plan = self.plan(w, h, model).ok()??;
                if !plan.resamples() {
                    return None;
                }
                let ((mw, mh), (ow, oh)) = (plan.model_size, plan.size);
                format!(
                    "The model produces {factor}× ({mw}×{mh}); the result is then resampled to \
                     {ow}×{oh}."
                )
            }
            None => {
                if matches!(size, SizeChoice::Scale(s) if self.passes(s) == factor) {
                    return None;
                }
                let rule = self.size_rule(model)?;
                format!("The model produces {factor}×; each result is then resampled to {rule}.")
            }
        };
        Some((format!("model {factor}×, resampled"), explained))
    }

    /// Why Start cannot be pressed with these settings, `None` when it can. `source` is the size of
    /// the selected single image, as for [`Settings::extend_summary`].
    pub fn start_blocker(&self, source: Option<[u32; 2]>) -> Option<String> {
        if !self.upscales() && !self.extend_enabled {
            return Some("Turn on Extend canvas or choose a size".into());
        }
        // Whether the sizes can be made does not depend on the model.
        match self.extend_summary(source, None) {
            Some(Err(e)) => Some(format!("Extend canvas: {e}")),
            _ => None,
        }
    }

    /// These settings with the upscaling left out: what the Extend only button runs.
    pub fn extend_only(&self) -> Settings {
        let mut s = Settings {
            double: false,
            ..self.clone()
        };
        s.set_size(SizeChoice::None);
        s
    }

    /// Why the Extend only button cannot be pressed, `None` when it can. `source` as for
    /// [`Settings::start_blocker`].
    pub fn extend_blocker(&self, source: Option<[u32; 2]>) -> Option<String> {
        if !self.extend_enabled {
            return Some("Turn on Extend canvas".into());
        }
        self.extend_only().start_blocker(source)
    }

    /// Left, top, right, bottom as the user set them; all the left value when linked.
    pub fn extend_sides(&self) -> [f32; 4] {
        if self.extend_linked {
            [self.extend_left; 4]
        } else {
            [
                self.extend_left,
                self.extend_top,
                self.extend_right,
                self.extend_bottom,
            ]
        }
    }

    /// The canvas extension these settings ask for: `None` when it is off, an error when the fill
    /// cannot be read.
    pub fn to_extend_options(&self) -> Result<Option<ExtendOptions>, String> {
        if !self.extend_enabled {
            return Ok(None);
        }
        let fill = Fill::parse(&self.extend_fill)?;
        Ok(Some(ExtendOptions {
            margins: self.margin_spec(),
            fill,
        }))
    }

    /// The margins the "Extend canvas" fields ask for, whether or not extension is on and the fill
    /// can be read.
    pub fn margin_spec(&self) -> MarginSpec {
        let [left, top, right, bottom] = self.extend_sides();
        let px = |v: f32| v.max(0.0).round() as u32;
        match self.extend_mode {
            ExtendMode::Pixels => MarginSpec::Pixels(Margins {
                left: px(left),
                top: px(top),
                right: px(right),
                bottom: px(bottom),
            }),
            ExtendMode::Percent => MarginSpec::Percent {
                left,
                top,
                right,
                bottom,
            },
            ExtendMode::Aspect => MarginSpec::Aspect {
                w: self.extend_aspect.0,
                h: self.extend_aspect.1,
            },
        }
    }

    /// The "resulting size" line of the Extend section, `None` when extension is off. With the
    /// source size: `1200×800 to 1600×800 to 6400×3200`; without it (a folder, where every file has
    /// its own size) the rule, `+64 px each side, then 4×`. With the scale "None" the canvas is the
    /// final size: `1200×800 to 1600×800`, or the rule alone. `model` is the scale of the upscaling
    /// model, when known. `Err` holds why the settings cannot be used, for this image when its size
    /// is known.
    pub fn extend_summary(
        &self,
        source: Option<[u32; 2]>,
        model: Option<u32>,
    ) -> Option<Result<String, String>> {
        let ext = match self.to_extend_options() {
            Ok(None) => return None,
            Ok(Some(ext)) => ext,
            Err(e) => return Some(Err(e)),
        };
        let Some([w, h]) = source else {
            let rule = margin_rule(&ext.margins);
            return Some(Ok(match self.size_rule(model) {
                Some(size) => format!("{rule}, then {size}"),
                None => rule,
            }));
        };
        Some(
            ext.margins
                .resolve(w, h)
                .and_then(|m| {
                    let (cw, ch) = (w + m.left + m.right, h + m.top + m.bottom);
                    let canvas = format!("{w}×{h} to {cw}×{ch}");
                    if !self.upscales() {
                        return Ok(canvas);
                    }
                    Ok(canvas + &self.result_size(cw, ch, model)?)
                })
                .map_err(option_reason),
        )
    }

    /// The size line of the Output section: what the run makes of the picture, with or without
    /// Extend. With Extend on it is [`Settings::extend_summary`]; otherwise `1200×800 to
    /// 4800×3200`, or for a folder (`source` is `None`) `Each image 4×` or `Each image 1920 px
    /// wide`. `None` when a run neither upscales nor extends. `model` as for
    /// [`Settings::extend_summary`].
    pub fn output_summary(
        &self,
        source: Option<[u32; 2]>,
        model: Option<u32>,
    ) -> Option<Result<String, String>> {
        if self.extend_enabled {
            return self.extend_summary(source, model);
        }
        let rule = self.size_rule(model)?;
        let Some([w, h]) = source else {
            return Some(Ok(format!("Each image {rule}")));
        };
        Some(
            self.result_size(w, h, model)
                .map(|size| format!("{w}×{h}{size}"))
                .map_err(option_reason),
        )
    }

    /// The configured output folder, else the folder `input` is in. A file lying directly in the
    /// temp folder (a pasted image) has its results in [`paste::results_dir`] instead, where
    /// they are not cleaned away.
    pub fn output_dir_for(&self, input: &Path) -> PathBuf {
        if let Some(dir) = &self.output_dir {
            return dir.clone();
        }
        let parent = input.parent().unwrap_or(Path::new(""));
        if parent == std::env::temp_dir() {
            paste::results_dir()
        } else {
            parent.to_path_buf()
        }
    }
}

/// Why a size cannot be worked out, for people.
fn option_reason(e: ScaleUpError) -> String {
    match e {
        ScaleUpError::InvalidOption(m) => m,
        other => other.to_string(),
    }
}

/// `+64 px each side`, `+1/2/3/4 px (L/T/R/B)`, `+10% each side` or `grow to 16:9`.
fn margin_rule(spec: &MarginSpec) -> String {
    fn sides<T: PartialEq + std::fmt::Display>(v: [T; 4], unit: &str) -> String {
        if v.iter().all(|x| *x == v[0]) {
            format!("+{}{unit} each side", v[0])
        } else {
            let [l, t, r, b] = v;
            format!("+{l}/{t}/{r}/{b}{unit} (L/T/R/B)")
        }
    }
    match *spec {
        MarginSpec::Pixels(m) => sides([m.left, m.top, m.right, m.bottom], " px"),
        MarginSpec::Percent {
            left,
            top,
            right,
            bottom,
        } => sides([left, top, right, bottom], "%"),
        MarginSpec::Aspect { w, h } => format!("grow to {w}:{h}"),
    }
}

/// `+128 px`, `+1/2/3/4 px`, `+10%` or `to 16:9`: the short form of [`margin_rule`] for labels.
fn margin_short(spec: &MarginSpec) -> String {
    fn sides<T: PartialEq + std::fmt::Display>(v: [T; 4], unit: &str) -> String {
        if v.iter().all(|x| *x == v[0]) {
            format!("+{}{unit}", v[0])
        } else {
            let [l, t, r, b] = v;
            format!("+{l}/{t}/{r}/{b}{unit}")
        }
    }
    match *spec {
        MarginSpec::Pixels(m) => sides([m.left, m.top, m.right, m.bottom], " px"),
        MarginSpec::Percent {
            left,
            top,
            right,
            bottom,
        } => sides([left, top, right, bottom], "%"),
        MarginSpec::Aspect { w, h } => format!("to {w}:{h}"),
    }
}

/// `fill` as [`Settings::extend_fill`] stores it, the text [`Fill::parse`] reads back.
pub fn fill_setting(fill: &Fill) -> String {
    match fill {
        Fill::Ai => "ai".into(),
        Fill::Mirror => "mirror".into(),
        Fill::Edge => "edge".into(),
        Fill::Transparent => "transparent".into(),
        Fill::Color([r, g, b]) => format!("#{r:02x}{g:02x}{b:02x}"),
    }
}

/// The catalogue name of `id`, else the file stem of a model file, else `id` itself.
fn model_name(id: &str, registry: &Registry) -> String {
    match registry.get(id) {
        Some(e) => e.name.clone(),
        None => Path::new(id)
            .file_stem()
            .map_or_else(|| id.to_string(), |s| s.to_string_lossy().into_owned()),
    }
}

/// What fills the new canvas, for people: `Mirror`, `Colour #ffffff`, or the inpainting model's
/// name for the AI fill (`LaMa (512)`). `?` when the fill cannot be read.
pub fn fill_title(s: &Settings, registry: &Registry) -> String {
    match Fill::parse(&s.extend_fill) {
        Ok(Fill::Ai) => model_name(&s.extend_model, registry),
        Ok(Fill::Mirror) => "Mirror".into(),
        Ok(Fill::Edge) => "Edge pixels".into(),
        Ok(Fill::Transparent) => "Transparent".into(),
        Ok(fill @ Fill::Color(_)) => format!("Colour {}", fill_setting(&fill)),
        Err(_) => "?".into(),
    }
}

/// The history label of a run made with `s`: `Extend +128 px · LaMa (512) · 4×`,
/// `Extend +10% · Mirror` (extend only), `Upscale 4× · Real-ESRGAN General v3 (fast)`. Names come
/// from `registry`; `model` is the scale of the upscaling model, when known. A sharpened result says
/// so. Only ASCII, `×` and `·`: the app's fonts have no other symbols.
pub fn step_label(s: &Settings, registry: &Registry, model: Option<u32>) -> String {
    let size = s.size_rule(model);
    // Sharpening is part of the upscaling.
    let sharpen = (s.upscales() && s.sharpen > 0).then(|| format!("sharpen {}", s.sharpen));
    match s.to_extend_options() {
        Ok(Some(ext)) => {
            let mut parts = vec![
                format!("Extend {}", margin_short(&ext.margins)),
                fill_title(s, registry),
            ];
            parts.extend(size);
            parts.extend(sharpen);
            parts.join(" · ")
        }
        _ => {
            let mut parts = vec![
                format!("Upscale {}", size.unwrap_or_default()),
                model_name(&s.model_id, registry),
            ];
            parts.extend(sharpen);
            parts.join(" · ")
        }
    }
}

/// One fill of a *Try several* queue.
#[derive(Clone, Debug, PartialEq)]
pub enum FillChoice {
    /// A fill that needs no model, as [`Fill::parse`] reads it. `Fill::Ai` here means the AI fill
    /// with the inpainting model of the settings.
    Plain(Fill),
    /// The AI fill with this inpainting model (catalogue id).
    Ai(String),
}

impl FillChoice {
    /// `base` with this fill; everything else, the extension included, stays as it is.
    pub fn apply(&self, base: &Settings) -> Settings {
        let mut s = base.clone();
        match self {
            FillChoice::Plain(fill) => s.extend_fill = fill_setting(fill),
            FillChoice::Ai(model) => {
                s.extend_fill = "ai".into();
                s.extend_model = model.clone();
            }
        }
        s
    }

    /// The fill `s` makes a single run with, when it is one the Try several list offers: the AI
    /// fill with its model, Mirror or Edge pixels. A colour or a transparent fill is not.
    pub fn current(s: &Settings) -> Option<FillChoice> {
        match Fill::parse(&s.extend_fill) {
            Ok(Fill::Ai) => Some(FillChoice::Ai(s.extend_model.clone())),
            Ok(fill @ (Fill::Mirror | Fill::Edge)) => Some(FillChoice::Plain(fill)),
            _ => None,
        }
    }

    /// What the fill is called for people: the model's name, `Mirror` or `Edge pixels`.
    pub fn title(&self, registry: &Registry) -> String {
        fill_title(&self.apply(&Settings::default()), registry)
    }
}

/// Which fills the Try several list has ticked, and whether it is open. Interface state of this
/// session only: it is not part of the saved settings.
#[derive(Clone, Debug, Default)]
pub struct TrySeveral {
    pub open: bool,
    /// The fills ticked once the user has ticked or unticked any. Until then the fill of the
    /// settings is the only one ticked, and follows it when it changes.
    ticked: Option<Vec<FillChoice>>,
}

impl TrySeveral {
    pub fn is_ticked(&self, choice: &FillChoice, s: &Settings) -> bool {
        match &self.ticked {
            Some(list) => list.contains(choice),
            None => FillChoice::current(s).as_ref() == Some(choice),
        }
    }

    pub fn set(&mut self, choice: &FillChoice, on: bool, s: &Settings) {
        let list = self
            .ticked
            .get_or_insert_with(|| FillChoice::current(s).into_iter().collect());
        list.retain(|c| c != choice);
        if on {
            list.push(choice.clone());
        }
    }
}

/// The text of the queue's end of run: `3 fills done`, `2 fills done, 1 failed`.
fn queue_summary(done: usize, failed: usize) -> String {
    let fills = if done == 1 { "fill" } else { "fills" };
    if failed == 0 {
        format!("{done} {fills} done")
    } else {
        format!("{done} {fills} done, {failed} failed")
    }
}

/// Most steps the history keeps; the oldest goes first (D3).
pub const HISTORY_LIMIT: usize = 30;

/// One finished single-image run, as the history shows it again. The files stay on disk whatever
/// happens to the step.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    pub input: PathBuf,
    /// The file the run wrote. With Overwrite on, a later run of the same image and settings
    /// writes this same path again: both steps then show the newest picture, the only one on disk.
    pub output: PathBuf,
    /// The settings of the run, for "Restore settings".
    pub settings: Settings,
    /// Size of the input with its EXIF orientation applied, as the run saw it.
    pub source_size: [u32; 2],
    pub result_size: [u32; 2],
    /// Canvas the run added around the input, in input pixels; zero when it did not extend.
    pub margins: Margins,
    /// What the run did, from [`step_label`].
    pub label: String,
}

/// The results of this session, oldest first, and the one being looked at. Moving the cursor never
/// drops steps: a new result goes after the last one wherever the cursor is.
///
/// The cursor's step is on screen until something else replaces the picture (another image, "Use
/// as input"): [`History::leave`]. The cursor stays where it was, so Back shows that step again.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct History {
    steps: Vec<Step>,
    at: Option<usize>,
    /// The image area shows something other than the cursor's step.
    away: bool,
}

impl History {
    pub fn steps(&self) -> &[Step] {
        &self.steps
    }

    /// Index of the current step; `None` only when there are no steps.
    pub fn at(&self) -> Option<usize> {
        self.at
    }

    pub fn current(&self) -> Option<&Step> {
        self.steps.get(self.at?)
    }

    /// Index of the step on screen: the cursor's, unless the picture was replaced since.
    pub fn shown(&self) -> Option<usize> {
        self.at.filter(|_| !self.away)
    }

    /// The picture on screen is no longer the cursor's step. The cursor stays.
    pub fn leave(&mut self) {
        self.away = true;
    }

    /// Adds `step` after the last one and makes it current. Past [`HISTORY_LIMIT`] the oldest step
    /// is dropped.
    pub fn push(&mut self, step: Step) {
        self.steps.push(step);
        if self.steps.len() > HISTORY_LIMIT {
            self.steps.remove(0);
        }
        self.at = Some(self.steps.len() - 1);
        self.away = false;
    }

    /// Back can show a step: the one before the shown step, or, with no step shown, the
    /// cursor's own.
    pub fn can_back(&self) -> bool {
        self.at.is_some_and(|i| i > 0 || self.away)
    }

    pub fn can_forward(&self) -> bool {
        self.at.is_some_and(|i| i + 1 < self.steps.len())
    }

    /// The step before the current one becomes current and shown; `None`, and no change, at the
    /// first. With no step shown, the cursor's step is shown again instead.
    pub fn back(&mut self) -> Option<&Step> {
        let at = self.at.filter(|_| self.can_back())?;
        self.go(if self.away { at } else { at - 1 })
    }

    /// The step after the current one becomes current and shown; `None`, and no change, at the
    /// last.
    pub fn forward(&mut self) -> Option<&Step> {
        let i = self.at.filter(|_| self.can_forward())? + 1;
        self.go(i)
    }

    /// Makes step `index` current and shown; `None`, and no change, when there is no such step.
    pub fn go(&mut self, index: usize) -> Option<&Step> {
        if index >= self.steps.len() {
            return None;
        }
        self.at = Some(index);
        self.away = false;
        self.steps.get(index)
    }

    /// Takes step `index` out of the history (its files stay on disk). The cursor stays on the
    /// step it was on; when that is the one removed, it moves to the next step, else the previous.
    pub fn remove(&mut self, index: usize) -> Option<Step> {
        if index >= self.steps.len() {
            return None;
        }
        let step = self.steps.remove(index);
        self.at = match self.at {
            _ if self.steps.is_empty() => None,
            Some(at) if at > index => Some(at - 1),
            Some(at) => Some(at.min(self.steps.len() - 1)),
            None => None,
        };
        Some(step)
    }

    /// "Use as input": the file to select, the output of step `index`. Extending, looking, then
    /// upscaling is chained this way.
    pub fn use_as_input(&self, index: usize) -> Option<&Path> {
        self.steps.get(index).map(|s| s.output.as_path())
    }
}

/// What the next run will process.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Mode {
    Single(PathBuf),
    Batch(PathBuf),
}

#[derive(Clone, Debug, PartialEq, Default)]
pub enum Status {
    #[default]
    Idle,
    Downloading {
        done: u64,
        total: u64,
    },
    Running {
        file: usize,
        files: usize,
        percent: f32,
        phase: String,
    },
    Done(PathBuf),
    Error(String),
    Stopped {
        done: usize,
        total: usize,
    },
}

#[derive(Clone, Debug, Default)]
pub struct AppState {
    pub settings: Settings,
    pub mode: Option<Mode>,
    pub status: Status,
    pub last_result: Option<PathBuf>,
    pub device_name: String,
    pub log: Vec<String>,
    /// GPU choices the worker found (probing them is too slow for the UI thread).
    pub devices: Vec<scaleup_core::DeviceInfo>,
    /// Message of the most recent failed file, for the end-of-run status.
    pub last_file_error: Option<String>,
    /// Files of the running folder run left as they were because their output exists.
    pub skipped_files: usize,
    /// Stop was pressed and the worker has not confirmed yet.
    pub stopping: bool,
    /// Size of the selected single image, once its preview is decoded; `None` for a folder.
    pub source_size: Option<[u32; 2]>,
    /// Finished single-image runs of this session.
    pub history: History,
    /// The Try several list: open or closed, and what is ticked.
    pub try_several: TrySeveral,
    /// The run in progress is a Try several queue: its end says how many fills finished.
    pub fill_queue: bool,
    /// The furthest the run in progress has got (`0..=1`), so that the overall progress does not
    /// go back with every phase: see [`AppState::overall_progress`]. Zero outside a run.
    pub progress_floor: f32,
    /// What the run in progress makes of a single image: `1000×800 to 4000×3200`. `None` outside
    /// a run, and for a folder.
    pub run_size: Option<String>,
}

/// What a selected or dropped path means: a folder is a batch, a supported image a single run.
pub fn mode_from_path(p: &Path) -> Option<Mode> {
    if p.is_dir() {
        Some(Mode::Batch(p.to_path_buf()))
    } else if p.is_file() && is_supported_input(p) {
        Some(Mode::Single(p.to_path_buf()))
    } else {
        None
    }
}

/// Lines kept in the log panel.
const MAX_LOG_LINES: usize = 1000;

/// Folds one worker event into the state; the returned toast, if any, is for the user to see.
pub fn apply_event(state: &mut AppState, ev: WorkerEvent) -> Option<Toast> {
    let toast = reduce(state, ev);
    if !matches!(state.status, Status::Running { .. }) {
        state.progress_floor = 0.0;
    }
    if !state.status.is_running() {
        state.run_size = None;
    }
    if state.log.len() > MAX_LOG_LINES {
        state.log.drain(..state.log.len() - MAX_LOG_LINES);
    }
    toast
}

fn reduce(state: &mut AppState, ev: WorkerEvent) -> Option<Toast> {
    match ev {
        WorkerEvent::Device(name) => state.device_name = name,
        WorkerEvent::Devices(devices) => state.devices = devices,
        WorkerEvent::Download { done, total } => state.status = Status::Downloading { done, total },
        WorkerEvent::Progress {
            file,
            files,
            percent,
            phase,
        } => {
            // A queue's fills are one file each: every fill counts from zero again.
            let new_fill = matches!(&state.status, Status::Running { phase: old, .. }
                if fill_prefix(old) != fill_prefix(&phase));
            // The extension of a single image ends at 100%: the upscaling after it has to count
            // from zero, or the whole of it would read 100%.
            let upscale_after_extend = files <= 1
                && phase.ends_with("Upscaling")
                && matches!(&state.status, Status::Running { phase: old, .. }
                    if old.ends_with("Extending"));
            if new_fill || upscale_after_extend {
                state.progress_floor = 0.0;
            }
            state.status = Status::Running {
                file,
                files,
                percent,
                phase,
            };
            if let Some(f) = state.status.overall() {
                state.progress_floor = state.progress_floor.max(f);
            }
        }
        WorkerEvent::FileDone { output, step } => {
            state.last_result = Some(output);
            if let Some(step) = step {
                state.history.push(*step);
            }
        }
        WorkerEvent::FileFailed { input, error } => {
            // The log and the status keep the whole path; the toast has room for the name.
            let text = format!("{}: {error}", input.display());
            state.log.push(text.clone());
            state.last_file_error = Some(text);
            return Some(Toast::error(format!("{}: {error}", file_name(&input))));
        }
        WorkerEvent::Skipped(files) => state.skipped_files = files,
        WorkerEvent::AllDone { done, failed } => {
            state.stopping = false;
            let skipped = std::mem::take(&mut state.skipped_files).min(done);
            let saved = done - skipped;
            let queue = std::mem::take(&mut state.fill_queue);
            let error = state.last_file_error.take();
            match (&state.last_result, saved, error) {
                (Some(path), 1.., _) => state.status = Status::Done(path.clone()),
                (_, _, Some(error)) => state.status = Status::Error(error),
                _ => state.status = Status::Idle,
            }
            if queue {
                let text = queue_summary(done, failed);
                return Some(if failed > 0 {
                    Toast::error(text)
                } else {
                    Toast::success(text)
                });
            }
            let kept = match skipped {
                0 => String::new(),
                1 => ", 1 already exists and was kept".to_owned(),
                n => format!(", {n} already exist and were kept"),
            };
            return Some(if failed > 0 {
                Toast::error(format!("{saved} saved, {failed} failed{kept}"))
            } else if skipped > 0 && saved == 0 {
                Toast::success(format!(
                    "Nothing saved: the results already exist ({skipped}). Turn on Overwrite existing files to replace them"
                ))
            } else {
                Toast::success(match &state.last_result {
                    Some(path) if done == 1 => format!("Saved {}", file_name(path)),
                    _ => format!("Saved {saved} images{kept}"),
                })
            });
        }
        WorkerEvent::Stopped {
            done,
            total,
            failed,
        } => {
            state.stopping = false;
            state.last_file_error = None;
            state.status = Status::Stopped { done, total };
            // A queue also says what became of its fills; "after 1 of 3" alone hides a failure.
            if std::mem::take(&mut state.fill_queue) {
                let text = format!("Stopped: {}", queue_summary(done, failed));
                return Some(if failed > 0 {
                    Toast::error(text)
                } else {
                    Toast::success(text)
                });
            }
        }
        WorkerEvent::Error(message) => {
            state.stopping = false;
            state.fill_queue = false;
            state.last_file_error = None;
            state.log.push(message.clone());
            state.status = Status::Error(message.clone());
            return Some(Toast::error(message));
        }
        WorkerEvent::Log(line) => state.log.push(line),
        WorkerEvent::ModelDownloaded(id) => {
            state.status = Status::Idle;
            state.log.push(format!("downloaded {id}"));
            return Some(Toast::success(format!("Downloaded {id}")));
        }
        WorkerEvent::HubInstalled(m) => {
            state.stopping = false;
            state.status = Status::Idle;
            state.log.push(format!(
                "installed {} from OpenModelDB: {}",
                m.id,
                m.file.display()
            ));
            return Some(if m.verified {
                Toast::success(format!("Installed {}", m.name))
            } else {
                state.log.push(format!(
                    "{}: OpenModelDB lists no sha256, not verified",
                    m.id
                ));
                Toast::error(format!(
                    "Installed {}, but it could not be verified: OpenModelDB lists no sha256 for it",
                    m.name
                ))
            });
        }
        // Nothing was running: the status stays as it was.
        WorkerEvent::HubCatalogFailed(message) => {
            state.log.push(message.clone());
            return Some(Toast::error(message));
        }
        WorkerEvent::HubRemoved(id) => {
            if state.settings.model_id == id {
                state.settings.model_id = Settings::default().model_id;
            }
            state.log.push(format!("removed {id}"));
            return Some(Toast::success(format!("Removed {id}")));
        }
        // Pixels and the catalogue belong to the views, not the state.
        WorkerEvent::Preview { .. } | WorkerEvent::HubCatalog(_) | WorkerEvent::HubThumb { .. } => {
        }
    }
    None
}

impl AppState {
    /// Records that Stop was pressed; the run ends when the worker says so.
    pub fn request_stop(&mut self) {
        self.stopping = self.status.is_running();
    }

    /// Remembers the size of a decoded preview: the "before" of a single image is the source. A
    /// history step's "before" is its input, which going to the step made the selected image, so
    /// the size always describes the image the next run reads.
    pub fn note_preview(&mut self, which: Which, size: [u32; 2]) {
        if which == Which::Before && matches!(self.mode, Some(Mode::Single(_))) {
            self.source_size = Some(size);
        }
    }

    /// "Restore settings": the settings of step `index`, with this window's own preferences (the
    /// OpenModelDB filters, the non-commercial group) kept as they are now.
    pub fn restore_settings(&self, index: usize) -> Option<Settings> {
        let step = self.history.steps().get(index)?;
        Some(Settings {
            hub: self.settings.hub.clone(),
            show_nc_models: self.settings.show_nc_models,
            ..step.settings.clone()
        })
    }
}

/// "Adjust canvas" on a history step: `settings` with the extension `step` (the step's settings)
/// was made with: its mode, the four side values, linked, aspect, fill and inpainting model. The
/// edit stage then previews, and the next run makes, the fill on screen rather than the one in the
/// sidebar. Everything else stays: Extend on or off, the scale, the format, the upscaling model.
/// A step that did not extend has no extension to give, so `settings` comes back as it is.
pub fn with_extend_of(settings: &Settings, step: &Settings) -> Settings {
    if !step.extend_enabled {
        return settings.clone();
    }
    Settings {
        extend_mode: step.extend_mode,
        extend_left: step.extend_left,
        extend_top: step.extend_top,
        extend_right: step.extend_right,
        extend_bottom: step.extend_bottom,
        extend_linked: step.extend_linked,
        extend_aspect: step.extend_aspect,
        extend_fill: step.extend_fill.clone(),
        extend_model: step.extend_model.clone(),
        ..settings.clone()
    }
}

impl AppState {
    /// How far the run or download is, `0..=1`. Within a run it only goes back where a full count
    /// starts again: at each fill of a queue, and when a single image is upscaled after it was
    /// extended.
    pub fn overall_progress(&self) -> Option<f32> {
        let now = self.status.overall()?;
        Some(match self.status {
            Status::Running { .. } => now.max(self.progress_floor),
            _ => now,
        })
    }

    /// The size line of a run of `s` on the open image or folder, with the note on resampling.
    pub fn size_line(&self, s: &Settings, model: Option<u32>) -> Option<Result<String, String>> {
        let line = s.output_summary(self.source_size, model)?;
        Some(
            line.map(|line| match s.resample_note(self.source_size, model) {
                Some((note, _)) => format!("{line} · {note}"),
                None => line,
            }),
        )
    }

    /// The status bar text.
    pub fn status_line(&self) -> String {
        if self.stopping {
            "Stopping…".into()
        } else {
            self.status.label()
        }
    }
}

impl Status {
    pub fn is_running(&self) -> bool {
        matches!(self, Status::Downloading { .. } | Status::Running { .. })
    }

    /// How far the run or download is, `0..=1`: for a run over several files, the files done
    /// plus the current one's share. `None` when there is nothing to measure. The current file's
    /// share goes back when a phase starts counting again: see [`AppState::overall_progress`].
    pub fn overall(&self) -> Option<f32> {
        let f = match *self {
            Status::Running {
                file,
                files,
                percent,
                ..
            } if files > 1 => (file as f32 + percent / 100.0) / files as f32,
            Status::Running { percent, .. } => percent / 100.0,
            Status::Downloading { done, total } if total > 0 => done as f32 / total as f32,
            _ => return None,
        };
        Some(f.clamp(0.0, 1.0))
    }

    /// One line for the status bar.
    pub fn label(&self) -> String {
        const MB: f64 = 1024.0 * 1024.0;
        match self {
            Status::Idle => "Ready".into(),
            Status::Downloading { done, total: 0 } => {
                format!("Downloading model: {:.1} MB", *done as f64 / MB)
            }
            Status::Downloading { done, total } => format!(
                "Downloading model: {:.1} / {:.1} MB",
                *done as f64 / MB,
                *total as f64 / MB
            ),
            Status::Running {
                phase, files: 1, ..
            } => phase.clone(),
            Status::Running {
                file, files, phase, ..
            } => format!("{phase} (file {} of {files})", file + 1),
            Status::Done(path) => format!("Saved {}", file_name(path)),
            Status::Error(message) => message.clone(),
            Status::Stopped { done, total } => format!("Stopped after {done} of {total}"),
        }
    }
}

/// The name of `path` without its folders; the whole path when it has none.
fn file_name(path: &Path) -> String {
    path.file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned()
}

/// The `Fill 2 of 3` a fill queue puts before each phase.
fn fill_prefix(phase: &str) -> Option<&str> {
    phase.split_once(": ").map(|(fill, _)| fill)
}

/// The time left for a run that is `fraction` done after `elapsed_s` seconds: `about 25 s left`
/// (in steps of 5 s) or `about 3 min left`. `None` while there is too little to go by.
pub fn eta_text(elapsed_s: f32, fraction: f32) -> Option<String> {
    if elapsed_s < 3.0 || fraction < 0.05 {
        return None;
    }
    let left = elapsed_s * (1.0 - fraction.min(1.0)) / fraction;
    let seconds = ((left / 5.0).round() as u32).max(1) * 5;
    Some(if seconds < 60 {
        format!("about {seconds} s left")
    } else {
        format!("about {} min left", (left / 60.0).round().max(1.0))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::toast::ToastKind;

    #[test]
    fn mode_from_path_file_dir_and_unsupported() {
        let d = tempfile::tempdir().unwrap();
        let png = d.path().join("a.PNG");
        let txt = d.path().join("a.txt");
        std::fs::write(&png, b"x").unwrap();
        std::fs::write(&txt, b"x").unwrap();
        assert_eq!(mode_from_path(&png), Some(Mode::Single(png.clone())));
        assert_eq!(
            mode_from_path(d.path()),
            Some(Mode::Batch(d.path().to_path_buf()))
        );
        assert_eq!(mode_from_path(&txt), None);
        assert_eq!(mode_from_path(&d.path().join("missing.png")), None);
    }

    #[test]
    fn progress_updates_status() {
        let mut st = AppState::default();
        apply_event(
            &mut st,
            WorkerEvent::Progress {
                file: 1,
                files: 3,
                percent: 50.0,
                phase: "Upscaling".into(),
            },
        );
        assert_eq!(
            st.status,
            Status::Running {
                file: 1,
                files: 3,
                percent: 50.0,
                phase: "Upscaling".into()
            }
        );
        assert!(st.status.is_running());
        assert_eq!(st.status.label(), "Upscaling (file 2 of 3)");
    }

    #[test]
    fn error_sets_error_and_keeps_last_result() {
        let mut st = AppState {
            last_result: Some(PathBuf::from("old.png")),
            ..AppState::default()
        };
        let toast = apply_event(&mut st, WorkerEvent::Error("boom".into())).unwrap();
        assert_eq!(st.status, Status::Error("boom".into()));
        assert!(!st.status.is_running());
        assert_eq!(st.last_result, Some(PathBuf::from("old.png")));
        assert_eq!(toast.kind, ToastKind::Error);
    }

    #[test]
    fn stop_request_shows_until_the_worker_confirms() {
        let mut st = AppState {
            status: Status::Running {
                file: 0,
                files: 3,
                percent: 10.0,
                phase: "Saving".into(),
            },
            ..AppState::default()
        };
        st.request_stop();
        assert_eq!(st.status_line(), "Stopping…");
        apply_event(
            &mut st,
            WorkerEvent::Progress {
                file: 0,
                files: 3,
                percent: 10.0,
                phase: "Saving".into(),
            },
        );
        assert_eq!(st.status_line(), "Stopping…");
        apply_event(
            &mut st,
            WorkerEvent::Stopped {
                done: 0,
                total: 3,
                failed: 0,
            },
        );
        assert_eq!(st.status_line(), "Stopped after 0 of 3");
    }

    #[test]
    fn done_label_names_only_the_file() {
        let st = Status::Done(PathBuf::from("a/b/c.png"));
        assert_eq!(st.label(), "Saved c.png");
    }

    #[test]
    fn model_downloaded_returns_to_idle_with_a_toast() {
        let mut st = AppState {
            status: Status::Downloading { done: 1, total: 2 },
            ..AppState::default()
        };
        let toast = apply_event(&mut st, WorkerEvent::ModelDownloaded("m".into())).unwrap();
        assert_eq!(st.status, Status::Idle);
        assert_eq!(toast.kind, ToastKind::Success);
    }

    fn installed(verified: bool) -> scaleup_core::hub::InstalledModel {
        scaleup_core::hub::InstalledModel {
            id: "4x-Hub".into(),
            name: "Hub model".into(),
            arch: "span".into(),
            scale: 4,
            license: Some("MIT".into()),
            format: "onnx".into(),
            file: PathBuf::from("hub/4x-Hub/m.onnx"),
            sha256: None,
            verified,
            source_url: String::new(),
            installed_at: String::new(),
        }
    }

    #[test]
    fn hub_installed_returns_to_idle_and_warns_when_unverified() {
        let mut st = AppState {
            status: Status::Downloading { done: 1, total: 2 },
            stopping: true,
            ..AppState::default()
        };
        let toast = apply_event(&mut st, WorkerEvent::HubInstalled(installed(true))).unwrap();
        assert_eq!(st.status, Status::Idle);
        assert!(!st.stopping);
        assert_eq!(toast.kind, ToastKind::Success);
        let toast = apply_event(&mut st, WorkerEvent::HubInstalled(installed(false))).unwrap();
        assert_eq!(toast.kind, ToastKind::Error);
        assert!(
            toast.text.contains("could not be verified"),
            "{}",
            toast.text
        );
    }

    #[test]
    fn hub_removed_unselects_the_removed_model() {
        let mut st = AppState::default();
        st.settings.model_id = "4x-Hub".into();
        let toast = apply_event(&mut st, WorkerEvent::HubRemoved("4x-Hub".into())).unwrap();
        assert_eq!(toast.kind, ToastKind::Success);
        assert_eq!(st.settings.model_id, Settings::default().model_id);
        st.settings.model_id = "other".into();
        apply_event(&mut st, WorkerEvent::HubRemoved("4x-Hub".into()));
        assert_eq!(st.settings.model_id, "other");
    }

    #[test]
    fn hub_catalogue_failure_toasts_without_touching_the_status() {
        let mut st = AppState {
            status: Status::Done(PathBuf::from("o.png")),
            ..AppState::default()
        };
        let toast = apply_event(&mut st, WorkerEvent::HubCatalogFailed("offline".into())).unwrap();
        assert_eq!(toast.kind, ToastKind::Error);
        assert_eq!(st.status, Status::Done(PathBuf::from("o.png")));
        assert_eq!(st.log, ["offline"]);
    }

    #[test]
    fn hub_filters_default_to_commercial_and_runnable() {
        let f = HubFilters::default();
        assert!(f.commercial_only && f.runnable_only);
        assert!(f.scales.is_empty() && f.content.is_empty() && f.arch.is_none());
        let s: Settings = serde_json::from_str(r#"{"hub":{"scales":[4]}}"#).unwrap();
        assert_eq!(s.hub.scales, [4]);
        assert!(s.hub.commercial_only, "missing toggles keep their default");
    }

    #[test]
    fn log_is_capped() {
        let mut st = AppState::default();
        for i in 0..MAX_LOG_LINES + 5 {
            apply_event(&mut st, WorkerEvent::Log(i.to_string()));
        }
        assert_eq!(st.log.len(), MAX_LOG_LINES);
        assert_eq!(st.log[0], "5");
    }

    #[test]
    fn stopped_sets_counts() {
        let mut st = AppState::default();
        apply_event(
            &mut st,
            WorkerEvent::Stopped {
                done: 1,
                total: 3,
                failed: 0,
            },
        );
        assert_eq!(st.status, Status::Stopped { done: 1, total: 3 });
        assert_eq!(st.status.label(), "Stopped after 1 of 3");
    }

    #[test]
    fn download_shows_bytes() {
        let mut st = AppState::default();
        apply_event(
            &mut st,
            WorkerEvent::Download {
                done: 1_048_576,
                total: 4_194_304,
            },
        );
        assert!(st.status.is_running());
        assert_eq!(st.status.label(), "Downloading model: 1.0 / 4.0 MB");
    }

    #[test]
    fn all_done_after_file_done_is_done_with_a_green_toast() {
        let mut st = AppState::default();
        apply_event(
            &mut st,
            WorkerEvent::FileDone {
                output: PathBuf::from("o.png"),
                step: None,
            },
        );
        let toast = apply_event(&mut st, WorkerEvent::AllDone { done: 1, failed: 0 }).unwrap();
        assert_eq!(st.status, Status::Done(PathBuf::from("o.png")));
        assert_eq!(toast.kind, ToastKind::Success);
    }

    #[test]
    fn a_fill_queue_says_how_many_fills_finished() {
        let end = |done, failed| {
            let mut st = AppState {
                fill_queue: true,
                ..AppState::default()
            };
            let toast = apply_event(&mut st, WorkerEvent::AllDone { done, failed }).unwrap();
            assert!(!st.fill_queue, "the queue is over");
            (toast.kind, toast.text)
        };
        assert_eq!(end(3, 0), (ToastKind::Success, "3 fills done".into()));
        assert_eq!(end(1, 0), (ToastKind::Success, "1 fill done".into()));
        assert_eq!(
            end(2, 1),
            (ToastKind::Error, "2 fills done, 1 failed".into())
        );
        assert_eq!(
            end(0, 2),
            (ToastKind::Error, "0 fills done, 2 failed".into())
        );
        // An ordinary run keeps its wording.
        let mut st = AppState::default();
        let toast = apply_event(&mut st, WorkerEvent::AllDone { done: 2, failed: 0 }).unwrap();
        assert_eq!(toast.text, "Saved 2 images");
        // Files left as they were are not called saved.
        let mut end = |skipped, done, failed| {
            st.last_result = Some(PathBuf::from("out/a_4x.png"));
            apply_event(&mut st, WorkerEvent::Skipped(skipped));
            let toast = apply_event(&mut st, WorkerEvent::AllDone { done, failed }).unwrap();
            assert_eq!(st.skipped_files, 0, "the count does not reach the next run");
            (toast.text, matches!(st.status, Status::Done(_)))
        };
        assert_eq!(
            end(3, 5, 0),
            ("Saved 2 images, 3 already exist and were kept".into(), true)
        );
        assert_eq!(
            end(1, 3, 1),
            (
                "2 saved, 1 failed, 1 already exists and was kept".into(),
                true
            )
        );
        let (text, done) = end(4, 4, 0);
        assert!(
            text.starts_with("Nothing saved: the results already exist (4)"),
            "{text}"
        );
        assert!(!done, "the status does not say Saved either");
        // A stopped queue says what became of its fills; an ordinary stopped run has no toast.
        let stop = |fill_queue, done, failed| {
            let mut st = AppState {
                fill_queue,
                ..AppState::default()
            };
            let ev = WorkerEvent::Stopped {
                done,
                total: 3,
                failed,
            };
            let toast = apply_event(&mut st, ev).map(|t| (t.kind, t.text));
            assert_eq!(st.status.label(), format!("Stopped after {done} of 3"));
            toast
        };
        assert_eq!(
            stop(true, 1, 1),
            Some((ToastKind::Error, "Stopped: 1 fill done, 1 failed".into()))
        );
        assert_eq!(
            stop(true, 2, 0),
            Some((ToastKind::Success, "Stopped: 2 fills done".into()))
        );
        assert_eq!(stop(false, 1, 1), None);
        // A stopped or failed queue is over too: the next run is not a queue.
        for ev in [
            WorkerEvent::Stopped {
                done: 1,
                total: 3,
                failed: 0,
            },
            WorkerEvent::Error("x".into()),
        ] {
            let mut st = AppState {
                fill_queue: true,
                ..AppState::default()
            };
            apply_event(&mut st, ev);
            assert!(!st.fill_queue);
        }
    }

    #[test]
    fn try_several_starts_with_the_current_fill_ticked_and_follows_it_until_touched() {
        let mut s = Settings {
            extend_fill: "mirror".into(),
            ..Settings::default()
        };
        let mirror = FillChoice::Plain(Fill::Mirror);
        let edge = FillChoice::Plain(Fill::Edge);
        let lama = FillChoice::Ai("lama-512".into());
        let mut t = TrySeveral::default();
        assert!(t.is_ticked(&mirror, &s) && !t.is_ticked(&edge, &s));
        s.extend_fill = "ai".into();
        assert!(t.is_ticked(&lama, &s) && !t.is_ticked(&mirror, &s));
        // A colour fill is not on the list: nothing is ticked.
        s.extend_fill = "#102030".into();
        assert!(![&mirror, &edge, &lama].iter().any(|c| t.is_ticked(c, &s)));
        // The first tick keeps the current fill and adds to it; later changes of the fill do
        // not touch the ticks.
        s.extend_fill = "mirror".into();
        t.set(&edge, true, &s);
        s.extend_fill = "ai".into();
        assert!(t.is_ticked(&mirror, &s) && t.is_ticked(&edge, &s) && !t.is_ticked(&lama, &s));
        t.set(&mirror, false, &s);
        t.set(&edge, true, &s);
        assert!(!t.is_ticked(&mirror, &s) && t.is_ticked(&edge, &s));
    }

    #[test]
    fn fill_choices_know_their_names_and_the_fill_of_the_settings() {
        let dir = tempfile::tempdir().unwrap();
        let reg = Registry::with_dir(dir.path().to_path_buf());
        assert_eq!(FillChoice::Plain(Fill::Mirror).title(&reg), "Mirror");
        assert_eq!(FillChoice::Plain(Fill::Edge).title(&reg), "Edge pixels");
        assert_eq!(FillChoice::Ai("lama-512".into()).title(&reg), "LaMa (512)");
        let mut s = Settings::default();
        assert_eq!(
            FillChoice::current(&s),
            Some(FillChoice::Ai("lama-512".into()))
        );
        s.extend_fill = "edge".into();
        assert_eq!(FillChoice::current(&s), Some(FillChoice::Plain(Fill::Edge)));
        s.extend_fill = "transparent".into();
        assert_eq!(FillChoice::current(&s), None);
    }

    #[test]
    fn failed_file_keeps_the_run_going_and_is_reported_at_the_end() {
        let mut st = AppState {
            status: Status::Running {
                file: 0,
                files: 1,
                percent: 0.0,
                phase: String::new(),
            },
            last_result: Some(PathBuf::from("older-run.png")),
            ..AppState::default()
        };
        apply_event(
            &mut st,
            WorkerEvent::FileFailed {
                input: PathBuf::from("a.png"),
                error: "bad".into(),
            },
        );
        assert!(st.status.is_running());
        apply_event(&mut st, WorkerEvent::AllDone { done: 0, failed: 1 });
        assert!(matches!(&st.status, Status::Error(e) if e.contains("bad")));
    }

    #[test]
    fn settings_default_values() {
        let s = Settings::default();
        assert_eq!(s.model_id, "realesr-general-x4v3");
        assert_eq!(s.scale, Some(4));
        assert!(!s.use_width);
        assert_eq!(s.width, 1920);
        assert_eq!(s.format, "png");
        assert_eq!(s.quality, 90);
        assert_eq!(s.tile, 0);
        assert_eq!(s.gpu, "auto");
        assert!(!s.tta && !s.double && !s.overwrite && !s.show_nc_models);
        assert_eq!(s.output_dir, None);
        // The size of new users is what it was before the other choices came.
        assert_eq!(s.size_choice(), SizeChoice::Scale(4));
        assert!(!s.use_height && !s.use_model_scale);
        assert_eq!(s.sharpen, 0);
        assert_eq!(s.to_options().sharpen, 0);
    }

    #[test]
    fn settings_json_roundtrip() {
        let s = Settings {
            model_id: "x".into(),
            scale: Some(2),
            use_width: true,
            width: 800,
            use_height: true,
            height: 700,
            use_model_scale: true,
            sharpen: 35,
            format: "webp".into(),
            quality: 40,
            tile: 256,
            gpu: "cpu".into(),
            tta: true,
            double: true,
            overwrite: true,
            output_dir: Some(PathBuf::from("out")),
            show_nc_models: true,
            extend_enabled: true,
            extend_mode: ExtendMode::Percent,
            extend_left: 1.0,
            extend_top: 2.0,
            extend_right: 3.0,
            extend_bottom: 4.5,
            extend_linked: false,
            extend_aspect: (9, 16),
            extend_fill: "#102030".into(),
            extend_model: "migan-512-places2".into(),
            hub: HubFilters {
                scales: vec![2, 4],
                content: vec!["anime".into()],
                commercial_only: false,
                runnable_only: false,
                arch: Some("span".into()),
            },
        };
        let json = serde_json::to_string(&s).unwrap();
        assert_eq!(serde_json::from_str::<Settings>(&json).unwrap(), s);
    }

    #[test]
    fn settings_from_older_json_fill_missing_fields() {
        let s: Settings = serde_json::from_str(r#"{"scale":2}"#).unwrap();
        assert_eq!(s.scale, Some(2));
        assert_eq!(s.format, "png");
        // A file of 0.5, before the model's scale, the height and the sharpening.
        let old = r#"{"scale":3,"use_width":false,"width":1000,"quality":80}"#;
        let s: Settings = serde_json::from_str(old).unwrap();
        assert_eq!(s.size_choice(), SizeChoice::Scale(3));
        assert_eq!((s.height, s.sharpen), (1080, 0));
        let old = r#"{"scale":3,"use_width":true,"width":1000}"#;
        let s: Settings = serde_json::from_str(old).unwrap();
        assert_eq!(s.size_choice(), SizeChoice::Width(1000));
    }

    /// The whole settings file 0.5.0 writes, every field away from its default: nothing is lost,
    /// and the settings that came later are off.
    #[test]
    fn a_settings_file_of_0_5_0_loads_whole() {
        let old = r##"{"model_id":"4x-UltraSharp","scale":null,"use_width":true,"width":1000,
            "format":"jpg","quality":80,"tile":256,"gpu":"cpu","tta":true,"double":true,
            "overwrite":true,"output_dir":"out","show_nc_models":true,"extend_enabled":true,
            "extend_mode":"percent","extend_left":1.5,"extend_top":2.0,"extend_right":3.0,
            "extend_bottom":4.0,"extend_linked":false,"extend_aspect":[4,3],
            "extend_fill":"#102030","extend_model":"lama-manga","hub":{"scales":[1,4],
            "content":["anime"],"commercial_only":false,"runnable_only":false,"arch":"dat"}}"##;
        let s: Settings = serde_json::from_str(old).unwrap();
        assert_eq!(s.size_choice(), SizeChoice::Width(1000));
        // Written again, every old field has its old value, and only the new ones are added.
        let mut now = serde_json::to_value(&s).unwrap();
        let now = now.as_object_mut().unwrap();
        for (key, value) in [
            ("use_height", serde_json::json!(false)),
            ("height", serde_json::json!(1080)),
            ("use_model_scale", serde_json::json!(false)),
            ("sharpen", serde_json::json!(0)),
        ] {
            assert_eq!(now.remove(key), Some(value), "{key}");
        }
        let old: serde_json::Value = serde_json::from_str(old).unwrap();
        assert_eq!(now, old.as_object().unwrap());
    }

    #[test]
    fn each_size_choice_is_the_only_one_and_reaches_the_core() {
        let mut s = Settings::default();
        let opts = |s: &Settings| {
            let o = s.to_options();
            (o.output_scale, o.output_width, o.output_height)
        };
        // In an order that leaves each choice to be cleared by the next.
        for (size, want) in [
            (SizeChoice::Width(640), (None, Some(640), None)),
            (SizeChoice::Height(480), (None, None, Some(480))),
            (SizeChoice::Model, (None, None, None)),
            (SizeChoice::Scale(2), (Some(2), None, None)),
            (SizeChoice::Width(640), (None, Some(640), None)),
            (SizeChoice::None, (None, None, None)),
        ] {
            s.set_size(size);
            assert_eq!(s.size_choice(), size);
            assert_eq!(opts(&s), want, "{size:?}");
            assert_eq!(s.upscales(), size != SizeChoice::None);
            assert_eq!(s.extend_only().size_choice(), SizeChoice::None);
        }
        s.sharpen = 40;
        assert_eq!(s.to_options().sharpen, 40);
        s.sharpen = 200;
        assert_eq!(s.to_options().sharpen, 100);
    }

    #[test]
    fn the_models_own_scale_and_a_height_have_a_size_line() {
        let with = |size| {
            let mut s = Settings::default();
            s.set_size(size);
            s
        };
        let line = |s: &Settings, source, model| s.output_summary(source, model).unwrap().unwrap();
        let source = Some([1000, 800]);
        let mut model = with(SizeChoice::Model);
        assert_eq!(line(&model, source, Some(4)), "1000×800 to 4000×3200");
        assert_eq!(line(&model, source, Some(1)), "1000×800 to 1000×800");
        assert_eq!(line(&model, source, None), "1000×800 at the model's scale");
        assert_eq!(line(&model, None, Some(1)), "Each image 1×");
        assert_eq!(line(&model, None, None), "Each image at the model's scale");
        assert_eq!(model.resample_note(source, Some(4)), None);
        model.double = true;
        assert_eq!(line(&model, source, Some(2)), "1000×800 to 4000×3200");
        let height = with(SizeChoice::Height(400));
        assert_eq!(line(&height, source, Some(4)), "1000×800 to 500×400");
        assert_eq!(line(&height, None, Some(4)), "Each image 400 px high");
        let mut extend = with(SizeChoice::Model);
        extend.extend_enabled = true;
        extend.extend_left = 100.0;
        assert_eq!(
            line(&extend, source, Some(2)),
            "1000×800 to 1200×1000 to 2400×2000"
        );
        assert_eq!(line(&extend, None, Some(2)), "+100 px each side, then 2×");
        // A scale the core does not take is an error, not a size.
        let s = with(SizeChoice::Scale(9));
        assert!(s.output_summary(source, Some(4)).unwrap().is_err());
    }

    #[test]
    fn the_size_line_says_when_the_result_is_resampled() {
        let mut s = Settings::default();
        let source = Some([1000, 800]);
        let note = |s: &Settings, source, model| s.resample_note(source, model);
        // The model makes the size asked for, or its scale is not known.
        assert_eq!(note(&s, source, Some(4)), None);
        assert_eq!(note(&s, None, Some(4)), None);
        assert_eq!(note(&s, source, None), None);
        s.set_size(SizeChoice::Scale(2));
        let (short, long) = note(&s, source, Some(4)).unwrap();
        assert_eq!(short, "model 4×, resampled");
        assert_eq!(
            long,
            "The model produces 4× (4000×3200); the result is then resampled to 2000×1600."
        );
        let (short, long) = note(&s, None, Some(1)).unwrap();
        assert_eq!(short, "model 1×, resampled");
        assert_eq!(
            long,
            "The model produces 1×; each result is then resampled to 2×."
        );
        s.double = true;
        assert_eq!(note(&s, source, Some(4)).unwrap().0, "model 16×, resampled");
        s.double = false;
        // A width that is what the model makes needs no resampling.
        s.set_size(SizeChoice::Width(4000));
        assert_eq!(note(&s, source, Some(4)), None);
        // With an extension the canvas is what the model enlarges.
        s.extend_enabled = true;
        s.extend_left = 100.0;
        let (_, long) = note(&s, source, Some(4)).unwrap();
        assert!(long.contains("(4800×4000)"), "{long}");
        let st = AppState {
            source_size: source,
            ..AppState::default()
        };
        assert_eq!(
            st.size_line(&s, Some(4)).unwrap().unwrap(),
            "1000×800 to 1200×1000 to 4000×3333 · model 4×, resampled"
        );
        assert!(
            long.chars()
                .chain(short.chars())
                .all(|c| c.is_ascii() || c == '×'),
            "{long}"
        );
    }

    #[test]
    fn extend_settings_default_and_load_from_older_json() {
        let s: Settings = serde_json::from_str(r#"{"scale":2}"#).unwrap();
        assert!(!s.extend_enabled);
        assert_eq!(s.extend_mode, ExtendMode::Pixels);
        assert_eq!(
            [s.extend_left, s.extend_top, s.extend_right, s.extend_bottom],
            [64.0; 4]
        );
        assert!(s.extend_linked);
        assert_eq!(s.extend_aspect, (16, 9));
        assert_eq!(s.extend_fill, "ai");
        assert_eq!(s.extend_model, "lama-512");
        assert_eq!(s.to_extend_options(), Ok(None));
    }

    fn extending(mode: ExtendMode, sides: [f32; 4], fill: &str) -> Settings {
        let [l, t, r, b] = sides;
        Settings {
            extend_enabled: true,
            extend_mode: mode,
            extend_left: l,
            extend_top: t,
            extend_right: r,
            extend_bottom: b,
            extend_linked: false,
            extend_aspect: (4, 3),
            extend_fill: fill.into(),
            ..Settings::default()
        }
    }

    #[test]
    fn extend_settings_roundtrip_to_core_options() {
        let s = extending(ExtendMode::Pixels, [1.0, 2.4, 3.6, 0.0], "mirror");
        let json = serde_json::to_string(&s).unwrap();
        let back: Settings = serde_json::from_str(&json).unwrap();
        assert_eq!(back, s);
        assert_eq!(
            back.to_extend_options(),
            Ok(Some(ExtendOptions {
                margins: MarginSpec::Pixels(Margins {
                    left: 1,
                    top: 2,
                    right: 4,
                    bottom: 0
                }),
                fill: Fill::Mirror,
            }))
        );
        let s = extending(ExtendMode::Percent, [10.0, 0.0, 12.5, 5.0], "#FF8000");
        assert_eq!(
            s.to_extend_options(),
            Ok(Some(ExtendOptions {
                margins: MarginSpec::Percent {
                    left: 10.0,
                    top: 0.0,
                    right: 12.5,
                    bottom: 5.0
                },
                fill: Fill::Color([255, 128, 0]),
            }))
        );
        let s = extending(ExtendMode::Aspect, [0.0; 4], "ai");
        assert_eq!(
            s.to_extend_options(),
            Ok(Some(ExtendOptions {
                margins: MarginSpec::Aspect { w: 4, h: 3 },
                fill: Fill::Ai,
            }))
        );
        assert!(
            extending(ExtendMode::Pixels, [1.0; 4], "blur")
                .to_extend_options()
                .is_err()
        );
        // Linked sides all follow the left value.
        let mut s = extending(ExtendMode::Pixels, [8.0, 1.0, 2.0, 3.0], "edge");
        s.extend_linked = true;
        let Ok(Some(o)) = s.to_extend_options() else {
            panic!()
        };
        assert_eq!(
            o.margins,
            MarginSpec::Pixels(Margins {
                left: 8,
                top: 8,
                right: 8,
                bottom: 8
            })
        );
    }

    #[test]
    fn extend_summary_shows_sizes_rules_and_errors() {
        let mut s = extending(ExtendMode::Pixels, [200.0, 0.0, 200.0, 0.0], "ai");
        s.extend_linked = false;
        assert_eq!(
            s.extend_summary(Some([1200, 800]), Some(4)),
            Some(Ok("1200×800 to 1600×800 to 6400×3200".into()))
        );
        assert_eq!(
            s.extend_summary(None, Some(4)),
            Some(Ok("+200/0/200/0 px (L/T/R/B), then 4×".into()))
        );
        s.extend_linked = true;
        s.extend_left = 64.0;
        assert_eq!(
            s.extend_summary(None, Some(4)),
            Some(Ok("+64 px each side, then 4×".into()))
        );
        s.double = true;
        assert_eq!(
            s.extend_summary(None, Some(4)),
            Some(Ok("+64 px each side, then 16×".into()))
        );
        s.use_width = true;
        assert_eq!(
            s.extend_summary(Some([100, 100]), Some(4)),
            Some(Ok("100×100 to 228×228 to 1920×1920".into()))
        );
        assert_eq!(
            s.extend_summary(None, Some(4)),
            Some(Ok("+64 px each side, then 1920 px wide".into()))
        );
        let mut s = extending(ExtendMode::Percent, [12.5; 4], "ai");
        assert_eq!(
            s.extend_summary(None, Some(4)),
            Some(Ok("+12.5% each side, then 4×".into()))
        );
        s.extend_mode = ExtendMode::Aspect;
        assert_eq!(
            s.extend_summary(None, Some(4)),
            Some(Ok("grow to 4:3, then 4×".into()))
        );
        // Over the limits for this image: the core's reason, without the error-kind prefix.
        let s = extending(ExtendMode::Pixels, [500.0; 4], "ai");
        let Some(Err(e)) = s.extend_summary(Some([100, 100]), Some(4)) else {
            panic!()
        };
        assert!(e.starts_with("left margin 500 px exceeds"), "{e}");
        assert!(
            extending(ExtendMode::Pixels, [1.0; 4], "blur")
                .extend_summary(None, Some(4))
                .is_some_and(|r| r.is_err())
        );
        assert_eq!(
            Settings::default().extend_summary(Some([10, 10]), Some(4)),
            None
        );
    }

    #[test]
    fn source_size_comes_from_the_single_image_preview() {
        let mut st = AppState {
            mode: Some(Mode::Single(PathBuf::from("a.png"))),
            ..AppState::default()
        };
        st.note_preview(crate::worker::Which::Before, [30, 20]);
        assert_eq!(st.source_size, Some([30, 20]));
        st.note_preview(crate::worker::Which::After, [120, 80]);
        assert_eq!(st.source_size, Some([30, 20]));
        // A batch shows each file's preview: none of them is "the" source size.
        st.mode = Some(Mode::Batch(PathBuf::from("dir")));
        st.source_size = None;
        st.note_preview(crate::worker::Which::Before, [30, 20]);
        assert_eq!(st.source_size, None);
    }

    #[test]
    fn to_options_width_overrides_scale() {
        let mut st = Settings {
            tile: 128,
            tta: true,
            ..Settings::default()
        };
        let o = st.to_options();
        assert_eq!(o.output_scale, Some(4));
        assert_eq!(o.output_width, None);
        assert_eq!(o.tile_size, 128);
        assert!(o.tta);
        st.use_width = true;
        let o = st.to_options();
        assert_eq!(o.output_scale, None);
        assert_eq!(o.output_width, Some(1920));
    }

    #[test]
    fn scale_none_loads_saves_and_older_numbers_still_load() {
        let old: Settings = serde_json::from_str(r#"{"scale":3}"#).unwrap();
        assert_eq!(old.scale, Some(3));
        let missing: Settings = serde_json::from_str("{}").unwrap();
        assert_eq!(missing.scale, Some(4));
        let none = Settings {
            scale: None,
            ..Settings::default()
        };
        let json = serde_json::to_string(&none).unwrap();
        assert!(json.contains(r#""scale":null"#), "{json}");
        assert_eq!(serde_json::from_str::<Settings>(&json).unwrap(), none);
    }

    #[test]
    fn scale_none_upscales_only_with_a_custom_width() {
        let mut s = Settings {
            scale: None,
            ..Settings::default()
        };
        assert!(!s.upscales());
        assert_eq!(s.to_options().output_scale, None);
        assert_eq!(s.to_options().output_width, None);
        // A custom width overrides the scale, "None" included: the model runs, then the resize.
        s.use_width = true;
        assert!(s.upscales());
        assert_eq!(s.to_options().output_width, Some(1920));
        assert!(Settings::default().upscales());
    }

    #[test]
    fn extend_only_summary_ends_at_the_canvas() {
        let mut s = extending(ExtendMode::Pixels, [64.0; 4], "mirror");
        s.scale = None;
        s.double = true;
        assert_eq!(
            s.extend_summary(Some([100, 50]), Some(4)),
            Some(Ok("100×50 to 228×178".into()))
        );
        assert_eq!(
            s.extend_summary(None, Some(4)),
            Some(Ok("+64 px each side".into()))
        );
        s.use_width = true;
        assert_eq!(
            s.extend_summary(Some([100, 100]), Some(4)),
            Some(Ok("100×100 to 228×228 to 1920×1920".into()))
        );
    }

    #[test]
    fn start_is_blocked_with_nothing_to_do_or_a_bad_extension() {
        let mut s = Settings::default();
        assert_eq!(s.start_blocker(Some([10, 10])), None);
        s.scale = None;
        assert_eq!(
            s.start_blocker(None).as_deref(),
            Some("Turn on Extend canvas or choose a size")
        );
        s.extend_enabled = true;
        assert_eq!(s.start_blocker(Some([100, 100])), None);
        s.extend_left = 500.0;
        let why = s.start_blocker(Some([100, 100])).unwrap();
        assert!(
            why.starts_with("Extend canvas: left margin 500 px"),
            "{why}"
        );
        s.extend_enabled = false;
        s.use_width = true;
        assert_eq!(s.start_blocker(None), None);
    }

    /// The label with the scale the catalogue gives for the model.
    fn step_label(s: &Settings, registry: &Registry) -> String {
        super::step_label(s, registry, s.model_scale(registry))
    }

    fn catalogue() -> (tempfile::TempDir, Registry) {
        let d = tempfile::tempdir().unwrap();
        let reg = Registry::with_dir(d.path().to_path_buf());
        (d, reg)
    }

    #[test]
    fn step_labels_say_what_the_run_did() {
        let (_d, reg) = catalogue();
        assert_eq!(
            step_label(&Settings::default(), &reg),
            "Upscale 4× · Real-ESRGAN General v3 (fast)"
        );
        let mut s = extending(ExtendMode::Pixels, [128.0; 4], "ai");
        s.extend_linked = true;
        assert_eq!(step_label(&s, &reg), "Extend +128 px · LaMa (512) · 4×");
        s.double = true;
        assert_eq!(step_label(&s, &reg), "Extend +128 px · LaMa (512) · 16×");
        let mut s = extending(ExtendMode::Percent, [10.0; 4], "mirror");
        s.scale = None;
        assert_eq!(step_label(&s, &reg), "Extend +10% · Mirror");
        s.extend_mode = ExtendMode::Pixels;
        s.extend_fill = "#FF8000".into();
        s.extend_left = 1.0;
        assert_eq!(
            step_label(&s, &reg),
            "Extend +1/10/10/10 px · Colour #ff8000"
        );
        s.extend_mode = ExtendMode::Aspect;
        s.use_width = true;
        assert_eq!(
            step_label(&s, &reg),
            "Extend to 4:3 · Colour #ff8000 · 1920 px wide"
        );
        let custom = Settings {
            model_id: "C:/models/my model.onnx".into(),
            scale: Some(2),
            ..Settings::default()
        };
        assert_eq!(step_label(&custom, &reg), "Upscale 2× · my model");
        // The model's own scale: from the catalogue, or from the loaded file when there is one.
        let mut own = Settings::default();
        own.set_size(SizeChoice::Model);
        own.sharpen = 30;
        assert_eq!(
            step_label(&own, &reg),
            "Upscale 4× · Real-ESRGAN General v3 (fast) · sharpen 30"
        );
        own.model_id = custom.model_id.clone();
        own.sharpen = 0;
        assert_eq!(
            super::step_label(&own, &reg, Some(1)),
            "Upscale 1× · my model"
        );
        own.set_size(SizeChoice::Height(700));
        assert_eq!(step_label(&own, &reg), "Upscale 700 px high · my model");
        // Only characters the app's fonts have.
        for label in [step_label(&s, &reg), step_label(&custom, &reg)] {
            assert!(
                label.chars().all(|c| c.is_ascii() || "×·…".contains(c)),
                "{label}"
            );
        }
    }

    #[test]
    fn fill_settings_read_back_as_the_same_fill() {
        for fill in [
            Fill::Ai,
            Fill::Mirror,
            Fill::Edge,
            Fill::Transparent,
            Fill::Color([1, 0xab, 0xff]),
        ] {
            assert_eq!(Fill::parse(&fill_setting(&fill)), Ok(fill));
        }
    }

    #[test]
    fn fill_titles_name_the_fill_or_its_model() {
        let (_d, reg) = catalogue();
        let mut s = Settings::default();
        assert_eq!(fill_title(&s, &reg), "LaMa (512)");
        s.extend_model = "migan-512-places2".into();
        assert_eq!(fill_title(&s, &reg), "MI-GAN Places2 (512, fast)");
        s.extend_fill = "edge".into();
        assert_eq!(fill_title(&s, &reg), "Edge pixels");
        s.extend_fill = "plaid".into();
        assert_eq!(fill_title(&s, &reg), "?");
    }

    #[test]
    fn fill_choices_change_only_the_fill() {
        let base = extending(ExtendMode::Pixels, [8.0; 4], "ai");
        let s = FillChoice::Plain(Fill::Mirror).apply(&base);
        assert_eq!(s.extend_fill, "mirror");
        assert_eq!(
            Settings {
                extend_fill: "ai".into(),
                ..s.clone()
            },
            base
        );
        let s = FillChoice::Ai("migan-512-places2".into()).apply(&base);
        assert_eq!(
            (s.extend_fill.as_str(), s.extend_model.as_str()),
            ("ai", "migan-512-places2")
        );
        let s = FillChoice::Plain(Fill::Ai).apply(&base);
        assert_eq!(s, base, "the AI fill with the settings' own model");
    }

    fn step(n: usize) -> Step {
        Step {
            input: PathBuf::from(format!("in{n}.png")),
            output: PathBuf::from(format!("out{n}.png")),
            settings: Settings::default(),
            source_size: [10, 10],
            result_size: [40, 40],
            margins: Margins::default(),
            label: format!("step {n}"),
        }
    }

    fn labels(h: &History) -> Vec<&str> {
        h.steps().iter().map(|s| s.label.as_str()).collect()
    }

    #[test]
    fn history_push_back_forward_and_go() {
        let mut h = History::default();
        assert_eq!((h.current(), h.at()), (None, None));
        assert!(!h.can_back() && !h.can_forward());
        assert_eq!(h.back(), None);
        assert_eq!(h.forward(), None);
        for n in 0..3 {
            h.push(step(n));
        }
        assert_eq!(h.at(), Some(2));
        assert!(h.can_back() && !h.can_forward());
        assert_eq!(h.forward(), None);
        assert_eq!(h.back().map(|s| s.label.as_str()), Some("step 1"));
        assert_eq!(h.back().map(|s| s.label.as_str()), Some("step 0"));
        assert_eq!(h.back(), None);
        assert_eq!(h.at(), Some(0));
        assert_eq!(h.forward().map(|s| s.label.as_str()), Some("step 1"));
        assert!(h.can_back() && h.can_forward());
        // A new result goes after the last step, wherever the cursor is, and becomes current.
        h.push(step(3));
        assert_eq!(labels(&h), ["step 0", "step 1", "step 2", "step 3"]);
        assert_eq!(h.at(), Some(3));
        assert_eq!(h.go(1).map(|s| s.label.as_str()), Some("step 1"));
        assert_eq!(h.go(9), None);
        assert_eq!(h.current().map(|s| s.label.as_str()), Some("step 1"));
        assert_eq!(h.use_as_input(2), Some(Path::new("out2.png")));
        assert_eq!(h.use_as_input(9), None);
    }

    #[test]
    fn leaving_the_history_keeps_the_cursor_and_back_shows_it_again() {
        let mut h = History::default();
        assert_eq!(h.shown(), None);
        for n in 0..3 {
            h.push(step(n));
        }
        h.go(1);
        assert_eq!(h.shown(), Some(1));
        h.leave();
        assert_eq!(h.shown(), None);
        assert_eq!(h.at(), Some(1));
        // Back shows the cursor's step again, not the one before it.
        assert!(h.can_back());
        assert_eq!(h.back().map(|s| s.label.clone()), Some("step 1".into()));
        assert_eq!(h.shown(), Some(1));
        // Forward goes on to the next step when there is one.
        h.leave();
        assert!(h.can_forward());
        h.forward();
        assert_eq!(h.shown(), Some(2));
        h.leave();
        assert!(!h.can_forward());
        assert!(h.forward().is_none());
        assert_eq!(h.shown(), None);
        // Left at the first step, Back is still there: it shows that step.
        h.go(0);
        assert!(!h.can_back());
        h.leave();
        assert!(h.can_back());
        assert_eq!(h.back().map(|s| s.label.clone()), Some("step 0".into()));
        // A new result is shown; a click on a step shows it.
        h.leave();
        h.push(step(3));
        assert_eq!(h.shown(), Some(3));
        h.leave();
        h.go(2);
        assert_eq!(h.shown(), Some(2));
        // Removing keeps "away"; the last removed leaves nothing shown.
        h.leave();
        h.remove(2);
        assert_eq!(h.shown(), None);
        for _ in 0..3 {
            h.remove(0);
        }
        assert_eq!((h.at(), h.shown()), (None, None));
        assert!(!h.can_back());
    }

    #[test]
    fn history_keeps_the_last_thirty_steps() {
        let mut h = History::default();
        for n in 0..HISTORY_LIMIT + 2 {
            h.push(step(n));
        }
        assert_eq!(h.steps().len(), HISTORY_LIMIT);
        assert_eq!(h.steps()[0].label, "step 2");
        assert_eq!(h.at(), Some(HISTORY_LIMIT - 1));
        assert_eq!(
            h.current().map(|s| s.label.clone()),
            Some(format!("step {}", HISTORY_LIMIT + 1))
        );
    }

    #[test]
    fn history_push_at_the_cap_with_the_cursor_back_goes_to_the_new_step() {
        let mut h = History::default();
        for n in 0..HISTORY_LIMIT {
            h.push(step(n));
        }
        h.go(5);
        h.push(step(99));
        assert_eq!(h.steps().len(), HISTORY_LIMIT);
        assert_eq!(h.steps()[0].label, "step 1");
        assert_eq!(h.at(), Some(HISTORY_LIMIT - 1));
        assert_eq!(h.current().map(|s| s.label.as_str()), Some("step 99"));
    }

    #[test]
    fn history_remove_keeps_the_cursor_on_its_step() {
        let mut h = History::default();
        for n in 0..4 {
            h.push(step(n));
        }
        h.go(2);
        // Before the cursor: the cursor follows its step.
        assert_eq!(h.remove(0).map(|s| s.label), Some("step 0".into()));
        assert_eq!(h.current().map(|s| s.label.as_str()), Some("step 2"));
        // After the cursor: nothing moves.
        h.remove(2);
        assert_eq!(h.current().map(|s| s.label.as_str()), Some("step 2"));
        assert_eq!(labels(&h), ["step 1", "step 2"]);
        // The current one, last: the previous step.
        h.remove(1);
        assert_eq!(h.current().map(|s| s.label.as_str()), Some("step 1"));
        assert_eq!(h.remove(5), None);
        h.push(step(7));
        h.go(0);
        // The current one, not last: the next step.
        h.remove(0);
        assert_eq!(h.current().map(|s| s.label.as_str()), Some("step 7"));
        h.remove(0);
        assert_eq!((h.current(), h.at()), (None, None));
        assert!(!h.can_back() && !h.can_forward());
    }

    #[test]
    fn removing_a_step_leaves_its_files() {
        let d = tempfile::tempdir().unwrap();
        let out = d.path().join("out.png");
        std::fs::write(&out, b"x").unwrap();
        let mut h = History::default();
        h.push(Step {
            output: out.clone(),
            ..step(0)
        });
        h.remove(0);
        assert!(out.is_file());
    }

    #[test]
    fn file_done_with_a_step_adds_it_to_the_history() {
        let mut st = AppState::default();
        apply_event(
            &mut st,
            WorkerEvent::FileDone {
                output: PathBuf::from("out0.png"),
                step: Some(Box::new(step(0))),
            },
        );
        assert_eq!(labels(&st.history), ["step 0"]);
        assert_eq!(st.last_result, Some(PathBuf::from("out0.png")));
        // A folder file carries no step.
        apply_event(
            &mut st,
            WorkerEvent::FileDone {
                output: PathBuf::from("b.png"),
                step: None,
            },
        );
        assert_eq!(st.history.steps().len(), 1);
        // Failures and stops add nothing.
        apply_event(
            &mut st,
            WorkerEvent::FileFailed {
                input: PathBuf::from("a.png"),
                error: "bad".into(),
            },
        );
        apply_event(
            &mut st,
            WorkerEvent::Stopped {
                done: 0,
                total: 1,
                failed: 0,
            },
        );
        apply_event(&mut st, WorkerEvent::Error("boom".into()));
        assert_eq!(st.history.steps().len(), 1);
    }

    #[test]
    fn extend_only_drops_the_upscale_and_keeps_the_extension() {
        let mut s = extending(ExtendMode::Pixels, [64.0; 4], "mirror");
        s.scale = Some(4);
        s.use_width = true;
        s.double = true;
        let only = s.extend_only();
        assert!(!only.upscales());
        assert!(!only.double);
        assert_eq!(
            Settings {
                scale: s.scale,
                use_width: true,
                double: true,
                ..only.clone()
            },
            s
        );
        assert_eq!(s.extend_blocker(Some([256, 192])), None);
        // An extension that cannot be made blocks it, as it blocks Start.
        let huge = extending(ExtendMode::Pixels, [100_000.0; 4], "mirror");
        assert_eq!(
            huge.extend_blocker(Some([256, 192])),
            huge.start_blocker(Some([256, 192]))
        );
        assert!(huge.extend_blocker(Some([256, 192])).is_some());
        // Nothing to do with Extend off, whatever the scale.
        let off = Settings::default();
        assert_eq!(
            off.extend_blocker(None).as_deref(),
            Some("Turn on Extend canvas")
        );
    }

    #[test]
    fn restore_settings_brings_back_the_run_and_keeps_window_preferences() {
        let mut st = AppState::default();
        let mut made = extending(ExtendMode::Percent, [5.0; 4], "edge");
        made.scale = None;
        made.show_nc_models = true;
        st.history.push(Step {
            settings: made.clone(),
            ..step(0)
        });
        st.settings.hub.commercial_only = false;
        let restored = st.restore_settings(0).unwrap();
        assert_eq!(restored.extend_fill, "edge");
        assert_eq!(restored.scale, None);
        assert!(!restored.hub.commercial_only && !restored.show_nc_models);
        assert_eq!(st.restore_settings(1), None);
    }

    #[test]
    fn with_extend_of_takes_the_steps_extension_and_nothing_else() {
        let mut step = extending(ExtendMode::Percent, [5.0, 6.0, 7.0, 8.0], "ai");
        step.extend_linked = false;
        step.extend_aspect = (4, 3);
        step.extend_model = "migan-512-places2".into();
        step.scale = None;
        step.format = "webp".into();
        step.model_id = "realesrgan-x4plus".into();
        let now = Settings {
            extend_enabled: true,
            extend_fill: "mirror".into(),
            scale: Some(2),
            ..Settings::default()
        };
        let s = with_extend_of(&now, &step);
        assert_eq!(s.extend_mode, ExtendMode::Percent);
        assert_eq!(s.extend_sides(), [5.0, 6.0, 7.0, 8.0]);
        assert!(!s.extend_linked);
        assert_eq!(s.extend_aspect, (4, 3));
        assert_eq!(s.extend_fill, "ai");
        assert_eq!(s.extend_model, "migan-512-places2");
        // The rest is the sidebar's.
        assert!(s.extend_enabled);
        assert_eq!(s.scale, Some(2));
        assert_eq!(s.format, "png");
        assert_eq!(s.model_id, now.model_id);
        // A step that did not extend gives nothing.
        let upscaled = Settings {
            extend_fill: "edge".into(),
            ..Settings::default()
        };
        assert_eq!(with_extend_of(&now, &upscaled), now);
    }

    #[test]
    fn the_end_of_a_run_says_what_was_saved() {
        let end = |done, failed| {
            let mut st = AppState::default();
            apply_event(
                &mut st,
                WorkerEvent::FileDone {
                    output: PathBuf::from("a/b/cat_4x.png"),
                    step: None,
                },
            );
            apply_event(&mut st, WorkerEvent::AllDone { done, failed })
                .unwrap()
                .text
        };
        assert_eq!(end(1, 0), "Saved cat_4x.png");
        assert_eq!(end(3, 0), "Saved 3 images");
        assert_eq!(end(2, 1), "2 saved, 1 failed");
    }

    #[test]
    fn a_failed_file_toasts_its_name_and_logs_its_path() {
        let mut st = AppState::default();
        let input = Path::new("some").join("folder").join("a.png");
        let toast = apply_event(
            &mut st,
            WorkerEvent::FileFailed {
                input: input.clone(),
                error: "bad".into(),
            },
        )
        .unwrap();
        assert_eq!(toast.text, "a.png: bad");
        assert_eq!(st.log, [format!("{}: bad", input.display())]);
    }

    #[test]
    fn output_summary_says_the_result_size() {
        let s = Settings::default();
        let line = |s: &Settings, source| s.output_summary(source, Some(4)).map(Result::unwrap);
        let source = Some([1200, 800]);
        assert_eq!(line(&s, source).unwrap(), "1200×800 to 4800×3200");
        assert_eq!(line(&s, None).unwrap(), "Each image 4×");
        let double = Settings {
            scale: Some(2),
            double: true,
            ..s.clone()
        };
        assert_eq!(line(&double, source).unwrap(), "1200×800 to 4800×3200");
        assert_eq!(line(&double, None).unwrap(), "Each image 4×");
        let width = Settings {
            use_width: true,
            width: 600,
            ..s.clone()
        };
        assert_eq!(line(&width, source).unwrap(), "1200×800 to 600×400");
        assert_eq!(line(&width, None).unwrap(), "Each image 600 px wide");
        let nothing = Settings {
            scale: None,
            ..s.clone()
        };
        assert_eq!(line(&nothing, source), None);
        assert_eq!(line(&nothing, None), None);
        let extending = Settings {
            extend_enabled: true,
            ..s
        };
        assert_eq!(
            extending.output_summary(source, Some(4)),
            extending.extend_summary(source, Some(4))
        );
        assert!(extending.output_summary(source, Some(4)).is_some());
    }

    #[test]
    fn overall_progress_never_goes_back_within_a_run() {
        let mut st = AppState::default();
        assert_eq!(st.overall_progress(), None);
        let progress = |st: &mut AppState, file, files, percent, phase: &str| {
            apply_event(
                st,
                WorkerEvent::Progress {
                    file,
                    files,
                    percent,
                    phase: phase.into(),
                },
            );
            st.overall_progress().unwrap()
        };
        assert_eq!(progress(&mut st, 0, 2, 50.0, "Extending"), 0.25);
        // Upscaling counts its own tiles from zero: the raw value goes back, the shown one not.
        assert_eq!(progress(&mut st, 0, 2, 0.0, "Upscaling"), 0.25);
        assert_eq!(st.status.overall(), Some(0.0));
        assert_eq!(progress(&mut st, 1, 2, 50.0, "Upscaling"), 0.75);
        apply_event(&mut st, WorkerEvent::AllDone { done: 2, failed: 0 });
        assert_eq!(st.progress_floor, 0.0);
        assert_eq!(st.overall_progress(), None);
        // The next run starts low again.
        assert_eq!(progress(&mut st, 0, 1, 10.0, "Upscaling"), 0.1);
    }

    #[test]
    fn upscaling_an_extended_image_counts_from_zero() {
        for prefix in ["", "Fill 1 of 2: "] {
            let mut st = AppState::default();
            let mut progress = |percent, phase: &str| {
                apply_event(
                    &mut st,
                    WorkerEvent::Progress {
                        file: 0,
                        files: 1,
                        percent,
                        phase: format!("{prefix}{phase}"),
                    },
                );
                st.overall_progress().unwrap()
            };
            assert_eq!(progress(100.0, "Extending"), 1.0);
            assert_eq!(progress(0.0, "Upscaling"), 0.0);
            assert_eq!(progress(30.0, "Upscaling"), 0.3);
            assert_eq!(progress(0.0, "Upscaling"), 0.3);
            assert_eq!(progress(100.0, "Saving"), 1.0);
        }
    }

    #[test]
    fn each_fill_of_a_queue_counts_from_zero() {
        let mut st = AppState::default();
        let mut progress = |percent, phase: &str| {
            apply_event(
                &mut st,
                WorkerEvent::Progress {
                    file: 0,
                    files: 1,
                    percent,
                    phase: phase.into(),
                },
            );
            st.overall_progress().unwrap()
        };
        assert_eq!(progress(100.0, "Fill 1 of 2: Saving"), 1.0);
        assert_eq!(progress(0.0, "Fill 2 of 2: Loading image"), 0.0);
        assert_eq!(progress(40.0, "Fill 2 of 2: Upscaling"), 0.4);
        assert_eq!(progress(0.0, "Fill 2 of 2: Saving"), 0.4);
    }

    #[test]
    fn a_download_has_a_fraction_once_its_size_is_known() {
        let downloading = |done, total| Status::Downloading { done, total }.overall();
        assert_eq!(downloading(1, 4), Some(0.25));
        assert_eq!(downloading(1, 0), None);
        assert_eq!(Status::Idle.overall(), None);
    }

    #[test]
    fn eta_waits_for_enough_to_go_by() {
        assert_eq!(eta_text(2.9, 0.5), None);
        assert_eq!(eta_text(10.0, 0.04), None);
        let eta = |elapsed, fraction| eta_text(elapsed, fraction).unwrap();
        assert_eq!(eta(10.0, 0.5), "about 10 s left");
        assert_eq!(eta(12.0, 0.5), "about 10 s left");
        assert_eq!(eta(13.0, 0.5), "about 15 s left");
        assert_eq!(eta(10.0, 1.0), "about 5 s left");
        assert_eq!(eta(58.0, 0.5), "about 1 min left");
        assert_eq!(eta(60.0, 0.25), "about 3 min left");
    }

    #[test]
    fn a_pasted_image_saves_next_to_nothing_temporary() {
        let pasted = std::env::temp_dir().join("scaleup-paste-1.png");
        let mut st = Settings::default();
        assert_eq!(st.output_dir_for(&pasted), paste::results_dir());
        // A folder below the temp folder is an ordinary folder.
        let below = std::env::temp_dir().join("work").join("a.png");
        assert_eq!(st.output_dir_for(&below), std::env::temp_dir().join("work"));
        st.output_dir = Some(PathBuf::from("out"));
        assert_eq!(st.output_dir_for(&pasted), PathBuf::from("out"));
    }

    #[test]
    fn output_dir_defaults_to_input_parent() {
        let mut st = Settings::default();
        assert_eq!(
            st.output_dir_for(Path::new("a/b/c.png")),
            PathBuf::from("a/b")
        );
        st.output_dir = Some(PathBuf::from("out"));
        assert_eq!(
            st.output_dir_for(Path::new("a/b/c.png")),
            PathBuf::from("out")
        );
    }
}
