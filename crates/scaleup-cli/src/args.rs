//! Command line definition, compatible with the `upscayl-bin` short flags.

use std::path::PathBuf;

use clap::{ArgGroup, Args, Parser, Subcommand, ValueEnum};
use scaleup_core::{DevicePreference, ExtendOptions, Fill, MarginSpec};

#[derive(Parser, Debug)]
#[command(
    name = "scaleup",
    version,
    about = "AI image upscaler",
    subcommand_negates_reqs = true
)]
pub struct Cli {
    #[command(subcommand)]
    pub cmd: Option<Cmd>,
    /// Bare `scaleup -i .. -o ..` is the same as `scaleup upscale`. The halves are separate: clap
    /// tests an optional flattened struct by its own args, and `opts` has only defaulted ones.
    #[command(flatten)]
    pub common: Option<CommonArgs>,
    #[command(flatten)]
    pub opts: UpscaleOpts,
}

#[derive(Subcommand, Debug)]
pub enum Cmd {
    /// Upscale an image or a folder of images
    Upscale(Box<UpscaleArgs>),
    /// Add canvas around an image or a folder of images, without upscaling
    #[command(mut_arg("extend", |a| a.required_unless_present("aspect")))]
    Extend(Box<ExtendArgs>),
    /// List, inspect and download models
    Models {
        #[command(subcommand)]
        cmd: ModelsCmd,
    },
    /// Find, install and import models from OpenModelDB
    Hub {
        #[command(subcommand)]
        cmd: HubCmd,
    },
    /// List the devices inference can run on
    Devices,
}

#[derive(Subcommand, Debug)]
pub enum HubCmd {
    /// Search the OpenModelDB catalogue (all models matching the filters when no text is given)
    Search {
        /// Words to look for in id, name, description, tags and authors
        text: Option<String>,
        /// Only models with this scale
        #[arg(long)]
        scale: Option<u32>,
        /// Only models with this tag (repeat for several)
        #[arg(long)]
        tag: Vec<String>,
        /// Only models of this architecture (for example esrgan, compact, span)
        #[arg(long)]
        arch: Option<String>,
        /// Only models whose license allows commercial use
        #[arg(long)]
        commercial: bool,
        /// Only models that are installed or can be installed on this machine
        #[arg(long)]
        runnable: bool,
        /// Fetch the catalogue again even if the cached one is recent
        #[arg(long)]
        refresh: bool,
        /// Rows to show
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// Everything the catalogue knows about one model
    Info { id: String },
    /// Download a model, verify it and add it to the model list
    Install {
        id: String,
        /// Use this resource of the model (index shown by `hub info`) instead of the automatic choice
        #[arg(long)]
        resource: Option<usize>,
        /// Download the PyTorch file and convert it to ONNX with Python (spandrel, torch, onnx)
        #[arg(long)]
        convert: bool,
    },
    /// Add a model file downloaded by hand
    Import { id: String, file: PathBuf },
    /// Delete an installed model
    Remove { id: String },
    /// Suggest models for an image type and goal
    Recommend {
        /// photo, anime, cartoon, pixel-art, game-textures, text, cgi, ai-generated, faces or any
        #[arg(long, default_value = "any")]
        content: String,
        /// upscale, restore, denoise, dejpeg, deblur or any
        #[arg(long, default_value = "upscale")]
        goal: String,
        /// Only models with this scale
        #[arg(long)]
        scale: Option<u32>,
        /// fastest, balanced or quality
        #[arg(long, default_value = "balanced")]
        speed: String,
        /// Only models whose license allows commercial use
        #[arg(long)]
        commercial: bool,
        /// How many models to suggest
        #[arg(short = 'n', long = "count", default_value_t = 5)]
        n: usize,
    },
    /// Fetch the OpenModelDB catalogue again
    Refresh,
}

/// Which catalogue models `models list` shows.
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum KindFilter {
    Upscale,
    Inpaint,
    All,
}

#[derive(Subcommand, Debug)]
pub enum ModelsCmd {
    /// Table of catalogue models
    List {
        /// Which models: upscale, inpaint (for --extend-model) or all
        #[arg(long, value_enum, default_value_t = KindFilter::Upscale)]
        kind: KindFilter,
    },
    /// Details and license of one model
    Info { id: String },
    /// Download a model (verified against its sha256)
    Download { id: String },
    /// Print where the model file lives (or would live)
    Path { id: String },
    /// Copy a folder of ncnn .param/.bin pairs into the models folder and list them
    Import { dir: PathBuf },
    /// Convert a PyTorch checkpoint (.pth or .safetensors) to ONNX with Python and list it
    Convert {
        file: PathBuf,
        /// Folder for the ONNX file (default: the models folder)
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

/// Input, output and run-wide flags shared by `upscale` and `extend`.
#[derive(Args, Debug, Clone)]
pub struct CommonArgs {
    /// Input image or folder
    #[arg(short = 'i', long)]
    pub input: PathBuf,
    /// Output file or folder
    #[arg(short = 'o', long)]
    pub output: PathBuf,
    /// Models directory
    #[arg(short = 'm', long)]
    pub models_dir: Option<PathBuf>,
    /// Output format: png, jpg or webp (default: output extension, else png)
    #[arg(short = 'f', long)]
    pub format: Option<String>,
    /// Quality 0..100 for jpg; PNG compression level
    #[arg(short = 'c', long, default_value_t = 90, value_parser = clap::value_parser!(u8).range(0..=100))]
    pub quality: u8,
    /// Device: auto, cpu or a GPU index
    #[arg(short = 'g', long, default_value = "auto", value_parser = validate_gpu)]
    pub gpu: String,
    /// Replace existing output files
    #[arg(long)]
    pub overwrite: bool,
    /// Files processed in parallel in folder mode
    #[arg(long, default_value_t = 1, value_parser = parse_jobs)]
    pub jobs: usize,
    /// Print phases and device information
    #[arg(short = 'v', long)]
    pub verbose: bool,
    /// One JSON object per line on stderr
    #[arg(long)]
    pub json: bool,
}

/// Canvas extension flags, shared by `upscale` (optional) and `extend` (one of the first two required).
#[derive(Args, Debug, Clone)]
#[command(group(ArgGroup::new("canvas").args(["extend", "aspect"]).multiple(false)))]
pub struct CanvasArgs {
    /// Add canvas: 64 (all sides), l,t,r,b, 20% or l%,t%,r%,b%, in source pixels or percent
    #[arg(long, value_parser = parse_extend, value_name = "SPEC")]
    pub extend: Option<MarginSpec>,
    /// Grow, centred, to this aspect ratio (W:H, for example 16:9); never crops
    #[arg(long, value_parser = parse_aspect, value_name = "W:H")]
    pub aspect: Option<MarginSpec>,
    /// What fills the new canvas: ai, mirror, edge, transparent or #rrggbb [default: ai]
    #[arg(long, value_parser = Fill::parse, requires = "canvas", value_name = "FILL")]
    pub extend_fill: Option<Fill>,
    /// Inpainting model for the ai fill: catalogue id or path to an .onnx file [default: lama-512]
    #[arg(long, requires = "canvas", value_name = "ID|PATH")]
    pub extend_model: Option<String>,
}

impl CanvasArgs {
    /// The requested extension, if any.
    pub fn options(&self) -> Option<ExtendOptions> {
        let margins = self.extend.clone().or_else(|| self.aspect.clone())?;
        Some(ExtendOptions {
            margins,
            fill: self.extend_fill.clone().unwrap_or(Fill::Ai),
        })
    }

    pub fn model(&self) -> &str {
        self.extend_model.as_deref().unwrap_or(DEFAULT_EXTEND_MODEL)
    }
}

pub const DEFAULT_EXTEND_MODEL: &str = "lama-512";

/// `scaleup upscale`: the shared flags plus the upscaling and canvas flags.
#[derive(Args, Debug, Clone)]
pub struct UpscaleArgs {
    #[command(flatten)]
    pub common: CommonArgs,
    #[command(flatten)]
    pub opts: UpscaleOpts,
}

#[derive(Args, Debug, Clone)]
pub struct UpscaleOpts {
    /// Model id from the catalogue, or path to an .onnx file
    #[arg(short = 'n', long, default_value = "realesr-general-x4v3")]
    pub model: String,
    /// Output scale 2..4 (default: the model's own scale, 1x models included)
    #[arg(short = 's', long, value_parser = clap::value_parser!(u32).range(2..=4))]
    pub scale: Option<u32>,
    /// Output width in pixels, the height follows (overrides -s)
    #[arg(short = 'w', long, value_parser = clap::value_parser!(u32).range(1..))]
    pub width: Option<u32>,
    /// Output height in pixels, the width follows (overrides -s; not with -w)
    #[arg(long, conflicts_with = "width", value_parser = clap::value_parser!(u32).range(1..))]
    pub height: Option<u32>,
    /// Tile size, 0 = automatic, otherwise at least 32
    #[arg(short = 't', long, default_value_t = 0, value_parser = parse_tile)]
    pub tile: u32,
    /// Pixels of context around each tile, capped at a quarter tile (default: what the model asks for)
    #[arg(long)]
    pub tile_overlap: Option<u32>,
    /// Test-time augmentation (8x slower, slightly better)
    #[arg(short = 'x', long)]
    pub tta: bool,
    /// Run the model twice
    #[arg(long)]
    pub double: bool,
    /// Sharpen the result, 0 (off) to 100
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u8).range(0..=100))]
    pub sharpen: u8,
    #[command(flatten)]
    pub canvas: CanvasArgs,
    /// Accepted for upscayl-bin compatibility, ignored
    #[arg(short = 'z', long = "model-scale")]
    pub model_scale: Option<u32>,
    /// upscayl-bin `load:proc:save` thread counts; accepted and ignored
    #[arg(short = 'j', long)]
    pub threads: Option<String>,
}

/// `scaleup extend`: add canvas, no upscaling.
#[derive(Args, Debug, Clone)]
pub struct ExtendArgs {
    #[command(flatten)]
    pub common: CommonArgs,
    #[command(flatten)]
    pub canvas: CanvasArgs,
}

fn parse_extend(s: &str) -> Result<MarginSpec, String> {
    match MarginSpec::parse(s)? {
        MarginSpec::Aspect { .. } => Err(format!(
            "'{s}' is an aspect ratio; use --aspect {s}. --extend takes 64, l,t,r,b, 20% or l%,t%,r%,b%"
        )),
        spec => Ok(spec),
    }
}

fn parse_aspect(s: &str) -> Result<MarginSpec, String> {
    match MarginSpec::parse(s) {
        Ok(spec @ MarginSpec::Aspect { .. }) => Ok(spec),
        Ok(_) => Err(format!(
            "'{s}' is not an aspect ratio; --aspect takes W:H, for example 16:9 (margins go to --extend)"
        )),
        Err(e) if s.contains(':') => Err(e),
        Err(_) => Err(format!(
            "'{s}' is not an aspect ratio; --aspect takes W:H, for example 16:9"
        )),
    }
}

fn parse_jobs(s: &str) -> Result<usize, String> {
    match s.parse::<usize>() {
        Ok(n) if n >= 1 => Ok(n),
        _ => Err(format!("'{s}' is not a positive number")),
    }
}

fn parse_tile(s: &str) -> Result<u32, String> {
    let t: u32 = s.parse().map_err(|_| format!("'{s}' is not a number"))?;
    if t == 0 || t >= 32 {
        Ok(t)
    } else {
        Err("tile size must be 0 (auto) or at least 32".into())
    }
}

fn validate_gpu(s: &str) -> Result<String, String> {
    parse_gpu(s).map(|_| s.to_string())
}

/// `auto`, `cpu` or a single digit GPU index.
pub fn parse_gpu(s: &str) -> Result<DevicePreference, String> {
    DevicePreference::parse(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_gpu_cases() {
        assert_eq!(parse_gpu("auto"), Ok(DevicePreference::Auto));
        assert_eq!(parse_gpu("CPU"), Ok(DevicePreference::Cpu));
        assert_eq!(parse_gpu("0"), Ok(DevicePreference::Gpu(0)));
        assert_eq!(parse_gpu("9"), Ok(DevicePreference::Gpu(9)));
        assert_eq!(parse_gpu("vk:1"), Ok(DevicePreference::Vulkan(1)));
        assert!(parse_gpu("10").is_err());
        assert!(parse_gpu("bogus").is_err());
        assert!(parse_gpu("").is_err());
    }

    #[test]
    fn tile_rules() {
        assert_eq!(parse_tile("0"), Ok(0));
        assert_eq!(parse_tile("32"), Ok(32));
        assert!(parse_tile("16").is_err());
        assert!(parse_tile("x").is_err());
    }
}
