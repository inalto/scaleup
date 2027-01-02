//! ONNX Runtime backend: the only FFI boundary in the crate.
//!
//! Execution providers are tried in the spec's "GPU policy" order and the first one that registers
//! wins: Windows CUDA → DirectML → CPU, Linux CUDA → CPU, macOS CoreML → CPU.

use std::path::Path;
use std::sync::{Mutex, OnceLock};

use ::ort::environment::Environment;
use ::ort::session::Session;
use ::ort::session::builder::SessionBuilder;
use ::ort::value::{TensorElementType, TensorRef, ValueType};
use half::f16;

use crate::backend::{Backend, DeviceInfo, DeviceKind, DevicePreference, Model};
use crate::hub::guard::{Element, InputInfo};
use crate::image32::Image32;
use crate::{Result, ScaleUpError};

pub(crate) fn backend_err(e: impl std::fmt::Display) -> ScaleUpError {
    ScaleUpError::Backend(e.to_string())
}

/// The process-wide ONNX Runtime environment. ORT allows only one per process, so concurrent first
/// callers block on a single initialisation (and share its error, if any).
fn environment() -> Result<&'static Environment> {
    static ENV: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();
    ENV.get_or_init(|| {
        ::ort::init()
            .with_name("scaleup")
            .build()
            .map_err(|e| e.to_string())
    })
    .as_ref()
    .map_err(|e| ScaleUpError::Backend(e.clone()))
}

fn element(ty: &ValueType) -> Element {
    match ty {
        ValueType::Tensor { ty, .. } if *ty == TensorElementType::Float32 => Element::F32,
        ValueType::Tensor { ty, .. } if *ty == TensorElementType::Float16 => Element::F16,
        _ => Element::Other,
    }
}

/// The required inputs of the ONNX file at `path` (initializers are not among them), read on the
/// CPU.
pub(crate) fn inspect_inputs(path: &Path) -> Result<Vec<InputInfo>> {
    // Read here rather than by ONNX Runtime: a handle it opens is inherited by a process started
    // meanwhile (a conversion), and on Windows the downloaded file then cannot be renamed.
    let bytes = std::fs::read(path)?;
    let session = builder_for(&cpu_device())?
        .commit_from_memory(&bytes)
        .map_err(backend_err)?;
    Ok(session
        .inputs()
        .iter()
        .map(|input| InputInfo {
            element: element(input.dtype()),
            shape: match input.dtype() {
                ValueType::Tensor { shape, .. } => shape.to_vec(),
                _ => Vec::new(),
            },
        })
        .collect())
}

/// Tiny 2× model used to prove a device can actually create and run a session.
const PROBE_MODEL: &[u8] = include_bytes!("../../../../tests/fixtures/nearest2x.onnx");

/// Creates a session on `device` and runs one 16×16 inference. Registering an execution provider
/// alone is not enough: some (CUDA) only initialise the device when the session is committed.
fn verify_device(device: &DeviceInfo) -> Result<()> {
    let session = builder_for(device)?
        .commit_from_memory(PROBE_MODEL)
        .map_err(backend_err)?;
    let model = OrtModel {
        session: Mutex::new(session),
        input_name: "input".into(),
        half_input: false,
        scale: 2,
    };
    model.run(&Image32::new(16, 16)).map(|_| ())
}

/// GPU execution providers compiled in for this target, in registration order.
fn gpu_candidates() -> &'static [DeviceKind] {
    if cfg!(target_os = "windows") {
        &[DeviceKind::Cuda, DeviceKind::DirectMl]
    } else if cfg!(target_os = "linux") {
        &[DeviceKind::Cuda]
    } else if cfg!(target_os = "macos") {
        &[DeviceKind::CoreMl]
    } else {
        &[]
    }
}

pub(crate) fn cpu_device() -> DeviceInfo {
    DeviceInfo {
        kind: DeviceKind::Cpu,
        index: 0,
        name: "CPU".into(),
    }
}

/// Registers the execution provider for `kind`/`index` on `builder`. CPU registers nothing.
#[allow(unused_variables)]
fn register(builder: &mut SessionBuilder, kind: DeviceKind, index: u32) -> Result<()> {
    #[allow(unused_imports)]
    use ::ort::ep::ExecutionProvider;
    match kind {
        DeviceKind::Cpu => Ok(()),
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        DeviceKind::Cuda => ::ort::ep::CUDA::default()
            .with_device_id(index as i32)
            .register(builder)
            .map_err(backend_err),
        #[cfg(target_os = "windows")]
        DeviceKind::DirectMl => ::ort::ep::DirectML::default()
            .with_device_id(index as i32)
            .register(builder)
            .map_err(backend_err),
        #[cfg(target_os = "macos")]
        DeviceKind::CoreMl => ::ort::ep::CoreML::default()
            .register(builder)
            .map_err(backend_err),
        other => Err(ScaleUpError::Backend(format!(
            "{other:?} is not supported by the ONNX Runtime backend"
        ))),
    }
}

fn device_name(kind: DeviceKind, index: u32) -> String {
    match kind {
        DeviceKind::Cuda => format!("CUDA GPU {index}"),
        DeviceKind::DirectMl => format!("DirectML GPU {index}"),
        DeviceKind::CoreMl => "CoreML".into(),
        DeviceKind::Vulkan => format!("Vulkan GPU {index}"),
        DeviceKind::Cpu => "CPU".into(),
    }
}

/// Fresh session builder with the provider for `device` registered and its required options set.
pub(crate) fn builder_for(device: &DeviceInfo) -> Result<SessionBuilder> {
    let mut builder = Session::builder(environment()?).map_err(backend_err)?;
    if device.kind == DeviceKind::DirectMl {
        // DirectML does not support memory patterns or parallel execution.
        builder = builder
            .with_memory_pattern(false)
            .map_err(backend_err)?
            .with_parallel_execution(false)
            .map_err(backend_err)?;
    }
    register(&mut builder, device.kind, device.index)?;
    Ok(builder)
}

/// The first GPU provider that registers for device `index`, if any.
fn probe_gpu(index: u32) -> Option<DeviceInfo> {
    gpu_candidates().iter().find_map(|&kind| {
        let device = DeviceInfo {
            kind,
            index,
            name: device_name(kind, index),
        };
        match verify_device(&device) {
            Ok(()) => Some(device),
            Err(e) => {
                tracing::debug!("{kind:?} execution provider unavailable: {e}");
                None
            }
        }
    })
}

pub(crate) fn available_devices() -> Vec<DeviceInfo> {
    probe_gpu(0).into_iter().chain([cpu_device()]).collect()
}

/// ONNX Runtime backend bound to one device.
pub struct OrtBackend {
    device: DeviceInfo,
}

impl OrtBackend {
    /// Picks the device for `pref`. A GPU that fails to initialise falls back to the CPU with a warning.
    pub fn new(pref: DevicePreference) -> Result<Self> {
        environment()?;
        let device = match pref {
            DevicePreference::Cpu => cpu_device(),
            DevicePreference::Vulkan(_) => {
                return Err(ScaleUpError::InvalidOption(
                    "ONNX Runtime has no Vulkan device; vk:<n> needs the wgpu backend".into(),
                ));
            }
            DevicePreference::Auto | DevicePreference::Gpu(_) => {
                let index = if let DevicePreference::Gpu(i) = pref {
                    i
                } else {
                    0
                };
                probe_gpu(index).unwrap_or_else(|| {
                    tracing::warn!("no GPU execution provider could be initialised for device {index}; using CPU");
                    cpu_device()
                })
            }
        };
        tracing::info!("ONNX Runtime device: {}", device.name);
        Ok(Self { device })
    }

    /// A backend on `device` as it is, without probing: for a device another `OrtBackend` already
    /// verified.
    pub(crate) fn on_device(device: DeviceInfo) -> Self {
        Self { device }
    }
}

impl Backend for OrtBackend {
    fn name(&self) -> &'static str {
        "onnxruntime"
    }

    fn device(&self) -> &DeviceInfo {
        &self.device
    }

    fn load_model(&self, path: &Path, scale_hint: Option<u32>) -> Result<Box<dyn Model>> {
        if !path.is_file() {
            return Err(ScaleUpError::Model(format!(
                "model file not found: {}",
                path.display()
            )));
        }
        let session = builder_for(&self.device)?
            .commit_from_file(path)
            .map_err(|e| ScaleUpError::Model(format!("{}: {e}", path.display())))?;
        let Some(input_name) = session.inputs().first().map(|o| o.name().to_string()) else {
            return Err(ScaleUpError::Model(format!(
                "{}: model has no inputs",
                path.display()
            )));
        };
        if session.outputs().is_empty() {
            return Err(ScaleUpError::Model(format!(
                "{}: model has no outputs",
                path.display()
            )));
        }
        let half_input = element(session.inputs()[0].dtype()) == Element::F16;
        let mut model = OrtModel {
            session: Mutex::new(session),
            input_name,
            half_input,
            scale: scale_hint.unwrap_or(0),
        };
        if scale_hint.is_none() {
            model.scale = model.probe_scale()?;
        }
        Ok(Box::new(model))
    }
}

struct OrtModel {
    session: Mutex<Session>,
    input_name: String,
    /// The graph takes float16, so tiles are cast on the way in.
    half_input: bool,
    scale: u32,
}

impl OrtModel {
    /// Raw inference on `[1,3,H,W]`: returns (width, height, CHW data) of the first output.
    fn infer(&self, tile: &Image32) -> Result<(u32, u32, Vec<f32>)> {
        let shape = [1usize, 3, tile.height as usize, tile.width as usize];
        let halves: Vec<f16> = if self.half_input {
            tile.data.iter().map(|&v| f16::from_f32(v)).collect()
        } else {
            Vec::new()
        };
        let mut session = self
            .session
            .lock()
            .map_err(|_| ScaleUpError::Backend("session mutex poisoned".into()))?;
        let name = self.input_name.as_str();
        let outputs = if self.half_input {
            let input =
                TensorRef::from_array_view((shape, halves.as_slice())).map_err(backend_err)?;
            session.run(::ort::inputs![name => input])
        } else {
            let input =
                TensorRef::from_array_view((shape, tile.data.as_slice())).map_err(backend_err)?;
            session.run(::ort::inputs![name => input])
        }
        .map_err(|e| ScaleUpError::Model(e.to_string()))?;
        let model_err = |e: ::ort::Error| ScaleUpError::Model(e.to_string());
        let (out_shape, data) = if element(outputs[0].dtype()) == Element::F16 {
            let (shape, data) = outputs[0].try_extract_tensor::<f16>().map_err(model_err)?;
            (shape, data.iter().map(|v| v.to_f32()).collect())
        } else {
            let (shape, data) = outputs[0].try_extract_tensor::<f32>().map_err(model_err)?;
            (shape, data.to_vec())
        };
        match **out_shape {
            [1, 3, h, w] if h > 0 && w > 0 => Ok((w as u32, h as u32, data)),
            ref other => Err(ScaleUpError::Model(format!(
                "expected output shape [1,3,H,W], got {other:?}"
            ))),
        }
    }

    /// Runs a 16×16 tile and derives the integer scale from the output size.
    fn probe_scale(&self) -> Result<u32> {
        let (w, h, _) = self.infer(&Image32::new(16, 16))?;
        if w == 0 || w % 16 != 0 || w != h {
            return Err(ScaleUpError::Model(format!(
                "cannot infer scale: 16x16 input gave {w}x{h} output"
            )));
        }
        Ok(w / 16)
    }
}

impl Model for OrtModel {
    fn scale(&self) -> u32 {
        self.scale
    }

    /// 16 satisfies every catalogue architecture (pixel-unshuffle RRDBNet needs 2 or 4, DAT needs
    /// 16) at the cost of at most 15 extra pixels per tile side.
    fn input_multiple(&self) -> u32 {
        16
    }

    fn run(&self, tile: &Image32) -> Result<Image32> {
        let (w, h, data) = self.infer(tile)?;
        if (w, h) != (tile.width * self.scale, tile.height * self.scale) {
            return Err(ScaleUpError::Model(format!(
                "model output {w}x{h} does not match {}x{} at scale {}",
                tile.width, tile.height, self.scale
            )));
        }
        Ok(Image32 {
            width: w,
            height: h,
            data,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::fake::NearestModel;
    use crate::backend::test_onnx;
    use std::path::PathBuf;

    fn fixture() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/nearest2x.onnx")
    }

    fn ramp(w: u32, h: u32) -> Image32 {
        let mut img = Image32::new(w, h);
        for (i, v) in img.data.iter_mut().enumerate() {
            *v = i as f32 / (3 * w * h) as f32;
        }
        img
    }

    #[test]
    fn cpu_backend_runs_nearest2x_fixture() {
        let backend = OrtBackend::new(DevicePreference::Cpu).unwrap();
        assert_eq!(backend.device().kind, DeviceKind::Cpu);
        let model = backend.load_model(&fixture(), Some(2)).unwrap();
        assert_eq!(model.scale(), 2);
        let img = ramp(4, 3);
        let out = model.run(&img).unwrap();
        assert_eq!((out.width, out.height), (8, 6));
        assert_eq!(out, NearestModel { scale: 2 }.run(&img).unwrap());
    }

    #[test]
    fn probe_detects_scale_without_hint() {
        let backend = OrtBackend::new(DevicePreference::Cpu).unwrap();
        let model = backend.load_model(&fixture(), None).unwrap();
        assert_eq!(model.scale(), 2);
    }

    #[test]
    fn wrong_scale_hint_is_caught_at_run() {
        let backend = OrtBackend::new(DevicePreference::Cpu).unwrap();
        let model = backend.load_model(&fixture(), Some(4)).unwrap();
        assert!(matches!(
            model.run(&ramp(4, 4)),
            Err(ScaleUpError::Model(_))
        ));
    }

    #[test]
    fn float16_models_are_fed_and_read_by_casting() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("half.onnx");
        std::fs::write(
            &path,
            test_onnx::model(test_onnx::FLOAT16, &[&[1, 3, -1, -1]]),
        )
        .unwrap();
        let backend = OrtBackend::new(DevicePreference::Cpu).unwrap();
        let model = backend.load_model(&path, None).unwrap();
        assert_eq!(model.scale(), 1);
        let img = ramp(5, 4);
        let out = model.run(&img).unwrap();
        assert_eq!((out.width, out.height), (5, 4));
        for (a, b) in out.data.iter().zip(&img.data) {
            assert!((a - b).abs() < 1e-3, "{a} vs {b}");
        }
    }

    #[test]
    fn inspection_reads_the_required_inputs() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("two.onnx");
        let shape: &[i64] = &[1, 3, 64, -1];
        std::fs::write(&path, test_onnx::model(test_onnx::FLOAT, &[shape, shape])).unwrap();
        let info = InputInfo {
            element: Element::F32,
            shape: shape.to_vec(),
        };
        assert_eq!(inspect_inputs(&path).unwrap(), [info.clone(), info]);
    }

    #[test]
    fn missing_model_file_is_error() {
        let backend = OrtBackend::new(DevicePreference::Cpu).unwrap();
        assert!(
            backend
                .load_model(std::path::Path::new("nope.onnx"), Some(2))
                .is_err()
        );
    }

    #[test]
    fn verify_device_runs_probe_session_on_cpu() {
        verify_device(&cpu_device()).unwrap();
    }

    #[test]
    fn environment_init_is_shared_across_threads() {
        let handles: Vec<_> = (0..8)
            .map(|_| std::thread::spawn(|| environment().map(|e| e as *const _ as usize)))
            .collect();
        let ptrs: Vec<usize> = handles
            .into_iter()
            .map(|h| h.join().unwrap().unwrap())
            .collect();
        assert!(ptrs.windows(2).all(|w| w[0] == w[1]));
    }

    #[test]
    fn list_devices_ends_with_cpu() {
        let devices = crate::backend::list_devices();
        assert_eq!(devices.last().unwrap().kind, DeviceKind::Cpu);
    }

    #[test]
    #[ignore = "needs a GPU; run with: cargo test -p scaleup-core -- --ignored"]
    fn gpu_backend_reports_non_cpu() {
        let backend = OrtBackend::new(DevicePreference::Auto).unwrap();
        println!("selected device: {:?}", backend.device());
        assert_ne!(backend.device().kind, DeviceKind::Cpu);
        let model = backend.load_model(&fixture(), None).unwrap();
        let img = ramp(37, 21);
        assert_eq!(
            model.run(&img).unwrap(),
            NearestModel { scale: 2 }.run(&img).unwrap()
        );
    }
}
