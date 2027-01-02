# ScaleUP

ScaleUP is an AI image upscaler written in Rust: a command line (`scaleup`) and a desktop app
(`scaleup-app`) that run super-resolution models (Real-ESRGAN, Nomos, RealPLKSR and others) on the GPU through ONNX Runtime
(CUDA, DirectML, CoreML) or through a pure-Rust `wgpu` backend (Vulkan, Metal, DX12) that executes
ncnn `.param`/`.bin` models and PyTorch `.pth`/`.safetensors` weights directly, with a CPU fallback.
It can browse and install the models of [OpenModelDB](https://openmodeldb.info). It can also add canvas
around an image, filling the new area with an inpainting network or a plain fill (see the
[user guide](docs/USER_GUIDE.md#extending-the-canvas)). The desktop app can also drag the picture's border to
add canvas, try several fills on one extension and walk back through the session's results. It also has 1× clean-up
models for noise and JPEG artefacts, output sharpening, and output at an exact width or height. It is a rebuild
inspired by
[Upscayl](https://github.com/upscayl/upscayl): the command line accepts the same flags as
`upscayl-bin`, so existing scripts keep working. Licensed under the AGPL-3.0-or-later.

## Screenshots

| Idle | Before/after comparison | Batch run |
|---|---|---|
| ![Idle](docs/screenshots/idle.png) | ![Done](docs/screenshots/done-compare.png) | ![Batch](docs/screenshots/running-batch.png) |

More in [`docs/screenshots/`](docs/screenshots/).

## Install

Download the archive or installer for your platform from the
[Releases](https://github.com/inalto/scaleup/releases) page. Every archive contains `scaleup`,
`scaleup-app`, `LICENSE`, this README and the model licenses; the Windows and Linux archives also
carry the ONNX Runtime provider libraries (ONNX Runtime itself is linked statically).

| OS | Archive | Installer |
|---|---|---|
| Windows x64 | `scaleup-<version>-x86_64-pc-windows-msvc.zip` | `scaleup-<version>-x86_64-pc-windows-msvc.msi` |
| Linux x64 | `scaleup-<version>-x86_64-unknown-linux-gnu.tar.gz` | `scaleup_<version>-1_amd64.deb` |
| macOS Apple Silicon | `scaleup-<version>-aarch64-apple-darwin.tar.gz` | `scaleup-<version>-macos.dmg` |

Release builds for macOS are signed and notarized when the release is built with the project's signing certificate.

Intel Macs are not covered by the release builds yet: the `ort` crate ships no prebuilt ONNX
Runtime for `x86_64-apple-darwin`, so that target needs ONNX Runtime built from source.

Or build the command line from source:

```bash
cargo install --path crates/scaleup-cli
```

## Quick start

```bash
scaleup upscale -i in.jpg -o out/ -n realesrgan-x4plus
```

The model is downloaded and sha256-verified on first use. The output lands in `out/` as
`in_scaleup_4x_realesrgan-x4plus.png`. Run `scaleup models list` to see the catalogue and
`scaleup devices` to see which GPU will be used. The [user guide](docs/USER_GUIDE.md) covers every
option; [`docs/UPSCAYL_COMPAT.md`](docs/UPSCAYL_COMPAT.md) maps `upscayl-bin` flags to `scaleup`.

## GPU support

ONNX Runtime execution providers are tried in order and the first one that initialises wins
(CUDA → DirectML → CPU on Windows, CUDA → CPU on Linux, CoreML → CPU on macOS). ncnn and PyTorch
models run on the `wgpu` backend instead ("ncnn models" in the table stands for both). A GPU that
fails to initialise is a warning, not an error: the run continues on the CPU.

| OS | NVIDIA | AMD | Intel | Apple |
|---|---|---|---|---|
| Windows | CUDA (ORT), DirectML (ORT), DX12/Vulkan (wgpu, ncnn models) | DirectML (ORT), DX12/Vulkan (wgpu) | DirectML (ORT), DX12/Vulkan (wgpu) | — |
| Linux | CUDA (ORT), Vulkan (wgpu, ncnn models) | Vulkan (wgpu, ncnn models); ONNX models on CPU | Vulkan (wgpu, ncnn models); ONNX models on CPU | — |
| macOS | — | — | — | CoreML (ORT), Metal (wgpu, ncnn models) |

CUDA needs the CUDA 12 and cuDNN 9 runtimes installed; without them ScaleUP falls through to the
next provider.

## Models

The catalogue is `models/manifest.json`; every model's license text is in `models/licenses/`, and
`scaleup models info <id>` prints the license name. Non-commercial models are listed in a separate,
collapsed group in the app and marked with a badge; the command line accepts them like any other
id, so check the license before using their output.

| id | Scale | License | Commercial use |
|---|---|---|---|
| `realesr-general-x4v3` (default, fast) | 4× | BSD-3-Clause | yes |
| `realesrgan-x4plus` | 4× | BSD-3-Clause | yes |
| `realesrgan-x4plus-anime` | 4× | BSD-3-Clause | yes |
| `realesrgan-x2plus` | 2× | BSD-3-Clause | yes |
| `realesr-animevideov3` (very fast) | 4× | BSD-3-Clause | yes |
| `4xNomosUni_span_multijpg` | 4× | CC-BY-4.0 | yes |
| `4x-UltraSharp` | 4× | CC-BY-NC-SA-4.0 | no |
| `4x_foolhardy_Remacri` | 4× | CC-BY-NC-SA-4.0 | no |
| `4xNomosWebPhoto_esrgan` | 4× | CC-BY-4.0 | yes |
| `4x-UltraSharpV2_Lite` | 4× | CC-BY-NC-SA-4.0 | no |
| `realesr-general-wdn-x4v3` (fast) | 4× | BSD-3-Clause | yes |
| `2xNomosUni_span_multijpg_ldl` (fast) | 2× | CC-BY-4.0 | yes |
| `4xNomos2_hq_mosr` | 4× | CC-BY-4.0 | yes |
| `4xNomosWebPhoto_RealPLKSR` | 4× | CC-BY-4.0 | yes |
| `2x_Text2HD_RealPLKSR` | 2× | CC-BY-SA-4.0 | yes |
| `1xDeNoise_realplksr_otf` | 1× | CC-BY-4.0 | yes |
| `1xDeJPG_realplksr_otf` | 1× | CC-BY-4.0 | yes |

The 1× models keep the size of the image: they remove noise or JPEG artefacts, and are run before an upscaling model.
See [the user guide](docs/USER_GUIDE.md#model-catalogue) for every model and how to use the clean-up models.

Your own `.onnx` files work with `-n path/to/model.onnx`; folders of ncnn `.param`/`.bin` pairs
(for example an existing Upscayl models folder) are added with `scaleup models import <dir>`.

PyTorch weights (`.pth`, `.safetensors`) of the ESRGAN, ESRGAN+, Compact (SRVGGNet), SPAN and
RealPLKSR architectures run as they are, with no Python and no conversion:
`-n path/to/model.pth`. Other architectures need an ONNX file, or a conversion with your own
Python.

### Canvas extension models

The `ai` fill of the canvas extension (`--extend-fill ai`, the default) uses one of these inpainting
models. They are not upscalers and do not appear in the upscale model list.

| id | License | Download | Runs on |
|---|---|---|---|
| `lama-512` (default) | Apache-2.0 | about 198 MB | CPU only |
| `migan-512-places2` | MIT | about 28 MB | the device of the run |
| `lama-manga` | Apache-2.0, declared by the uploader | about 197 MB | the device of the run; CPU if the GPU cannot load it |

Plain fills (`mirror`, `edge`, `#rrggbb`, `transparent`) need no model. `lama-manga` suits illustrations and
flat colour. See the [user guide](docs/USER_GUIDE.md#extending-the-canvas) for what each model is good for and
how each does.

### OpenModelDB

`scaleup hub search`, `hub info`, `hub install` and `hub recommend`, and **Browse OpenModelDB…** in
the app, list the models of [OpenModelDB](https://openmodeldb.info), show each one's license and
whether it runs on this machine, download it and check its sha256. See the
[user guide](docs/USER_GUIDE.md#openmodeldb).

## Build from source

Rust 1.95 or newer (required by egui 0.38). On Linux install the GTK and xdo development packages first:

```bash
sudo apt-get install libgtk-3-dev libxdo-dev
```

Then:

```bash
cargo build --release --workspace
cargo test --workspace
```

ONNX Runtime is downloaded by the `ort` crate at build time and its provider libraries are copied
next to the binaries in `target/release/`; keep them together when moving the executables.
Packaging scripts and installer sources are in [`packaging/`](packaging/) and
[`.github/workflows/release.yml`](.github/workflows/release.yml).

## License

ScaleUP is free software under the [GNU Affero General Public License v3.0 or later](LICENSE).

The models are not part of ScaleUP and keep their own licenses, listed above and in
`models/licenses/`. Models marked non-commercial (CC-BY-NC-SA-4.0) may not be used for commercial
purposes; it is your responsibility to check that a model's license allows your use of its output.
