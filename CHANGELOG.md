# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.0] - 2027-01-02

### Added

- Nine more models in the catalogue, 20 in all: `4xNomosWebPhoto_esrgan`, `4xNomosWebPhoto_RealPLKSR`,
  `4xNomos2_hq_mosr`, `4x-UltraSharpV2_Lite` (non-commercial), `realesr-general-wdn-x4v3`,
  `2xNomosUni_span_multijpg_ldl`, `2x_Text2HD_RealPLKSR` for text and scans, and the 1x clean-up models
  `1xDeNoise_realplksr_otf` and `1xDeJPG_realplksr_otf`, which remove noise or JPEG artefacts without
  enlarging.
- A 1x model keeps the size of the image: `-s` defaults to the scale of the model, and the app has a
  **Model** choice in the Size row.
- An exact output height: `--height <px>` in the CLI and **Height** in the app, next to the width.
- Sharpening of the result: `--sharpen 0..100` in the CLI and a **Sharpen** slider in the app. Off by default.
- Every catalogue model says what it is good for, in the app and in `scaleup models list`.
- App: the line under the settings gives the size of the result before the run, and the status bar shows the
  progress with the time left. The window title shows the percentage.
- App: keys for the before/after view (`0` fit, `1` 1:1, `+`/`-` zoom, hold `B` for the original, Left/Right
  for the split), Ctrl+Shift+O to open a folder, and a list of the shortcuts in the About window.
- App: the results of a pasted image are saved in `Pictures/ScaleUP` unless an output folder is set; the
  history has **Show in folder**.
- macOS: the release build signs the app with a Developer ID certificate and has it notarized by Apple when
  the signing secrets are set in the repository (see `packaging/SIGNING.md`). Without them it is signed
  ad hoc as before, and the build says so.

### Changed

- App: the sidebar is reworded and reordered. **Open image...** and **Open folder...**, one **Size** row
  (`2x 3x 4x Model`, `Width Height None`), an **Extend canvas** checkbox, **Save to** in Output. Errors stay
  on screen until dismissed, deleting a model asks for confirmation, and the contrast of the text is higher
  in both themes.
- RealPLKSR models are run with blended tiles, so the seams between tiles no longer show.
- OpenModelDB: a model that cannot run (fixed input size, more than one input, not RGB, an archive in place
  of a model file) is refused on download with the reason, instead of failing at the first run. ONNX files
  with float16 input and output are accepted.

### Fixed

- An image that takes more than one tile no longer comes out different along its four borders than the same
  image in one tile. Border tiles were given mirrored pixels from outside the image; they now end where the
  image ends, as in a whole-image run.
- A model whose name contains a number followed by `x` inside a word (`flux1...`) is no longer taken for a
  1x model.

### Notes

- From the review of [RePixel](https://github.com/juansebsol/re-pixel): the exact output size, the
  sharpening and the clean-up models come from there. Its generative (diffusion) upscalers are not included:
  they need several gigabytes of weights and a different runtime.
- The app is still in English only.

## [0.5.0] - 2026-12-30

### Added

- App: an **About** button in the status bar opens a window with the version, the license, the link to the
  repository and the maker, Martini Multimedia.

### Fixed

- The output keeps the RGB ICC profile embedded in the input (JPEG, PNG and WebP output). It was dropped, so a
  colour-managed viewer had to guess the colour space of the result (#23).

## [0.4.1] - 2026-11-24

### Added

- App: an **Extend only** button in the Extend canvas section. It makes the extension alone, whatever the
  Scale row says; the main button still extends and upscales in one run.

### Changed

- App: the Extend canvas checkbox reads "Add canvas" (was "Add canvas before upscaling").

## [0.4.0] - 2026-11-24

### Added

- App: the Extend canvas section has handles on the border of the picture. Drag a side or a corner outward to
  add canvas; Shift moves all four sides, Alt moves the opposite side too, and the arrow keys move a focused
  handle by 1 px (10 px with Shift). The new area previews its fill.
- App: **Try several fills** runs a list of fills on one extension, one after another: the inpainting models,
  Mirror and Edge pixels. Each finished fill becomes a history step.
- App: a history strip under the image area keeps the session's single-image results (30 steps at most), with
  Back and Forward, the shortcuts Alt+Left, Alt+Right, Ctrl+Z, Ctrl+Shift+Z and Ctrl+Y, and the actions Use as
  input, Open folder, Restore settings and Remove. Removing a step keeps its file.
- App: Scale **None** extends the canvas without upscaling.
- Inpainting model `lama-manga` (LaMa Manga, for illustrations and flat colour; Apache-2.0 as declared by its
  uploader). It runs on the GPU; if the model cannot be loaded on the GPU it is loaded on the CPU.
- `scaleup models list --kind inpaint` (and `--kind all`) shows a GOOD FOR column, and `models info` prints the
  good-for line of an inpainting model.

### Changed

- Extended outputs always name their fill, also when they are upscaled: `_ext_mirror_4x_<model>`,
  `_ext_ai-lama-512_4x_<model>` and so on. Files extended and upscaled with 0.3.x keep the old names, which
  carry no fill. A folder re-run with extend therefore no longer recognises the outputs 0.3.x wrote for
  extended and upscaled images, or for the AI fill (`_ext_ai`), and processes those images again.
- App: a single-image run with **Overwrite existing files** off writes the next free name (`-2`, `-3`, ...)
  instead of reusing an existing file. Folder runs still skip existing outputs.
- App: the inpainting picker shows each model's licence and what it is good for; the Models window shows the
  same line for inpainting models.
- App: settings saved with Scale **None** cannot be read by 0.3.x; a 0.3.x app that reads them falls back
  to its default settings.
- An invalid entry in a model manifest is an error that names the entry (its id, or its position when it
  has none).
- `scaleup-core` API: `Upscaler::output_name_for` takes the inpainting model id for an AI fill, and names a
  model given as a file path by its file stem. `OrtBackend::load_inpainter` (in `scaleup_core::backend`)
  takes the entry's `&InpaintLayout`. `ModelEntry` gained `good_for` and an optional `layout`, described by
  the new `InpaintLayout` and `OutputRange` types; code that builds a `ModelEntry` with a struct literal
  must set them.

## [0.3.2] - 2026-11-16

### Changed

- App: a model's license opens under the list of the Models window at full width; the output folder
  has a Choose… button with the current folder under it; the OpenModelDB details show Markdown links
  as links and file addresses on one line; the dialogs open centred and no longer collapse; hover
  help on the advanced options.

## [0.3.1] - 2026-11-15

### Changed

- App: one colour and spacing scheme for every window, the brand blue on the Upscale button and the
  progress bar, section titles and an aligned label column in the sidebar, a drop target while a file
  is held over the window, a zoom readout, a header row in the Models window, and screen-reader names
  for every dropdown.

### Fixed

- App: symbols that the fonts of egui 0.37 cannot draw showed as empty boxes: the arrows in the Extend
  section's resulting-size line (now `256×192 to 512×448 to 2048×1792`) and the readiness icons of
  the OpenModelDB window (now drawn shapes).
- App: the model row and the model dropdown no longer run past the edge of the sidebar.

## [0.3.0] - 2026-11-11

### Added

- Canvas extension: `scaleup extend` adds canvas around an image or a folder without upscaling, and
  `scaleup upscale` takes the same options (`--extend`, `--aspect`, `--extend-fill`,
  `--extend-model`). The new area is filled by an inpainting model or by a plain fill (`mirror`,
  `edge`, `transparent` or `#rrggbb`). The app's sidebar has an **Extend canvas** section with the
  same options. Two inpainting models are in the catalogue: `lama-512` (default, LaMa, Apache-2.0,
  runs on the CPU) and `migan-512-places2` (MI-GAN, MIT, fast, may invent objects in the new area).

### Changed

- `scaleup-core` API: `Upscaler::run_file` now takes `Option<&dyn Model>` (`None` extends without
  upscaling) and an `Option<&dyn Inpainter>`; `FileJob` gained an `extend` field and no longer
  implements `Eq`; the new `Upscaler::load_inpainter` takes a `CancelToken` that stops its download.
- Dependencies: `eframe`/`egui` 0.37, `rfd` 0.18. Building from source now needs Rust 1.95.

## [0.2.1] - 2026-11-05

First published release: everything listed under 0.2.0 and 0.1.0 below, with updated dependencies.

### Changed

- Dependencies: `wgpu` 30, `ndarray` 0.17, `sha2` 0.11, `dirs` 7, `pollster` 1.

### Fixed

- The release workflow's check of the tag against the workspace version, which stopped the 0.2.0
  release before it built anything.
- The Mish activation returned NaN for large values on DX12.
- A failed or cancelled model conversion no longer removes an ONNX file converted earlier.
- The tile overlap of a network follows the size of its convolutions, not only their number.

### Known limitations

- RealPLKSR models without layer norm normalise each tile on its own, so their output depends on the
  tile size and faint lines can show where tiles meet (see the user guide, OpenModelDB).

## 0.2.0 - 2026-11-05

Tagged but not published as a release; its content shipped in 0.2.1.

### Added

- OpenModelDB: `scaleup hub search | info | install | import | remove | recommend | refresh` and
  the app's **Browse OpenModelDB…** window list the models of openmodeldb.info with their license
  class and whether they run on this machine, download them (direct hosts and Google Drive; other
  hosts through the browser, then import), check the sha256 and add them to the model list.
  `hub recommend` and the window's **Recommend…** suggest models for a kind of image, a goal and a
  speed.
- PyTorch weights run natively on the `wgpu` backend, with no Python: `.pth` (zip and legacy
  formats) and `.safetensors` files of the ESRGAN, ESRGAN+, Compact (SRVGGNet), SPAN and RealPLKSR
  architectures, detected from the file. The `.pth` reader only builds tensors and never executes
  code from the file.
- Optional conversion of other architectures to ONNX with the user's own Python (spandrel, torch,
  onnx): `scaleup models convert`, `scaleup hub install <id> --convert` and the app's **Convert**
  button.
- Each network asks for the tile overlap it needs.
- CI on Linux, Windows and macOS (`cargo fmt`, `cargo clippy`, `cargo test`).
- Release workflow: archives for Windows x64, Linux x64 and macOS arm64, plus `.deb`, `.msi` and `.dmg` installers.
- Repository documentation: README, user guide, Upscayl compatibility notes, contribution files.

## 0.1.0 - 2026-11-04

Not published as a release; its content shipped in 0.2.0.

### Added

- `scaleup` command line, compatible with the `upscayl-bin` flags (`-i`, `-o`, `-n`, `-s`, `-w`,
  `-f`, `-c`, `-t`, `-g`, `-x`, `-m`), plus `--double`, `--overwrite`, `--jobs`, `--json` and the
  `models` and `devices` subcommands.
- `scaleup-app` desktop app (eframe/egui): file and folder picker, drag and drop, clipboard paste,
  model dropdown with license badges, before/after comparison slider, batch progress, log panel,
  persisted settings.
- ONNX Runtime backend (`ort` 2.0.0-rc.15): CUDA, DirectML and CoreML execution providers with a
  CPU fallback; tiling with reflect padding, alpha channel, TTA, double upscale, Lanczos3 resize.
- `wgpu` backend: ncnn `.param`/`.bin` models executed on Vulkan, Metal and DX12 compute shaders.
- Model registry: embedded catalogue (`models/manifest.json`), sha256-verified cancellable
  downloads, bundled license texts, import of ncnn model folders.

[Unreleased]: https://github.com/inalto/scaleup/compare/v0.6.0...HEAD
[0.6.0]: https://github.com/inalto/scaleup/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/inalto/scaleup/releases/tag/v0.5.0
[0.4.1]: https://github.com/inalto/scaleup/releases/tag/v0.4.1
[0.4.0]: https://github.com/inalto/scaleup/releases/tag/v0.4.0
[0.3.2]: https://github.com/inalto/scaleup/releases/tag/v0.3.2
[0.3.1]: https://github.com/inalto/scaleup/releases/tag/v0.3.1
[0.3.0]: https://github.com/inalto/scaleup/releases/tag/v0.3.0
[0.2.1]: https://github.com/inalto/scaleup/releases/tag/v0.2.1
