//! Tile grid geometry and tiled model execution.

use crate::backend::{DeviceKind, Model};
use crate::image32::Image32;
use crate::{Result, ScaleUpError};

/// Pixel rectangle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

/// One unit of tiled work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileJob {
    /// Keep rect with its overlap, clamped to the image, in image coordinates. The model is fed at
    /// least this; next to the image border [`run_tiled`] adds more of the image on the inner side.
    pub input: TileRect,
    /// Region to paste back, relative to `input`. All `keep` rects partition the image.
    pub keep: TileRect,
}

/// Splits a `width`×`height` image into tiles of at most `tile`×`tile` pixels.
///
/// Keep rects are laid out on a grid with stride `tile - 2*overlap`; the last row/column shrinks to
/// fit. `overlap` is capped at `tile / 4` (see [`effective_overlap`]). Each input rect is its keep rect grown by `overlap` on every side, clamped to the image.
/// An image that fits in one tile yields a single job covering it whole.
pub fn tile_grid(width: u32, height: u32, tile: u32, overlap: u32) -> Result<Vec<TileJob>> {
    if tile < 32 {
        return Err(ScaleUpError::InvalidOption(format!(
            "tile size {tile} is below the minimum of 32"
        )));
    }
    let overlap = effective_overlap(tile, overlap);
    if width <= tile && height <= tile {
        let whole = TileRect {
            x: 0,
            y: 0,
            w: width,
            h: height,
        };
        return Ok(vec![TileJob {
            input: whole,
            keep: whole,
        }]);
    }
    let stride = tile - 2 * overlap;
    // (start, len) of keep spans and their input spans along one axis.
    let spans = |len: u32| -> Vec<(u32, u32, u32, u32)> {
        (0..len)
            .step_by(stride as usize)
            .map(|k0| {
                let k1 = (k0 + stride).min(len);
                let i0 = k0.saturating_sub(overlap);
                let i1 = (k1 + overlap).min(len);
                (i0, i1 - i0, k0 - i0, k1 - k0)
            })
            .collect()
    };
    let (xs, ys) = (spans(width), spans(height));
    let mut jobs = Vec::with_capacity(xs.len() * ys.len());
    for &(iy, ih, ky, kh) in &ys {
        for &(ix, iw, kx, kw) in &xs {
            jobs.push(TileJob {
                input: TileRect {
                    x: ix,
                    y: iy,
                    w: iw,
                    h: ih,
                },
                keep: TileRect {
                    x: kx,
                    y: ky,
                    w: kw,
                    h: kh,
                },
            });
        }
    }
    Ok(jobs)
}

/// Overlap actually used for `tile`: capped at `tile / 4` so the stride stays at least half a tile.
pub fn effective_overlap(tile: u32, overlap: u32) -> u32 {
    overlap.min(tile / 4)
}

/// `tile`, grown if needed so that [`effective_overlap`] does not cap `overlap`. For automatic tile
/// sizes only: with the overlap at its cap the stride is half a tile whatever the size, so this costs
/// memory but no extra inference per pixel.
pub fn room_for_overlap(tile: u32, overlap: u32) -> u32 {
    tile.max(overlap.saturating_mul(4))
}

/// Default tile size (spec "Default tile size"): GPU with ≥ 6 GiB free → 512, other GPU → 256, CPU → 128.
pub fn auto_tile_size(kind: DeviceKind, free_vram_bytes: Option<u64>) -> u32 {
    const SIX_GIB: u64 = 6 << 30;
    if !kind.is_gpu() {
        128
    } else if free_vram_bytes.is_some_and(|b| b >= SIX_GIB) {
        512
    } else {
        256
    }
}

/// Mirror index `i` into `0..n` without repeating the edge pixel (`-1 → 1`, `n → n-2`).
fn reflect_index(i: i64, n: u32) -> u32 {
    if n == 1 {
        return 0;
    }
    let period = 2 * (n as i64 - 1);
    let m = i.rem_euclid(period);
    (if m < n as i64 { m } else { period - m }) as u32
}

/// Extracts the `w`×`h` window whose top-left is (`x0`, `y0`) in image coordinates; samples outside
/// the image are reflected back in.
fn window_reflect(img: &Image32, x0: i64, y0: i64, w: u32, h: u32) -> Image32 {
    let mut out = Image32::new(w, h);
    let xs: Vec<u32> = (0..w)
        .map(|x| reflect_index(x0 + x as i64, img.width))
        .collect();
    for c in 0..3 {
        for y in 0..h {
            let sy = reflect_index(y0 + y as i64, img.height);
            for (x, &sx) in xs.iter().enumerate() {
                out.set(c, x as u32, y, img.get(c, sx, sy));
            }
        }
    }
    out
}

/// Pads `img` by reflection (edge pixel not repeated). Pads larger than the image fold back and forth.
pub fn reflect_pad(img: &Image32, left: u32, top: u32, right: u32, bottom: u32) -> Image32 {
    window_reflect(
        img,
        -(left as i64),
        -(top as i64),
        img.width + left + right,
        img.height + top + bottom,
    )
}

/// Runs `model` over `img` tile by tile and stitches the result: cut at the keep rects, or blended
/// over the overlap when the model [asks for it](Model::blends).
///
/// Every tile is fed as its keep rect plus at least `overlap` on each side, but never past the image
/// border, so the model treats the border as it does when it gets the whole image. An image that fits
/// in one tile is processed whole. Input sides are a multiple of [`Model::input_multiple`] (4 by
/// default); an image whose sides are not is reflect-padded on the right/bottom. `on_tile(done, total)` is called
/// after each tile; returning `false` aborts with [`ScaleUpError::Cancelled`].
pub fn run_tiled(
    model: &dyn Model,
    img: &Image32,
    tile: u32,
    overlap: u32,
    on_tile: &mut dyn FnMut(u32, u32) -> bool,
) -> Result<Image32> {
    let s = model.scale();
    let mut out = Image32::new(img.width * s, img.height * s);
    run_tiled_into(model, img, tile, overlap, on_tile, &mut |kept, x, y| {
        out.paste(kept, x, y)
    })?;
    Ok(out)
}

/// Where the model input for the keep span `k0..k0 + n` starts along one axis, and its length. `len`
/// is the side of the image and `pad` the context wanted on both sides of the keep span.
///
/// The input never reaches outside the image as a whole-image run would see it, which is the image
/// padded on the right/bottom to `multiple`. At the image border it is moved inwards instead: a
/// network pads what it is given in its own way (most with zeros), and only when the input ends where
/// the image ends does it do there what it does to the whole image. Moving keeps the input sizes, and
/// so the compiled shapes, the same for border and inner tiles.
fn input_span(k0: u32, n: u32, len: u32, pad: u32, multiple: u32) -> (u32, u32) {
    let whole = len.next_multiple_of(multiple);
    let size = (n + 2 * pad).next_multiple_of(multiple).min(whole);
    (k0.saturating_sub(pad).min(whole - size), size)
}

/// Runs `model` on the keep rect of `job` with at least `pad` pixels around it, as far as the image
/// goes (see [`input_span`]). Returns the output and where the keep rect starts in it.
fn run_job(
    model: &dyn Model,
    img: &Image32,
    job: &TileJob,
    pad: u32,
) -> Result<(Image32, u32, u32)> {
    let s = model.scale();
    let multiple = model.input_multiple().max(1);
    let kx = job.input.x + job.keep.x;
    let ky = job.input.y + job.keep.y;
    let (x0, w) = input_span(kx, job.keep.w, img.width, pad, multiple);
    let (y0, h) = input_span(ky, job.keep.h, img.height, pad, multiple);
    let input = window_reflect(img, x0.into(), y0.into(), w, h);
    let result = model.run(&input)?;
    if result.width != w * s || result.height != h * s {
        return Err(ScaleUpError::Model(format!(
            "model returned {}x{} for a {w}x{h} tile at scale {s}",
            result.width, result.height
        )));
    }
    Ok((result, (kx - x0) * s, (ky - y0) * s))
}

/// Like [`run_tiled`] but hands each finished piece of the output to `sink(piece, x, y)` (output
/// coordinates) instead of stitching a full-size float image, so callers can write straight into
/// their own buffer. The pieces cover the output once.
///
/// A piece is the keep rect of one tile, or for a model that [blends](Model::blends) a strip as wide
/// as the output. The tiles, and so the progress, are the same for both.
pub fn run_tiled_into(
    model: &dyn Model,
    img: &Image32,
    tile: u32,
    overlap: u32,
    on_tile: &mut dyn FnMut(u32, u32) -> bool,
    sink: &mut dyn FnMut(&Image32, u32, u32),
) -> Result<()> {
    let jobs = tile_grid(img.width, img.height, tile, overlap)?;
    let overlap = effective_overlap(tile, overlap);
    let s = model.scale();
    let total = jobs.len() as u32;
    let single = total == 1;
    if model.blends() && !single && overlap > 0 {
        return run_blended_into(model, img, &jobs, overlap, on_tile, sink);
    }
    for (n, job) in jobs.iter().enumerate() {
        let pad = if single { 0 } else { overlap };
        let (result, left, top) = run_job(model, img, job, pad)?;
        let kept = result.crop(left, top, job.keep.w * s, job.keep.h * s);
        let (kx, ky) = (job.input.x + job.keep.x, job.input.y + job.keep.y);
        sink(&kept, kx * s, ky * s);
        if !on_tile(n as u32 + 1, total) {
            return Err(ScaleUpError::Cancelled);
        }
    }
    Ok(())
}

/// The part of one tile column (or row) in the blended output, along that axis.
#[derive(Clone, Debug, PartialEq)]
struct BlendSpan {
    /// First output pixel the tile contributes to.
    start: u32,
    /// Its share of each pixel from there on. The shares of all tiles sum to 1 at every pixel.
    weights: Vec<f32>,
}

impl BlendSpan {
    fn end(&self) -> u32 {
        self.start + self.weights.len() as u32
    }
}

/// How the tiles along one axis share the output. `keeps` are their keep spans `(start, len)`, which
/// partition `0..len`, and `pad` the overlap around each, all in output pixels.
///
/// Before normalisation a tile weighs 1 over its keep span, falls linearly to 0 over the half of the
/// overlap next to it, and weighs 0 in the outer half, where the network sees the least context.
/// Nothing lies beyond the image border, so there the weight stays 1. Idea from RePixel (MIT OR
/// Apache-2.0), written here from a description of it.
fn blend_spans(keeps: &[(u32, u32)], len: u32, pad: u32) -> Vec<BlendSpan> {
    let half = pad as f32 / 2.0;
    // Pixels beyond the keep span whose centre lies on the ramp.
    let reach = pad / 2;
    let mut total = vec![0.0f32; len as usize];
    let mut spans: Vec<BlendSpan> = keeps
        .iter()
        .map(|&(k0, n)| {
            let k1 = k0 + n;
            let start = k0.saturating_sub(reach);
            let end = (k1 + reach).min(len);
            let weights: Vec<f32> = (start..end)
                .map(|x| {
                    // Pixels between the keep span and this one.
                    let outside = if x < k0 {
                        k0 - 1 - x
                    } else if x >= k1 {
                        x - k1
                    } else {
                        return 1.0;
                    };
                    1.0 - (outside as f32 + 0.5) / half
                })
                .collect();
            for (t, w) in total[start as usize..].iter_mut().zip(&weights) {
                *t += w;
            }
            BlendSpan { start, weights }
        })
        .collect();
    for span in &mut spans {
        for (w, t) in span.weights.iter_mut().zip(&total[span.start as usize..]) {
            *w /= t;
        }
    }
    spans
}

/// Rows per piece handed to the sink, so that the copy of a finished band stays small.
const STRIP_ROWS: u32 = 64;

/// The blending half of [`run_tiled_into`]: every output pixel is `sum(weight · tile) / sum(weight)`
/// over the tiles that reach it, with the weights of [`blend_spans`] in x times those in y.
///
/// The tiles form a full grid, so the sum of the products is the product of the sums: normalising
/// each axis on its own gives the same result without a plane of weights. What remains is one sum
/// of 3 `f32` planes, as wide as the output and as high as one row of tiles with its ramps
/// (`tile - overlap` input rows at most): rows no later tile reaches are handed over and dropped
/// after each row of tiles.
fn run_blended_into(
    model: &dyn Model,
    img: &Image32,
    jobs: &[TileJob],
    overlap: u32,
    on_tile: &mut dyn FnMut(u32, u32) -> bool,
    sink: &mut dyn FnMut(&Image32, u32, u32),
) -> Result<()> {
    let s = model.scale();
    let pad = overlap * s;
    let (width, height) = (img.width * s, img.height * s);
    // Jobs are in row-major order.
    let columns = jobs
        .iter()
        .take_while(|j| j.input.y + j.keep.y == 0)
        .count();
    let keeps_x: Vec<(u32, u32)> = jobs[..columns]
        .iter()
        .map(|j| ((j.input.x + j.keep.x) * s, j.keep.w * s))
        .collect();
    let keeps_y: Vec<(u32, u32)> = jobs
        .iter()
        .step_by(columns)
        .map(|j| ((j.input.y + j.keep.y) * s, j.keep.h * s))
        .collect();
    let xs = blend_spans(&keeps_x, width, pad);
    let ys = blend_spans(&keeps_y, height, pad);
    let band_rows = ys.iter().map(|y| y.weights.len() as u32).max().unwrap_or(0);
    // Row 0 of the band is output row `ys[row].start`.
    let mut band = Image32::new(width, band_rows);
    let plane = width as usize * band_rows as usize;

    for (n, job) in jobs.iter().enumerate() {
        let (row, column) = (n / columns, n % columns);
        let (span_x, span_y) = (&xs[column], &ys[row]);
        let (result, left, top) = run_job(model, img, job, overlap)?;
        // Where the contributing part starts inside the tile, whose keep rect is at (left, top).
        let tx = (span_x.start + left - keeps_x[column].0) as usize;
        let ty = (span_y.start + top - keeps_y[row].0) as usize;
        let (rw, rh) = (result.width as usize, result.height as usize);
        for c in 0..3 {
            for (y, wy) in span_y.weights.iter().enumerate() {
                let src = &result.data[(c * rh + ty + y) * rw + tx..];
                let dst = &mut band.data[c * plane + y * width as usize + span_x.start as usize..];
                for ((d, v), wx) in dst.iter_mut().zip(src).zip(&span_x.weights) {
                    *d += wx * wy * v;
                }
            }
        }
        if column + 1 == columns {
            let next = ys.get(row + 1).map_or(height, |y| y.start);
            let done = next - span_y.start;
            for y in (0..done).step_by(STRIP_ROWS as usize) {
                let rows = STRIP_ROWS.min(done - y);
                sink(&band.crop(0, y, width, rows), 0, span_y.start + y);
            }
            // The rows the next tiles add to become the top of the band.
            let (from, to) = (
                done as usize * width as usize,
                (span_y.end() - span_y.start) as usize * width as usize,
            );
            for p in band.data.chunks_exact_mut(plane) {
                p.copy_within(from..to, 0);
                p[to - from..].fill(0.0);
            }
        }
        if !on_tile(n as u32 + 1, jobs.len() as u32) {
            return Err(ScaleUpError::Cancelled);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::DeviceKind;

    const GIB: u64 = 1 << 30;

    #[test]
    fn grid_partitions_exactly() {
        let sizes = [1u32, 5, 31, 32, 33, 255, 256, 257, 1000, 733];
        for &w in &sizes {
            for &h in &sizes {
                for &tile in &[32u32, 64, 256] {
                    let jobs = tile_grid(w, h, tile, 16).unwrap();
                    let mut cover = vec![0u8; (w * h) as usize];
                    let mut area = 0u64;
                    for j in &jobs {
                        let (i, k) = (j.input, j.keep);
                        assert!(i.x + i.w <= w && i.y + i.h <= h, "input outside image");
                        assert!(i.w <= tile && i.h <= tile, "input larger than tile");
                        assert!(k.x + k.w <= i.w && k.y + k.h <= i.h, "keep outside input");
                        area += (k.w * k.h) as u64;
                        for y in 0..k.h {
                            for x in 0..k.w {
                                cover[((i.y + k.y + y) * w + i.x + k.x + x) as usize] += 1;
                            }
                        }
                    }
                    assert_eq!(area, (w * h) as u64, "{w}x{h} tile {tile}");
                    assert!(cover.iter().all(|&c| c == 1), "{w}x{h} tile {tile}");
                }
            }
        }
    }

    #[test]
    fn small_image_single_tile() {
        let jobs = tile_grid(200, 100, 256, 16).unwrap();
        assert_eq!(jobs.len(), 1);
        let whole = TileRect {
            x: 0,
            y: 0,
            w: 200,
            h: 100,
        };
        assert_eq!(jobs[0].input, whole);
        assert_eq!(jobs[0].keep, whole);
    }

    #[test]
    fn input_includes_overlap_clamped() {
        // tile 64, overlap 16 -> stride 32; 100 px wide -> keep columns 0..32, 32..64, 64..96, 96..100
        let jobs = tile_grid(100, 40, 64, 16).unwrap();
        let first = jobs[0];
        assert_eq!(
            first.input,
            TileRect {
                x: 0,
                y: 0,
                w: 48,
                h: 40
            }
        );
        assert_eq!(
            first.keep,
            TileRect {
                x: 0,
                y: 0,
                w: 32,
                h: 32
            }
        );
        let interior = jobs.iter().find(|j| j.input.x == 16).unwrap();
        assert_eq!(interior.input.w, 64);
        assert_eq!(interior.keep.x, 16);
        assert!(tile_grid(100, 40, 31, 4).is_err());
        // Overlap is capped at tile/4: tile 32 + overlap 16 behaves like overlap 8 (stride 16).
        let capped = tile_grid(100, 40, 32, 16).unwrap();
        assert_eq!(
            capped[0].input,
            TileRect {
                x: 0,
                y: 0,
                w: 24,
                h: 24
            }
        );
    }

    #[test]
    fn auto_tile_size_table() {
        assert_eq!(auto_tile_size(DeviceKind::Cuda, Some(8 * GIB)), 512);
        assert_eq!(auto_tile_size(DeviceKind::Cuda, Some(4 * GIB)), 256);
        assert_eq!(auto_tile_size(DeviceKind::Cuda, None), 256);
        assert_eq!(auto_tile_size(DeviceKind::DirectMl, Some(6 * GIB)), 512);
        assert_eq!(auto_tile_size(DeviceKind::Cpu, Some(64 * GIB)), 128);
        assert_eq!(auto_tile_size(DeviceKind::Cpu, None), 128);
    }
}

#[cfg(test)]
mod run_tests {
    use super::*;
    use crate::backend::Model;
    use crate::backend::fake::NearestModel;
    use crate::image32::Image32;

    /// Nearest 2× that, like pixel-unshuffle / window-attention nets, rejects inputs whose sides are
    /// not a multiple of 16.
    struct StrictModel;

    impl Model for StrictModel {
        fn scale(&self) -> u32 {
            2
        }

        fn input_multiple(&self) -> u32 {
            16
        }

        fn run(&self, tile: &Image32) -> Result<Image32> {
            if !tile.width.is_multiple_of(16) || !tile.height.is_multiple_of(16) {
                return Err(ScaleUpError::Model(format!(
                    "{}x{} not a multiple of 16",
                    tile.width, tile.height
                )));
            }
            NearestModel { scale: 2 }.run(tile)
        }
    }

    #[test]
    fn windows_padded_to_model_multiple() {
        for &(w, h, tile, overlap) in &[
            (5, 3, 64, 8),
            (1000, 733, 256, 16),
            (1, 1000, 32, 16),
            (1001, 1001, 256, 16),
            (37, 300, 100, 10),
        ] {
            let img = ramp(w, h);
            let tiled = run_tiled(&StrictModel, &img, tile, overlap, &mut |_, _| true)
                .unwrap_or_else(|e| panic!("{w}x{h} tile {tile}: {e}"));
            assert_eq!(
                tiled,
                NearestModel { scale: 2 }.run(&img).unwrap(),
                "{w}x{h} tile {tile}"
            );
        }
    }

    /// `inner`, with its tiles blended.
    struct Blended<M>(M);

    impl<M: Model> Model for Blended<M> {
        fn scale(&self) -> u32 {
            self.0.scale()
        }

        fn input_multiple(&self) -> u32 {
            self.0.input_multiple()
        }

        fn blends(&self) -> bool {
            true
        }

        fn run(&self, tile: &Image32) -> Result<Image32> {
            self.0.run(tile)
        }
    }

    /// Layouts of (width, height, tile, overlap): one tile, several, a last tile narrower than the
    /// ramp, odd and zero overlaps, one pixel wide.
    const LAYOUTS: [(u32, u32, u32, u32); 9] = [
        (5, 3, 64, 8),
        (64, 64, 64, 16),
        (65, 33, 64, 16),
        (98, 131, 64, 16),
        (300, 217, 64, 7),
        (300, 217, 64, 1),
        (100, 90, 64, 0),
        (1, 1000, 32, 16),
        (400, 333, 256, 64),
    ];

    #[test]
    fn blended_equals_unblended_for_a_pointwise_model() {
        for (w, h, tile, overlap) in LAYOUTS {
            for scale in [1, 2, 3] {
                let img = ramp(w, h);
                let model = Blended(NearestModel { scale });
                let got = run_tiled(&model, &img, tile, overlap, &mut |_, _| true).unwrap();
                let want = model.run(&img).unwrap();
                assert_eq!((got.width, got.height), (want.width, want.height));
                let worst = got
                    .data
                    .iter()
                    .zip(&want.data)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    worst < 1e-6,
                    "{w}x{h} tile {tile}/{overlap} x{scale}: {worst}"
                );
            }
        }
        // The padding to the model's multiple stays out of the result.
        let img = ramp(130, 75);
        let got = run_tiled(&Blended(StrictModel), &img, 64, 10, &mut |_, _| true).unwrap();
        let want = NearestModel { scale: 2 }.run(&img).unwrap();
        for (a, b) in got.data.iter().zip(&want.data) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    /// Nearest 2× of a lopsided 7x7 blur that takes the pixels outside its input as 0, like the
    /// zero-padded convolutions of a real network: where the input ends changes the result.
    struct ZeroPaddedBlur {
        multiple: u32,
    }

    impl ZeroPaddedBlur {
        const RADIUS: i64 = 3;
    }

    impl Model for ZeroPaddedBlur {
        fn scale(&self) -> u32 {
            2
        }

        fn input_multiple(&self) -> u32 {
            self.multiple
        }

        fn run(&self, tile: &Image32) -> Result<Image32> {
            let (w, h) = (tile.width as i64, tile.height as i64);
            let r = Self::RADIUS;
            let mut blurred = Image32::new(tile.width, tile.height);
            for c in 0..3 {
                for y in 0..h {
                    for x in 0..w {
                        let mut sum = 0.0;
                        for dy in (-r).max(-y)..=r.min(h - 1 - y) {
                            for dx in (-r).max(-x)..=r.min(w - 1 - x) {
                                let weight = (10 + 2 * dx + dy) as f32 / 490.0;
                                sum += weight * tile.get(c, (x + dx) as u32, (y + dy) as u32);
                            }
                        }
                        blurred.set(c, x as u32, y as u32, sum);
                    }
                }
            }
            NearestModel { scale: 2 }.run(&blurred)
        }
    }

    #[test]
    fn tiled_equals_whole_up_to_the_image_border() {
        // Blending uses tile pixels up to half the overlap outside the keep rect, so the overlap
        // must be twice the radius there.
        for (w, h, tile, overlap) in [
            (65, 33, 64, 16),
            (98, 131, 64, 16),
            (101, 75, 64, 7),
            (1, 200, 32, 16),
            // Larger than a tile in one direction only.
            (150, 20, 64, 16),
            (20, 150, 64, 16),
            // Sides that are a multiple of 16.
            (112, 80, 64, 16),
        ] {
            assert!(i64::from(effective_overlap(tile, overlap) / 2) >= ZeroPaddedBlur::RADIUS);
            for multiple in [1, 4, 16] {
                let img = ramp(w, h);
                // One tile: the whole image, padded to the multiple.
                let one = w.max(h).max(32);
                let model = ZeroPaddedBlur { multiple };
                let whole = run_tiled(&model, &img, one, overlap, &mut |_, _| true).unwrap();
                if multiple == 1 {
                    assert_eq!(whole, model.run(&img).unwrap());
                }
                let cut = run_tiled(&model, &img, tile, overlap, &mut |_, _| true).unwrap();
                let blended =
                    run_tiled(&Blended(model), &img, tile, overlap, &mut |_, _| true).unwrap();
                for (name, got) in [("cut", cut), ("blended", blended)] {
                    let worst = got
                        .data
                        .iter()
                        .zip(&whole.data)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        worst < 1e-6,
                        "{name} {w}x{h} tile {tile}/{overlap} multiple {multiple}: {worst}"
                    );
                }
            }
        }
    }

    /// Every input the model is given, as (width, height).
    struct Sizes(std::sync::Mutex<Vec<(u32, u32)>>);

    impl Model for Sizes {
        fn scale(&self) -> u32 {
            1
        }

        fn run(&self, tile: &Image32) -> Result<Image32> {
            self.0.lock().unwrap().push((tile.width, tile.height));
            Ok(tile.clone())
        }
    }

    #[test]
    fn border_tiles_are_as_large_as_inner_ones() {
        // Stride 32, and the last tile keeps 32 as well: one input size for the whole image.
        let model = Sizes(Default::default());
        run_tiled(&model, &ramp(160, 128), 64, 16, &mut |_, _| true).unwrap();
        assert_eq!(*model.0.lock().unwrap(), vec![(64, 64); 20]);
    }

    #[test]
    fn blend_weights_sum_to_one_everywhere() {
        for (w, h, tile, overlap) in LAYOUTS {
            let jobs = tile_grid(w, h, tile, overlap).unwrap();
            let pad = 2 * effective_overlap(tile, overlap);
            let mut keeps: Vec<(u32, u32)> = jobs
                .iter()
                .filter(|j| j.input.y + j.keep.y == 0)
                .map(|j| (2 * (j.input.x + j.keep.x), 2 * j.keep.w))
                .collect();
            keeps.sort();
            let spans = blend_spans(&keeps, 2 * w, pad);
            let mut sum = vec![0.0f32; 2 * w as usize];
            for s in &spans {
                assert!(s.weights.iter().all(|v| *v > 0.0 && *v <= 1.0));
                for (i, v) in s.weights.iter().enumerate() {
                    sum[s.start as usize + i] += v;
                }
            }
            let label = format!("{w}x{h} tile {tile}/{overlap}");
            assert!(sum.iter().all(|v| (v - 1.0).abs() < 1e-6), "{label}");
            // The border pixels belong to the border tiles alone, at full weight.
            assert_eq!((spans[0].start, spans[0].weights[0]), (0, 1.0), "{label}");
            assert_eq!(spans.last().unwrap().end(), 2 * w, "{label}");

            // In two dimensions: a white image stays white, through the sink as well.
            let mut white = Image32::new(w, h);
            white.data.fill(1.0);
            let mut covered = vec![0u8; (4 * w * h) as usize];
            run_tiled_into(
                &Blended(NearestModel { scale: 2 }),
                &white,
                tile,
                overlap,
                &mut |_, _| true,
                &mut |piece, x0, y0| {
                    assert!(piece.data.iter().all(|v| (v - 1.0).abs() < 1e-6), "{label}");
                    for y in 0..piece.height {
                        for x in 0..piece.width {
                            covered[((y0 + y) * 2 * w + x0 + x) as usize] += 1;
                        }
                    }
                },
            )
            .unwrap();
            assert!(covered.iter().all(|c| *c == 1), "{label}");
        }
    }

    #[test]
    fn blend_weights_follow_the_ramp() {
        // Keep spans 0..8 and 8..16, overlap 8: the ramp is the 4 pixels next to the keep span.
        let spans = blend_spans(&[(0, 8), (8, 8)], 16, 8);
        assert_eq!((spans[0].start, spans[0].end()), (0, 12));
        assert_eq!((spans[1].start, spans[1].end()), (4, 16));
        let ramp = [0.875f32, 0.625, 0.375, 0.125];
        for (i, r) in ramp.into_iter().enumerate() {
            let near = (1.0 / (1.0 + r), r / (1.0 + r));
            assert!((spans[0].weights[7 - i] - near.0).abs() < 1e-6);
            assert!((spans[0].weights[8 + i] - near.1).abs() < 1e-6);
            assert!((spans[1].weights[3 - i] - near.1).abs() < 1e-6);
            assert!((spans[1].weights[4 + i] - near.0).abs() < 1e-6);
        }
        assert!(spans[0].weights[..4].iter().all(|w| *w == 1.0));
        assert!(spans[1].weights[8..].iter().all(|w| *w == 1.0));
    }

    /// Largest difference between horizontal and between vertical neighbours.
    fn largest_steps(img: &Image32) -> (f32, f32) {
        let (mut dx, mut dy) = (0.0f32, 0.0f32);
        for y in 0..img.height {
            for x in 0..img.width {
                let v = img.get(0, x, y);
                if x > 0 {
                    dx = dx.max((v - img.get(0, x - 1, y)).abs());
                }
                if y > 0 {
                    dy = dy.max((v - img.get(0, x, y - 1)).abs());
                }
            }
        }
        (dx, dy)
    }

    #[test]
    fn blending_turns_a_step_between_tiles_into_a_ramp() {
        use crate::backend::fake::TileToneModel;
        // 5x5 tiles (stride 32): the tone alternates along rows and along columns.
        let mut img = Image32::new(150, 140);
        img.data.fill(0.4);
        let run = |blends| {
            let model = TileToneModel::new(2, blends);
            run_tiled(&model, &img, 64, 16, &mut |_, _| true).unwrap()
        };
        let tone = TileToneModel::TONE;
        let hard = largest_steps(&run(false));
        assert!((hard.0 - tone).abs() < 1e-6 && (hard.1 - tone).abs() < 1e-6);
        // The ramp is half the overlap: 16 output pixels.
        let soft_image = run(true);
        let soft = largest_steps(&soft_image);
        let bound = tone / 16.0 + 1e-6;
        assert!(soft.0 <= bound && soft.1 <= bound, "{soft:?} over {bound}");
        // Still between the tones of the tiles, and each tile keeps its own in its middle.
        assert!(
            soft_image
                .data
                .iter()
                .all(|v| (0.4 - 1e-6..=0.4 + tone + 1e-6).contains(v))
        );
        assert!((soft_image.get(0, 32, 32) - 0.4).abs() < 1e-6);
        assert!((soft_image.get(0, 96, 32) - 0.4 - tone).abs() < 1e-6);
    }

    #[test]
    fn blending_reports_and_cancels_like_pasting() {
        let img = ramp(300, 217);
        let progress = |model: &dyn Model| {
            let mut seen = Vec::new();
            run_tiled(model, &img, 64, 8, &mut |d, t| {
                seen.push((d, t));
                true
            })
            .unwrap();
            seen
        };
        let model = NearestModel { scale: 2 };
        assert_eq!(progress(&Blended(model)), progress(&model));
        let mut calls = 0;
        let res = run_tiled(&Blended(model), &img, 64, 8, &mut |_, _| {
            calls += 1;
            false
        });
        assert!(matches!(res, Err(ScaleUpError::Cancelled)));
        assert_eq!(calls, 1);
    }

    fn ramp(w: u32, h: u32) -> Image32 {
        let mut img = Image32::new(w, h);
        for c in 0..3 {
            for y in 0..h {
                for x in 0..w {
                    let v = ((x * 7 + y * 13 + c as u32 * 31) % 256) as f32 / 255.0;
                    img.set(c, x, y, v);
                }
            }
        }
        img
    }

    #[test]
    fn tiled_equals_untiled_nearest() {
        let model = NearestModel { scale: 2 };
        for &(w, h, tile, overlap) in &[
            (5, 3, 64, 8),
            (33, 31, 64, 8),
            (300, 217, 64, 8),
            (1000, 733, 256, 16),
        ] {
            let img = ramp(w, h);
            let tiled = run_tiled(&model, &img, tile, overlap, &mut |_, _| true).unwrap();
            assert_eq!(tiled, model.run(&img).unwrap(), "{w}x{h} tile {tile}");
        }
    }

    #[test]
    fn reflect_pad_values() {
        let mut row = Image32::new(3, 1);
        for (x, v) in [0.1f32, 0.2, 0.3].into_iter().enumerate() {
            row.set(0, x as u32, 0, v);
        }
        let padded = reflect_pad(&row, 2, 0, 0, 0);
        let got: Vec<f32> = (0..5).map(|x| padded.get(0, x, 0)).collect();
        assert_eq!(got, vec![0.3, 0.2, 0.1, 0.2, 0.3]);
        let both = reflect_pad(&row, 1, 1, 2, 0);
        assert_eq!((both.width, both.height), (6, 2));
        assert_eq!(both.get(0, 5, 1), 0.1);
        // A 1-pixel-wide image reflects onto itself.
        let one = reflect_pad(&Image32::new(1, 1), 3, 3, 3, 3);
        assert_eq!((one.width, one.height), (7, 7));
    }

    #[test]
    fn cancel_stops_early() {
        let model = NearestModel { scale: 2 };
        let img = ramp(300, 217);
        let mut calls = 0;
        let res = run_tiled(&model, &img, 64, 8, &mut |done, total| {
            calls += 1;
            assert!(done < total);
            false
        });
        assert!(matches!(res, Err(ScaleUpError::Cancelled)));
        assert_eq!(calls, 1);
    }

    #[test]
    fn progress_counts_every_tile() {
        let model = NearestModel { scale: 2 };
        let img = ramp(300, 217);
        let total_jobs = tile_grid(300, 217, 64, 8).unwrap().len() as u32;
        let mut seen = Vec::new();
        run_tiled(&model, &img, 64, 8, &mut |d, t| {
            seen.push((d, t));
            true
        })
        .unwrap();
        assert_eq!(seen.len() as u32, total_jobs);
        assert_eq!(*seen.last().unwrap(), (total_jobs, total_jobs));
    }
}
