//! Output sharpening: a Gaussian unsharp mask over the colour channels.

use image::RgbaImage;

/// Standard deviation of the blur, in output pixels.
const SIGMA: f32 = 1.0;
/// Gain applied to the detail (image minus blur) at an amount of 1.
const MAX_GAIN: f32 = 1.5;
/// The kernel reaches three sigma to each side.
const RADIUS: usize = 3;
const TAPS: usize = 2 * RADIUS + 1;

fn kernel() -> [f32; TAPS] {
    let mut k: [f32; TAPS] = std::array::from_fn(|i| {
        let d = i as f32 - RADIUS as f32;
        (-d * d / (2.0 * SIGMA * SIGMA)).exp()
    });
    let sum: f32 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= sum);
    k
}

/// One row blurred horizontally, as `[r, g, b, weight]` with the colour weighted by alpha. Pixels
/// outside the row repeat the edge.
fn blur_row(row: &[u8], k: &[f32; TAPS], out: &mut [[f32; 4]]) {
    let last = out.len() - 1;
    for (x, acc) in out.iter_mut().enumerate() {
        *acc = [0.0; 4];
        for (i, &kv) in k.iter().enumerate() {
            let at = (x + i).saturating_sub(RADIUS).min(last) * 4;
            let weight = kv * f32::from(row[at + 3]);
            for c in 0..3 {
                acc[c] += weight * f32::from(row[at + c]);
            }
            acc[3] += weight;
        }
    }
}

/// Sharpens `img` in place with an unsharp mask of sigma 1 px: `amount` in `0..=1` (clamped) sets
/// the gain, up to 1.5. An amount of 0 leaves the image untouched.
///
/// Only RGB changes. The blur weights each colour by its alpha, so the colour hidden under
/// transparent pixels does not bleed into the visible ones. It works on the encoded values, without
/// converting to linear light.
pub fn sharpen(img: &mut RgbaImage, amount: f32) {
    let gain = amount.clamp(0.0, 1.0) * MAX_GAIN;
    let (w, h) = (img.width() as usize, img.height() as usize);
    // A NaN amount survives the clamp, and is off too.
    if gain.is_nan() || gain <= 0.0 || w == 0 || h == 0 {
        return;
    }
    let k = kernel();
    let stride = w * 4;
    let pixels: &mut [u8] = img;
    // Only the rows under the kernel are kept, so the extra memory does not grow with the height.
    // A row is blurred before anything writes to it: row `y` is changed once `y + RADIUS` is done.
    let mut ring = vec![vec![[0.0f32; 4]; w]; TAPS];
    let mut blurred = 0;
    for y in 0..h {
        while blurred <= (y + RADIUS).min(h - 1) {
            blur_row(
                &pixels[blurred * stride..][..stride],
                &k,
                &mut ring[blurred % TAPS],
            );
            blurred += 1;
        }
        let rows: [&[[f32; 4]]; TAPS] = std::array::from_fn(|i| {
            let at = (y + i).saturating_sub(RADIUS).min(h - 1);
            ring[at % TAPS].as_slice()
        });
        let (row_pixels, _) = pixels[y * stride..][..stride].as_chunks_mut::<4>();
        for (x, px) in row_pixels.iter_mut().enumerate() {
            let mut acc = [0.0f32; 4];
            for (row, &kv) in rows.iter().zip(&k) {
                for c in 0..4 {
                    acc[c] += kv * row[x][c];
                }
            }
            // Nothing visible anywhere near: there is no colour to compare with.
            if acc[3] <= 0.0 {
                continue;
            }
            for c in 0..3 {
                let v = f32::from(px[c]);
                let detail = v - acc[c] / acc[3];
                px[c] = (v + gain * detail).clamp(0.0, 255.0).round() as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    /// Columns left of the middle are `low`, the rest `high`.
    fn step(low: u8, high: u8) -> RgbaImage {
        RgbaImage::from_fn(16, 9, |x, _| {
            let v = if x < 8 { low } else { high };
            Rgba([v, v, v, 255])
        })
    }

    /// Every channel differs from pixel to pixel, alpha included.
    fn busy(w: u32, h: u32) -> RgbaImage {
        RgbaImage::from_fn(w, h, |x, y| {
            Rgba([
                (x * 37 + y * 11) as u8,
                (x * 5 + y * 53) as u8,
                (x * y * 7) as u8,
                (x * 29 + y * 17) as u8,
            ])
        })
    }

    #[test]
    fn amount_zero_is_bit_identical() {
        for amount in [0.0, -1.0, f32::NAN] {
            let mut img = busy(23, 17);
            sharpen(&mut img, amount);
            assert_eq!(img, busy(23, 17), "{amount}");
        }
    }

    #[test]
    fn a_flat_image_is_unchanged() {
        for v in [0, 1, 127, 254, 255] {
            let flat = RgbaImage::from_pixel(12, 10, Rgba([v, 255 - v, v / 2, 200]));
            let mut img = flat.clone();
            sharpen(&mut img, 1.0);
            assert_eq!(img, flat, "{v}");
        }
    }

    #[test]
    fn a_step_edge_gains_contrast_within_bounds() {
        let mut img = step(80, 160);
        sharpen(&mut img, 1.0);
        let row: Vec<u8> = (0..16).map(|x| img.get_pixel(x, 4)[0]).collect();
        // The two sides of the edge move apart, by less than gain x half the step.
        assert!(row[7] < 80 && row[7] >= 20, "{row:?}");
        assert!(row[8] > 160 && row[8] <= 220, "{row:?}");
        // Beyond the kernel nothing changes.
        assert_eq!(&row[..5], &[80; 5]);
        assert_eq!(&row[11..], &[160; 5]);
        // The edge is vertical, so every row is the same, the border rows included.
        for y in 0..9 {
            for x in 0..16 {
                assert_eq!(img.get_pixel(x, y)[0], row[x as usize], "{x},{y}");
            }
        }
        // A stronger amount moves further.
        let mut half = step(80, 160);
        sharpen(&mut half, 0.5);
        assert!(half.get_pixel(7, 4)[0] > row[7] && half.get_pixel(7, 4)[0] < 80);
    }

    #[test]
    fn overshoot_is_clamped() {
        let mut img = step(2, 253);
        sharpen(&mut img, 1.0);
        assert_eq!(img.get_pixel(7, 4)[0], 0);
        assert_eq!(img.get_pixel(8, 4)[0], 255);
    }

    #[test]
    fn matches_a_direct_two_dimensional_blur() {
        let mut src = busy(13, 11);
        src.pixels_mut().for_each(|p| p[3] = 255);
        let mut out = src.clone();
        sharpen(&mut out, 0.6);
        let k = kernel();
        for (x, y, px) in out.enumerate_pixels() {
            for c in 0..3 {
                let mut blur = 0.0;
                for (j, kj) in k.iter().enumerate() {
                    for (i, ki) in k.iter().enumerate() {
                        let sx = (x as i32 + i as i32 - 3).clamp(0, 12) as u32;
                        let sy = (y as i32 + j as i32 - 3).clamp(0, 10) as u32;
                        blur += ki * kj * f32::from(src.get_pixel(sx, sy)[c]);
                    }
                }
                let v = f32::from(src.get_pixel(x, y)[c]);
                let want = (v + 0.6 * 1.5 * (v - blur)).clamp(0.0, 255.0);
                assert!(
                    (f32::from(px[c]) - want).abs() <= 0.51,
                    "{x},{y},{c}: {} != {want}",
                    px[c]
                );
            }
        }
    }

    #[test]
    fn alpha_is_unchanged() {
        let mut img = busy(23, 17);
        sharpen(&mut img, 1.0);
        let before = busy(23, 17);
        assert_ne!(img, before);
        assert!(img.pixels().zip(before.pixels()).all(|(a, b)| a[3] == b[3]));
    }

    #[test]
    fn hidden_colour_does_not_bleed_into_visible_pixels() {
        // Opaque grey next to fully transparent black.
        let src = RgbaImage::from_fn(10, 6, |x, _| {
            if x < 5 {
                Rgba([100, 100, 100, 255])
            } else {
                Rgba([0, 0, 0, 0])
            }
        });
        let mut img = src.clone();
        sharpen(&mut img, 1.0);
        assert_eq!(img, src);
    }

    #[test]
    fn images_smaller_than_the_kernel_work() {
        for (w, h) in [(1, 1), (1, 9), (9, 1), (2, 3)] {
            let mut img = RgbaImage::from_pixel(w, h, Rgba([9, 8, 7, 255]));
            sharpen(&mut img, 1.0);
            assert!(img.pixels().all(|p| p.0 == [9, 8, 7, 255]), "{w}x{h}");
        }
    }
}
