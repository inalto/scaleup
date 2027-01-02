//! Output size rules and the final Lanczos3 resize.

use image::imageops::{self, FilterType};
use image::{Rgba, Rgba32FImage, RgbaImage};

use crate::pipeline::UpscaleOptions;
use crate::{Result, ScaleUpError};

/// Final output size. `output_width` wins (height keeps the aspect ratio, rounded, at least 1);
/// otherwise `output_scale` (must be 2, 3 or 4), otherwise the model's own scale.
pub fn target_size(
    in_w: u32,
    in_h: u32,
    model_scale: u32,
    output_scale: Option<u32>,
    output_width: Option<u32>,
) -> Result<(u32, u32)> {
    if let Some(s) = output_scale
        && !(2..=4).contains(&s)
    {
        return Err(ScaleUpError::InvalidOption(format!(
            "output scale must be 2, 3 or 4, got {s}"
        )));
    }
    if let Some(w) = output_width {
        if w == 0 {
            return Err(ScaleUpError::InvalidOption(
                "output width must be positive".into(),
            ));
        }
        let h = (in_h as f64 * w as f64 / in_w as f64).round().max(1.0) as u32;
        return Ok((w, h));
    }
    let s = output_scale.unwrap_or(model_scale);
    Ok((in_w * s, in_h * s))
}

/// What a run does to the size of one image: the model enlarges it `model_factor` times, then it is
/// resampled to `size` if that differs from `model_size`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SizePlan {
    /// The factor the model applies, both passes of a double upscale included.
    pub model_factor: u32,
    /// Width and height as the model leaves them.
    pub model_size: (u32, u32),
    /// Width and height of the result.
    pub size: (u32, u32),
}

impl SizePlan {
    /// Whether the model's output is resampled to another size.
    pub fn resamples(&self) -> bool {
        self.size != self.model_size
    }
}

/// The plan for an `in_w`×`in_h` image, a model of `model_scale` (1 or more) and the size options of
/// `opts`; `double` is two passes of the model. `output_width` or `output_height` fix that side of
/// the result, the other following the aspect ratio (rounded, at least 1); setting both is an error.
/// Otherwise `output_scale` (2, 3 or 4; squared with `double`) applies, and with none of the three
/// the result keeps the size the model gives it.
pub fn size_plan(
    in_w: u32,
    in_h: u32,
    model_scale: u32,
    double: bool,
    opts: &UpscaleOptions,
) -> Result<SizePlan> {
    let passes = |s: u32| if double { s * s } else { s };
    let model_factor = passes(model_scale);
    let model_size = (in_w * model_factor, in_h * model_factor);
    let (width, height) = (opts.output_width, opts.output_height);
    // Also rejects a scale out of range and a zero width.
    let by_width = target_size(in_w, in_h, model_scale, opts.output_scale, width)?;
    let size = match (width, height) {
        (Some(_), Some(_)) => {
            return Err(ScaleUpError::InvalidOption(
                "set the output width or the output height, not both".into(),
            ));
        }
        (Some(_), None) => by_width,
        (None, Some(0)) => {
            return Err(ScaleUpError::InvalidOption(
                "output height must be positive".into(),
            ));
        }
        (None, Some(h)) => {
            let w = (in_w as f64 * h as f64 / in_h as f64).round().max(1.0) as u32;
            (w, h)
        }
        (None, None) => match opts.output_scale {
            Some(s) => (in_w * passes(s), in_h * passes(s)),
            None => model_size,
        },
    };
    Ok(SizePlan {
        model_factor,
        model_size,
        size,
    })
}

/// Lanczos3 resize in premultiplied-alpha space (so transparent pixels do not bleed dark fringes into
/// visible edges); returns a copy when the size already matches.
pub fn resize_rgba(img: &RgbaImage, w: u32, h: u32) -> RgbaImage {
    if img.dimensions() == (w, h) {
        return img.clone();
    }
    if img.pixels().all(|p| p[3] == 255) {
        return imageops::resize(img, w, h, FilterType::Lanczos3);
    }
    let premultiplied = Rgba32FImage::from_fn(img.width(), img.height(), |x, y| {
        let p = img.get_pixel(x, y);
        let a = p[3] as f32 / 255.0;
        Rgba([
            p[0] as f32 / 255.0 * a,
            p[1] as f32 / 255.0 * a,
            p[2] as f32 / 255.0 * a,
            a,
        ])
    });
    let resized = imageops::resize(&premultiplied, w, h, FilterType::Lanczos3);
    let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    RgbaImage::from_fn(w, h, |x, y| {
        let p = resized.get_pixel(x, y);
        let a = p[3].clamp(0.0, 1.0);
        if a <= 0.0 {
            return Rgba([0, 0, 0, 0]);
        }
        Rgba([to_u8(p[0] / a), to_u8(p[1] / a), to_u8(p[2] / a), to_u8(a)])
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ScaleUpError;

    #[test]
    fn target_size_table() {
        assert_eq!(target_size(100, 50, 4, None, None).unwrap(), (400, 200));
        assert_eq!(target_size(100, 50, 4, Some(2), None).unwrap(), (200, 100));
        assert_eq!(target_size(100, 50, 2, Some(3), None).unwrap(), (300, 150));
        assert_eq!(
            target_size(100, 50, 4, Some(2), Some(1920)).unwrap(),
            (1920, 960)
        );
        // 7 * 2 / 3 = 4.67 -> 5 ; 7 * 4 / 3 = 9.33 -> 9
        assert_eq!(target_size(3, 7, 4, None, Some(2)).unwrap(), (2, 5));
        assert_eq!(target_size(3, 7, 4, None, Some(4)).unwrap(), (4, 9));
        // Height never rounds to zero.
        assert_eq!(target_size(1000, 1, 4, None, Some(10)).unwrap(), (10, 1));
        for bad in [0, 1, 5, 8] {
            assert!(matches!(
                target_size(100, 50, 4, Some(bad), None),
                Err(ScaleUpError::InvalidOption(_))
            ));
        }
        assert!(matches!(
            target_size(100, 50, 4, None, Some(0)),
            Err(ScaleUpError::InvalidOption(_))
        ));
    }

    fn opts(
        output_scale: Option<u32>,
        output_width: Option<u32>,
        output_height: Option<u32>,
    ) -> UpscaleOptions {
        UpscaleOptions {
            output_scale,
            output_width,
            output_height,
            ..UpscaleOptions::default()
        }
    }

    #[test]
    fn size_plan_table() {
        // (source, model scale, double, scale, width, height) -> (factor, model size, final size)
        type Case = (
            (u32, u32),
            u32,
            bool,
            [Option<u32>; 3],
            (u32, (u32, u32), (u32, u32)),
        );
        let n = None;
        let cases: &[Case] = &[
            // The model's own scale, 1x included.
            ((100, 50), 1, false, [n, n, n], (1, (100, 50), (100, 50))),
            ((100, 50), 4, false, [n, n, n], (4, (400, 200), (400, 200))),
            ((100, 50), 1, true, [n, n, n], (1, (100, 50), (100, 50))),
            ((100, 50), 2, true, [n, n, n], (4, (400, 200), (400, 200))),
            // A chosen scale, squared by two passes.
            (
                (100, 50),
                1,
                false,
                [Some(4), n, n],
                (1, (100, 50), (400, 200)),
            ),
            (
                (100, 50),
                4,
                false,
                [Some(2), n, n],
                (4, (400, 200), (200, 100)),
            ),
            ((10, 5), 4, true, [Some(2), n, n], (16, (160, 80), (40, 20))),
            // Exact width: the height follows.
            ((3, 7), 4, false, [n, Some(2), n], (4, (12, 28), (2, 5))),
            (
                (100, 50),
                1,
                false,
                [Some(2), Some(30), n],
                (1, (100, 50), (30, 15)),
            ),
            // Exact height: the width follows, rounded, at least 1.
            (
                (100, 50),
                4,
                false,
                [n, n, Some(1080)],
                (4, (400, 200), (2160, 1080)),
            ),
            ((7, 3), 4, false, [n, n, Some(2)], (4, (28, 12), (5, 2))),
            (
                (100, 50),
                1,
                false,
                [Some(2), n, Some(10)],
                (1, (100, 50), (20, 10)),
            ),
            (
                (1, 1000),
                4,
                false,
                [n, n, Some(10)],
                (4, (4, 4000), (1, 10)),
            ),
            (
                (10, 5),
                2,
                true,
                [n, n, Some(100)],
                (4, (40, 20), (200, 100)),
            ),
        ];
        for &((w, h), s, double, [scale, width, height], (factor, model_size, size)) in cases {
            let plan = size_plan(w, h, s, double, &opts(scale, width, height)).unwrap();
            let want = SizePlan {
                model_factor: factor,
                model_size,
                size,
            };
            assert_eq!(
                plan, want,
                "{w}x{h} s={s} double={double} {scale:?} {width:?} {height:?}"
            );
            assert_eq!(plan.resamples(), model_size != size);
        }
    }

    #[test]
    fn size_plan_rejects_bad_options() {
        for bad in [
            opts(None, Some(10), Some(10)),
            opts(None, None, Some(0)),
            opts(None, Some(0), None),
            opts(Some(1), None, None),
            opts(Some(5), None, Some(10)),
        ] {
            assert!(
                matches!(
                    size_plan(100, 50, 4, false, &bad),
                    Err(ScaleUpError::InvalidOption(_))
                ),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn resize_does_not_darken_transparent_edges() {
        // Opaque red on the left, fully transparent black on the right.
        let img = image::RgbaImage::from_fn(16, 4, |x, _| {
            if x < 8 {
                image::Rgba([255, 0, 0, 255])
            } else {
                image::Rgba([0, 0, 0, 0])
            }
        });
        for (w, h) in [(40, 10), (12, 3)] {
            let out = resize_rgba(&img, w, h);
            for p in out.pixels().filter(|p| p[3] >= 8) {
                assert!(
                    p[0] >= 250 && p[1] <= 5 && p[2] <= 5,
                    "{w}x{h}: dark fringe pixel {p:?}"
                );
            }
        }
    }

    #[test]
    fn resize_identity_when_same_size() {
        let img = image::RgbaImage::from_fn(5, 4, |x, y| {
            image::Rgba([x as u8 * 40, y as u8 * 50, 7, 200])
        });
        assert_eq!(resize_rgba(&img, 5, 4), img);
        let half = resize_rgba(&img, 3, 2);
        assert_eq!(half.dimensions(), (3, 2));
    }
}
