//! Guards against hub downloads that cannot run: denied architectures, page links, payloads that
//! are no model file, and ONNX graphs whose inputs the tile pipeline cannot feed.

use std::path::Path;

use super::catalog::ModelCard;
use crate::{Result, ScaleUpError};

/// Architectures no file of which can run: both are video models that take several frames.
const DENIED_ARCHS: [&str; 2] = ["tscunet", "wavesmfa-dyvsr"];

/// Whether no file of this architecture can run in ScaleUP.
pub fn is_unsupported_arch(arch: &str) -> bool {
    DENIED_ARCHS.iter().any(|a| arch.eq_ignore_ascii_case(a))
}

/// Fails for a card of a denied architecture.
pub(crate) fn check_arch(card: &ModelCard) -> Result<()> {
    if is_unsupported_arch(&card.architecture) {
        return Err(ScaleUpError::Model(format!(
            "'{}' cannot run in ScaleUP: {} is a video architecture that needs several frames as input",
            card.id, card.architecture
        )));
    }
    Ok(())
}

/// A Hugging Face file page (`.../blob/<rev>/<file>`) as its download link
/// (`.../resolve/<rev>/<file>`); any other URL as it is.
pub(crate) fn download_url(url: &str) -> String {
    let Some(path) = url.strip_prefix("https://huggingface.co/") else {
        return url.to_owned();
    };
    let mut parts: Vec<&str> = path.split('/').collect();
    // `<owner>/<repo>/blob/...`, with `datasets/` or `spaces/` in front for those.
    let at = if matches!(parts.first(), Some(&("datasets" | "spaces"))) {
        3
    } else {
        2
    };
    match parts.get_mut(at) {
        Some(part) if *part == "blob" => *part = "resolve",
        _ => return url.to_owned(),
    }
    format!("https://huggingface.co/{}", parts.join("/"))
}

/// Whether `prefix` starts a zip archive. A `.pth` file is one too, so only ask this of the
/// other formats.
pub(crate) fn is_zip(prefix: &[u8]) -> bool {
    prefix.starts_with(b"PK\x03\x04") || prefix.starts_with(b"PK\x05\x06")
}

/// The element type of a graph input, as far as the pipeline cares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Element {
    F32,
    F16,
    Other,
}

/// A required input of an ONNX graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct InputInfo {
    pub element: Element,
    /// A dynamic dimension is negative. Empty when the input is not a tensor.
    pub shape: Vec<i64>,
}

/// Why the tile pipeline cannot feed a graph with these inputs, if it cannot: it needs one
/// `[N,3,H,W]` float input whose height and width are free.
pub(crate) fn input_problem(inputs: &[InputInfo]) -> Option<String> {
    let [input] = inputs else {
        return Some(format!(
            "it needs {} inputs, and only single-image models work",
            inputs.len()
        ));
    };
    if input.element == Element::Other {
        return Some("its input is not a float32 tensor".into());
    }
    let [n, c, h, w] = input.shape[..] else {
        return Some(format!(
            "its input has {} dimensions instead of [N,3,H,W]",
            input.shape.len()
        ));
    };
    if c >= 0 && c != 3 {
        return Some(format!(
            "its input has {c} channels instead of 3 (RGB only)"
        ));
    }
    if n >= 0 && n != 1 {
        return Some(format!("its input has a fixed batch size of {n}"));
    }
    if h >= 0 || w >= 0 {
        let side = |d: i64| if d < 0 { "any".into() } else { d.to_string() };
        return Some(format!(
            "its input size is fixed (height {}, width {}), and tiles need any size",
            side(h),
            side(w)
        ));
    }
    None
}

/// Opens the ONNX file and fails when its inputs cannot be fed. A file ONNX Runtime cannot open
/// here is let through with a warning: loading it later reports the reason.
pub(crate) fn check_onnx(id: &str, path: &Path) -> Result<()> {
    let inputs = match crate::backend::ort::inspect_inputs(path) {
        Ok(inputs) => inputs,
        Err(e) => {
            tracing::warn!("could not inspect the ONNX file of '{id}': {e}");
            return Ok(());
        }
    };
    match input_problem(&inputs) {
        Some(why) => Err(ScaleUpError::Model(format!(
            "'{id}' cannot run in ScaleUP: {why}"
        ))),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deny_list() {
        for a in ["tscunet", "TSCUNet", "wavesmfa-dyvsr", "WaveSMFA-DyVSR"] {
            assert!(is_unsupported_arch(a), "{a}");
        }
        for a in ["scunet", "esrgan", "span", "wavesmfa"] {
            assert!(!is_unsupported_arch(a), "{a}");
        }
    }

    #[test]
    fn hugging_face_page_links_become_download_links() {
        for (from, to) in [
            (
                "https://huggingface.co/a/b/blob/main/x.onnx",
                "https://huggingface.co/a/b/resolve/main/x.onnx",
            ),
            (
                "https://huggingface.co/a/b/blob/v1/dir/blob/x.onnx?download=true",
                "https://huggingface.co/a/b/resolve/v1/dir/blob/x.onnx?download=true",
            ),
            (
                "https://huggingface.co/datasets/a/b/blob/main/x.pth",
                "https://huggingface.co/datasets/a/b/resolve/main/x.pth",
            ),
        ] {
            assert_eq!(download_url(from), to);
        }
        for same in [
            "https://huggingface.co/a/b/resolve/main/x.onnx",
            "https://huggingface.co/a/blob/resolve/main/x.onnx",
            "https://github.com/a/b/blob/main/x.onnx",
            "https://huggingface.co.evil.example/a/b/blob/main/x.onnx",
        ] {
            assert_eq!(download_url(same), same);
        }
    }

    #[test]
    fn zip_magic() {
        assert!(is_zip(b"PK\x03\x04rest"));
        assert!(is_zip(b"PK\x05\x06"));
        assert!(!is_zip(b"PK"));
        assert!(!is_zip(b"\x08\x08\x12\x07scaleup"));
    }

    fn input(element: Element, shape: &[i64]) -> InputInfo {
        InputInfo {
            element,
            shape: shape.to_vec(),
        }
    }

    #[test]
    fn a_dynamic_rgb_float_input_is_fine() {
        for i in [
            input(Element::F32, &[1, 3, -1, -1]),
            input(Element::F16, &[-1, 3, -1, -1]),
            input(Element::F32, &[-1, -1, -1, -1]),
        ] {
            assert_eq!(input_problem(std::slice::from_ref(&i)), None, "{i:?}");
        }
    }

    #[test]
    fn inputs_the_pipeline_cannot_feed_are_named() {
        let good = input(Element::F32, &[1, 3, -1, -1]);
        for (inputs, expected) in [
            (vec![], "0 inputs"),
            (vec![good.clone(), good], "2 inputs"),
            (vec![input(Element::Other, &[1, 3, -1, -1])], "float32"),
            (vec![input(Element::F32, &[3, -1, -1])], "3 dimensions"),
            (vec![input(Element::F32, &[1, 15, -1, -1])], "15 channels"),
            (
                vec![input(Element::F32, &[4, 3, -1, -1])],
                "batch size of 4",
            ),
            (
                vec![input(Element::F32, &[1, 3, 256, 256])],
                "height 256, width 256",
            ),
            (
                vec![input(Element::F32, &[1, 3, -1, 64])],
                "height any, width 64",
            ),
        ] {
            let why = input_problem(&inputs).unwrap_or_default();
            assert!(why.contains(expected), "{inputs:?}: {why}");
        }
    }
}
