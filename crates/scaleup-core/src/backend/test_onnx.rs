//! Writes tiny ONNX files for tests: just enough protobuf, so that no fixtures or Python are
//! needed.

pub(crate) const FLOAT: u64 = 1;
pub(crate) const FLOAT16: u64 = 10;

fn varint(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn number(field: u64, v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    varint(field << 3, &mut out);
    varint(v, &mut out);
    out
}

fn bytes(field: u64, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    varint(field << 3 | 2, &mut out);
    varint(body.len() as u64, &mut out);
    out.extend_from_slice(body);
    out
}

/// A tensor of `elem` type; a negative dimension is dynamic.
fn value_info(name: &str, elem: u64, shape: &[i64]) -> Vec<u8> {
    let dims: Vec<u8> = shape
        .iter()
        .enumerate()
        .flat_map(|(i, &d)| {
            let dim = match u64::try_from(d) {
                Ok(d) => number(1, d),
                Err(_) => bytes(2, format!("d{i}").as_bytes()),
            };
            bytes(1, &dim)
        })
        .collect();
    let tensor = [number(1, elem), bytes(2, &dims)].concat();
    [bytes(1, name.as_bytes()), bytes(2, &bytes(1, &tensor))].concat()
}

/// A model whose output is its first input (`Identity`), or the sum of its two inputs (`Add`).
/// The inputs are named `input`, `input1`.
pub(crate) fn model(elem: u64, inputs: &[&[i64]]) -> Vec<u8> {
    let names = ["input", "input1"];
    let op = if inputs.len() == 1 { "Identity" } else { "Add" };
    let mut node: Vec<u8> = names[..inputs.len()]
        .iter()
        .flat_map(|n| bytes(1, n.as_bytes()))
        .collect();
    node.extend(bytes(2, b"output"));
    node.extend(bytes(4, op.as_bytes()));
    let mut graph = [bytes(1, &node), bytes(2, b"tiny")].concat();
    for (name, shape) in names.iter().zip(inputs) {
        graph.extend(bytes(11, &value_info(name, elem, shape)));
    }
    graph.extend(bytes(12, &value_info("output", elem, inputs[0])));
    [number(1, 8), bytes(7, &graph), bytes(8, &number(2, 18))].concat()
}
