//! Templates for the fixed 15343-vocabulary export. Static constants live in
//! the templates. Model parameters come from the verified ONNX export.
//! See rapidformula/README.md for the two protobuf formats and replacement rules.
use super::{
    messages,
    proto::{Bytes, Field, Msg},
    invalid,
};
use rapiddoc_core::Error;
use std::collections::BTreeMap;

pub(crate) struct Weights(BTreeMap<String, Msg>);

// CUDA ArgMax over a 15343-wide row is expensive. First choose the winning
// 128-column group, then the winning column. Both reductions use first-index
// tie breaking, and the final partial group is padded with negative infinity.
fn grouped_argmax(g: &mut Msg) -> Result<(), Error> {
    use super::{node, attr_i};
    for (name, data) in [
        ("pool_shape", &[5i64, 1, 120, 128][..]),
        ("groups", &[5, 120, 128]),
        ("scores_shape", &[5, 120]),
        ("width", &[128]),
        ("flat", &[5]),
    ] {
        let mut t = Msg::default();
        t.set_text(8, name);
        t.set_int(1, data.len() as i64);
        t.set_int(2, 7);
        t.replace(7, data.iter().map(|x| Field::integer(7, *x)).collect());
        g.fields.push(Field::nested(5, &t));
    }
    let mut neg = Msg::default();
    neg.set_text(8, "minus_inf");
    neg.set_int(2, 1);
    neg.replace(1, vec![Field::integer(1, 5), Field::integer(1, 17)]);
    let mut raw = Field::text(9, "");
    raw.data = Bytes::new(f32::NEG_INFINITY.to_le_bytes().repeat(85));
    neg.fields.push(raw);
    g.fields.push(Field::nested(5, &neg));
    let mut nodes = vec![];
    let mut done = false;
    for field in g.all(1) {
        let op = field.msg()?;
        if done || op.text(4)? != "ArgMax" {
            nodes.push(field);
            continue;
        }
        let x = op.text(1)?;
        let y = op.text(2)?;
        let mut add = |kind: &str, inputs: &[&str], output: &str, attrs: Vec<Msg>| {
            let args = inputs.iter().map(|s| s.to_string()).collect::<Vec<_>>();
            nodes.push(Field::nested(
                1,
                &node(kind, &args, &[output.to_owned()], "", attrs),
            ));
        };
        add(
            "Concat",
            &[&x, "minus_inf"],
            "padded",
            vec![attr_i("axis", 1)],
        );
        add("Reshape", &["padded", "groups"], "rows", vec![]);
        add("Reshape", &["padded", "pool_shape"], "pool_input", vec![]);
        add(
            "MaxPool",
            &["pool_input"],
            "pooled",
            vec![
                super::attr_ints("kernel_shape", &[1, 128]),
                super::attr_ints("strides", &[1, 128]),
            ],
        );
        add("Reshape", &["pooled", "scores_shape"], "maxima", vec![]);
        add("ArgMax", &["maxima"], "winner", vec![attr_i("axis", 1)]);
        add(
            "ArgMax",
            &["rows"],
            "columns",
            vec![attr_i("axis", 2), attr_i("keepdims", 0)],
        );
        add(
            "GatherElements",
            &["columns", "winner"],
            "column",
            vec![attr_i("axis", 1)],
        );
        add("Mul", &["winner", "width"], "base", vec![]);
        add("Add", &["base", "column"], "index", vec![]);
        add("Reshape", &["index", "flat"], &y, vec![]);
        done = true;
    }
    g.replace(1, nodes);
    Ok(())
}

fn half(bytes: &[u8]) -> f32 {
    let u = u16::from_le_bytes([bytes[0], bytes[1]]) as u32;
    let sign = (u & 0x8000) << 16;
    let e = (u >> 10) & 31;
    let frac = u & 1023;
    if e == 0 {
        return (if sign == 0 { 1.0 } else { -1.0 }) * frac as f32 * (1.0 / 16777216.0);
    }
    f32::from_bits(sign | ((if e == 31 { 255 } else { e + 112 }) << 23) | (frac << 13))
}

/// Skip the graph and tokenizer without allocating the model for unrelated ORT sessions.
fn has_name(path: &std::path::Path) -> Option<bool> {
    use std::io::{BufReader, Read, Seek, SeekFrom};
    fn varint(r: &mut impl Read) -> Option<u64> {
        let mut value = 0;
        for shift in (0..64).step_by(7) {
            let mut b = [0];
            r.read_exact(&mut b).ok()?;
            value |= u64::from(b[0] & 127) << shift;
            if b[0] < 128 {
                return Some(value);
            }
        }
        None
    }
    let mut r = BufReader::new(std::fs::File::open(path).ok()?);
    while let Some(key) = varint(&mut r) {
        let size = match key & 7 {
            0 => {
                varint(&mut r)?;
                continue;
            }
            1 => 8,
            2 => varint(&mut r)?,
            5 => 4,
            _ => return None,
        };
        if key == (14 << 3 | 2) && size <= 256 {
            let mut bytes = vec![0; size as usize];
            r.read_exact(&mut bytes).ok()?;
            let entry = Msg::decode(bytes).ok()?;
            if entry.text(1).ok()? == "model_name" {
                return Some(entry.text(2).ok()? == "RapidFormula-M");
            }
        } else {
            r.seek(SeekFrom::Current(i64::try_from(size).ok()?)).ok()?;
        }
    }
    Some(false)
}

pub(crate) struct V1(Msg);

impl V1 {
    pub(crate) fn detect(path: &std::path::Path) -> Option<Self> {
        if !has_name(path)? {
            return None;
        }
        let model = Msg::decode(std::fs::read(path).ok()?).ok()?;
        Self::validate(&model).ok()?;
        Some(Self(model))
    }

    fn validate(m: &Msg) -> Result<(), Error> {
        let mut meta = BTreeMap::new();
        for field in m.all(14) {
            let entry = field.msg()?;
            let key = entry.text(1)?;
            if matches!(
                key.as_str(),
                "model_name" | "architecture" | "architecture_version"
            ) && meta.insert(key, entry.text(2)?).is_some()
            {
                return Err(invalid("duplicate architecture metadata"));
            }
        }
        for (key, value) in [
            ("model_name", "RapidFormula-M"),
            ("architecture", "rapidformula"),
            ("architecture_version", "1"),
        ] {
            if meta.get(key).map(String::as_str) != Some(value) {
                return Err(invalid("unsupported RapidFormula architecture"));
            }
        }
        let g = m.sub(7)?;
        let feature = g.sub(13)?.text(1)?;
        let nodes = g.all(1);
        let boundary = nodes
            .windows(2)
            .find(|pair| {
                pair[1]
                    .msg()
                    .and_then(|n| n.text(3))
                    .is_ok_and(|s| s.starts_with("cross_"))
            })
            .ok_or_else(|| invalid("missing encoder boundary"))?;
        if boundary[0].msg()?.text(2)? != feature || boundary[1].msg()?.text(1)? != feature {
            return Err(invalid("incorrect encoder boundary"));
        }
        let mut tensors = BTreeMap::new();
        for field in g.all(5) {
            let t = field.msg()?;
            let name = t.text(8)?;
            if tensors.insert(name, t).is_some() {
                return Err(invalid("duplicate tensor"));
            }
        }
        let check = |key: &str, ty: i64, dims: &[i64]| -> Result<(), Error> {
            let t = tensors.get(key).ok_or_else(|| invalid(key))?;
            let width = match ty {
                7 => 8,
                10 => 2,
                _ => 4,
            };
            if t.int(2, 0)? != ty
                || t.ints(1)? != dims
                || t.one(9).map(|f| f.data.as_ref().len())
                    != Some(width * dims.iter().product::<i64>() as usize)
            {
                return Err(invalid(key));
            }
            Ok(())
        };
        check("table", 7, &[15343])?;
        check("draft_map", 7, &[15343])?;
        check("draft_local", 7, &[512])?;
        check("draft_token.weight", 10, &[513, 64])?;
        check("draft_net.0.weight", 10, &[384, 576])?;
        check("draft_net.2.weight", 10, &[2048, 384])?;
        check(
            "step_decoder_model_decoder_embed_tokens_weight_half",
            10,
            &[15343, 512],
        )?;
        check(
            "step_decoder_model_decoder_embed_positions_weight_half",
            10,
            &[2562, 512],
        )?;
        check("step_onnx::MatMul_715_half", 10, &[512, 15343])?;
        check("cross_onnx::MatMul_266", 1, &[2048, 512])?;
        if tensors
            .keys()
            .filter(|k| k.starts_with("step_onnx::MatMul_"))
            .count()
            != 49
        {
            return Err(invalid("unexpected decoder layer count"));
        }
        for i in 0..48 {
            let dims = match i % 8 {
                6 => [512, 2048],
                7 => [2048, 512],
                _ => [512, 512],
            };
            check(&format!("step_onnx::MatMul_{}_half", 667 + i), 10, &dims)?;
        }
        for i in 267..279 {
            check(&format!("cross_onnx::MatMul_{i}"), 1, &[512, 512])?;
        }
        let w = Weights(tensors);
        for (key, limit) in [("draft_map", 513), ("draft_local", 15343)] {
            if w.ints(key)?.iter().any(|i| !(0..limit).contains(i)) {
                return Err(invalid(key));
            }
        }
        Ok(())
    }

    pub(crate) fn split(&self, compact: bool) -> Result<(Vec<u8>, Weights), Error> {
        let mut m = self.0.clone();
        let mut g = m.sub(7)?;
        let mut nodes = Vec::new();
        for f in g.all(1) {
            if f.msg()?.text(3)?.starts_with("cross_") {
                break;
            }
            nodes.push(f);
        }
        g.replace(1, nodes);
        let mut encoder = Vec::new();
        let mut weights = BTreeMap::new();
        for f in g.all(5) {
            let t = f.msg()?;
            let k = t.text(8)?;
            if k.starts_with("encoder_") {
                encoder.push(f);
            } else {
                weights.insert(k, t);
            }
        }
        if compact {
            let plan = Msg::decode(include_bytes!("rapidformula/encoder.pb").to_vec())?;
            g.replace(1, plan.all(1));
            encoder.extend(plan.all(5));
        }
        g.replace(5, encoder);
        g.replace(12, vec![Field::nested(12, &g.sub(13)?)]);
        g.replace(13, vec![]);
        m.set_sub(7, &g);
        Ok((m.encode(), Weights(weights)))
    }
}
impl Weights {
    fn raw(&self, k: &str) -> Result<&[u8], Error> {
        self.0
            .get(k)
            .and_then(|t| t.one(9))
            .map(|v| v.data.as_ref())
            .ok_or_else(|| invalid(format!("missing tensor {k}")))
    }
    pub(crate) fn ints(&self, k: &str) -> Result<Vec<i64>, Error> {
        Ok(self
            .raw(k)?
            .chunks_exact(8)
            .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
            .collect())
    }
    pub(crate) fn floats(&self, k: &str) -> Result<Vec<f32>, Error> {
        let b = self.raw(k)?;
        match self.0[k].int(2, 0)? {
            10 => Ok(b.chunks_exact(2).map(half).collect()),
            1 => Ok(b
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                .collect()),
            _ => Err(invalid("expected floating point weights")),
        }
    }
    fn qkv(&self, i: usize) -> Result<Vec<u8>, Error> {
        let mut data = Vec::with_capacity(512 * 1536 * 2);
        let a = (0..3)
            .map(|j| self.raw(&format!("step_onnx::MatMul_{}_half", 667 + 8 * i + j)))
            .collect::<Result<Vec<_>, _>>()?;
        for n in 0..512 {
            for t in &a {
                data.extend_from_slice(&t[n * 1024..(n + 1) * 1024]);
            }
        }
        Ok(data)
    }
    pub(crate) fn packed(&self, k: &str) -> Result<Vec<f32>, Error> {
        let mut out = Vec::new();
        if let Some(index) = k.strip_prefix("qkv/") {
            out.extend(
                self.qkv(index.parse().map_err(invalid)?)?
                    .chunks_exact(2)
                    .map(half),
            );
        } else if let Some(i) = k.strip_prefix("bias/") {
            for c in ['q', 'k', 'v'] {
                out.extend(self.floats(&format!(
                    "step_decoder_model_decoder_layers_{i}_self_attn_{c}_proj_bias"
                ))?);
            }
        } else if let Some(name) = k.strip_prefix("transpose/") {
            let a = self.floats(name)?;
            let cols = if name == "draft_net.0.weight" {
                576
            } else {
                384
            };
            for j in 0..cols {
                out.extend(a.iter().skip(j).step_by(cols).copied());
            }
        } else if k == "mapped" {
            let a = self.floats("draft_token.weight")?;
            for i in self.ints("draft_map")? {
                let p = i as usize * 64;
                out.extend_from_slice(&a[p..p + 64]);
            }
        } else {
            return self.floats(k);
        }
        Ok(out)
    }
    pub(crate) fn graph(&self, size: usize, cuda: bool) -> Result<Vec<u8>, Error> {
        let template: &[u8] = match size {
            1 => include_bytes!("rapidformula/cpu.pb"),
            0 => include_bytes!("rapidformula/0.pb"),
            128 => include_bytes!("rapidformula/128.pb"),
            512 => include_bytes!("rapidformula/512.pb"),
            2565 => include_bytes!("rapidformula/2565.pb"),
            _ => return Err(invalid("unknown decoder size")),
        };
        let mut m = Msg::decode(template.to_vec())?;
        let mut g = m.sub(7)?;
        let mut tensors = Vec::new();
        for mut t in messages(&g, 5)? {
            if let Some(f) = t.one(12) {
                let k = f.string()?.to_owned();
                t.replace(12, vec![]);
                if size == 1 && self.0.contains_key(&k) {
                    if k != "emptykv" {
                        t = self.0[&k].clone();
                    }
                } else {
                    let raw = if size == 1 {
                        let n: usize = k
                            .split('_')
                            .nth(2)
                            .ok_or_else(|| invalid("invalid projection"))?
                            .parse()
                            .map_err(invalid)?;
                        self.qkv((n - 667) / 8)?
                    } else {
                        self.packed(&k)?
                            .into_iter()
                            .flat_map(f32::to_le_bytes)
                            .collect()
                    };
                    let mut field = Field::text(9, "");
                    field.data = Bytes::new(raw);
                    t.replace(9, vec![field]);
                }
            }
            tensors.push(Field::nested(5, &t));
        }
        g.replace(5, tensors);
        if cuda && size >= 128 {
            grouped_argmax(&mut g)?;
        }
        m.set_sub(7, &g);
        Ok(m.encode())
    }
}

#[test]
fn templates_keep_their_graph_and_parameter_contracts() {
    let encoder = Msg::decode(include_bytes!("rapidformula/encoder.pb").to_vec()).unwrap();
    assert_eq!(encoder.all(1).len(), 1375);
    assert_eq!(encoder.all(5).len(), 493);
    for (bytes, nodes, slots) in [
        (&include_bytes!("rapidformula/cpu.pb")[..], 139, 197),
        (&include_bytes!("rapidformula/0.pb")[..], 50, 26),
        (&include_bytes!("rapidformula/128.pb")[..], 310, 118),
        (&include_bytes!("rapidformula/512.pb")[..], 310, 118),
        (&include_bytes!("rapidformula/2565.pb")[..], 310, 118),
    ] {
        let graph = Msg::decode(bytes.to_vec()).unwrap().sub(7).unwrap();
        assert_eq!(graph.all(1).len(), nodes);
        let tensors = messages(&graph, 5).unwrap();
        assert_eq!(tensors.iter().filter(|t| t.one(12).is_some()).count(), slots);
    }
}
