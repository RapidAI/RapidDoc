use super::*;

const ORIGINAL: &str = "52afa60ff51ad66cd7840a74188a058fe99081e617d3bd780117a2d67d94f50d";

pub(crate) fn projection_enabled(sha: &str) -> bool {
    sha.eq_ignore_ascii_case(ORIGINAL)
        && std::env::var("RAPID_DOC_FORMULA_PROJECTION").as_deref() == Ok("1")
}

pub(crate) fn project_source(source: Vec<u8>) -> Result<Vec<u8>, Error> {
    let mut model = Msg::decode(source)?;
    project(&mut model)?;
    Ok(model.encode())
}

// The original M export projects the same encoder feature on every token.
// Move only the verified MatMul/Add pair and its two private weights.
pub(super) fn project(model: &mut Msg) -> Result<(), Error> {
    let mut graph = model.sub(7)?;
    let mut nodes = messages(&graph, 1)?;
    let mut tail = nodes.pop().ok_or_else(|| invalid("Missing formula Loop"))?;
    let mut attributes = messages(&tail, 5)?;
    let attr = attributes
        .iter_mut()
        .find(|a| a.text(1).ok().as_deref() == Some("body"))
        .ok_or_else(|| invalid("Missing formula body"))?;
    let mut body = attr.sub(6)?;
    let mut ops = messages(&body, 1)?;
    let feature = "p2o.pd_op.transpose.0.0";
    let product = "p2o.sub_block.pd_op.matmul.0.0";
    if tail.text(4)? != "Loop"
        || ops.len() < 7
        || ops[5].text(4)? != "MatMul"
        || ops[5].texts(1)? != [feature, "linear_292.w_0"]
        || ops[5].texts(2)? != [product]
        || ops[6].text(4)? != "Add"
        || ops[6].texts(1)? != [product, "linear_292.b_0"]
        || ops[6].texts(2)? != ["Add.21"]
    {
        return Err(invalid("Unexpected formula projection"));
    }
    for (tag, key, names) in [
        (5, 8, ["linear_292.w_0", "linear_292.b_0"]),
        (13, 1, [product, "Add.21"]),
    ] {
        let mut keep = Vec::new();
        let mut moved = Vec::new();
        for item in body.all(tag) {
            if names.contains(&item.msg()?.text(key)?.as_str()) {
                moved.push(item);
            } else {
                keep.push(item);
            }
        }
        if tag == 5 && moved.len() != 2 {
            return Err(invalid("Missing projection weights"));
        }
        body.replace(tag, keep);
        graph.fields.extend(moved);
    }
    nodes.extend(ops.drain(5..7));
    body.replace(1, ops.iter().map(|n| Field::nested(1, n)).collect());
    attr.set_sub(6, &body);
    tail.replace(5, attributes.iter().map(|a| Field::nested(5, a)).collect());
    nodes.push(tail);
    graph.replace(1, nodes.iter().map(|n| Field::nested(1, n)).collect());
    model.set_sub(7, &graph);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example(feature: &str) -> Msg {
        let mut ops = vec![node("Identity", &[], &[], "", vec![]); 5];
        let product = "p2o.sub_block.pd_op.matmul.0.0";
        ops.push(node(
            "MatMul",
            &[feature.into(), "linear_292.w_0".into()],
            &[product.into()],
            "",
            vec![],
        ));
        ops.push(node(
            "Add",
            &[product.into(), "linear_292.b_0".into()],
            &["Add.21".into()],
            "",
            vec![],
        ));
        let mut body = Msg::default();
        body.replace(1, ops.iter().map(|n| Field::nested(1, n)).collect());
        for name in ["linear_292.w_0", "linear_292.b_0", "other"] {
            let mut weight = Msg::default();
            weight.set_text(8, name);
            body.fields.push(Field::nested(5, &weight));
        }
        let mut attr = Msg::default();
        attr.set_text(1, "body");
        attr.set_sub(6, &body);
        let mut graph = Msg::default();
        graph.set_sub(1, &node("Loop", &[], &[], "", vec![attr]));
        let mut model = Msg::default();
        model.set_sub(7, &graph);
        model
    }

    #[test]
    fn move_only_the_invariant_pair() {
        assert!(project_source(example("state").encode()).is_err());
        let bytes = project_source(example("p2o.pd_op.transpose.0.0").encode()).unwrap();
        let graph = Msg::decode(bytes).unwrap().sub(7).unwrap();
        let ops = messages(&graph, 1).unwrap();
        assert_eq!(
            ops.iter().map(|n| n.text(4).unwrap()).collect::<Vec<_>>(),
            ["MatMul", "Add", "Loop"]
        );
        assert_eq!(graph.all(5).len(), 2);
        let body = ops[2].sub(5).unwrap().sub(6).unwrap();
        assert_eq!(body.all(1).len(), 5);
        assert_eq!(body.sub(5).unwrap().text(8).unwrap(), "other");
    }
}
