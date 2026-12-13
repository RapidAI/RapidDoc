"""Split the exported PP-FormulaNet graph at the decoder's captured encoder features."""


def partition_formula(path, *, project=False):
    import onnx
    from onnx.utils import Extractor

    model = None
    if project:
        from rapid_doc.backend.formula_projection import load_original
        model = load_original(path)
        project = model is not None
    if model is None:
        model = onnx.load(str(path))
    onnx.external_data_helper.convert_model_from_external_data(model)
    graph = model.graph
    if len(graph.input) != 1 or not graph.node or graph.node[-1].op_type != "Loop":
        raise ValueError("Expected a single-input FormulaNet model with a final Loop")
    body = next(attr.g for attr in graph.node[-1].attribute if attr.name == "body")
    local = {v.name for v in body.input} | {v.name for v in body.initializer}
    local.update(name for node in body.node for name in node.output)
    captures = {name for node in body.node for name in node.input if name} - local
    # In the hoisted FormulaNet M export, the CPU decoder projects the
    # encoder feature once. Extractor cannot follow implicit Loop captures.
    extra = []
    if captures == {"p2o.pd_op.transpose.0.0", "Add.21"} and len(graph.node) >= 3:
        mm, add = graph.node[-3:-1]
        if (mm.op_type == "MatMul"
                and list(mm.input) == ["p2o.pd_op.transpose.0.0", "linear_292.w_0"]
                and add.op_type == "Add"
                and list(add.input) == [mm.output[0], "linear_292.b_0"]
                and list(add.output) == ["Add.21"]):
            captures.remove("Add.21")
            extra.append("Add.21")
    if len(captures) != 1:
        raise ValueError("Expected one captured FormulaNet encoder feature")
    feature, = captures
    if not any(node.op_type == "Transpose" and feature in node.output for node in graph.node):
        raise ValueError("Unknown FormulaNet feature boundary")
    extractor = Extractor(model)
    encoder = extractor.extract_model([graph.input[0].name], [feature])
    decoder = extractor.extract_model([feature], [v.name for v in graph.output] + extra)
    if project:
        from rapid_doc.backend.formula_projection import hoist
        hoist(decoder)
    if extra:
        decoder.graph.value_info.append(decoder.graph.output[-1])
        del decoder.graph.output[-1]
    encoder.metadata_props.extend(model.metadata_props)
    onnx.checker.check_model(encoder)
    onnx.checker.check_model(decoder)
    return encoder.SerializeToString(), decoder.SerializeToString()
