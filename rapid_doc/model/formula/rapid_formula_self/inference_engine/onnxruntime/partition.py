"""Split the exported PP-FormulaNet graph at the decoder's captured encoder features."""


def partition_formula(path):
    import onnx
    from onnx.utils import Extractor

    model = onnx.load(str(path))
    onnx.external_data_helper.convert_model_from_external_data(model)
    graph = model.graph
    from .rapidformula import is_supported
    if is_supported(model):
        from .unified_runtime import webgpu_parts

        return webgpu_parts(model)
    if len(graph.input) != 1 or not graph.node or graph.node[-1].op_type != "Loop":
        raise ValueError("Expected a single-input FormulaNet model with a final Loop")
    body = next(attr.g for attr in graph.node[-1].attribute if attr.name == "body")
    local = {v.name for v in body.input} | {v.name for v in body.initializer}
    local.update(name for node in body.node for name in node.output)
    captures = {name for node in body.node for name in node.input if name} - local
    if len(captures) != 1:
        raise ValueError("Expected one captured FormulaNet encoder feature")
    feature, = captures
    if not any(node.op_type == "Transpose" and feature in node.output for node in graph.node):
        raise ValueError("Unknown FormulaNet feature boundary")
    extractor = Extractor(model)
    encoder = extractor.extract_model([graph.input[0].name], [feature])
    decoder = extractor.extract_model([feature], [v.name for v in graph.output])
    encoder.metadata_props.extend(model.metadata_props)
    onnx.checker.check_model(encoder)
    onnx.checker.check_model(decoder)
    return encoder.SerializeToString(), decoder.SerializeToString()
