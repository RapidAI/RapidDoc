from rapid_doc.model.common.registry import ModelProcessor as BaseProcessor, catalog


class ModelProcessor(BaseProcessor):
    model_map = catalog()["formula"]
