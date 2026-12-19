"""ONNX session accessors shared by RapidDoc model adapters."""


class ONNXRuntimeError(Exception):
    pass


class OnnxSessionMixin:
    def get_metadata(self):
        return self.session.get_modelmeta().custom_metadata_map

    def run_single_input(self, image):
        try:
            return self.session.run(self.get_output_names(), {self.get_input_names()[0]: image})
        except Exception as exc:
            raise ONNXRuntimeError(str(exc)) from exc

    def get_input_names(self):
        return [value.name for value in self.session.get_inputs()]

    def get_output_names(self):
        decoder = getattr(self, "decoder_session", None)
        session = self.session if decoder is None else decoder
        return [value.name for value in session.get_outputs()]

    def get_character_list(self, key="character"):
        return self.get_metadata()[key].splitlines()

    def have_key(self, key="character"):
        return key in self.get_metadata()
