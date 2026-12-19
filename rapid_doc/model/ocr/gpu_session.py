"""Install GPU sessions without replacing caller-supplied RapidOCR sessions."""
from rapid_doc.backend.ort_runtime import CUDA, auto_device, check_provider, create_model_session


class _DmlRecognitionSession:
    """Avoid DirectML's per-width compilation for dynamically widened OCR lines."""

    def __init__(self, primary, cpu, width):
        self._primary = primary
        self._cpu = cpu
        self._width = width

    def __getattr__(self, name):
        return getattr(self._primary, name)

    def run(self, output_names, input_feed, *args, **kwargs):
        image = next(iter(input_feed.values()))
        session = self._cpu if image.shape[-1] > self._width else self._primary
        return session.run(output_names, input_feed, *args, **kwargs)


def install_gpu_sessions(engine, device):
    """Keep user sessions and non-ORT engines intact. Never hide CPU-only fallback."""
    selected = auto_device() if device == "auto" else device
    if selected == "cpu":
        return
    for task, adapter in (("Det", engine.text_det), ("Rec", engine.text_rec)):
        cfg = getattr(engine.cfg, task)
        if getattr(cfg.engine_type, "value", cfg.engine_type) != "onnxruntime" or cfg.get("session") is not None:
            continue
        base = adapter.session
        if selected.startswith("cuda") and device != "auto":
            check_provider(base.session, CUDA, cfg.model_path)
            continue
        # Reuse RapidOCR's original session for CPU comparisons and fallback.
        original = base.session
        options = cfg.get("engine_cfg") or {}
        if options.get("use_coreml") and "CoreMLExecutionProvider" in original.get_providers():
            continue
        session = create_model_session(
            cfg.model_path, original.get_session_options, cfg=options, device=device, cpu_session=original,
        )
        if device == "auto" and selected == "dml" and task == "Rec" and session is not original:
            from rapid_doc.backend.ort_calibration import calibration_enabled

            if calibration_enabled():
                session = _DmlRecognitionSession(session, original, adapter.rec_image_shape[2])
        base.session = session
