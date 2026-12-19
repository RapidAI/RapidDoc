"""Device selection shared by inference and model downloads."""
import os
import re

DEFAULT_DEVICE = "auto"


def device_from_env() -> str | None:
    mode = (
        os.getenv("RAPID_DOC_DEVICE_MODE", "").strip()
        or os.getenv("MINERU_DEVICE_MODE", "").strip()
        or None
    )
    if mode and not re.fullmatch(r"auto|cpu|webgpu|openvino(?::(?:cpu|gpu|npu))?|mps|all|(?:cuda|npu|dml|directml)(?::[0-9]+)?", mode):
        raise ValueError(f"Unsupported RapidDoc device mode: {mode!r}")
    return mode
