import time

from loguru import logger

from rapid_doc.model.formula.rapid_formula_pdf import RapidFormulaPdfModel, use_pdf_formula_fastpath
from rapid_doc.model.formula.rapid_formula_self import ModelType, RapidFormula, RapidFormulaInput, EngineType
from rapid_doc.utils.config_reader import get_device

class RapidFormulaModel(object):
    def __init__(self, formula_config=None):
        cfg = RapidFormulaInput()
        device = get_device()
        if device.startswith(("cuda", "npu")):
            device_id = int(device.partition(":")[2] or 0)
            provider = "cuda" if device.startswith("cuda") else "cann"
            cfg.engine_cfg = {f"use_{provider}": True, f"{provider}_ep_cfg.device_id": device_id}

        raw_cfg = dict(formula_config or {})
        use_pdf = use_pdf_formula_fastpath(raw_cfg)
        is_pdf_only = raw_cfg.get("model_type") in (
            ModelType.RAPID_FORMULA_PDF,
            ModelType.RAPID_FORMULA_PDF.value,
        )

        self.pdf_engine = None
        self.pdf_pending = False
        if use_pdf:
            pdf_model_path = raw_cfg.get("pdf_model_dir_or_path")
            if pdf_model_path is None and is_pdf_only:
                pdf_model_path = raw_cfg.get("model_dir_or_path")
            self._pdf_cfg = raw_cfg.get("engine_cfg") or cfg.engine_cfg
            if is_pdf_only or pdf_model_path is not None:
                self.pdf_engine = RapidFormulaPdfModel(
                    model_dir_or_path=pdf_model_path, engine_cfg=self._pdf_cfg,
                )
            else:
                self.pdf_pending = True

        if is_pdf_only:
            self.latex_engine = None
            return

        if formula_config is not None:
            # 遍历字典，把传入配置设置到 default_cfg 对象中
            for key, value in formula_config.items():
                if hasattr(cfg, key):
                    setattr(cfg, key, value)
        self.latex_engine = RapidFormula(cfg=cfg)

    def predict_pdf_entries(self, entries):
        # BatchAnalyze serializes recognition. Never require a second model
        # download on image-only runs, or repeat a failed download per page.
        if self.pdf_pending and any(RapidFormulaPdfModel.eligible(e) for e in entries):
            self.pdf_pending = False
            try:
                self.pdf_engine = RapidFormulaPdfModel(engine_cfg=self._pdf_cfg)
            except Exception as exc:
                logger.warning("RapidFormula-PDF unavailable, using visual recognition: {}", exc)
                return [("", False, "model_unavailable") for _ in entries]
        if self.pdf_engine is None:
            return [("", False, "disabled") for _ in entries]
        return self.pdf_engine.predict_pdf_entries(entries, allow_fallback=self.latex_engine is not None)

    def predict(self, image):
        return self.batch_predict(images=[image], batch_size=1)[0]

    def batch_predict(self, images: list, batch_size) -> list[str]:
        if self.latex_engine is None:
            return ["" for _ in images]
        images_formula_res = []
        all_results = self.latex_engine(img_contents=images, batch_size=batch_size, tqdm_enable=True)
        for results in all_results:
            # fixed_str = latex_rm_whitespace(results.rec_formula)
            # images_formula_res.append(fixed_str)
            images_formula_res.append(results.rec_formula)
        return images_formula_res


if __name__ == "__main__":
    # cfg = RapidFormulaInput(model_type=ModelType.PP_FORMULANET_PLUS_M, engine_type=EngineType.ONNXRUNTIME)
    cfg = RapidFormulaInput(model_type=ModelType.PP_FORMULANET_PLUS_M, engine_type=EngineType.ONNXRUNTIME)

    engine_cfg = {'use_cuda': True, "cuda_ep_cfg.device_id": 0} #onnx
    cfg.engine_cfg = engine_cfg
    layout_engine = RapidFormula(cfg=cfg)

    img_path = r"C:\ocr\latex\6.png"
    img_paths = [img_path] * 10
    start_time = time.time()
    for path in img_paths:
        results = layout_engine([path], batch_size=4)
        print(results[0].rec_formula)
    print(f"总运行时间: {time.time() - start_time}秒")
