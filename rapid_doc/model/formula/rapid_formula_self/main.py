import argparse
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
from tqdm import tqdm

from .inference_engine.base import get_engine
from .model_handler import ModelHandler, ModelProcessor
from rapid_doc.model.common.image import LoadImage
from .utils.typings import EngineType, ModelType, RapidFormulaInput, RapidFormulaOutput
from rapid_doc.model.common.utils import is_url


class RapidFormula:
    def __init__(self, cfg: Optional[RapidFormulaInput] = None):
        if cfg is None:
            cfg = RapidFormulaInput()

        cfg.engine_type = EngineType(cfg.engine_type)
        cfg.model_type = ModelType(cfg.model_type)
        if cfg.model_type == ModelType.RAPID_FORMULA_PDF:
            raise ValueError(
                "rapid_formula_pdf requires PDF glyphs. Use RapidDoc with "
                "formula_config={'model_type': 'rapid_formula_pdf'} for PDF input."
            )
        if not cfg.model_dir_or_path:
            cfg.model_dir_or_path = ModelProcessor.get_model_path(cfg.model_type, cfg.engine_type)

        self.session = get_engine(cfg.engine_type)(cfg)
        self.model_handler = ModelHandler(cfg, self.session)

        self.load_img = LoadImage()

    def __call__(
        self, img_contents: List[Union[str, np.ndarray, bytes, Path]], batch_size: Optional[int] = None, tqdm_enable=False
    ) -> List[RapidFormulaOutput]:
        # 先读取所有图片
        img_contents = [self.load_img(img_content) for img_content in img_contents]
        # A bounded queue lets newly finished CUDA slots take another crop.
        # Start large crops early and restore the caller's order below.
        worker = getattr(getattr(self, "session", None), "decoder_worker", None)
        order = list(range(len(img_contents)))
        if batch_size is None:
            batch_size = getattr(worker, "default_batch_size", 1)
        if getattr(worker, "supports_batch", False) is True:
            if type(batch_size) is not int or batch_size < 1:
                raise ValueError("formula batch_num must be a positive integer")
            batch_size = min(batch_size, 32)
            if batch_size > 1:
                order.sort(key=lambda i: img_contents[i].size, reverse=True)
        batch_results = [None] * len(order)
        with tqdm(total=len(img_contents), desc="Formula Predict", disable=not tqdm_enable) as pbar:
            # 分批处理
            for i in range(0, len(img_contents), batch_size):
                indices = order[i:i + batch_size]
                batch_imgs = [img_contents[j] for j in indices]
                results = self.model_handler(batch_imgs)
                if len(results) != len(indices):
                    raise RuntimeError("Unexpected formula result count")
                for j, result in zip(indices, results):
                    batch_results[j] = result
                pbar.update(len(batch_imgs))  # 用实际处理的数量更新进度条
        return batch_results


def parse_args(arg_list: Optional[List[str]] = None):
    parser = argparse.ArgumentParser()
    parser.add_argument("img_path", type=str, help="Path to image for layout.")
    parser.add_argument(
        "-m",
        "--model_type",
        type=str,
        default=ModelType.RAPID_FORMULA_M.value,
        choices=[v.value for v in ModelType],
        help="Support model type",
    )
    parser.add_argument(
        "-v",
        "--vis",
        action="store_true",
        help="Wheter to visualize the layout results.",
    )
    args = parser.parse_args(arg_list)
    return args


def main(arg_list: Optional[List[str]] = None):
    args = parse_args(arg_list)

    input_args = RapidFormulaInput(
        model_type=ModelType(args.model_type),
    )
    layout_engine = RapidFormula(input_args)

    results = layout_engine(args.img_path)
    print(results)

    if args.vis:
        save_path = "layout_vis.jpg"
        if not is_url(args.img_path):
            save_path = args.img_path.resolve().parent / "layout_vis.jpg"
        results.vis(save_path)


if __name__ == "__main__":
    main()
