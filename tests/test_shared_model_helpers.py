import inspect

import numpy as np


def test_model_handlers_share_contract():
    from rapid_doc.model.common.model_handler import BaseModelHandler
    from rapid_doc.model.formula.rapid_formula_self.model_handler.pp_formulanet_plus.main import (
        PPFormulaNetPlusModelHandler,
    )
    from rapid_doc.model.layout.rapid_layout_self.model_handler.pp_doclayout.main import (
        PPDocLayoutModelHandler,
    )

    for handler in (PPFormulaNetPlusModelHandler, PPDocLayoutModelHandler):
        assert issubclass(handler, BaseModelHandler)
        assert not inspect.isabstract(handler)


def test_formula_environment_rules():
    from rapid_doc.model.formula import fix_utils
    from rapid_doc.model.formula.rapid_formula_self.model_handler.pp_formulanet_plus import utils

    expression = r"\begin{align}x"
    assert fix_utils.fix_latex_environments(expression) == r"\begin{align}x \end{align}"
    assert utils.fix_latex_environments(expression).rstrip().endswith(r"\end{align}")
    assert utils.latex_rm_whitespace(expression) != fix_utils.latex_rm_whitespace(expression)


def test_shared_visualizers():
    from rapid_doc.model.formula.rapid_formula_self.utils.vis_res import VisLayout as Formula
    from rapid_doc.model.layout.rapid_layout_self.utils.vis_res import VisLayout as Layout
    from rapid_doc.model.reading_order.utils import VisReadOrder

    box = np.array([2, 10, 20, 18])
    for visualizer in (Formula, Layout, VisReadOrder):
        image = np.zeros((24, 24, 3), dtype=np.uint8)
        visualizer.draw_box(image, box)
        assert image[10, 2].tolist() == [0, 0, 255]
        visualizer.draw_text(image, "A", box, font_size=0.25)
        assert image[:10].any()
