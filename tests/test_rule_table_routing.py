from unittest.mock import Mock, patch

import numpy as np

from rapid_doc.model.table.rapid_table import RapidTableModel
from rapid_doc.model.table.rapid_table_self import ModelType
from rapid_doc.model.table.rapid_table_self.utils.typings import RapidTableOutput


def _model(model_type):
    model=RapidTableModel.__new__(RapidTableModel)
    model.model_type=model_type
    return model


def test_single_wired_model_is_rule_eligible_without_classifier():
    assert _model(ModelType.UNET).rule_table_class(np.zeros((10,10,3), dtype=np.uint8)) == ('wired', 1.0)


def test_single_wireless_model_skips_rules():
    assert _model(ModelType.SLANETPLUS).rule_table_class(np.zeros((10,10,3), dtype=np.uint8)) == (None, 1.0)


def test_combined_model_returns_classifier_route_once():
    model=_model(ModelType.UNET_SLANET_PLUS)
    calls=[]
    class Classifier:
        def __call__(self, images, return_scores=False):
            calls.append(images)
            return ['wireless'], [.98], 0.01
    model.table_cls=Classifier()
    assert model.rule_table_class(np.zeros((10,10,3), dtype=np.uint8)) == ('wireless', .98)
    assert len(calls) == 1


def test_unet_tatr_uses_combined_routing_and_branch_specific_ocr():
    unet_html = "<table><tr><td>UNet</td></tr></table>"
    tatr_html = "<table><tr><td>TATR</td></tr></table>"
    unet = Mock(return_value=RapidTableOutput(pred_htmls=[unet_html]))
    tatr = Mock(return_value=RapidTableOutput(pred_htmls=[tatr_html]))
    classifier = Mock(return_value=(["wireless"], [0.7], 0.0))
    with (
        patch("rapid_doc.model.table.rapid_table.RapidTable", side_effect=[unet, tatr]) as make,
        patch("rapid_doc.model.table.rapid_table.TableCls", return_value=classifier),
        patch("rapid_doc.model.table.rapid_table.get_device", return_value="cpu"),
    ):
        model = RapidTableModel(None, {
            "model_type": "unet_tatr",
            "table_transformer.model_dir_or_path": "custom-tatr.onnx",
        })

    configs = [call.args[0] for call in make.call_args_list]
    assert [cfg.model_type for cfg in configs] == [ModelType.UNET, ModelType.TABLE_TRANSFORMER]
    assert configs[1].model_dir_or_path == "custom-tatr.onnx"
    assert model.fallback_model_type is None

    image = np.zeros((20, 20, 3), dtype=np.uint8)
    rows = [[[[1, 1], [10, 1], [10, 10], [1, 10]]], ["A &amp; B"], [0.99]]
    assert model.rule_table_class(image) == ("wireless", 0.7)
    with patch("rapid_doc.model.table.rapid_table.select_best_table_model", return_value=tatr_html) as select:
        assert model.predict(image, rows, table_class="wireless", table_class_score=0.7) == tatr_html
    select.assert_called_once_with(rows, unet_html, tatr_html)
    assert unet.call_args.args[1][0][1] == ["A &amp; B"]
    assert tatr.call_args.args[1][0][1] == ["A & B"]
    assert rows[1] == ["A &amp; B"]

    tatr.reset_mock()
    unet.reset_mock()
    assert model.predict(image, rows, table_class="wired", table_class_score=0.95) == unet_html
    unet.assert_called_once()
    tatr.assert_not_called()
