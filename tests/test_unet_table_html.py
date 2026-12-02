import numpy as np

from rapid_doc.model.table.rapid_table_self.table_structure.unet.utils.utils_table_recover import (
    plot_html_table,
)


def test_unet_html_emits_only_spans_larger_than_one():
    points = np.array([[0, 1, 0, 0], [0, 0, 1, 2], [1, 1, 1, 1], [1, 1, 2, 2]])
    text = {0: ["A"], 1: ["B"], 2: ["text rowspan=1"], 3: ["D"]}

    html = plot_html_table(points, text)

    assert html == (
        "<html><body><table>"
        "<tr><td rowspan=2>A</td><td colspan=2>B</td></tr>"
        "<tr><td>text rowspan=1</td><td>D</td></tr>"
        "</table></body></html>"
    )
