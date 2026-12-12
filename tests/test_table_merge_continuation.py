from rapid_doc.utils.table_merge import (
    _apply_cell_merge,
    _align_rendered_column_grid,
    _infer_sparse_continuation_cell_merge,
    build_table_state_from_html,
    build_visual_col_mapping,
    perform_table_merge,
)


def test_continuation_aligns_columns_hidden_by_previous_rowspans():
    previous = build_table_state_from_html(
        '<table><tr><td rowspan="3">Category</td><td>Index</td><td colspan="11">Task</td>'
        '<td colspan="3">Person</td><td colspan="3">Work</td></tr>'
        '<tr><td rowspan="2">1</td><td colspan="11" rowspan="2">Task1</td>'
        '<td colspan="3">P1</td><td colspan="3">W1</td></tr>'
        '<tr><td colspan="3">P2</td><td colspan="3">W2</td></tr></table>'
    )
    current = build_table_state_from_html(
        '<table><tr><td rowspan="2"></td><td rowspan="2">2</td><td rowspan="2">Task2</td>'
        '<td>P1</td><td>W3</td></tr><tr><td>P2</td><td>W4</td></tr></table>'
    )
    owner = {'blocks': []}
    perform_table_merge(previous, current, owner, [])
    assert len(previous.rows) == 5
    cells = previous.rows[-2].find_all('td')
    assert [int(c.get('colspan', 1)) for c in cells] == [1, 1, 11, 3, 3]
    assert [int(c.get('rowspan', 1)) for c in cells] == [2, 2, 2, 1, 1]
    assert build_visual_col_mapping(previous.rows, -2) == [0, 1, 2, 13, 16]
    assert build_visual_col_mapping(previous.rows, -1) == [13, 16]
    assert previous.total_cols == 19


def test_larger_continuation_grid_expands_previous_inherited_cells():
    previous = build_table_state_from_html(
        '<table><tr><td rowspan="2">A</td><td rowspan="2">B</td><td>C</td></tr>'
        '<tr><td>D</td></tr></table>'
    )
    current = build_table_state_from_html(
        '<table><tr><td colspan="2">X</td><td colspan="4">Y</td><td colspan="3">Z</td></tr></table>'
    )
    perform_table_merge(previous, current, {'blocks': []}, [])
    assert [int(c.get('colspan', 1)) for c in previous.rows[0].find_all('td')] == [2, 4, 3]
    assert build_visual_col_mapping(previous.rows, 1) == [6]
    assert previous.total_cols == 9


def test_unmapped_interior_boundaries_do_not_partially_rewrite_table():
    source = build_table_state_from_html(
        '<table><tr><td colspan="2">A</td><td colspan="2">B</td><td colspan="2">C</td></tr>'
        '<tr>' + '<td>x</td>'*6 + '</tr></table>'
    )
    reference = build_table_state_from_html(
        '<table><tr><td>X</td><td colspan="3">Y</td><td colspan="5">Z</td></tr></table>'
    )
    original = str(source.soup)
    assert not _align_rendered_column_grid(source, reference, 0, 0)
    assert str(source.soup) == original
    assert source.total_cols == 6


def test_sparse_page_break_row_continues_previous_cells():
    previous = build_table_state_from_html(
        '<table><tr><td>9</td><td>海南（取送</td><td>1</td>'
        '<td>山东核电设备制造有</td></tr></table>'
    )
    current = build_table_state_from_html(
        '<table><tr><td></td><td>费）</td><td></td><td>限公司</td></tr>'
        '<tr><td>10</td><td>海南（不含税）</td><td>1</td><td>山东公司</td></tr></table>'
    )

    flags = _infer_sparse_continuation_cell_merge(previous, current, 0)
    assert flags == [1, 1, 1, 1]
    current.owner_block['cell_merge'] = flags
    _apply_cell_merge(previous, current, 0)

    assert len(current.rows) == 1
    assert previous.rows[-1].find_all('td')[1].get_text() == '海南（取送费）'
    assert previous.rows[-1].find_all('td')[3].get_text() == '山东核电设备制造有限公司'


def test_sparse_first_row_with_key_is_not_inferred_as_continuation():
    previous = build_table_state_from_html(
        '<table><tr><td>9</td><td>old</td><td>1</td></tr></table>'
    )
    current = build_table_state_from_html(
        '<table><tr><td>10</td><td>new</td><td></td></tr>'
        '<tr><td>11</td><td>next</td><td>1</td></tr></table>'
    )
    assert _infer_sparse_continuation_cell_merge(previous, current, 0) is None

def test_explicit_blank_cell_preserves_independent_boundary_and_inherited_rowspan():
    previous = build_table_state_from_html(
        '<table><tr><td rowspan="2">ID</td><td>X</td></tr><tr><td>Y</td></tr></table>'
    )
    current = build_table_state_from_html(
        '<table><tr><td rowspan="2"></td><td></td></tr><tr><td>Z</td></tr></table>'
    )
    current.owner_block["cell_merge"] = [1, 0]
    _apply_cell_merge(previous, current, 0)

    assert previous.rows[0].td["rowspan"] == "4"
    assert len(current.rows) == 2
    assert len(current.rows[0].find_all("td")) == 1
    assert previous.tail_occupied == {0: {0}, 1: {0}}

def test_grouped_caption_requires_a_continuation_word_boundary(monkeypatch):
    from rapid_doc.backend.pipeline import pipeline_middle_json_mkcontent
    from rapid_doc.utils.table_merge import _is_continuation_caption

    monkeypatch.setattr(pipeline_middle_json_mkcontent, "merge_para_with_text", lambda text: text)
    for caption in ("Cont'd Table 3", "Table 4 (Cont'd.)", "续表 1", "续上表规格", "Ｃｏｎｔ． Table 3", "Continued: Table 3", "Cont’d Table 3"):
        assert _is_continuation_caption(caption)
    for caption in ("Continuation index", "Continuedness", "Cont’dness", "Table 4. Status"):
        assert not _is_continuation_caption(caption)


def test_cross_page_cell_keeps_styles_and_meaningful_hyphens():
    from bs4 import BeautifulSoup
    from rapid_doc.utils.table_merge import _append_merged_cell_content

    for start, end, expected in [
        ("<b>金额12.5</b>", "<i>00</i>", "<b>金额12.5</b><i>00</i>"),
        ("<b>inter-</b>", "national", "<b>inter-</b>national"),
        ("<b>inter&shy;</b>", "national", "<b>inter</b>national"),
        ("设备000", "4", "设备0004"),
        ("17", "32", "17 32"),
        ("12,", "345", "12,345"),
        ("0.35", "0.18", "0.35 0.18"),
    ]:
        doc = BeautifulSoup(f"<table><tr><td>{start}</td><td>{end}</td></tr></table>", "html.parser")
        a, b = doc.find_all("td")
        _append_merged_cell_content(a, b)
        assert a.decode_contents() == expected

def test_nested_inline_objects_stop_cross_page_number_detection():
    from bs4 import BeautifulSoup
    from rapid_doc.utils.table_merge import _append_merged_cell_content

    for barrier in ('<eq>x</eq>', '<img src="a"/>', '<br/>', '<span data-block-type="code">x</span>'):
        for start, end in [
            (f'12.<b>{barrier}17</b>', '32'),
            ('12,', f'<i>34{barrier}</i>5'),
        ]:
            doc = BeautifulSoup(f'<table><tr><td>{start}</td><td>{end}</td></tr></table>', 'html.parser')
            a, b = doc.find_all('td')
            _append_merged_cell_content(a, b)
            assert a.decode_contents() == start + ' ' + end


def test_long_table_chain_serializes_only_surviving_rows():
    from bs4 import BeautifulSoup

    from rapid_doc.utils.table_merge import BlockType, merge_table

    pages = []
    for page in range(40):
        rows = ''.join(
            f'<tr><td>{n}</td><td>Item {n}</td><td>{10+n}</td></tr>'
            for n in range(page * 10, (page + 1) * 10)
        )
        html = '<table><tr><th>ID</th><th>Name</th><th>Count</th></tr>' + rows + '</table>'
        body = dict(type=BlockType.TABLE_BODY, lines=[dict(spans=[dict(html=html)])])
        table = dict(type=BlockType.TABLE, bbox=[0, 0, 400, 700], blocks=[body])
        pages.append(dict(para_blocks=[table]))

    merge_table(pages)
    bodies = [p['para_blocks'][0]['blocks'][0] for p in pages]
    assert all(not body['lines'] for body in bodies[1:])
    merged = BeautifulSoup(bodies[0]['lines'][0]['spans'][0]['html'], 'html.parser')
    assert [th.text for th in merged.find_all('th')] == ['ID', 'Name', 'Count']
    assert [int(row.td.text) for row in merged.find_all('tr')[1:]] == list(range(400))


def test_cached_merge_metrics_match_rescan_across_rowspans():
    from rapid_doc.utils.table_merge import _scan_rows

    header = '<tr><th rowspan="2">ID</th><th>Name</th></tr><tr><th>Label</th></tr>'
    first = build_table_state_from_html(
        '<table>' + header + '<tr><td>1</td><td>A</td></tr></table>'
    )
    second = build_table_state_from_html(
        '<table>' + header + '<tr><td rowspan="2">2</td><td>B</td></tr></table>'
    )
    third = build_table_state_from_html(
        '<table>' + header + '<tr><td>C</td></tr><tr><td>3</td><td>D</td></tr></table>'
    )
    for continuation in (second, third):
        perform_table_merge(first, continuation, {'blocks': []}, [])
        scan = _scan_rows(first.rows)
        assert first.row_effective_cols == scan.row_effective_cols
        assert first.total_cols == scan.total_cols
        assert first.last_data_row_metrics == scan.last_nonempty_row_metrics
        assert first.tail_occupied == scan.tail_occupied
    assert [r.get_text() for r in first.rows] == ['IDName', 'Label', '1A', '2B', 'C', '3D']
