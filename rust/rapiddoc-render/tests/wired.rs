use rapiddoc_render::wired::html;
fn p(a: f64, c: f64) -> [[f64; 2]; 4] {
    [[a, 0.], [a, 40.], [c, 40.], [c, 0.]]
}
#[test]
fn normal_empty_column_retained_and_abnormal_empty_edge_trimmed() {
    let points = [[0, 0, 0, 0], [0, 0, 1, 1]];
    let normal = html(
        &points,
        &[p(0., 100.), p(100., 200.)],
        &[vec!["A".into()], vec![]],
    )
    .unwrap();
    assert!(normal.contains("<tr><td>A</td><td></td></tr>"));
    let noise = html(
        &points,
        &[p(0., 10.), p(10., 110.)],
        &[vec![], vec!["<script>&".into()]],
    )
    .unwrap();
    assert_eq!(noise.matches("<td>").count(), 1);
    assert!(noise.contains("&lt;script&gt;&amp;") && !noise.contains("<script>"));
}
#[test]
fn overlapping_cells_never_overwrite_text() {
    assert!(html(
        &[[0, 0, 0, 0], [0, 0, 0, 0]],
        &[p(0., 100.), p(0., 100.)],
        &[vec!["A".into()], vec!["B".into()]]
    )
    .is_err());
}

#[test]
fn legacy_overlapping_cells_follow_python_last_write_ownership() {
    let points = [[0, 0, 0, 0], [0, 0, 0, 0]];
    let polygons = [p(0., 100.), p(0., 100.)];
    let texts = [vec!["A".into()], vec!["B".into()]];
    let result = rapiddoc_render::wired::legacy_html(&points, &polygons, &texts).unwrap();
    assert_eq!(
        result,
        "<html><body><table><tr><td>B</td></tr></table></body></html>"
    );
}

#[test]
fn emits_only_spans_larger_than_one() {
    let result = rapiddoc_render::wired::legacy_html(
        &[[0, 1, 0, 0], [0, 0, 1, 2], [1, 1, 1, 1], [1, 1, 2, 2]],
        &[p(0., 100.), p(100., 300.), p(100., 200.), p(200., 300.)],
        &[
            vec!["A".into()],
            vec!["B".into()],
            vec!["text rowspan=1".into()],
            vec!["D".into()],
        ],
    )
    .unwrap();
    assert!(result.contains(
        "<tr><td rowspan=2>A</td><td colspan=2>B</td></tr><tr><td>text rowspan=1</td><td>D</td></tr>"
    ));
}

#[test]
fn emitted_grid_tracks_trimmed_cells_and_overlap_ownership() {
    let mut emitted = Vec::new();
    let result = rapiddoc_render::wired::legacy_html_with_grid(
        &[[0, 0, 0, 0], [0, 0, 1, 1]],
        &[p(0., 10.), p(10., 110.)],
        &[vec![], vec!["A".into()]],
        &mut emitted,
    )
    .unwrap();
    assert!(result.contains(">A</td>"));
    assert_eq!(emitted, vec![(1, [0, 0, 0, 0])]);
    emitted.clear();
    rapiddoc_render::wired::legacy_html_with_grid(
        &[[0, 0, 0, 0], [0, 0, 0, 0]],
        &[p(0., 100.), p(0., 100.)],
        &[vec!["A".into()], vec!["B".into()]],
        &mut emitted,
    )
    .unwrap();
    assert_eq!(emitted, vec![(1, [0, 0, 0, 0])]);
}
