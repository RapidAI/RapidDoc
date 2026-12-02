use flate2::read::GzDecoder;
use rapiddoc::legacy_model::{table_native_engine, table_native_text, table_text_styles};
use serde_json::{json, Value};

fn glyph(index: usize, text: &str, top: usize) -> Value {
    json!({
        "glyph_id": index, "source_index": index, "text": text,
        "bbox": [3, top, 24, top + 7], "visual_row": index,
        "explicit_space_before": false, "explicit_break_before": false
    })
}

#[test]
fn physical_cell_lines_preserve_word_boundaries_and_source_indices() {
    for (left, right, expected) in [
        ("Total", "2026", "Total 2026"),
        ("12.", "34", "12.34"),
        ("12", "34", "12 34"),
        ("inter\u{ad}", "national", "international"),
        ("X-", "Y", "X-Y"),
    ] {
        let request =
            json!({"median_height": 7, "glyphs": [glyph(0, left, 1), glyph(1, right, 17)]});
        let parts = table_native_text::cell_parts(&request).unwrap();
        assert_eq!(parts["text"], expected);
        let sources: Vec<_> = parts["parts"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|part| part[1].as_u64())
            .collect();
        assert_eq!(sources, vec![0, 1]);
    }
}

#[test]
fn cross_style_break_is_preserved_between_bold_and_regular_lines() {
    let request = json!({
        "cell": {"bbox":[0,0,30,30],"content":"Header body"},
        "glyphs":[glyph(0, "Header", 1),glyph(1,"body",17)], "median_height":7,
        "chars_by_source":{"0":{"font":{"name":"Helvetica-Bold"}},"1":{"font":{"name":"Helvetica"}}},
        "preserve_font_styles":true
    });
    assert_eq!(
        table_text_styles::render_cell(&request).unwrap(),
        "<b>Header</b><br>body"
    );
}

#[test]
fn interleaved_pdf_records_follow_horizontal_bands_with_or_without_bottom_rule() {
    // PDF and expected cells are produced by _printed_table in test_docvortex_table_sync.py.
    let fixture = include_bytes!("../../../tests/fixtures/docvortex_ruled_interleaved.json.gz");
    let data: Value = serde_json::from_reader(GzDecoder::new(&fixture[..])).unwrap();
    let mut input = data["input"].clone();
    for clipped in [false, true] {
        if clipped {
            let rules = input["drawing_lines"].as_array_mut().unwrap();
            let bottom = rules
                .iter()
                .map(|rule| rule["bbox"][3].as_f64().unwrap())
                .max_by(f64::total_cmp)
                .unwrap();
            rules.retain(|rule| rule["bbox"][3].as_f64() != Some(bottom));
        }
        let result = table_native_engine::recover(&json!({"table_input":input})).unwrap();
        assert_eq!(result["rows"], 6, "{result}");
        assert_eq!(result["cols"], 5);
        let cells = result["cells"].as_array().unwrap();
        let actual: Vec<_> = cells.iter().map(|cell| &cell["content"]).collect();
        assert!(actual.into_iter().eq(data["expected"].as_array().unwrap()));
        assert!(
            result["diagnostics"]
                .as_array()
                .unwrap()
                .iter()
                .any(|value| value == "evidence=ruled_interleaved_bands")
        );
    }
}

#[test]
fn paired_sparse_rows_follow_their_numbered_record() {
    let rows = [
        ["Item", "A", "B", "Status"],
        ["1", "18", "28", "OK"],
        ["", "(1.2)", "(2.4)", ""],
        ["2", "18", "28", "OK"],
        ["", "(1.2)", "(2.4)", ""],
        ["3", "18", "28", "OK"],
        ["", "(1.2)", "(2.4)", ""],
    ];
    let chars: Vec<_> = rows
        .iter()
        .enumerate()
        .flat_map(|(row, cols)| {
            cols.iter().enumerate().filter(|(_, value)| !value.is_empty()).map(move |(col, value)| {
            json!({"char":value,"bbox":[5+col*32,4+row*12,15+col*32,11+row*12]})
        })
        })
        .collect();
    let rules = [0., 15., 90.]
        .map(|y| json!({"bbox":[0.,y-0.25,128.,y+0.25],"width":0.5,"orientation":"horizontal"}));
    for vertical in [false, true] {
        let mut rules = rules.to_vec();
        if vertical {
            rules.extend([0., 32., 64., 96., 128.].map(
                |x| json!({"bbox":[x-0.25,0.,x+0.25,90.],"width":0.5,"orientation":"vertical"}),
            ));
        }
        let result = table_native_engine::recover(&json!({"table_input":{
            "table_bbox":[0,0,128,90],"page_size":[128,90],"angle":0,"chars":chars,"drawing_lines":rules
        }})).unwrap();
        assert_eq!(result["rows"], 4, "{result}");
        assert_eq!(result["cols"], 4);
        assert!(
            result["diagnostics"]
                .as_array()
                .unwrap()
                .iter()
                .any(|value| value == "evidence=paired_sparse_rows")
        );
    }
}

#[test]
fn grouped_caption_prefix_can_continue_the_previous_table() {
    let table = |text: &str| {
        json!({
            "type":"table","bbox":[0,5,100,80],
            "blocks":[{"type":"table_body","bbox":[0,25,100,80],"lines":[{"spans":[
                {"type":"table","html":format!("<table><tr><td>{text}</td><td>x</td></tr></table>")}
            ]}]}]
        })
    };
    for (label, expected) in [
        ("续上表规格", true),
        ("Ｃｏｎｔ． Table 3", true),
        ("Continuation index", false),
        ("Cont’dness", false),
    ] {
        let previous = table("a");
        let mut current = table("b");
        current["blocks"].as_array_mut().unwrap().push(json!({
            "type":"table_caption","bbox":[0,5,100,20],
            "lines":[{"spans":[{"type":"text","content":label}]}]
        }));
        let result = rapiddoc::legacy_table_merge::merge(&json!([
            {"para_blocks":[previous]}, {"para_blocks":[current]}
        ]))
        .unwrap();
        let body = result[0]["para_blocks"][0]["blocks"][0]["lines"][0]["spans"][0]["html"]
            .as_str()
            .unwrap();
        assert_eq!(body.contains(">b</td>"), expected, "{label}: {result}");
    }
}

#[test]
fn collapsed_numbered_body_requires_ascii_values_on_every_record() {
    for terminal in ["32", "２"] {
        let rows = [
            ["ID", "Chapter", "Page"],
            ["01", "Chapter", "31"],
            ["", "continued", ""],
            ["02", "Chapter", terminal],
            ["03", "Chapter", "33"],
            ["04", "Chapter", "34"],
        ];
        let mut chars = Vec::new();
        for (row, values) in rows.iter().enumerate() {
            for (col, value) in values.iter().enumerate() {
                for (offset, char) in value.chars().enumerate() {
                    let x = 80 * col + 8 + 3 * offset;
                    let y = 4 + 12 * row;
                    chars.push(json!({"char":char,"char_idx":chars.len(),"bbox":[x,y,x+3,y+7]}));
                }
            }
        }
        let mut rails = [0., 14., 76.]
            .map(|y| {
                json!({
                    "bbox":[0.,y,240.,y+0.25], "width":0.25, "orientation":"horizontal"
                })
            })
            .to_vec();
        rails.extend([0., 80., 160., 240.].map(|x| {
            json!({
                "bbox":[x,0.,x+0.25,76.],"width":0.25,"orientation":"vertical"
            })
        }));
        let request = json!({"table_input":{
            "table_bbox":[0.,0.,240.,76.25],"page_size":[240.,77.],"angle":0,"chars":chars,"drawing_lines":rails
        }});
        let result = table_native_engine::recover(&request).unwrap();
        if terminal == "32" {
            assert!(result.is_null(), "{result}");
            let evaluation = table_native_engine::evaluate_json(&request).unwrap();
            assert_eq!(evaluation["first_rejection_gate"], "collapsed_body_rows");
        } else {
            assert_eq!(result["rows"], 2);
            assert_eq!(result["cols"], 3);
        }
    }
}
