use rapiddoc_office::convert::parse_document;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, env, fs, sync::Arc};

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn main() {
    let path = env::args().nth(1).expect("fixture path");
    let bytes = fs::read(&path).unwrap();
    let hash = digest(&bytes);
    let doc = parse_document(
        Arc::from(bytes),
        "mm_markdown",
        "images",
        &Default::default(),
        false,
        None,
    )
    .unwrap();
    let assets: BTreeMap<_, _> = doc
        .assets
        .iter()
        .map(|(key, bytes)| (key, digest(bytes)))
        .collect();
    let result = json!({
        "input":path,"sha256":hash,
        "options":{"make_mode":"mm_markdown","image_dir_name":"images","delimiters":"default","docx_only":false,"empty_format":null},
        "models":[], "document":doc, "assets":assets
    });
    println!("{}", serde_json::to_string_pretty(&result).unwrap());
}
