// Worksheet comments are separate from cell values. Keep their coordinates
// and avoid emitting Excel's legacy copy of an available threaded comment.
use super::*;

fn related<'a>(rels: &'a [Relationship], kind: &str) -> Option<&'a str> {
    rels.iter()
        .find(|r| !r.external && r.kind_tail() == kind)?
        .resolved
        .as_deref()
}

fn people(package: &mut Package) -> Result<BTreeMap<String, String>> {
    let main = package.main_part()?;
    let rels = optional_rels(package, &main)?;
    let mut names = BTreeMap::new();
    if let Some(part) = related(&rels, "person") {
        if let Some(xml) = optional_xml(package, part)? {
            let doc = xml::parse(&xml)?;
            for n in doc
                .root_element()
                .children()
                .filter(|n| named(*n, "person"))
            {
                if let (Some(id), Some(name)) = (n.attribute("id"), n.attribute("displayName")) {
                    names.insert(id.to_owned(), name.to_owned());
                }
            }
        }
    }
    Ok(names)
}

impl Context {
    pub(in crate::xlsx) fn append_comments(
        &mut self,
        package: &mut Package,
        sheet: &Worksheet,
        page: &mut Vec<Value>,
    ) -> Result<()> {
        let mut notes = Vec::new();
        let mut threaded = BTreeSet::new();
        if let Some(part) = related(&sheet.relationships, "threadedComment") {
            if let Some(xml) = optional_xml(package, part)? {
                if self.people.is_none() {
                    self.people = Some(people(package)?);
                }
                let doc = xml::parse(&xml)?;
                for n in doc
                    .root_element()
                    .children()
                    .filter(|n| named(*n, "threadedComment"))
                {
                    let Some(reference) = n.attribute("ref") else {
                        continue;
                    };
                    let Some(body) = direct(n, "text")
                        .and_then(|t| t.text())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    else {
                        continue;
                    };
                    let author = n
                        .attribute("personId")
                        .and_then(|id| self.people.as_ref()?.get(id))
                        .map(String::as_str)
                        .unwrap_or("");
                    let time = n.attribute("dT").unwrap_or("");
                    threaded.insert(reference.to_owned());
                    notes.push((
                        reference.to_owned(),
                        author.to_owned(),
                        time.to_owned(),
                        body.to_owned(),
                    ));
                }
            }
        }
        if let Some(part) = related(&sheet.relationships, "comments") {
            if let Some(xml) = optional_xml(package, part)? {
                let doc = xml::parse(&xml)?;
                let root = doc.root_element();
                let authors: Vec<_> = direct(root, "authors")
                    .into_iter()
                    .flat_map(|n| n.children())
                    .filter(|n| named(*n, "author"))
                    .map(|n| n.text().unwrap_or(""))
                    .collect();
                for n in direct(root, "commentList")
                    .into_iter()
                    .flat_map(|n| n.children())
                    .filter(|n| named(*n, "comment"))
                {
                    let Some(reference) = n.attribute("ref") else {
                        continue;
                    };
                    let author = n
                        .attribute("authorId")
                        .and_then(|a| a.parse::<usize>().ok())
                        .and_then(|i| authors.get(i))
                        .copied()
                        .unwrap_or("");
                    if author.starts_with("tc=") && threaded.contains(reference) {
                        continue;
                    }
                    let body = direct(n, "text")
                        .into_iter()
                        .flat_map(|t| t.descendants())
                        .filter(|t| named(*t, "t"))
                        .filter_map(|t| t.text())
                        .collect::<String>();
                    if !body.trim().is_empty() {
                        notes.push((
                            reference.to_owned(),
                            author.to_owned(),
                            String::new(),
                            body.trim().to_owned(),
                        ));
                    }
                }
            }
        }
        notes.sort_by_cached_key(|(reference, ..)| position(reference).unwrap_or(UNKNOWN));
        for (reference, author, time, body) in notes {
            let mut label = reference;
            if !author.is_empty() {
                label.push_str(&format!(", author: {author}"));
            }
            if !time.is_empty() {
                label.push_str(&format!(", time: {time}"));
            }
            page.push(json!({"type":"text","content":[{"type":"text","content":format!("[{label}] {body}")}]}));
        }
        Ok(())
    }
}
