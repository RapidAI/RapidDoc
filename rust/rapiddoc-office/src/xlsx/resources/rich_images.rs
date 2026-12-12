// Excel stores both in-cell pictures and cached IMAGE() results as rich values.
// Only follow internal image relationships. A web address is never a fallback.
use super::*;

type ImageMap = BTreeMap<usize, (String, String)>;

fn image_paths(package: &mut Package, part: &str, web: bool) -> Result<Vec<Option<String>>> {
    let Some(text) = optional_xml(package, part)? else {
        return Ok(vec![]);
    };
    let tree = xml::parse(&text)?;
    let rels = optional_rels(package, part)?;
    let paths: BTreeMap<_, _> = rels
        .iter()
        .filter(|r| !r.external && r.kind_tail() == "image")
        .filter_map(|r| Some((r.id.as_str(), r.resolved.as_ref()?)))
        .collect();
    Ok(tree
        .root_element()
        .children()
        .filter(|n| named(*n, if web { "webImageSrd" } else { "rel" }))
        .map(|n| {
            let node = if web { direct(n, "blip")? } else { n };
            Some((*paths.get(rid(node)?)?).clone())
        })
        .collect())
}

fn read(package: &mut Package) -> Result<ImageMap> {
    let mut out = ImageMap::new();
    let Some(meta) = optional_xml(package, "xl/metadata.xml")? else {
        return Ok(out);
    };
    let Some(structures) = optional_xml(package, "xl/richData/rdrichvaluestructure.xml")? else {
        return Ok(out);
    };
    let Some(values) = optional_xml(package, "xl/richData/rdrichvalue.xml")? else {
        return Ok(out);
    };
    let local = image_paths(package, "xl/richData/richValueRel.xml", false)?;
    let web = image_paths(package, "xl/richData/rdRichValueWebImage.xml", true)?;
    let types = xml::parse(&structures)?;
    let layouts: Vec<_> = types
        .root_element()
        .children()
        .filter(|n| named(*n, "s"))
        .map(|s| {
            let (paths, key) = match s.attribute("t")? {
                "_localImage" => (&local, "_rvRel:LocalImageIdentifier"),
                "_webimage" => (&web, "WebImageIdentifier"),
                _ => return None,
            };
            let index = |name: &str| {
                s.children()
                    .filter(|n| named(*n, "k"))
                    .position(|k| k.attribute("n") == Some(name))
            };
            Some((paths, index(key)?, index("Text")))
        })
        .collect();
    let data = xml::parse(&values)?;
    let images: Vec<_> = data
        .root_element()
        .children()
        .filter(|n| named(*n, "rv"))
        .map(|rv| {
            let (paths, id, alt) = layouts
                .get(rv.attribute("s")?.parse::<usize>().ok()?)?
                .as_ref()?;
            let value = |i| rv.children().filter(|n| named(*n, "v")).nth(i)?.text();
            let path = paths.get(value(*id)?.parse::<usize>().ok()?)?.as_ref()?;
            Some((path, alt.and_then(value).unwrap_or("")))
        })
        .collect();
    let tree = xml::parse(&meta)?;
    let root = tree.root_element();
    let Some(kind) = direct(root, "metadataTypes").and_then(|t| {
        t.children()
            .filter(|n| named(*n, "metadataType"))
            .position(|n| n.attribute("name") == Some("XLRICHVALUE"))
    }) else {
        return Ok(out);
    };
    let future: Vec<_> = root
        .children()
        .find(|n| named(*n, "futureMetadata") && n.attribute("name") == Some("XLRICHVALUE"))
        .into_iter()
        .flat_map(|n| n.children())
        .filter(|n| named(*n, "bk"))
        .map(|bk| descendant(bk, "rvb")?.attribute("i")?.parse::<usize>().ok())
        .collect();
    for (i, bk) in direct(root, "valueMetadata")
        .into_iter()
        .flat_map(|n| n.children())
        .filter(|n| named(*n, "bk"))
        .enumerate()
    {
        let image = bk.children().filter(|n| named(*n, "rc")).find_map(|rc| {
            if rc.attribute("t")?.parse::<usize>().ok()? != kind + 1 {
                return None;
            }
            let idx = future
                .get(rc.attribute("v")?.parse::<usize>().ok()?)?
                .as_ref()?;
            images.get(*idx)?.as_ref()
        });
        if let Some((path, alt)) = image {
            out.insert(i + 1, ((*path).clone(), alt.to_string()));
        }
    }
    Ok(out)
}

impl Context {
    pub(super) fn rich_images(
        &mut self,
        package: &mut Package,
        sheet: &mut Worksheet,
    ) -> Result<()> {
        if sheet.rich_cells.is_empty() {
            return Ok(());
        }
        if self.rich_images.is_none() {
            self.rich_images = Some(read(package)?);
        }
        for (pos, vm) in std::mem::take(&mut sheet.rich_cells) {
            let Some((path, alt)) = self.rich_images.as_ref().and_then(|m| m.get(&vm)).cloned()
            else {
                continue;
            };
            let Some(cell) = sheet.cells.cells.get_mut(&pos) else {
                continue;
            };
            if cell.cell.text != "#VALUE!" {
                continue;
            }
            let media = if let Some(s) = self.cell_image_cache.get(&path) {
                Some(s.clone())
            } else {
                match self.resolve_cell_image(package, &path) {
                    Ok(image) => image,
                    Err(e) if matches!(e.kind, ErrorKind::ResourceLimit | ErrorKind::Encrypted) => {
                        return Err(e)
                    }
                    Err(_) => None,
                }
            };
            if let Some(media) = media {
                cell.cell.text = alt;
                cell.cell.media.push(media);
                cell.semantic = true;
            }
        }
        Ok(())
    }
}
