"""Resolve Excel rich-value images from the package only, never from the web."""

from .ooxml_ole import _read_xml, _relationship_id, _relationships


def _paths(source, part, *, web=False):
    root = _read_xml(source, part)
    if root is None:
        return []
    rels = _relationships(source, part)
    paths = []
    for node in root.findall("{*}webImageSrd" if web else "{*}rel"):
        ref = node.find("{*}blip") if web else node
        rel = rels.get(_relationship_id(ref)) if ref is not None else None
        paths.append(rel.target if rel and not rel.external and rel.reltype.endswith("/image") else None)
    return paths


def _index(value):
    return int(value) if value and len(value) <= 10 and value.isdecimal() else -1


def rich_images(source) -> dict[str, tuple[str, str]]:
    """Map one-based cell vm values via metadata blocks to cached image parts."""
    meta = _read_xml(source, "xl/metadata.xml")
    if meta is None:
        return {}
    types = meta.findall("{*}metadataTypes/{*}metadataType")
    kind = next((str(i) for i, t in enumerate(types, 1) if t.get("name") == "XLRICHVALUE"), None)
    if kind is None:
        return {}
    structures = _read_xml(source, "xl/richData/rdrichvaluestructure.xml")
    data = _read_xml(source, "xl/richData/rdrichvalue.xml")
    if structures is None or data is None:
        return {}
    paths = {
        "_localImage": ("_rvRel:LocalImageIdentifier", _paths(source, "xl/richData/richValueRel.xml")),
        "_webimage": ("WebImageIdentifier", _paths(source, "xl/richData/rdRichValueWebImage.xml", web=True)),
    }
    layouts = {}
    for i, structure in enumerate(structures.findall("{*}s")):
        spec = paths.get(structure.get("t"))
        if spec:
            keys = [k.get("n") for k in structure.findall("{*}k")]
            if spec[0] in keys:
                layouts[i] = (spec[1], keys.index(spec[0]), keys.index("Text") if "Text" in keys else None)
    images = {}
    for i, value in enumerate(data.findall("{*}rv")):
        layout = layouts.get(_index(value.get("s")))
        if layout is None:
            continue
        targets, key, alt = layout
        fields = value.findall("{*}v")
        index = _index(fields[key].text) if key < len(fields) else -1
        if 0 <= index < len(targets) and targets[index]:
            text = fields[alt].text if alt is not None and alt < len(fields) else ""
            images[i] = targets[index], text or ""
    future = {}
    for i, block in enumerate(meta.findall("{*}futureMetadata[@name='XLRICHVALUE']/{*}bk")):
        rvb = block.find(".//{*}rvb")
        if rvb is not None:
            future[i] = _index(rvb.get("i"))
    result = {}
    for i, block in enumerate(meta.findall("{*}valueMetadata/{*}bk"), 1):
        for record in block.findall("{*}rc"):
            if record.get("t") == kind:
                image = images.get(future.get(_index(record.get("v"))))
                if image:
                    result[str(i)] = image
                    break
    return result
