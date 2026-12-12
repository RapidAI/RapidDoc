"""Read worksheet notes separately from values, keeping cell coordinates."""

from openpyxl.utils.cell import coordinate_to_tuple

from .ooxml_ole import WORKBOOK_PART, _read_xml, _relationships


def _related(source, relationships, kind):
    for rel in relationships.values():
        if rel.target and not rel.external and rel.reltype.endswith("/" + kind):
            return _read_xml(source, rel.target)
    return None


def _position(note):
    try:
        return coordinate_to_tuple(note[0])
    except (ValueError, KeyError, TypeError):
        return 1_048_577, 16_385


def sheet_comments(source, part, people):
    rels = _relationships(source, part)
    threads = _related(source, rels, "threadedComment")
    notes = []
    threaded = set()
    if threads is not None:
        if not people:
            persons = _related(source, _relationships(source, WORKBOOK_PART), "person")
            if persons is not None:
                people.update((p.get("id"), p.get("displayName", "")) for p in persons.findall("{*}person") if p.get("id"))
        for node in threads.findall("{*}threadedComment"):
            ref = node.get("ref")
            body = (node.findtext("{*}text") or "").strip()
            if ref and body:
                threaded.add(ref)
                notes.append((ref, people.get(node.get("personId"), ""), node.get("dT"), body))
    legacy = _related(source, rels, "comments")
    if legacy is not None:
        authors = [n.text or "" for n in legacy.findall("{*}authors/{*}author")]
        for node in legacy.findall("{*}commentList/{*}comment"):
            ref = node.get("ref")
            index = node.get("authorId", "")
            author = authors[int(index)] if index.isdecimal() and len(index) <= 10 and int(index) < len(authors) else ""
            if not ref or (author.startswith("tc=") and ref in threaded):
                continue
            body = "".join(t.text or "" for t in node.findall("{*}text//{*}t")).strip()
            if body:
                notes.append((ref, author, None, body))
    for ref, author, time, body in sorted(notes, key=_position):
        label = ref
        if author:
            label += f", author: {author}"
        if time:
            label += f", time: {time}"
        yield f"[{label}] {body}"
