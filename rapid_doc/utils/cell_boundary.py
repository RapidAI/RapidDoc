"""Cell-specific joins shared by OCR lines and cross-page HTML continuations."""

def continues_cell(previous, current):
    """Both fragments are visible, nonempty text with no explicit boundary space."""
    left, right = previous[-1], current[0]
    if left in "-‐‑\u00ad" and right.isalnum():
        return (previous == "-" and right.isascii() and right.isdigit()) or (
            len(previous) > 1 and previous[-2].isalnum()
        )
    if previous.endswith("/") and previous.startswith(("http://", "https://")):
        return not current.startswith(("http://", "https://"))
    if not (current.isascii() and current.isdigit()):
        return False
    if left in ".," and len(previous) > 1 and previous[-2] in "0123456789":
        return left == "." or len(current) == 3
    if left not in "0123456789":
        return False
    prefix = previous.rstrip("0123456789")
    return ((len(prefix) >= 2 and prefix[-1] == "." and prefix[-2] in "0123456789")
            or (len(current) == 1 and bool(prefix) and prefix[-1].isalpha()))
