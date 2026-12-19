"""Bounded read-ahead for the Rust evaluation driver. Only local PDF paths."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from time import perf_counter


def _read(path, limit):
    start = perf_counter()
    try:
        size = path.stat().st_size
        if size > limit:
            return path, 0.0
        with path.open("rb") as stream:
            data = stream.read(size + 1)
        if len(data) != size:
            return path, 0.0
        source = BytesIO(data)
        source.name = path.name
        return source, perf_counter() - start
    except OSError:
        # Keep the driver's per-page error handling and retry the original path.
        return path, 0.0


def prefetched_pdfs(paths, max_bytes=192 * 1024 * 1024, depth=4):
    """Yield ordered (path, named stream or path, read seconds, wait seconds).

    One reader, bounded by both file count and total queued PDF bytes.
    Files larger than the budget stay on the synchronous path.
    """
    if depth < 1 or max_bytes < 0:
        raise ValueError("Invalid prefetch limits")
    paths = iter(paths)
    queue = deque()
    available = max_bytes
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdf-read") as pool:
        path = next(paths, None)
        while path is not None or queue:
            start = perf_counter()
            while path is not None and len(queue) < depth:
                try:
                    size = path.stat().st_size
                except OSError:
                    size = 0
                reserve = size if size <= max_bytes else 0
                if reserve > available:
                    break
                available -= reserve
                queue.append((path, reserve, pool.submit(_read, path, reserve)))
                path = next(paths, None)
            current, reserve, pending = queue.popleft()
            source, elapsed = pending.result()
            available += reserve
            wait = perf_counter() - start
            try:
                yield current, source, elapsed, wait
            finally:
                if not isinstance(source, Path):
                    source.close()
