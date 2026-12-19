from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from .prefetch import prefetched_pdfs
else:
    from prefetch import prefetched_pdfs


class PrefetchTest(unittest.TestCase):
    def test_preserves_name_order_and_contents(self):
        with TemporaryDirectory() as tmp:
            paths = [Path(tmp, name) for name in ("b.pdf", "a.pdf")]
            for path in paths:
                path.write_bytes(path.name.encode())
            streams = []
            for path, stream, read, wait in prefetched_pdfs(paths, max_bytes=5):
                expected = paths[len(streams)]
                self.assertEqual(expected, path)
                self.assertEqual(path.name, stream.name)
                self.assertEqual(path.read_bytes(), stream.read())
                self.assertGreaterEqual(min(read, wait), 0)
                streams.append(stream)
            self.assertEqual(len(streams), 2)
            self.assertTrue(all(stream.closed for stream in streams))

    def test_empty_missing_and_large(self):
        self.assertEqual(list(prefetched_pdfs([])), [])
        with TemporaryDirectory() as tmp:
            paths = [Path(tmp, name) for name in ("missing.pdf", "large.pdf")]
            paths[1].write_bytes(b"1234")
            rows = list(prefetched_pdfs(paths, max_bytes=3))
            self.assertEqual([r[1] for r in rows], paths)
