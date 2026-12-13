"""Measure reversible ONNX transfer compression without modifying the model files.

Requires zstandard. Compare ordinary Zstd with a byte shuffle before Zstd.
The shuffle treats every four bytes as a group, even outside ONNX tensor data.
"""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import tempfile
import zipfile
from pathlib import Path
from time import perf_counter

import zstandard as zstd


BLOCK = 4 << 20
ROLES = (
    "pp_formulanet_plus_m", "pp_doclayoutv4", "lynxtsr_splitter", "lynxtsr_head",
    "pp_ocrv6_det_small", "pp_ocrv6_rec_small", "rapid_orientation", "pp_ocrv4_mobile_seal_det",
)


def bundle_models():
    catalog = Path(__file__).resolve().parents[2] / "rust/rapiddoc-inference/models.json"
    models = json.loads(catalog.read_text(encoding="utf-8"))["models"]
    for key in ROLES:
        entry = models[key]
        folder = "lynxtsr" if key.startswith("lynxtsr_") else ""
        yield Path(folder) / entry["filename"], entry["sha256"]


def encode_block(data, encoder, adaptive):
    if not adaptive:
        return encoder.compress(shuffle(data))
    # Tag each uncompressed block inside its checksummed frame. Some tensors
    # have long runs of identical bytes that are broken up by shuffling.
    return min(encoder.compress(b"\x00" + data),
               encoder.compress(b"\x01" + shuffle(data)), key=len)


def decode_block(data, adaptive):
    if not adaptive:
        return unshuffle(data)
    if len(data) < 2 or data[0] not in (0, 1):
        raise ValueError("Invalid adaptive model block")
    return unshuffle(data[1:]) if data[0] else data[1:]


def pack_frames(src, frames, digest, adaptive, level):
    if level < 12:
        encoder = zstd.ZstdCompressor(level=level, write_checksum=True)
        while data := src.read(BLOCK):
            digest.update(data)
            frames.write(encode_block(data, encoder, adaptive))
        return

    # Keep the input buffer bounded even on versions without Executor.map buffersize.
    def compress(data):
        encoder = zstd.ZstdCompressor(level=level, write_checksum=True)
        return encode_block(data, encoder, adaptive)

    pending = deque()
    with ThreadPoolExecutor(max_workers=3) as pool:
        while data := src.read(BLOCK):
            digest.update(data)
            pending.append(pool.submit(compress, data))
            if len(pending) == 4:
                frames.write(pending.popleft().result())
        for future in pending:
            frames.write(future.result())


def bundle(source, output, *, unpack=False, adaptive=False, level=None):
    """Publish only after every file matches the bundled catalog."""
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        if unpack:
            stage.mkdir()
        if level is None:
            level = 9 if adaptive else 3
        with zipfile.ZipFile(source if unpack else stage, "r" if unpack else "x") as archive:
            for name, expected in bundle_models():
                tagged = name.as_posix() + ".adaptive4m.zst"
                use_tags = tagged in archive.namelist() if unpack else adaptive
                member = tagged if use_tags else name.as_posix() + ".shuffle4m.zst"
                digest = hashlib.sha256()
                if unpack:
                    target = stage / name
                    target.parent.mkdir(exist_ok=True)
                    decoder = zstd.ZstdDecompressor(max_window_size=2 * BLOCK)
                    with archive.open(member) as frames, target.open("xb") as dst:
                        reader = decoder.stream_reader(frames, read_across_frames=True)
                        with io.BufferedReader(reader) as stream:
                            while data := stream.read(BLOCK + int(use_tags)):
                                if dst.tell() + len(data) > 1 << 30:
                                    raise ValueError(f"Oversized model: {name}")
                                original = decode_block(data, use_tags)
                                digest.update(original)
                                dst.write(original)
                else:
                    path = source / name
                    if not path.exists():
                        path = source / name.name
                    with path.open("rb") as src, archive.open(member, "w") as frames:
                        pack_frames(src, frames, digest, use_tags, level)
                if digest.hexdigest() != expected:
                    raise ValueError(f"Model checksum mismatch: {name}")
                print(name, expected, flush=True)
        stage.rename(output)


def shuffle(data):
    return b"".join(data[i::4] for i in range(4))


def unshuffle(data):
    result = bytearray(len(data))
    start = 0
    for i in range(4):
        end = start + len(range(i, len(data), 4))
        result[i::4] = data[start:end]
        start = end
    return result


def measure(path, level, block_size):
    # Independent frames bound peak memory even for large formula models.
    encoder = zstd.ZstdCompressor(level=level, write_checksum=True)
    decoder = zstd.ZstdDecompressor()
    source = hashlib.sha256()
    restored = hashlib.sha256()
    size = plain = shuffled = 0
    seconds = 0.0
    with path.open("rb") as file:
        while data := file.read(block_size):
            source.update(data)
            size += len(data)
            plain += len(encoder.compress(data))
            frame = encoder.compress(shuffle(data))
            shuffled += len(frame)
            start = perf_counter()
            original = unshuffle(decoder.decompress(frame))
            seconds += perf_counter() - start
            restored.update(original)
    if source.digest() != restored.digest():
        raise ValueError(f"Lossless round trip failed for {path}")
    return dict(model=path.name, original=size, zstd=plain, shuffle_zstd=shuffled,
                restore_ms=round(1000 * seconds, 2), sha256=source.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--level", type=int, help="Zstd level, default 3 or 9 for adaptive packing")
    parser.add_argument("--block-mib", type=int, default=4)
    parser.add_argument("--adaptive", action="store_true", help="With --pack, choose plain or shuffled Zstd per block")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pack", type=Path, help="Pack eight original models from MODELS into a new archive")
    mode.add_argument("--unpack", type=Path, help="Restore an archive into a new model directory")
    args = parser.parse_args()
    if args.adaptive and not args.pack:
        parser.error("--adaptive requires --pack")
    if args.pack or args.unpack:
        if len(args.models) != 1 or args.block_mib != 4 or (args.unpack and args.level is not None):
            parser.error("Use one source, 4 MiB blocks and specify level only when packing")
        bundle(args.models[0], args.pack or args.unpack, unpack=bool(args.unpack),
               adaptive=args.adaptive, level=args.level)
        return
    if args.block_mib < 1:
        parser.error("--block-mib must be positive")
    for path in args.models:
        level = args.level if args.level is not None else 3
        print(json.dumps(measure(path, level, args.block_mib << 20)), flush=True)


if __name__ == "__main__":
    main()
