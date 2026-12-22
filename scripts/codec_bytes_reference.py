#!/usr/bin/env python3
"""Independent reference for the codec bytes identifiers (src/compression.rs).

Written from the definitions, not from the Rust code's output:

- the probe inputs (`codec_probe_inputs`): their names and the SHA-256 of their bytes
- the fold (`fold_codec_outputs`) on fixed vectors

The `ans` codec has no standard-library counterpart, so its decoder below is written from
the format definition in `src/ans.rs`. ⚠️ It is therefore a **second implementation by the
same author**, which is weaker evidence than the zlib / lzma rows: those lean on code other
people wrote. It still catches the failure it exists for — the Rust encoder's bytes moving
without the recorded identifier moving — because the decoder is derived from the written
format rather than from the Rust source.

`tests/codec_bytes_golden.rs` holds the values this prints; `--check` recomputes them and
fails on a difference or when nothing was compared. `--decode <dir>` reads the files the
golden test writes with `ALICE_ZIP_DUMP_CODEC_OUTPUTS=<dir>` and decodes each with Python's
own zlib / lzma, comparing with the probe input (an encoder whose bytes are recorded must
still give a stream a different decoder reads).

Standard library only.
"""

import hashlib
import lzma
import os
import sys
import zlib

DOMAIN = b"alice-zip/codec-bytes/v1"
LEVELS = [0, 1, 6, 9]


def probe_inputs():
    lcg = bytearray()
    x = 0x12345678
    for _ in range(65536):
        x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
        lcg.append(x >> 24)
    ramp = bytes(i % 251 for i in range(4096))
    return [
        ("empty", b""),
        ("one-byte", b"a"),
        ("english", b"the quick brown fox jumps over the lazy dog. " * 64),
        ("japanese", ("準備で手が絵の具だらけになった。\n" * 48).encode("utf-8")),
        ("ramp", ramp),
        ("lcg-64k", bytes(lcg)),
    ]


# --- adaptive rANS decoder (src/ans.rs の MODEL 節から書き起こす) -----------
ANS_SCALE_BITS = 15
ANS_TOTAL = 1 << ANS_SCALE_BITS
ANS_ADAPT_RATE = 4
ANS_RANS_L = 1 << 23
ANS_SYMS = 256
ANS_STATE_BYTES = 4


def _ans_update(counts, ctx, sym):
    base = ctx * ANS_SYMS
    freed = 0
    for i in range(base, base + ANS_SYMS):
        d = counts[i] >> ANS_ADAPT_RATE
        counts[i] -= d
        freed += d
    counts[base + sym] += freed


def ans_decode(payload):
    """Decode an `ans` payload back to its bytes (raises on anything malformed)."""
    if len(payload) < ANS_STATE_BYTES:
        raise ValueError("ans: payload shorter than its length prefix")
    count = int.from_bytes(payload[:ANS_STATE_BYTES], "little")
    stream = payload[ANS_STATE_BYTES:]
    if count == 0:
        if stream:
            raise ValueError("ans: empty payload carries a stream")
        return b""
    if len(stream) < ANS_STATE_BYTES:
        raise ValueError("ans: payload carries no coder state")
    x = int.from_bytes(stream[:ANS_STATE_BYTES], "big")
    pos = ANS_STATE_BYTES
    counts = [ANS_TOTAL // ANS_SYMS] * (ANS_SYMS * ANS_SYMS)
    out = bytearray()
    ctx = 0
    for _ in range(count):
        slot = x & (ANS_TOTAL - 1)
        base = ctx * ANS_SYMS
        start = 0
        sym = None
        for i in range(ANS_SYMS):
            f = counts[base + i]
            if slot < start + f:
                sym, freq = i, f
                break
            start += f
        if sym is None:
            raise ValueError("ans: no symbol covers the decoded slot")
        out.append(sym)
        x = freq * (x >> ANS_SCALE_BITS) + slot - start
        while x < ANS_RANS_L:
            if pos >= len(stream):
                raise ValueError("ans: stream ended before the last symbol")
            x = (x << 8) | stream[pos]
            pos += 1
        _ans_update(counts, ctx, sym)
        ctx = sym
    if x != ANS_RANS_L:
        raise ValueError(f"ans: stream did not terminate at the initial state ({x})")
    if pos != len(stream):
        raise ValueError(f"ans: {len(stream) - pos} trailing byte(s)")
    return bytes(out)


def fold(codec, outputs):
    h = hashlib.sha256()

    def lp(b):
        h.update(len(b).to_bytes(8, "big"))
        h.update(b)

    lp(DOMAIN)
    lp(codec)
    h.update(len(outputs).to_bytes(8, "big"))
    for label, data in outputs:
        lp(label.encode("utf-8"))
        lp(data)
    return h.hexdigest()


FOLD_VECTORS = [
    ("deflate", []),
    ("deflate", [("a", b"")]),
    ("lzma", [("a", b"bc")]),
    ("lzma", [("ab", b"c")]),
    ("deflate", [("x", b"\x00\x01"), ("y", b"\xff")]),
    ("ans", [("ans/empty", b"\x00\x00\x00\x00")]),
]


def lines():
    out = []
    for name, data in probe_inputs():
        out.append(f"input {name} {len(data)} {hashlib.sha256(data).hexdigest()}")
    for i, (codec, outputs) in enumerate(FOLD_VECTORS):
        out.append(f"fold {i} {fold(codec.encode(), outputs)}")
    return out


def check():
    path = os.path.join(os.path.dirname(__file__), "..", "tests", "data", "codec_bytes", "reference.txt")
    with open(path, encoding="utf-8") as f:
        recorded = [l.rstrip("\n") for l in f if l.strip() and not l.startswith("#")]
    expected = lines()
    if not expected:
        print("codec_bytes_reference: nothing compared", file=sys.stderr)
        return 1
    if recorded != expected:
        for a, b in zip(recorded, expected):
            if a != b:
                print(f"recorded {a}\nreference {b}", file=sys.stderr)
        if len(recorded) != len(expected):
            print(f"recorded {len(recorded)} lines, reference {len(expected)}", file=sys.stderr)
        return 1
    print(f"codec_bytes_reference: {len(expected)} lines agree")
    return 0


def decode(directory):
    inputs = dict(probe_inputs())
    n = 0
    for fname in sorted(os.listdir(directory)):
        codec, level, name = fname.split("__")
        with open(os.path.join(directory, fname), "rb") as f:
            data = f.read()
        if codec == "zlib":
            got = zlib.decompress(data)
        elif codec == "deflate":
            got = zlib.decompress(data, -15)
        elif codec == "lzma":
            got = lzma.decompress(data, format=lzma.FORMAT_ALONE)
        elif codec == "ans":
            got = ans_decode(data)
        else:
            print(f"unknown codec {codec}", file=sys.stderr)
            return 1
        if got != inputs[name]:
            print(f"{fname}: decodes to other bytes", file=sys.stderr)
            return 1
        n += 1
    if n == 0:
        print("codec_bytes_reference: no outputs decoded", file=sys.stderr)
        return 1
    print(f"codec_bytes_reference: {n} outputs decode to their inputs")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        sys.exit(check())
    if len(sys.argv) == 3 and sys.argv[1] == "--decode":
        sys.exit(decode(sys.argv[2]))
    print("\n".join(lines()))
