#!/usr/bin/env python3
"""Print architecture metadata from a GGUF file's header.

Self-contained: stdlib only, reads just the leading KV block, never the tensors.
Skips huge tokenizer arrays so it stays fast on a 211 GB file.

Usage: gguf-arch.py MODEL.gguf [MODEL2.gguf ...]
"""
import struct
import sys

U8, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64 = range(13)
_FIXED = {
    U8: ("<B", 1), I8: ("<b", 1), U16: ("<H", 2), I16: ("<h", 2),
    U32: ("<I", 4), I32: ("<i", 4), F32: ("<f", 4), BOOL: ("<?", 1),
    U64: ("<Q", 8), I64: ("<q", 8), F64: ("<d", 8),
}
SKIP_PREFIXES = ("tokenizer.ggml.tokens", "tokenizer.ggml.scores",
                 "tokenizer.ggml.token_type", "tokenizer.ggml.merges")


class Reader:
    def __init__(self, fh):
        self.fh = fh

    def fixed(self, t):
        fmt, n = _FIXED[t]
        return struct.unpack(fmt, self.fh.read(n))[0]

    def string(self):
        n = struct.unpack("<Q", self.fh.read(8))[0]
        return self.fh.read(n).decode("utf-8", "replace")

    def value(self, t, key=""):
        if t in _FIXED:
            return self.fixed(t)
        if t == STR:
            return self.string()
        if t == ARR:
            et = struct.unpack("<I", self.fh.read(4))[0]
            n = struct.unpack("<Q", self.fh.read(8))[0]
            # Huge arrays are tokenizer payloads; skip their bytes cheaply.
            if any(key.startswith(p) for p in SKIP_PREFIXES) or n > 512:
                if et in _FIXED:
                    self.fh.seek(_FIXED[et][1] * n, 1)
                else:
                    for _ in range(n):
                        self.value(et)
                return f"<array of {n} x type{et}, skipped>"
            return [self.value(et) for _ in range(n)]
        raise ValueError(f"unknown GGUF type {t}")


def read_meta(path):
    with open(path, "rb") as fh:
        magic = fh.read(4)
        if magic != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file (magic={magic!r})")
        version, n_tensors, n_kv = struct.unpack("<IQQ", fh.read(20))
        r = Reader(fh)
        kv = {}
        for _ in range(n_kv):
            key = r.string()
            t = struct.unpack("<I", fh.read(4))[0]
            kv[key] = r.value(t, key)
        return version, n_tensors, kv


INTERESTING = (
    "architecture", "block_count", "embedding_length", "feed_forward_length",
    "expert_count", "expert_used_count", "expert_shared_count",
    "expert_feed_forward_length", "expert_shared_feed_forward_length",
    "attention.head_count", "attention.head_count_kv", "attention.key_length",
    "attention.value_length", "context_length", "vocab_size", "rope",
    "leading_dense_block_count", "expert_weights_scale", "q_lora_rank",
    "kv_lora_rank", "indexer", "dsa", "nextn",
)


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for path in sys.argv[1:]:
        version, n_tensors, kv = read_meta(path)
        print(f"\n=== {path}")
        print(f"    gguf v{version}, {n_tensors} tensors, {len(kv)} kv pairs")
        arch = kv.get("general.architecture", "?")
        print(f"    architecture: {arch}")
        for k in sorted(kv):
            if k.startswith("tokenizer."):
                continue
            if any(s in k for s in INTERESTING):
                print(f"    {k} = {kv[k]}")


if __name__ == "__main__":
    main()
