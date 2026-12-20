#!/usr/bin/env python3
"""
Generate engram_hash_meta.bin (STRIXEN1) from DeepSeek-V4.1-Flash-1214 tokenizer.json and config.json.
Implements exact compressed_token_map, find_next_prime, and compute_hash_multipliers from inference/engram.py.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
from pathlib import Path
from typing import List, Set

import numpy as np
from tokenizers import Regex, Tokenizer, normalizers


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    limit = math.isqrt(n)
    k = 5
    while k <= limit:
        if n % k == 0 or n % (k + 2) == 0:
            return False
        k += 6
    return True


def find_next_prime(start: int, seen_primes: Set[int]) -> int:
    candidate = start + 1
    while (not is_prime(candidate)) or (candidate in seen_primes):
        candidate += 1
    return candidate


def build_compressed_token_map(tokenizer: Tokenizer, vocab_size: int) -> tuple[List[int], int]:
    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )

    key_to_new: dict[str, int] = {}
    lookup = [0] * vocab_size
    for token_id in range(vocab_size):
        text = tokenizer.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = tokenizer.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text

        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id

    return lookup, len(key_to_new)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build engram_hash_meta.bin (STRIXEN1) for Glacier.Strix DS41.")
    parser.add_argument("--core-dir", required=True, help="Directory containing tokenizer.json and config.json")
    parser.add_argument("--out", default="", help="Output path (defaults to <core-dir>/engram_hash_meta.bin)")
    args = parser.parse_args()

    core_dir = Path(args.core_dir)
    out_path = Path(args.out) if args.out else (core_dir / "engram_hash_meta.bin")

    with open(core_dir / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    tcfg = cfg.get("text_config", cfg)

    vocab_size = int(tcfg["vocab_size"])
    layer_ids = list(tcfg["engram_layer_ids"])
    max_ngram_size = int(tcfg["engram_max_ngram_size"])
    engram_vocab_size = int(tcfg["engram_vocab_size"])
    n_heads = int(tcfg["engram_n_heads"])
    head_dim = int(tcfg["engram_head_dim"])
    raw_pad_id = int(tcfg.get("engram_pad_token_id", tcfg.get("engram_pad_id", 2)))
    expected_comp_vocab = int(tcfg["engram_compressed_vocab_size"])

    tok = Tokenizer.from_file(str(core_dir / "tokenizer.json"))
    tok_vocab = tok.get_vocab_size()
    if tok_vocab != vocab_size:
        print(f"[build_engram_meta] Note: tokenizer vocab_size={tok_vocab}, config vocab_size={vocab_size}; using tok_vocab")
        vocab_size = tok_vocab

    token_map, comp_vocab_size = build_compressed_token_map(tok, vocab_size)
    assert comp_vocab_size == expected_comp_vocab, (
        f"compressed_vocab_size mismatch: got {comp_vocab_size}, expected {expected_comp_vocab}"
    )
    pad_id = token_map[raw_pad_id]

    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // comp_vocab_size) // 2)
    mult_rows = []
    for lid in layer_ids:
        rng = np.random.default_rng(10007 * lid)
        values = rng.integers(low=0, high=multiplier_bound, size=(max_ngram_size,), dtype=np.int64)
        mult_rows.append(values * 2 + 1)
    multipliers = np.stack(mult_rows).astype("<i8")

    primes_flat: List[int] = []
    offsets_flat: List[int] = []
    seen_primes: Set[int] = set()
    for _ in layer_ids:
        layer_sizes: List[int] = []
        for _ in range(max_ngram_size - 1):
            current = engram_vocab_size - 1
            for _ in range(n_heads):
                current = find_next_prime(current, seen_primes)
                seen_primes.add(current)
                layer_sizes.append(current)
        running = 0
        for sz in layer_sizes:
            primes_flat.append(sz)
            offsets_flat.append(running)
            running += sz

    layer_arr = [0, 0]
    for i, lid in enumerate(layer_ids[:2]):
        layer_arr[i] = int(lid)

    header = struct.pack(
        "<8s8I2I4I",
        b"STRIXEN1",
        1,
        len(layer_ids),
        max_ngram_size,
        n_heads,
        vocab_size,
        comp_vocab_size,
        pad_id,
        head_dim,
        *layer_arr,
        0, 0, 0, 0,
    )
    assert len(header) == 64

    tmap_arr = np.array(token_map, dtype="<u4")
    primes_arr = np.array(primes_flat, dtype="<i8")
    offsets_arr = np.array(offsets_flat, dtype="<i8")

    tmp_path = out_path.with_suffix(".tmp")
    with open(tmp_path, "wb") as f:
        f.write(header)
        f.write(tmap_arr.tobytes())
        f.write(multipliers.tobytes())
        f.write(primes_arr.tobytes())
        f.write(offsets_arr.tobytes())
    os.replace(tmp_path, out_path)
    print(
        f"[build_engram_meta] Wrote {out_path} ({out_path.stat().st_size} B) | "
        f"layers={layer_ids} | comp_vocab={comp_vocab_size} | pad_id={pad_id} | primes[0..2]={primes_flat[:3]}"
    )


if __name__ == "__main__":
    main()
