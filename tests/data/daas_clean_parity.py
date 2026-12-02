#!/usr/bin/env python3
"""Regenerate the Daas cleaner parity digest used by the Rust unit test.

This is the frozen published Python recipe. No Rust cleaner code is used.
Run: python3 tests/data/daas_clean_parity.py
"""
import hashlib
import re
import unicodedata


def clean(text):
    text = unicodedata.normalize("NFKC", re.sub(r"<[^>]+>", " ", text))
    text = "".join(c for c in text if not "\u0591" <= c <= "\u05c7")
    return " ".join(text.split()).replace("״", '"').replace("׳", "'")


def inputs():
    tags = "<>א \u05b0"
    for length in range(8):
        for index in range(len(tags) ** length):
            text = ""
            for _ in range(length):
                text += tags[index % len(tags)]
                index //= len(tags)
            yield text
    chars = "<>/aאב \n\t\u001c\u00a0\u202f\u200b\ufeff\u05b0\u05be״׳‘”שׁﭏＡ１&;🙂"
    state = 7

    def next_value():
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        return state

    for _ in range(5_000):
        length = next_value() % 129
        yield "".join(chars[next_value() % len(chars)] for _ in range(length))


if __name__ == "__main__":
    digest = hashlib.sha256()
    count = 0
    for text in inputs():
        output = clean(text).encode("utf-8")
        digest.update(len(output).to_bytes(8, "little"))
        digest.update(output)
        count += 1
    print(f"{count} cases; Unicode {unicodedata.unidata_version}; SHA-256 {digest.hexdigest()}")
