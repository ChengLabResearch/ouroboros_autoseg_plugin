"""Rebuild backend/assets/tokenizer.json from OpenAI CLIP's MIT-licensed BPE table.

Pass a local copy of the pinned vocabulary to rebuild offline.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

REVISION = "d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
URL = f"https://raw.githubusercontent.com/openai/CLIP/{REVISION}/clip/bpe_simple_vocab_16e6.txt.gz"
SOURCE_SHA256 = "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a"
OUTPUT = Path(__file__).resolve().parents[1] / "assets/tokenizer.json"


def tokenizer(source):
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("OpenAI CLIP BPE source checksum mismatch")
    # CLIP simple_tokenizer.py: printable byte values first, then the rest
    # mapped to consecutive Unicode codepoints above Latin-1.
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    alphabet = [chr(b) for b in printable]
    alphabet.extend(chr(256 + i) for i in range(256 - len(printable)))
    merges = [line.split() for line in gzip.decompress(source).decode().splitlines()[1:48895]]
    start, end = "<|startoftext|>", "<|endoftext|>"
    words = alphabet + [c + "</w>" for c in alphabet] + ["".join(pair) for pair in merges] + [start, end]
    vocab = {word: i for i, word in enumerate(words)}
    pattern = r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"
    byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True}
    return {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": [
            {"id": vocab[word], "content": word, "single_word": False, "lstrip": False,
             "rstrip": False, "normalized": word == start, "special": True} for word in (start, end)
        ],
        "normalizer": {"type": "Sequence", "normalizers": [
            {"type": "NFC"}, {"type": "Replace", "pattern": {"Regex": r"\s+"}, "content": " "},
            {"type": "Lowercase"}]},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Removed", "invert": True}, byte_level]},
        "post_processor": {"type": "RobertaProcessing", "sep": [end, vocab[end]], "cls": [start, vocab[start]],
                           "trim_offsets": False, "add_prefix_space": False},
        "decoder": {**byte_level, "add_prefix_space": True},
        "model": {"type": "BPE", "unk_token": end, "end_of_word_suffix": "</w>", "continuing_subword_prefix": "",
                  "vocab": vocab, "merges": merges},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?")
    args = parser.parse_args()
    source = args.source.read_bytes() if args.source else urlopen(URL, timeout=60).read()
    OUTPUT.write_text(json.dumps(tokenizer(source), ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
