from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from judou.data import load_examples
from judou.vocab import build_vocab_from_texts
from judou.utils import write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-freq", type=int, default=1)
    parser.add_argument("--max-size", type=int, default=None)
    parser.add_argument("--max-char-len", type=int, default=None)
    args = parser.parse_args()

    examples, stats = load_examples(args.train, max_char_len=args.max_char_len, skip_too_long=args.max_char_len is not None)
    vocab = build_vocab_from_texts([ex.unsegmented for ex in examples], min_freq=args.min_freq, max_size=args.max_size)
    vocab.save(args.output)
    meta = {"train": args.train, "output": args.output, "vocab_size": len(vocab), "data_stats": stats}
    write_json(Path(args.output).with_suffix(".meta.json"), meta)
    print(meta)


if __name__ == "__main__":
    main()
