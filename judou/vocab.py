from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


PAD = "<PAD>"
UNK = "<UNK>"
MASK = "<MASK>"
SPECIALS = [PAD, UNK, MASK]


class CharVocab:
    def __init__(self, token_to_id: dict[str, int]):
        self.token_to_id = dict(token_to_id)
        self.id_to_token = [""] * len(token_to_id)
        for token, idx in self.token_to_id.items():
            self.id_to_token[idx] = token
        self.pad_id = self.token_to_id[PAD]
        self.unk_id = self.token_to_id[UNK]
        self.mask_id = self.token_to_id[MASK]

    def __len__(self) -> int:
        return len(self.id_to_token)

    def encode(self, text: str, max_len: int | None = None) -> list[int]:
        ids = [self.token_to_id.get(ch, self.unk_id) for ch in text]
        if max_len is not None:
            ids = ids[:max_len]
        return ids

    def decode(self, ids: list[int]) -> str:
        chars = []
        for idx in ids:
            if idx == self.pad_id:
                continue
            if 0 <= idx < len(self.id_to_token):
                token = self.id_to_token[idx]
                if token not in SPECIALS:
                    chars.append(token)
        return "".join(chars)

    def to_dict(self) -> dict[str, Any]:
        return {"token_to_id": self.token_to_id, "specials": SPECIALS}

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharVocab":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls({str(k): int(v) for k, v in data["token_to_id"].items()})


def build_vocab_from_texts(texts: list[str], min_freq: int = 1, max_size: int | None = None) -> CharVocab:
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(text)
    token_to_id = {tok: idx for idx, tok in enumerate(SPECIALS)}
    items = [(ch, freq) for ch, freq in counter.items() if freq >= min_freq]
    items.sort(key=lambda x: (-x[1], x[0]))
    if max_size is not None:
        keep = max(0, max_size - len(token_to_id))
        items = items[:keep]
    for ch, _ in items:
        if ch not in token_to_id:
            token_to_id[ch] = len(token_to_id)
    return CharVocab(token_to_id)
