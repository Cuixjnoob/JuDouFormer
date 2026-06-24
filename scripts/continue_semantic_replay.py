from __future__ import annotations

import argparse
import functools
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from judou.data import JudouDataset, collate_batch, iter_json_records, segmented_to_spans, spans_to_segmented
from judou.metrics import MetricAccumulator, sample_preview
from judou.utils import Timer, WarmupCosineScheduler, append_jsonl, ensure_dir, format_seconds, get_lr, set_seed, write_json
from judou.vocab import CharVocab
from models.leximemory_scrf import LexiMemoryConfig, LexiMemorySCRF


DEFAULT_PROBE45: list[dict[str, str]] = [
    {"id": "probe45_001", "source": "六国论", "segmented": "六国破灭/非兵不利/战不善/弊在赂秦/"},
    {"id": "probe45_002", "source": "六国论", "segmented": "赂秦而力亏/破灭之道也/"},
    {"id": "probe45_003", "source": "六国论", "segmented": "或曰/六国互丧/率赂秦耶/"},
    {"id": "probe45_004", "source": "六国论", "segmented": "不赂者以赂者丧/盖失强援/不能独完/"},
    {"id": "probe45_005", "source": "六国论", "segmented": "思厥先祖父/暴霜露/斩荆棘/以有尺寸之地/"},
    {"id": "probe45_006", "source": "六国论", "segmented": "子孙视之不甚惜/举以予人/如弃草芥/"},
    {"id": "probe45_007", "source": "六国论", "segmented": "今日割五城/明日割十城/然后得一夕安寝/"},
    {"id": "probe45_008", "source": "六国论", "segmented": "起视四境/而秦兵又至矣/"},
    {"id": "probe45_009", "source": "游褒禅山记", "segmented": "古人之观于天地/山川/草木/虫鱼/鸟兽/往往有得/以其求思之深而无不在也/"},
    {"id": "probe45_010", "source": "游褒禅山记", "segmented": "夫夷以近/则游者众/险以远/则至者少/"},
    {"id": "probe45_011", "source": "游褒禅山记", "segmented": "而世之奇伟瑰怪非常之观/常在于险远/"},
    {"id": "probe45_012", "source": "游褒禅山记", "segmented": "尽吾志也而不能至者/可以无悔矣/其孰能讥之乎/"},
    {"id": "probe45_013", "source": "游褒禅山记", "segmented": "余于仆碑/又以悲夫古书之不存/后世之谬其传而莫能名者/何可胜道也哉/"},
    {"id": "probe45_014", "source": "师说", "segmented": "师者/所以传道受业解惑也/"},
    {"id": "probe45_015", "source": "师说", "segmented": "人非生而知之者/孰能无惑/"},
    {"id": "probe45_016", "source": "师说", "segmented": "惑而不从师/其为惑也/终不解矣/"},
    {"id": "probe45_017", "source": "师说", "segmented": "生乎吾前/其闻道也固先乎吾/吾从而师之/"},
    {"id": "probe45_018", "source": "师说", "segmented": "彼童子之师/授之书而习其句读者/非吾所谓传其道解其惑者也/"},
    {"id": "probe45_019", "source": "师说", "segmented": "是故弟子不必不如师/师不必贤于弟子/"},
    {"id": "probe45_020", "source": "师说", "segmented": "闻道有先后/术业有专攻/如是而已/"},
    {"id": "probe45_021", "source": "醉翁亭记", "segmented": "醉翁之意不在酒/在乎山水之间也/"},
    {"id": "probe45_022", "source": "醉翁亭记", "segmented": "山水之乐/得之心而寓之酒也/"},
    {"id": "probe45_023", "source": "醉翁亭记", "segmented": "若夫日出而林霏开/云归而岩穴暝/"},
    {"id": "probe45_024", "source": "醉翁亭记", "segmented": "野芳发而幽香/佳木秀而繁阴/"},
    {"id": "probe45_025", "source": "醉翁亭记", "segmented": "风霜高洁/水落而石出者/山间之四时也/"},
    {"id": "probe45_026", "source": "醉翁亭记", "segmented": "朝而往/暮而归/四时之景不同/而乐亦无穷也/"},
    {"id": "probe45_027", "source": "醉翁亭记", "segmented": "前者呼/后者应/伛偻提携/往来而不绝者/滁人游也/"},
    {"id": "probe45_028", "source": "记承天寺夜游", "segmented": "庭下如积水空明/水中藻荇交横/盖竹柏影也/"},
    {"id": "probe45_029", "source": "赤壁赋", "segmented": "盖将自其变者而观之/则天地曾不能以一瞬/"},
    {"id": "probe45_030", "source": "赤壁赋", "segmented": "自其不变者而观之/则物与我皆无尽也/"},
    {"id": "probe45_031", "source": "谏太宗十思疏", "segmented": "将有作/则思知止以安人/"},
    {"id": "probe45_032", "source": "谏太宗十思疏", "segmented": "忧懈怠/则思慎始而敬终/"},
    {"id": "probe45_033", "source": "谏太宗十思疏", "segmented": "惧满溢/则思江海下百川/"},
    {"id": "probe45_034", "source": "谏太宗十思疏", "segmented": "乐盘游/则思三驱以为度/"},
    {"id": "probe45_035", "source": "谏太宗十思疏", "segmented": "虑壅蔽/则思虚心以纳下/"},
    {"id": "probe45_036", "source": "谏太宗十思疏", "segmented": "惧谗邪/则思正身以黜恶/"},
    {"id": "probe45_037", "source": "谏太宗十思疏", "segmented": "总此十思/弘兹九德/简能而任之/择善而从之/"},
    {"id": "probe45_038", "source": "劝学", "segmented": "青/取之于蓝/而青于蓝/冰/水为之/而寒于水/"},
    {"id": "probe45_039", "source": "劝学", "segmented": "木直中绳/輮以为轮/其曲中规/"},
    {"id": "probe45_040", "source": "劝学", "segmented": "故木受绳则直/金就砺则利/"},
    {"id": "probe45_041", "source": "劝学", "segmented": "君子博学而日参省乎己/则知明而行无过矣/"},
    {"id": "probe45_042", "source": "劝学", "segmented": "非蛇鳝之穴/无可寄托者/用心躁也/"},
    {"id": "probe45_043", "source": "劝学", "segmented": "积土成山/风雨兴焉/积水成渊/蛟龙生焉/"},
    {"id": "probe45_044", "source": "劝学", "segmented": "锲而舍之/朽木不折/锲而不舍/金石可镂/"},
    {"id": "probe45_045", "source": "师说", "segmented": "古之学者/必有师/师者/所以传道受业解惑也/"},
]


class LengthBucketBatchSampler(Sampler[list[int]]):
    def __init__(self, lengths: list[int], batch_size: int, pool_size: int, seed: int = 42, drop_last: bool = False):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.lengths = lengths
        self.batch_size = batch_size
        self.pool_size = max(pool_size, batch_size)
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)
        batches: list[list[int]] = []
        for start in range(0, len(indices), self.pool_size):
            pool = indices[start : start + self.pool_size]
            pool.sort(key=lambda idx: self.lengths[idx])
            for batch_start in range(0, len(pool), self.batch_size):
                batch = pool[batch_start : batch_start + self.batch_size]
                if len(batch) == self.batch_size or (batch and not self.drop_last):
                    batches.append(batch)
        rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.lengths) // self.batch_size
        return math.ceil(len(self.lengths) / self.batch_size)


@dataclass
class ProbeExample:
    id: str
    source: str
    segmented: str
    unsegmented: str
    spans: list[tuple[int, int]]


class DenoiseTextDataset(Dataset):
    def __init__(
        self,
        path: str | Path,
        vocab: CharVocab,
        max_char_len: int,
        mask_prob: float,
        span_len_min: int,
        span_len_max: int,
        max_records: int = 0,
    ):
        self.path = Path(path)
        self.vocab = vocab
        self.max_char_len = max_char_len
        self.mask_prob = mask_prob
        self.span_len_min = span_len_min
        self.span_len_max = span_len_max
        self.texts: list[str] = []
        stats = {"raw": 0, "valid": 0, "skipped_invalid": 0, "skipped_too_long": 0}
        for row in iter_denoise_records(self.path):
            stats["raw"] += 1
            text = str(row.get("unsegmented") or "").strip()
            if not text:
                segmented = str(row.get("segmented") or "")
                text = segmented.replace("/", "")
            if len(text) < 2:
                stats["skipped_invalid"] += 1
                continue
            if len(text) > max_char_len:
                stats["skipped_too_long"] += 1
                continue
            self.texts.append(text)
            stats["valid"] += 1
            if max_records and len(self.texts) >= max_records:
                break
        if not self.texts:
            raise ValueError(f"no valid denoise texts loaded from {self.path}; stats={stats}")
        self.stats = stats

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        text = self.texts[idx]
        ids = self.vocab.encode(text, max_len=self.max_char_len)
        input_ids, labels = make_span_denoise_example(
            ids=ids,
            mask_id=self.vocab.mask_id,
            mask_prob=self.mask_prob,
            span_len_min=self.span_len_min,
            span_len_max=self.span_len_max,
        )
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "text": text,
        }


def iter_denoise_records(path: str | Path) -> Iterable[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"denoise data file not found: {p}")
    with p.open("r", encoding="utf-8", errors="ignore") as f:
        first = ""
        while True:
            ch = f.read(1)
            if not ch:
                return
            if not ch.isspace():
                first = ch
                break
        f.seek(0)
        if first != "[":
            for line in f:
                line = line.strip()
                if line:
                    row = json.loads(line)
                    if isinstance(row, dict):
                        yield row
            return

        # The large longmix corpus is a JSON array formatted as one object per
        # line. Streaming it here avoids materializing a multi-GB list.
        for line in f:
            line = line.strip()
            if not line or line in {"[", "]"}:
                continue
            if line.endswith(","):
                line = line[:-1].rstrip()
            if not line or line in {"[", "]"}:
                continue
            if not (line.startswith("{") and line.endswith("}")):
                raise ValueError(f"unsupported JSON array layout in {p}; expected one object per line")
            row = json.loads(line)
            if isinstance(row, dict):
                yield row


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--resume", required=True)
    p.add_argument("--strict-train", required=True)
    p.add_argument("--denoise-train", required=True)
    p.add_argument("--valid", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--probe45", default="")
    p.add_argument("--lambda-denoise", type=float, default=0.20)
    p.add_argument("--strict-ratio", type=float, default=0.75)
    p.add_argument("--denoise-ratio", type=float, default=0.25)
    p.add_argument("--max-steps", type=int, default=12000)
    p.add_argument("--max-hours", type=float, default=0.0)
    p.add_argument("--lr-encoder", type=float, default=5e-6)
    p.add_argument("--lr-head", type=float, default=2e-5)
    p.add_argument("--lr-denoise-head", type=float, default=5e-5)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bucket-by-length", action="store_true")
    p.add_argument("--bucket-pool-size", type=int, default=4096)
    p.add_argument("--mask-prob", type=float, default=0.15)
    p.add_argument("--span-len-min", type=int, default=1)
    p.add_argument("--span-len-max", type=int, default=6)
    p.add_argument("--max-denoise-records", type=int, default=0)
    return p.parse_args()


def validate_training_path(path: str | Path, role: str) -> None:
    lowered = Path(path).name.lower()
    blocked = ["probe", "valid", "eval", "gaokao", "zhongkao", "高考", "中考"]
    if any(token in lowered for token in blocked):
        raise ValueError(f"{role} path looks like probe/eval data and must not be used for training: {path}")


def filter_by_lmax(ds: JudouDataset, lmax: int) -> None:
    kept = []
    dropped = 0
    for ex in ds.examples:
        if all((b - a + 1) <= lmax for a, b in ex.spans):
            kept.append(ex)
        else:
            dropped += 1
    ds.examples = kept
    ds.stats["skipped_span_too_long"] = dropped
    ds.stats["valid_after_lmax"] = len(kept)
    if not kept:
        raise ValueError(f"all examples filtered by lmax_span={lmax}")


def autocast_context(device: torch.device, bf16: bool, fp16: bool):
    if device.type != "cuda" or not (bf16 or fp16):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    if bf16 and torch.cuda.is_bf16_supported():
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    if bf16 and not torch.cuda.is_bf16_supported():
        print("warning: bf16 requested but unsupported; falling back to fp16 autocast", flush=True)
    return torch.amp.autocast(device_type="cuda", dtype=torch.float16)


def make_span_denoise_example(
    ids: list[int],
    mask_id: int,
    mask_prob: float,
    span_len_min: int,
    span_len_max: int,
) -> tuple[list[int], list[int]]:
    n = len(ids)
    if n == 0:
        return [], []
    input_ids = list(ids)
    labels = [-100] * n
    target = max(1, int(round(n * mask_prob)))
    masked = 0
    attempts = 0
    while masked < target and attempts < n * 8:
        attempts += 1
        span_len = random.randint(span_len_min, max(span_len_min, span_len_max))
        start = random.randint(0, n - 1)
        for pos in range(start, min(n, start + span_len)):
            if labels[pos] == -100:
                labels[pos] = ids[pos]
                input_ids[pos] = mask_id
                masked += 1
                if masked >= target:
                    break
    if masked == 0:
        labels[0] = ids[0]
        input_ids[0] = mask_id
    return input_ids, labels


def collate_denoise_batch(batch: list[dict[str, Any]], pad_id: int) -> dict[str, Any]:
    max_len = max(item["input_ids"].numel() for item in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.bool)
    texts: list[str] = []
    for b, item in enumerate(batch):
        n = item["input_ids"].numel()
        input_ids[b, :n] = item["input_ids"]
        labels[b, :n] = item["labels"]
        attention_mask[b, :n] = True
        texts.append(item["text"])
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels, "texts": texts}


def cycle_loader(loader: DataLoader) -> Iterable[dict[str, Any]]:
    while True:
        for batch in loader:
            yield batch


def make_mix_schedule(strict_ratio: float, denoise_ratio: float) -> list[str]:
    if strict_ratio < 0 or denoise_ratio < 0 or strict_ratio + denoise_ratio <= 0:
        raise ValueError("strict-ratio and denoise-ratio must be non-negative with positive sum")
    strict_share = strict_ratio / (strict_ratio + denoise_ratio)
    denominator = 20
    strict_count = max(1, round(strict_share * denominator)) if strict_ratio > 0 else 0
    denoise_count = max(1, denominator - strict_count) if denoise_ratio > 0 else 0
    divisor = math.gcd(strict_count, denoise_count) if strict_count and denoise_count else 1
    strict_count //= divisor
    denoise_count //= divisor
    schedule = ["strict"] * strict_count + ["denoise"] * denoise_count
    if strict_count == 3 and denoise_count == 1:
        return ["strict", "strict", "strict", "denoise"]
    random.Random(17).shuffle(schedule)
    return schedule


def load_resume_model(resume_path: str | Path, device: torch.device) -> tuple[LexiMemorySCRF, CharVocab, dict[str, Any], dict[str, Any]]:
    ckpt = torch.load(resume_path, map_location="cpu")
    vocab = CharVocab(ckpt["vocab"]["token_to_id"])
    cfg_dict = dict(ckpt["config"])
    model = LexiMemorySCRF(LexiMemoryConfig.from_dict(cfg_dict, len(vocab), vocab.pad_id))
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    allowed_missing = {name for name in missing if name.startswith("mlm_head.")}
    if set(missing) - allowed_missing or unexpected:
        raise RuntimeError(f"resume checkpoint mismatch: missing={missing} unexpected={unexpected}")
    if allowed_missing:
        print(f"initialized denoise head from scratch; missing={sorted(allowed_missing)}", flush=True)
    model.to(device)
    return model, vocab, cfg_dict, ckpt


def build_optimizer(model: LexiMemorySCRF, args: argparse.Namespace) -> torch.optim.Optimizer:
    encoder_params = []
    head_params = []
    denoise_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("mlm_head."):
            denoise_params.append(param)
        elif name.startswith(("char_embedding.", "position_embedding.", "blocks.", "final_norm.")):
            encoder_params.append(param)
        else:
            head_params.append(param)
    groups = [
        {"params": encoder_params, "lr": args.lr_encoder, "weight_decay": args.weight_decay, "name": "encoder"},
        {"params": head_params, "lr": args.lr_head, "weight_decay": args.weight_decay, "name": "scrf_head"},
        {"params": denoise_params, "lr": args.lr_denoise_head, "weight_decay": args.weight_decay, "name": "denoise_head"},
    ]
    return torch.optim.AdamW([group for group in groups if group["params"]], betas=(0.9, 0.95))


def lr_by_group(optimizer: torch.optim.Optimizer) -> dict[str, float]:
    return {str(group.get("name", i)): float(group.get("lr", 0.0)) for i, group in enumerate(optimizer.param_groups)}


def denoise_forward_loss(model: LexiMemorySCRF, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    h, mem = model.encode(input_ids, attention_mask)
    logits = model.mlm_head(h + mem)
    return F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100)


@torch.no_grad()
def evaluate_valid(
    model: LexiMemorySCRF,
    loader: DataLoader,
    device: torch.device,
    bf16: bool,
    fp16: bool,
) -> tuple[dict[str, float], list[str]]:
    model.eval()
    acc = MetricAccumulator()
    total_loss = 0.0
    total_batches = 0
    previews: list[str] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        gap_labels = batch["gap_labels"].to(device)
        gap_mask = batch["gap_mask"].to(device)
        with autocast_context(device, bf16, fp16):
            out = model(input_ids, attention_mask, spans=batch["spans"], gap_labels=gap_labels, gap_mask=gap_mask)
        total_loss += float(out["loss"].detach().cpu())
        total_batches += 1
        pred = model.decode(input_ids, attention_mask)
        for text, gold, spans in zip(batch["texts"], batch["spans"], pred):
            acc.update(text, gold, spans)
            if len(previews) < 50:
                previews.append(sample_preview(text, gold, spans))
    metrics = acc.compute()
    metrics["loss"] = total_loss / max(1, total_batches)
    return metrics, previews


def gap_labels_from_segmented(segmented: str) -> tuple[str, set[int]]:
    text = segmented.replace("/", "")
    gaps: set[int] = set()
    pos = 0
    for part in [part for part in segmented.split("/") if part]:
        pos += len(part)
        if pos < len(text):
            gaps.add(pos)
    return text, gaps


def boundary_label(text: str, gap: int) -> str:
    return f"{text[gap - 1]}|{text[gap]}"


def load_probe_examples(path: str | Path | None) -> list[ProbeExample]:
    rows: list[dict[str, Any]]
    if path:
        rows = list(iter_json_records(path))
    else:
        rows = list(DEFAULT_PROBE45)
    examples: list[ProbeExample] = []
    for i, row in enumerate(rows, start=1):
        segmented = str(row.get("segmented") or row.get("gold") or "")
        unsegmented = str(row.get("unsegmented") or segmented.replace("/", ""))
        if not segmented or segmented.replace("/", "") != unsegmented:
            raise ValueError(f"invalid probe45 row {i}: segmented/unsegmented mismatch")
        examples.append(
            ProbeExample(
                id=str(row.get("id") or f"probe45_{i:03d}"),
                source=str(row.get("source") or row.get("book") or ""),
                segmented=segmented,
                unsegmented=unsegmented,
                spans=segmented_to_spans(segmented),
            )
        )
    return examples


@torch.no_grad()
def evaluate_probe45(
    model: LexiMemorySCRF,
    vocab: CharVocab,
    examples: list[ProbeExample],
    device: torch.device,
) -> tuple[dict[str, float], list[dict[str, Any]], str]:
    model.eval()
    acc = MetricAccumulator()
    rows: list[dict[str, Any]] = []
    preview_blocks: list[str] = []
    for ex in examples:
        ids = torch.tensor([vocab.encode(ex.unsegmented, max_len=model.config.max_char_len)], dtype=torch.long, device=device)
        mask = torch.ones_like(ids, dtype=torch.bool, device=device)
        spans = model.decode(ids, mask)[0]
        pred = spans_to_segmented(ex.unsegmented, spans)
        acc.update(ex.unsegmented, ex.spans, spans)
        _, gold_gaps = gap_labels_from_segmented(ex.segmented)
        _, pred_gaps = gap_labels_from_segmented(pred)
        row = {
            "id": ex.id,
            "source": ex.source,
            "input": ex.unsegmented,
            "gold": ex.segmented,
            "pred": pred,
            "exact": pred == ex.segmented,
            "missing": [boundary_label(ex.unsegmented, gap) for gap in sorted(gold_gaps - pred_gaps)],
            "extra": [boundary_label(ex.unsegmented, gap) for gap in sorted(pred_gaps - gold_gaps)],
        }
        rows.append(row)
        preview_blocks.append(
            "\n".join(
                [
                    f"ID: {ex.id}",
                    f"SOURCE: {ex.source}",
                    f"INPUT: {ex.unsegmented}",
                    f"GOLD: {ex.segmented}",
                    f"PRED: {pred}",
                    f"EXACT: {row['exact']}",
                    f"MISSING: {', '.join(row['missing']) if row['missing'] else '-'}",
                    f"EXTRA: {', '.join(row['extra']) if row['extra'] else '-'}",
                ]
            )
        )
    return acc.compute(), rows, "\n\n---\n\n".join(preview_blocks)


def save_checkpoint(
    path: Path,
    model: LexiMemorySCRF,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupCosineScheduler,
    resume_step: int,
    replay_step: int,
    config: dict[str, Any],
    vocab: CharVocab,
    metrics: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "step": resume_step + replay_step,
            "resume_step": resume_step,
            "replay_step": replay_step,
            "config": config,
            "vocab": vocab.to_dict(),
            "metrics": metrics,
            "semantic_replay_args": vars(args),
        },
        path,
    )


def log_row(
    step: int,
    global_step: int,
    optimizer: torch.optim.Optimizer,
    losses: dict[str, float],
    timer: Timer,
    valid_metrics: dict[str, float] | None = None,
    probe_metrics: dict[str, float] | None = None,
    best_valid_f1: float | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "step": step,
        "global_step": global_step,
        "lr": get_lr(optimizer),
        "lr_groups": lr_by_group(optimizer),
        "loss_total": losses.get("loss_total", 0.0),
        "loss_scrf": losses.get("loss_scrf", 0.0),
        "loss_gap": losses.get("loss_gap", 0.0),
        "loss_denoise": losses.get("loss_denoise", 0.0),
        "valid_boundary_f1": 0.0,
        "valid_exact": 0.0,
        "elapsed_sec": timer.elapsed,
    }
    if valid_metrics:
        row.update(
            {
                "valid_boundary_precision": valid_metrics["boundary_precision"],
                "valid_boundary_recall": valid_metrics["boundary_recall"],
                "valid_boundary_f1": valid_metrics["boundary_f1"],
                "valid_exact": valid_metrics["exact_match"],
                "valid_loss": valid_metrics["loss"],
            }
        )
    if probe_metrics:
        row.update(
            {
                "probe45_boundary_precision": probe_metrics["boundary_precision"],
                "probe45_boundary_recall": probe_metrics["boundary_recall"],
                "probe45_boundary_f1": probe_metrics["boundary_f1"],
                "probe45_exact": probe_metrics["exact_match"],
            }
        )
    if best_valid_f1 is not None:
        row["best_valid_f1"] = best_valid_f1
    return row


def aggregate_running(running: dict[str, float]) -> dict[str, float]:
    total_count = max(1.0, running.get("total_count", 0.0))
    strict_count = max(1.0, running.get("strict_count", 0.0))
    denoise_count = max(1.0, running.get("denoise_count", 0.0))
    return {
        "loss_total": running.get("loss_total", 0.0) / total_count,
        "loss_scrf": running.get("loss_scrf", 0.0) / strict_count if running.get("strict_count", 0.0) else 0.0,
        "loss_gap": running.get("loss_gap", 0.0) / strict_count if running.get("strict_count", 0.0) else 0.0,
        "loss_denoise": running.get("loss_denoise", 0.0) / denoise_count if running.get("denoise_count", 0.0) else 0.0,
    }


def reset_running() -> dict[str, float]:
    return {"loss_total": 0.0, "loss_scrf": 0.0, "loss_gap": 0.0, "loss_denoise": 0.0, "total_count": 0.0, "strict_count": 0.0, "denoise_count": 0.0}


def compare_probe_rows(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    improved = []
    still_failed = []
    for b, a in zip(before, after):
        before_errors = len(b["missing"]) + len(b["extra"])
        after_errors = len(a["missing"]) + len(a["extra"])
        if (not b["exact"] and a["exact"]) or after_errors < before_errors:
            improved.append({"id": a["id"], "source": a["source"], "before": b["pred"], "after": a["pred"], "gold": a["gold"]})
        if not a["exact"]:
            still_failed.append({"id": a["id"], "source": a["source"], "pred": a["pred"], "gold": a["gold"], "missing": a["missing"], "extra": a["extra"]})
    return improved, still_failed


def make_report(
    args: argparse.Namespace,
    resume_step: int,
    elapsed: float,
    before_valid: dict[str, float],
    after_valid: dict[str, float],
    before_probe: dict[str, float],
    after_probe: dict[str, float],
    before_probe_rows: list[dict[str, Any]],
    after_probe_rows: list[dict[str, Any]],
    best_valid_f1: float,
    final_step: int,
) -> str:
    improved, still_failed = compare_probe_rows(before_probe_rows, after_probe_rows)
    lines = [
        "# Semantic Replay Continuation Report",
        "",
        f"- resume checkpoint: `{args.resume}`",
        f"- resume step: `{resume_step}`",
        f"- strict train: `{args.strict_train}`",
        f"- denoise train: `{args.denoise_train}`",
        f"- valid: `{args.valid}`",
        f"- probe45: `{args.probe45 or 'built-in default probe45'}`",
        f"- lambda_denoise: `{args.lambda_denoise}`",
        f"- strict/denoise ratio: `{args.strict_ratio}:{args.denoise_ratio}`",
        f"- replay optimizer steps: `{final_step}`",
        f"- elapsed: `{format_seconds(elapsed)}`",
        f"- best valid F1 in replay output: `{best_valid_f1:.6f}`",
        "",
        "## Valid Before/After",
        "",
        "| split | boundary P | boundary R | boundary F1 | exact | loss |",
        "|---|---:|---:|---:|---:|---:|",
        f"| before | {before_valid['boundary_precision']:.6f} | {before_valid['boundary_recall']:.6f} | {before_valid['boundary_f1']:.6f} | {before_valid['exact_match']:.6f} | {before_valid['loss']:.6f} |",
        f"| after | {after_valid['boundary_precision']:.6f} | {after_valid['boundary_recall']:.6f} | {after_valid['boundary_f1']:.6f} | {after_valid['exact_match']:.6f} | {after_valid['loss']:.6f} |",
        "",
        "## Probe45 Before/After",
        "",
        "| split | boundary P | boundary R | boundary F1 | exact |",
        "|---|---:|---:|---:|---:|",
        f"| before | {before_probe['boundary_precision']:.6f} | {before_probe['boundary_recall']:.6f} | {before_probe['boundary_f1']:.6f} | {before_probe['exact_match']:.6f} |",
        f"| after | {after_probe['boundary_precision']:.6f} | {after_probe['boundary_recall']:.6f} | {after_probe['boundary_f1']:.6f} | {after_probe['exact_match']:.6f} |",
        "",
        "## Typical Improvements",
        "",
    ]
    if improved:
        for row in improved[:8]:
            lines.extend(
                [
                    f"### {row['id']} {row['source']}",
                    "",
                    f"- GOLD: `{row['gold']}`",
                    f"- BEFORE: `{row['before']}`",
                    f"- AFTER: `{row['after']}`",
                    "",
                ]
            )
    else:
        lines.extend(["No probe45 improvement detected in this short run.", ""])
    lines.extend(["## Still Failed Examples", ""])
    if still_failed:
        for row in still_failed[:8]:
            lines.extend(
                [
                    f"### {row['id']} {row['source']}",
                    "",
                    f"- GOLD: `{row['gold']}`",
                    f"- PRED: `{row['pred']}`",
                    f"- MISSING: `{', '.join(row['missing']) if row['missing'] else '-'}`",
                    f"- EXTRA: `{', '.join(row['extra']) if row['extra'] else '-'}`",
                    "",
                ]
            )
    else:
        lines.extend(["All probe45 examples are exact under the reference segmentation.", ""])
    valid_drop = before_valid["boundary_f1"] - after_valid["boundary_f1"]
    probe_gain = after_probe["boundary_f1"] - before_probe["boundary_f1"]
    suggestion = "continue up to 8h" if valid_drop <= 0.002 and probe_gain >= 0 else "inspect before extending"
    lines.extend(
        [
            "## Recommendation",
            "",
            f"- valid F1 delta: `{after_valid['boundary_f1'] - before_valid['boundary_f1']:+.6f}`",
            f"- probe45 F1 delta: `{probe_gain:+.6f}`",
            f"- suggestion: `{suggestion}`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    validate_training_path(args.strict_train, "strict-train")
    validate_training_path(args.denoise_train, "denoise-train")
    set_seed(args.seed)

    out_dir = ensure_dir(args.output_dir)
    ckpt_dir = ensure_dir(out_dir / "checkpoints")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab, cfg_dict, resume_ckpt = load_resume_model(args.resume, device)
    resume_step = int(resume_ckpt.get("step", 0))

    strict_ds = JudouDataset(args.strict_train, vocab, max_char_len=model.config.max_char_len)
    valid_ds = JudouDataset(args.valid, vocab, max_char_len=model.config.max_char_len)
    filter_by_lmax(strict_ds, model.config.lmax_span)
    filter_by_lmax(valid_ds, model.config.lmax_span)
    denoise_ds = DenoiseTextDataset(
        args.denoise_train,
        vocab,
        max_char_len=model.config.max_char_len,
        mask_prob=args.mask_prob,
        span_len_min=args.span_len_min,
        span_len_max=args.span_len_max,
        max_records=args.max_denoise_records,
    )
    probe_examples = load_probe_examples(args.probe45 or None)

    strict_collate = functools.partial(collate_batch, pad_id=vocab.pad_id)
    denoise_collate = functools.partial(collate_denoise_batch, pad_id=vocab.pad_id)
    if args.bucket_by_length:
        batch_sampler = LengthBucketBatchSampler(
            [len(ex.unsegmented) for ex in strict_ds.examples],
            batch_size=args.batch_size,
            pool_size=args.bucket_pool_size,
            seed=args.seed,
        )
        strict_loader = DataLoader(
            strict_ds,
            batch_sampler=batch_sampler,
            num_workers=args.num_workers,
            collate_fn=strict_collate,
            pin_memory=device.type == "cuda",
        )
    else:
        strict_loader = DataLoader(
            strict_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=strict_collate,
            pin_memory=device.type == "cuda",
        )
    denoise_loader = DataLoader(
        denoise_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=denoise_collate,
        pin_memory=device.type == "cuda",
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=max(1, args.eval_batch_size),
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=strict_collate,
        pin_memory=device.type == "cuda",
    )

    optimizer = build_optimizer(model, args)
    scheduler = WarmupCosineScheduler(optimizer, max_steps=max(1, args.max_steps), warmup_steps=args.warmup_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and args.fp16 and not args.bf16)

    before_valid, before_valid_preview = evaluate_valid(model, valid_loader, device, args.bf16, args.fp16)
    before_probe, before_probe_rows, before_probe_preview = evaluate_probe45(model, vocab, probe_examples, device)
    best_valid_f1 = before_valid["boundary_f1"]
    (out_dir / "eval_valid_preview.txt").write_text("\n\n---\n\n".join(before_valid_preview), encoding="utf-8")
    (out_dir / "eval_probe45_preview.txt").write_text(before_probe_preview, encoding="utf-8")
    write_json(
        out_dir / "config.json",
        {
            "args": vars(args),
            "model_config": model.config.to_dict(),
            "resume_step": resume_step,
            "strict_stats": strict_ds.stats,
            "denoise_stats": denoise_ds.stats,
            "valid_stats": valid_ds.stats,
            "mix_schedule": make_mix_schedule(args.strict_ratio, args.denoise_ratio),
            "before_valid": before_valid,
            "before_probe45": before_probe,
        },
    )
    save_checkpoint(
        ckpt_dir / "best.pt",
        model,
        optimizer,
        scheduler,
        resume_step,
        0,
        cfg_dict,
        vocab,
        {"valid": before_valid, "probe45": before_probe, "best_valid_f1": best_valid_f1},
        args,
    )

    strict_iter = iter(cycle_loader(strict_loader))
    denoise_iter = iter(cycle_loader(denoise_loader))
    schedule = make_mix_schedule(args.strict_ratio, args.denoise_ratio)
    schedule_index = 0
    timer = Timer()
    replay_step = 0
    micro = 0
    running = reset_running()
    last_losses = aggregate_running(running)
    model.train()
    optimizer.zero_grad(set_to_none=True)

    while replay_step < args.max_steps:
        if args.max_hours and timer.elapsed >= args.max_hours * 3600:
            break
        task = schedule[schedule_index % len(schedule)]
        schedule_index += 1
        if task == "strict":
            batch = next(strict_iter)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            gap_labels = batch["gap_labels"].to(device)
            gap_mask = batch["gap_mask"].to(device)
            with autocast_context(device, args.bf16, args.fp16):
                out = model(input_ids, attention_mask, spans=batch["spans"], gap_labels=gap_labels, gap_mask=gap_mask)
                loss_to_backprop = out["loss"]
            running["loss_total"] += float(loss_to_backprop.detach().cpu())
            running["loss_scrf"] += float(out["semicrf_loss"].detach().cpu())
            running["loss_gap"] += float(out["gap_bce_loss"].detach().cpu())
            running["strict_count"] += 1.0
        else:
            batch = next(denoise_iter)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            with autocast_context(device, args.bf16, args.fp16):
                denoise_loss = denoise_forward_loss(model, input_ids, attention_mask, labels)
                loss_to_backprop = args.lambda_denoise * denoise_loss
            running["loss_total"] += float(loss_to_backprop.detach().cpu())
            running["loss_denoise"] += float(denoise_loss.detach().cpu())
            running["denoise_count"] += 1.0
        running["total_count"] += 1.0

        loss = loss_to_backprop / args.grad_accum
        if scaler.is_enabled():
            scaler.scale(loss).backward()
        else:
            loss.backward()
        micro += 1

        if micro % args.grad_accum != 0:
            continue

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        replay_step += 1
        global_step = resume_step + replay_step
        if replay_step % 10 == 0 or replay_step == 1:
            last_losses = aggregate_running(running)
            append_jsonl(
                out_dir / "train_log.jsonl",
                log_row(replay_step, global_step, optimizer, last_losses, timer, best_valid_f1=best_valid_f1),
            )
            running = reset_running()

        should_eval = replay_step % args.eval_every == 0 or replay_step == args.max_steps
        if should_eval:
            eval_losses = aggregate_running(running) if running.get("total_count", 0.0) else last_losses
            valid_metrics, valid_preview = evaluate_valid(model, valid_loader, device, args.bf16, args.fp16)
            probe_metrics, probe_rows, probe_preview = evaluate_probe45(model, vocab, probe_examples, device)
            (out_dir / "eval_valid_preview.txt").write_text("\n\n---\n\n".join(valid_preview), encoding="utf-8")
            (out_dir / "eval_probe45_preview.txt").write_text(probe_preview, encoding="utf-8")
            if valid_metrics["boundary_f1"] > best_valid_f1:
                best_valid_f1 = valid_metrics["boundary_f1"]
                save_checkpoint(
                    ckpt_dir / "best.pt",
                    model,
                    optimizer,
                    scheduler,
                    resume_step,
                    replay_step,
                    cfg_dict,
                    vocab,
                    {"valid": valid_metrics, "probe45": probe_metrics, "best_valid_f1": best_valid_f1},
                    args,
                )
            append_jsonl(
                out_dir / "train_log.jsonl",
                log_row(
                    replay_step,
                    global_step,
                    optimizer,
                    eval_losses,
                    timer,
                    valid_metrics=valid_metrics,
                    probe_metrics=probe_metrics,
                    best_valid_f1=best_valid_f1,
                ),
            )
            last_losses = eval_losses
            running = reset_running()
            model.train()

        if replay_step % args.save_every == 0:
            save_checkpoint(
                ckpt_dir / f"step_{replay_step}.pt",
                model,
                optimizer,
                scheduler,
                resume_step,
                replay_step,
                cfg_dict,
                vocab,
                {"best_valid_f1": best_valid_f1},
                args,
            )

    after_valid, after_valid_preview = evaluate_valid(model, valid_loader, device, args.bf16, args.fp16)
    after_probe, after_probe_rows, after_probe_preview = evaluate_probe45(model, vocab, probe_examples, device)
    (out_dir / "eval_valid_preview.txt").write_text("\n\n---\n\n".join(after_valid_preview), encoding="utf-8")
    (out_dir / "eval_probe45_preview.txt").write_text(after_probe_preview, encoding="utf-8")
    final_metrics = {
        "resume_checkpoint": args.resume,
        "resume_step": resume_step,
        "replay_step": replay_step,
        "global_step": resume_step + replay_step,
        "elapsed_sec": timer.elapsed,
        "best_valid_f1": best_valid_f1,
        "valid_before": before_valid,
        "valid_after": after_valid,
        "probe45_before": before_probe,
        "probe45_after": after_probe,
    }
    write_json(out_dir / "metrics_summary.json", final_metrics)
    save_checkpoint(
        ckpt_dir / "last.pt",
        model,
        optimizer,
        scheduler,
        resume_step,
        replay_step,
        cfg_dict,
        vocab,
        {"valid": after_valid, "probe45": after_probe, "best_valid_f1": best_valid_f1},
        args,
    )
    save_checkpoint(
        ckpt_dir / "final_replay.pt",
        model,
        optimizer,
        scheduler,
        resume_step,
        replay_step,
        cfg_dict,
        vocab,
        {"valid": after_valid, "probe45": after_probe, "best_valid_f1": best_valid_f1},
        args,
    )
    report = make_report(
        args=args,
        resume_step=resume_step,
        elapsed=timer.elapsed,
        before_valid=before_valid,
        after_valid=after_valid,
        before_probe=before_probe,
        after_probe=after_probe,
        before_probe_rows=before_probe_rows,
        after_probe_rows=after_probe_rows,
        best_valid_f1=best_valid_f1,
        final_step=replay_step,
    )
    (out_dir / "semantic_replay_report.md").write_text(report, encoding="utf-8")
    print(json.dumps(final_metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
