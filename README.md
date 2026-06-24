# JuDouFormer

Classical Chinese has no reliable word spacing. JuDouFormer predicts readable
`/` sentence segmentation from an unsegmented character stream.

```text
臣闻求木之长者必固其根本欲流之远者必浚其泉源
臣闻/求木之长者/必固其根本/欲流之远者/必浚其泉源/
```

The model is a small character-level LexiMemory-SemiCRF:

```text
characters -> Transformer encoder -> BiGRU memory -> span scorer -> Semi-CRF
```

Unlike a gap-by-gap classifier, the Semi-CRF scores complete spans and decodes
the best segmentation for the whole sentence.

Data source: [Cuixjnoob/JuDou](https://github.com/Cuixjnoob/JuDou).

## Local Run

Install:

```bash
pip install -r requirements.txt
```

Download the checkpoint from
[v0.1.0 releases](https://github.com/Cuixjnoob/JuDouFormer/releases/tag/v0.1.0):

```text
tinyjudou-leximemory-scrf-v0.1.0.pt
```

Predict:

```bash
python scripts/predict.py \
  --checkpoint tinyjudou-leximemory-scrf-v0.1.0.pt \
  --text "小则获邑大则得城较秦之所得与战胜而得者其实百倍"
```

Evaluate a JSONL file:

```bash
python scripts/evaluate.py \
  --checkpoint tinyjudou-leximemory-scrf-v0.1.0.pt \
  --eval data/sample/tiny_valid.jsonl \
  --output-dir outputs/eval_sample
```

Run tests:

```bash
python -m pytest -q
```

## Details

See `examples/` for 120 fixed test examples with raw input, gold segmentation,
and model prediction.

Input data is JSONL:

```json
{"id":"x1","segmented":"小则获邑/大则得城/","unsegmented":"小则获邑大则得城"}
```

If `unsegmented` is missing, it is derived with
`segmented.replace("/", "")`.

Release checkpoint:

```text
tinyjudou-leximemory-scrf-v0.1.0.pt
sha256: faf534fa2c599f495c31eadf5a2be9a3951bf839b8e9e8156b0e9feadf401814
```

Validation:

| dataset | boundary F1 | exact |
|---|---:|---:|
| JuDou test | 0.9659 | 0.7120 |
| book holdout | 0.9688 | 0.6994 |

Repository layout:

```text
examples/   fixed gold-vs-prediction examples
judou/      data loading, metrics, vocabulary
models/     LexiMemory-SemiCRF model
scripts/    predict.py and evaluate.py
tests/      small CPU tests
```
