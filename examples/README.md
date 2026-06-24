# Example Outputs

This folder stores fixed JuDouFormer v0.1.0 test examples with both the gold segmentation and the model prediction.

Files:

- `judouformer_v0.1.0_test120.jsonl`: machine-readable records.
- `judouformer_v0.1.0_test120.md`: the same 120 examples in a readable form.

Each example contains:

- `input`: raw unsegmented text
- `gold`: reference slash segmentation
- `prediction`: model output
- `exact_match`: whether the full segmentation exactly matches gold
