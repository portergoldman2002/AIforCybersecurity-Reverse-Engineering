# Verification Record

The runnable function-boundary demonstration was verified on December 7, 2026,
using macOS on Apple silicon, Python 3.12.16, and CPU execution.

## Commands

```bash
python src/generate_demo_data.py
python src/train.py --device cpu
python src/predict.py
python -m unittest discover -s tests -v
```

## Observed Results

- Generated 160 training samples and 40 validation samples.
- Completed all eight training epochs.
- Saved `output/function_boundary_model.pt`.
- Saved `output/metrics.json`.
- Loaded the saved model and produced instruction-level predictions.
- Passed all four automated tests.

The fixed-seed demonstration run reported a training F1 score of approximately
0.9486 and a validation F1 score of 1.0000. These values only describe the
small generated demonstration dataset. They are not a reproduction or
independent confirmation of the research paper's published results.

## Artifact Integrity

The demonstration verifies these bundled upstream artifacts before loading:

| Artifact | SHA-256 |
| --- | --- |
| `models/transformer.ep19` | `c3973d381e076e71e1110fb7497245a7e7ff3c4fd6ad9c7a791f84466756f62a` |
| `models/vocab` | `f6b99891c8eb462d43cb6b577651dc5a00cda935df4465af39cb3df248934c20` |
