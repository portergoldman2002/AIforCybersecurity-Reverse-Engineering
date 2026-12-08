# AI for Cybersecurity: Function-Boundary Identification

This repository contains the focused, runnable implementation for the Boise
State University CS 440 final project on AI-assisted reverse engineering. It
demonstrates function-boundary identification with pretrained PalmTree
instruction embeddings and a bidirectional LSTM classifier.

The software provides a complete demonstration workflow:

```text
Generated x86 instruction windows
                ↓
PalmTree instruction embeddings
                ↓
Bidirectional LSTM classifier
                ↓
Instruction-level boundary labels
                ↓
Saved checkpoint, metrics, and predictions
```

## Scope and Limitations

The original Chapter 2 package did not distribute the expected
`Data/x86_O1` research corpus. This focused repository therefore includes a
fixed-seed generator for a small x86-like demonstration dataset. The generated
data verifies that preprocessing, embedding, training, evaluation, checkpoint
saving, checkpoint loading, and prediction work from beginning to end.

The demonstration results are not a reproduction or independent confirmation
of the published research measurements. A research-scale replication would
require a much larger corpus of real binaries compiled across projects,
architectures, compilers, and optimization settings.

## Repository Structure

```text
AIforCybersecurity-Reverse-Engineering/
├── README.md
├── THIRD_PARTY_NOTICES.md
├── requirements.txt
├── .gitignore
├── LICENSES/
│   ├── PALMTREE-MIT.txt
│   └── PORTER-MIT.txt
├── src/
│   ├── data_utils.py
│   ├── generate_demo_data.py
│   ├── model.py
│   ├── palmtree_embedder.py
│   ├── predict.py
│   ├── train.py
│   └── vocab.py
├── models/
│   ├── transformer.ep19
│   └── vocab
├── tests/
│   └── test_pipeline.py
├── docs/
│   └── VERIFICATION.md
└── original/
    ├── README.md
    └── UPSTREAM_CHAPTER_README.md
```

Generated demonstration data is written under `Data/demo/`, and trained output
is written under `output/`. Both directories are ignored because their
contents can be recreated using the documented commands.

## Requirements

- macOS, Linux, or Windows.
- Python 3.12.
- Approximately 500 MB of free space for the Python environment.
- CPU execution is supported and is the documented default.

The bundled PalmTree checkpoint is a complete serialized PyTorch model.
Loading a complete serialized model can execute Python code. The embedding
loader verifies the model and vocabulary against reviewed SHA-256 values before
loading them. Do not replace the model assets with untrusted files.

## Setup

Clone or download this repository, open a terminal in its root directory, and
run:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

## Run the Demonstration

Generate 160 training samples and 40 validation samples:

```bash
python src/generate_demo_data.py
```

Train and evaluate the boundary classifier on the CPU:

```bash
python src/train.py --device cpu
```

The training command creates:

- `output/function_boundary_model.pt`: classifier weights and configuration.
- `output/metrics.json`: final training and validation measurements.

Reload the saved classifier and predict one validation instruction window:

```bash
python src/predict.py
```

The prediction table displays every instruction, its predicted label, its
expected demonstration label, and its predicted boundary probability.

## Run the Tests

```bash
python -m unittest discover -s tests -v
```

The tests verify:

- Demonstration sample dimensions and boundary labels.
- Bidirectional LSTM input and output dimensions.
- Precision, recall, F1, and accuracy calculations.
- PalmTree artifact integrity and 128-value embedding output.

## Short Verification Run

To verify the complete workflow with fewer samples and epochs:

```bash
python src/generate_demo_data.py \
    --training-samples 32 \
    --validation-samples 8

python src/train.py \
    --epochs 2 \
    --batch-size 8 \
    --device cpu

python src/predict.py
```

The default verification results and artifact checksums are recorded in
[`docs/VERIFICATION.md`](docs/VERIFICATION.md).

## Attribution and Project History

This project is a focused adaptation of the function-boundary demonstration in
the Penn State CyberSecurity Lab's
[`AIforCybersecurity`](https://github.com/PSUCyberSecurityLab/AIforCybersecurity)
repository. The upstream version reviewed for this project was commit
`d914f2ceaed33b482792ef040b91fc3f901f279e`.

The PalmTree model, vocabulary, and related vocabulary implementation originate
from the [`palmtreemodel/PalmTree`](https://github.com/palmtreemodel/PalmTree)
project. PalmTree is distributed under the MIT License.

The focused repository excludes the unrelated book chapters and the separate
EKLAVYA `FunSignature` submodule. Neither is required by the runnable
function-boundary pipeline.

See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and the `LICENSES/`
directory for the applicable notices and license texts.
