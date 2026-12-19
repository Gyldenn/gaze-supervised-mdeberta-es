# Gaze supervision for Spanish masked language models

Code for my undergraduate thesis in Data Science at the University of Buenos Aires (advisor: Bruno Bianchi, 2026).

**Question.** Do real human eye movements, recorded while people read, improve a Spanish language model when used as an auxiliary training signal, beyond what an auxiliary signal of the same shape but without human content gives?

**Approach.** Continued MLM pretraining of `microsoft/mdeberta-v3-base` on the [Cuentos](https://doi.org/10.1038/s41597-026-06798-z) eye-tracking corpus (Travi et al., 2026; 113 native Rioplatense Spanish readers). It adapts the scanpath branch of [Deng et al. (ACL 2024)](https://doi.org/10.18653/v1/2024.acl-short.21) in three ways: **recorded** scanpaths instead of model-generated ones, **self-supervised MLM** instead of supervised fine-tuning, and an extra branch that regresses per-word fixation measures. The auxiliary branches are dropped at inference, so the result is a plain mDeBERTa encoder.

```
Tokens with 15% masked (original order)
           │
           ▼
      mDeBERTa-v3
           │
    last_hidden_state
     ┌─────┴──────────────┐
     │                    │
  Standard            Scanpath branch
  branch              (reorder by fixations → GRU → reorder back)
     │                    │
     ▼                    ▼
   MLM head            MLM head (shared)
     │                    │
  L_mlm_std          L_mlm_scanpath
           │
           ▼
   L = L_std + λ · L_scanpath   (+ λ₂ · L_fixprops in mode 2)
```

## Main findings

From the thesis. Each configuration was trained once (seed 42) and no significance tests were run, so differences are observations, not established effects.

- **Sentiment improved with the scanpath branch.** With a frozen encoder, accuracy on InterTASS went from 0.448 (MLM-only baseline) to 0.497–0.536 for the human-scanpath models.
- **A random control did about as well.** A model trained with random scanpaths of the same length distribution reached 0.510 on sentiment and showed no consistent difference from the human-scanpath model (higher on 3 of 5 tasks, lower on 2). The results are compatible with the gain coming from having an auxiliary branch, not from the human content of the signal.
- **Probing found no gaze information in the encoder.** Layer-wise ridge probes for reading times (13 layers, 93k word–reader pairs) gave nearly the same R² for all 8 models, including those trained to predict fixation measures.
- **The published checkpoint is not an MLM.** `mdeberta-v3-base` is pretrained with replaced-token detection; evaluated as an MLM its loss is ≈ 20 nats, worse than a uniform guess, so the MLM head is in practice trained from scratch.

## What is in this repo

The first version of the training code: model, dataset, masking collator and trainer. It does not yet include the evaluation code used in the thesis (downstream benchmark, reading-time probing, random-scanpath control, cross-lingual evaluation), the MLM-only baseline, or the final configuration of the seven experiments.

Note on `data/`: these files use an early split stratified within each text. The thesis holds out whole texts instead (18 for training, 1 for validation, 1 for test).

## Repository structure

```
.
├── config.py                  # GazeMLMConfig (hyperparameters)
├── dataset.py                 # ScanpathMLMDataset + MLM masking collator
├── model.py                   # GazeSupervisedMLMDeberta + scanpath GRU
├── trainer.py                 # Extended HF Trainer (per-branch losses, perplexity)
├── train.py                   # Main entry point
├── preprocess_scanpaths.py    # raw texts/ + scanpaths/ → data/processed_scanpaths.json
├── utils.py                   # seed, split_data, count_params
├── summary.py                 # Loss curves + summary.txt at the end of training
├── run_train.sh               # Entry point for a remote (SSH) server
├── requirements.txt
└── data/
    ├── train.json             # 79,145 samples
    ├── val.json               #  9,885 samples
    ├── test.json              #  9,914 samples
    └── {train,val,test}_tiny.json   # 60 samples each (smoke test)
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### Smoke test (2 epochs on the tiny dataset)

```bash
python train.py \
    --train_file data/train_tiny.json \
    --val_file   data/val_tiny.json \
    --test_file  data/test_tiny.json \
    --output_dir result/smoke \
    --num_epochs 2 \
    --batch_size 8 \
    --fp16 False
```

### Full training

```bash
./run_train.sh
```

or directly:

```bash
python train.py \
    --train_file data/train.json \
    --val_file   data/val.json \
    --test_file  data/test.json \
    --output_dir result/mlm_gaze \
    --mode 1 \
    --num_epochs 20 \
    --batch_size 32 \
    --learning_rate 2e-5 \
    --lambda_scanpath 0.5 \
    --fp16 True
```

On a remote server, so training survives a disconnect:

```bash
mkdir -p logs
nohup ./run_train.sh > logs/train.log 2>&1 &
tail -f logs/train.log
```

Environment variables you can override in `run_train.sh`:

| Variable     | Default                         |
|--------------|---------------------------------|
| `DATA_DIR`   | `data`                          |
| `OUTPUT_DIR` | `result/mlm_gaze`               |
| `MODEL_NAME` | `microsoft/mdeberta-v3-base`    |
| `MODE`       | `1` (2 adds the fixation-property head) |
| `SEED`       | `42`                            |

### Training modes

- **Mode 1** (default): `L = L_mlm_std + 0.5 · L_mlm_scanpath`
- **Mode 2**: adds a fixation-property head (`log1p(num_fixations)` + `has_regression`):
  `L = L_mlm_std + 0.5 · L_mlm_scanpath + 0.3 · L_fixprops`

## Outputs

At the end of training, `summary.py` writes to `OUTPUT_DIR/`:

- `model.safetensors`: the trained model
- `training_curves.png`: train / validation loss per epoch, with per-branch components
- `summary.txt`: configuration, final metrics and checkpoint path
- `curves.json`: raw (epoch, loss) pairs
- `{train,eval,test}_results.json`: standard HF Trainer metrics

## Rebuilding `data/` from the raw corpus

The raw scanpaths are not included. With the Cuentos texts and scanpaths:

```bash
python preprocess_scanpaths.py \
    --texts_dir     ../texts \
    --scanpath_dir  ../scanpaths \
    --output_path   data/processed_scanpaths.json

python utils.py \
    --data_path     data/processed_scanpaths.json \
    --output_dir    data/ \
    --stratify_field text_name
```

## References

- Deng, Prasse, Reich, Scheffer and Jäger (2024). Fine-tuning pre-trained language models with gaze supervision. *ACL (Short Papers)*.
- Travi, Bianchi, Fernández Slezak and Kamienkowski (2026). Cuentos: A large-scale eye-tracking reading corpus on Spanish narrative texts. *Scientific Data*.
- He, Gao and Chen (2023). DeBERTaV3. *ICLR*.
