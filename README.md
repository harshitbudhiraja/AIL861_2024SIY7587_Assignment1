# Decoder-Only Transformer

Transformer model for text generation.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

Train the model:
```bash
python main.py train
```

Run inference:
```bash
python main.py infer
```

Train and infer:
```bash
python main.py both
```

## Compare Checkpointing

Compare training with and without gradient checkpointing:
```bash
python compare_checkpointing.py
```

## Configuration

Edit `configs/hyperparams.yaml` to adjust model and training parameters.
