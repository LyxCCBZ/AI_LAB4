from __future__ import annotations

import shutil
from pathlib import Path

import torch
from torch import nn

from seq2seq_lab.checkpoint import save_checkpoint
from seq2seq_lab.models import build_model


def config(kind: str, attention: bool) -> dict:
    if kind == "gru":
        model_config = {
            "vocab_size": 50,
            "embedding_dim": 16,
            "hidden_size": 24,
            "num_layers": 2,
            "dropout": 0.1,
            "pad_id": 0,
            "bos_id": 1,
            "eos_id": 2,
            "unk_id": 3,
        }
    else:
        model_config = {
            "vocab_size": 50,
            "d_model": 32,
            "nhead": 4,
            "num_encoder_layers": 2,
            "num_decoder_layers": 2,
            "dim_feedforward": 64,
            "dropout": 0.1,
            "max_position": 32,
            "pad_id": 0,
            "bos_id": 1,
            "eos_id": 2,
        }
    return {"model": kind, "attention": attention, "model_config": model_config}


def run_case(kind: str, attention: bool) -> None:
    torch.manual_seed(7)
    model = build_model(config(kind, attention), 50)
    source = torch.randint(4, 50, (3, 8))
    target = torch.randint(4, 50, (3, 7))
    target[:, 0] = 1
    if kind == "gru":
        output = model(source, target, teacher_forcing_ratio=0.8)
    else:
        output = model(source, target)
    assert output.logits.shape == (3, 6, 50), output.logits.shape
    loss = nn.CrossEntropyLoss()(output.logits.reshape(-1, 50), target[:, 1:].reshape(-1))
    loss.backward()
    generated, weights = model.greedy_decode(source, max_length=10)
    assert generated.shape[0] == 3 and generated.shape[1] <= 10
    if attention and kind == "gru":
        assert weights.shape[0] == 3 and weights.shape[-1] == 8


if __name__ == "__main__":
    run_case("gru", False)
    run_case("gru", True)
    run_case("transformer", True)
    directory = Path(".smoke_checkpoints")
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    try:
        path = directory / "last.pt"
        payload = {
            "model": {"w": torch.tensor([1.0])},
            "model_config": {},
            "optimizer": {},
            "scheduler": {},
            "epoch": 0,
            "history": [],
        }
        save_checkpoint(payload, path)
        assert path.exists()
    finally:
        shutil.rmtree(directory, ignore_errors=True)
    print("smoke test passed")
