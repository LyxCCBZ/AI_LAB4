from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .checkpoint import find_resume_checkpoint, restore_rng_state, rng_state, save_checkpoint
from .config import config_fingerprint, load_config, save_json
from .data import detokenize, load_processed, make_loader
from .metrics import corpus_bleu
from .models import build_model, count_parameters


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = False


def move_batch(batch: tuple[torch.Tensor, torch.Tensor], device: torch.device):
    return tuple(item.to(device, non_blocking=True) for item in batch)


def teacher_ratio(training_config: dict[str, Any], step: int, total_steps: int) -> float:
    start = float(training_config["teacher_forcing_start"])
    end = float(training_config["teacher_forcing_end"])
    decay_steps = max(1, total_steps)
    progress = min(1.0, step / max(1, decay_steps))
    return start + (end - start) * progress


def warmup_cosine(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return max(1e-8, (step + 1) / max(1, warmup_steps))
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return max(0.02, 0.5 * (1.0 + math.cos(math.pi * progress)))


def build_optimizer(model: nn.Module, config: dict[str, Any]):
    return torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )


def train_epoch(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    device: torch.device,
    training_config: dict[str, Any],
    global_step: int,
    total_steps: int,
    use_amp: bool,
) -> tuple[float, int]:
    model.train()
    total_loss = 0.0
    token_count = 0
    autocast = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_amp and device.type == "cuda"
        else contextlib.nullcontext()
    )
    for source, target in loader:
        source, target = move_batch((source, target), device)
        optimizer.zero_grad(set_to_none=True)
        with autocast:
            output = (
                model(source, target, teacher_ratio(training_config, global_step, total_steps))
                if hasattr(model, "encoder") and not hasattr(model, "position")
                else model(source, target)
            )
            logits = output.logits.reshape(-1, output.logits.size(-1))
            labels = target[:, 1:].reshape(-1)
            loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(training_config["grad_clip"]))
        optimizer.step()
        scheduler.step()
        non_padding = labels.ne(int(model.pad_id)).sum().item()
        total_loss += float(loss.detach().item()) * non_padding
        token_count += non_padding
        global_step += 1
    return total_loss / max(1, token_count), global_step


@torch.no_grad()
def generate_texts(
    model: nn.Module,
    loader: Any,
    vocabulary: Any,
    device: torch.device,
    max_length: int,
) -> list[str]:
    model.eval()
    predictions: list[str] = []
    for source, _ in loader:
        source = source.to(device, non_blocking=True)
        generated, _ = model.greedy_decode(source, max_length)
        for row in generated.cpu().tolist():
            predictions.append(detokenize(vocabulary.decode(row)))
    return predictions


def validate(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    vocabulary: Any,
    references: list[str],
    device: torch.device,
    max_length: int,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    token_count = 0
    with torch.no_grad():
        for source, target in loader:
            source, target = move_batch((source, target), device)
            output = model(source, target)
            logits = output.logits.reshape(-1, output.logits.size(-1))
            labels = target[:, 1:].reshape(-1)
            loss = criterion(logits, labels)
            non_padding = labels.ne(int(model.pad_id)).sum().item()
            total_loss += float(loss.item()) * non_padding
            token_count += non_padding
    predictions = generate_texts(model, loader, vocabulary, device, max_length)
    bleu = corpus_bleu(predictions, references, 4)
    loss_value = total_loss / max(1, token_count)
    return {"loss": loss_value, "perplexity": math.exp(min(loss_value, 20)), "bleu_4": bleu}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--project-root", default="artifacts")
    parser.add_argument("--resume", default="auto", help="auto, none, last, best, or checkpoint path")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    config = load_config(args.config)
    seed_everything(int(config["seed"]))
    project_root = Path(args.project_root)
    run_dir = project_root / "runs" / str(config["name"])
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.config, run_dir / "config.yaml")
    fingerprint = config_fingerprint(config)

    vocabulary, datasets, texts = load_processed(config, project_root)
    data_config = config["data"]
    train_loader = make_loader(
        datasets["train"], int(data_config["batch_size"]), True, int(data_config["num_workers"]), int(config["seed"])
    )
    valid_loader = make_loader(
        datasets["validation"], int(data_config["eval_batch_size"]), False, 0, int(config["seed"])
    )
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    model = build_model(config, len(vocabulary)).to(device)
    if bool(config["training"].get("compile", False)) and hasattr(torch, "compile"):
        model = torch.compile(model)
    optimizer = build_optimizer(model, config["training"])
    total_steps = int(config["training"]["epochs"]) * max(1, len(train_loader))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: warmup_cosine(step, total_steps, int(config["training"]["warmup_steps"])),
    )
    criterion = nn.CrossEntropyLoss(
        ignore_index=int(model.pad_id),
        label_smoothing=float(config["training"]["label_smoothing"]),
    )
    start_epoch = 0
    global_step = 0
    best_metric = -1.0
    stale_epochs = 0
    elapsed_seconds = 0.0
    history: list[dict[str, float]] = []
    resume = find_resume_checkpoint(run_dir, fingerprint, args.resume)
    if resume:
        checkpoint_path, checkpoint = resume
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        global_step = int(checkpoint.get("global_step", 0))
        best_metric = float(checkpoint.get("best_metric", -1.0))
        stale_epochs = int(checkpoint.get("stale_epochs", 0))
        elapsed_seconds = float(checkpoint.get("elapsed_seconds", 0.0))
        history = list(checkpoint.get("history", []))
        if checkpoint.get("rng_state"):
            restore_rng_state(checkpoint["rng_state"])
        print(f"Resumed from {checkpoint_path}, next epoch {start_epoch + 1}")

    metadata = {
        "model": config["model"],
        "attention": bool(config["attention"]),
        "parameters": count_parameters(model),
        "vocabulary_size": len(vocabulary),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch_version": torch.__version__,
        "config_fingerprint": fingerprint,
    }
    save_json(run_dir / "metadata.json", metadata)
    references = [detokenize(row["target"].split()) for row in texts["validation"]]

    for epoch in range(start_epoch, int(config["training"]["epochs"])):
        epoch_start = time.perf_counter()
        train_loss, global_step = train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scheduler,
            device,
            config["training"],
            global_step,
            total_steps,
            bool(config["training"].get("use_amp", True)),
        )
        validation = validate(
            model,
            valid_loader,
            criterion,
            vocabulary,
            references,
            device,
            int(config["evaluation"]["generation_max_length"]),
        )
        duration = time.perf_counter() - epoch_start
        elapsed_seconds += duration
        record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "valid_loss": validation["loss"],
            "valid_perplexity": validation["perplexity"],
            "valid_bleu_4": validation["bleu_4"],
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "epoch_seconds": duration,
            "cumulative_seconds": elapsed_seconds,
        }
        history.append(record)
        improved = validation["bleu_4"] > best_metric
        if improved:
            best_metric = validation["bleu_4"]
            stale_epochs = 0
        else:
            stale_epochs += 1
        payload = {
            "model": copy.deepcopy(model.state_dict()),
            "model_config": config["model_config"],
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "best_metric": best_metric,
            "stale_epochs": stale_epochs,
            "elapsed_seconds": elapsed_seconds,
            "history": history,
            "config_fingerprint": fingerprint,
            "rng_state": rng_state(),
        }
        save_checkpoint(payload, run_dir / "last.pt")
        if improved:
            payload["best_metric"] = best_metric
            save_checkpoint(payload, run_dir / "best.pt")
        save_json(run_dir / "history.json", history)
        with (run_dir / "train.log").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(
            f"epoch={epoch + 1} train_loss={train_loss:.4f} "
            f"valid_loss={validation['loss']:.4f} valid_bleu_4={validation['bleu_4']:.2f} "
            f"seconds={duration:.1f} total_seconds={elapsed_seconds:.1f}"
        )
        if stale_epochs >= int(config["training"]["early_stopping_patience"]):
            print(f"Early stopping after {stale_epochs} epochs without improvement")
            break


if __name__ == "__main__":
    main()
