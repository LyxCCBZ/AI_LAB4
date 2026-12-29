from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from .checkpoint import _validate_checkpoint, save_checkpoint
from .config import config_fingerprint, load_config, save_json
from .data import detokenize, load_processed, make_loader
from .metrics import evaluate_corpus
from .models import build_model
from .train import generate_texts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--project-root", default="artifacts")
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--skip-bertscore", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    config = load_config(args.config)
    run_dir = Path(args.project_root) / "runs" / str(config["name"])
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = run_dir / checkpoint_path
    checkpoint = _validate_checkpoint(checkpoint_path, config_fingerprint(config))
    vocabulary, datasets, texts = load_processed(config, args.project_root)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    model = build_model(config, len(vocabulary)).to(device)
    model.load_state_dict(checkpoint["model"])
    loader = make_loader(
        datasets["test"],
        int(config["data"]["eval_batch_size"]),
        False,
        0,
        int(config["seed"]),
    )
    generated = generate_texts(
        model,
        loader,
        vocabulary,
        device,
        int(config["evaluation"]["generation_max_length"]),
    )
    references = [detokenize(row["target"].split()) for row in texts["test"]]
    include_bertscore = not args.skip_bertscore
    metrics, per_example = evaluate_corpus(
        generated,
        references,
        str(config["evaluation"]["bertscore_model"]),
        int(config["evaluation"]["bertscore_batch_size"]),
        include_bertscore=include_bertscore,
    )
    output_dir = run_dir / "test"
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "metrics.json", metrics)
    table = pd.DataFrame(
        {
            "source": [row["source"] for row in texts["test"]],
            "reference": references,
            "prediction": generated,
            "rouge_l": per_example["rouge_l"],
            "bertscore_f1": per_example["bertscore_f1"],
        }
    )
    table.to_csv(output_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    save_json(
        output_dir / "evaluation_config.json",
        {
            "checkpoint": str(checkpoint_path),
            "bertscore_model": config["evaluation"]["bertscore_model"],
            "bertscore_included": include_bertscore,
            "device": str(device),
        },
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
