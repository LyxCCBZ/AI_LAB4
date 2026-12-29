from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import torch
from torch.utils.data import DataLoader, Dataset

from .config import load_config

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"
SPECIAL_TOKENS = [PAD, BOS, EOS, UNK]
TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower().strip())


def detokenize(tokens: Iterable[str]) -> str:
    text = " ".join(tokens)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"([¿¡])\s+", r"\1", text)
    return text.strip()


class Vocabulary:
    def __init__(self, stoi: dict[str, int]):
        self.stoi = dict(stoi)
        self.itos = [token for token, _ in sorted(self.stoi.items(), key=lambda item: item[1])]

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: list[str], max_length: int) -> list[int]:
        ids = [self.stoi.get(token, self.stoi[UNK]) for token in tokens[: max_length - 2]]
        return [self.stoi[BOS], *ids, self.stoi[EOS]]

    def decode(self, ids: Iterable[int], stop_at_eos: bool = True) -> list[str]:
        output: list[str] = []
        special = {self.stoi[PAD], self.stoi[BOS], self.stoi[EOS], self.stoi[UNK]}
        for index in ids:
            index = int(index)
            if index == self.stoi[EOS] and stop_at_eos:
                break
            if index not in special and 0 <= index < len(self.itos):
                output.append(self.itos[index])
        return output

    def to_dict(self) -> dict[str, int]:
        return self.stoi

    @classmethod
    def from_dict(cls, value: dict[str, int]) -> "Vocabulary":
        return cls(value)


class TokenDataset(Dataset):
    def __init__(self, source: list[list[int]], target: list[list[int]]):
        if len(source) != len(target):
            raise ValueError("Source and target lengths differ")
        self.source = source
        self.target = target

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.tensor(self.source[index], dtype=torch.long), torch.tensor(
            self.target[index], dtype=torch.long
        )


def _pad_batch(batch: list[tuple[torch.Tensor, torch.Tensor]], pad_id: int = 0):
    sources, targets = zip(*batch)
    source = torch.nn.utils.rnn.pad_sequence(sources, batch_first=True, padding_value=pad_id)
    target = torch.nn.utils.rnn.pad_sequence(targets, batch_first=True, padding_value=pad_id)
    return source, target


def make_loader(
    dataset: TokenDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    seed: int = 42,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=_pad_batch,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,
        generator=generator,
    )


def _raw_rows(split: Any, source_column: str, target_column: str) -> list[dict[str, str]]:
    return [
        {"source": str(row[source_column]), "target": str(row[target_column])}
        for row in split
    ]


def processed_paths(project_root: str | Path, data_config: dict[str, Any]) -> dict[str, Path]:
    key = (
        f"v{data_config['max_vocab_size']}_f{data_config['min_freq']}"
        f"_s{data_config['max_source_length']}_t{data_config['max_target_length']}"
    )
    directory = Path(project_root) / "data" / "processed" / key
    return {
        "directory": directory,
        "vocab": directory / "vocab.json",
        "train": directory / "train.jsonl",
        "validation": directory / "validation.jsonl",
        "test": directory / "test.jsonl",
        "manifest": directory / "manifest.json",
    }


def prepare_data(config: dict[str, Any], project_root: str | Path) -> dict[str, Any]:
    from datasets import load_dataset

    data_config = config["data"]
    paths = processed_paths(project_root, data_config)
    if paths["manifest"].exists():
        with paths["manifest"].open("r", encoding="utf-8") as handle:
            return json.load(handle)

    cache_dir = Path(project_root) / "cache" / "huggingface"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(
        data_config["dataset"],
        cache_dir=str(cache_dir),
        trust_remote_code=False,
    )
    train_rows = _raw_rows(
        dataset[data_config["train_split"]],
        data_config["source_column"],
        data_config["target_column"],
    )
    valid_rows = _raw_rows(
        dataset[data_config["valid_split"]],
        data_config["source_column"],
        data_config["target_column"],
    )
    test_rows = _raw_rows(
        dataset[data_config["test_split"]],
        data_config["source_column"],
        data_config["target_column"],
    )

    counts: Counter[str] = Counter()
    for row in train_rows:
        counts.update(tokenize(row["source"]))
        counts.update(tokenize(row["target"]))

    stoi = {token: index for index, token in enumerate(SPECIAL_TOKENS)}
    for token, frequency in counts.most_common():
        if frequency < int(data_config["min_freq"]):
            break
        if token not in stoi:
            stoi[token] = len(stoi)
        if len(stoi) >= int(data_config["max_vocab_size"]):
            break
    vocabulary = Vocabulary(stoi)

    paths["directory"].mkdir(parents=True, exist_ok=True)
    with paths["vocab"].open("w", encoding="utf-8") as handle:
        json.dump(vocabulary.to_dict(), handle, ensure_ascii=False, indent=2)

    split_names = [("train", train_rows), ("validation", valid_rows), ("test", test_rows)]
    for split_name, rows in split_names:
        with paths[split_name].open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "dataset": data_config["dataset"],
        "splits": {"train": len(train_rows), "validation": len(valid_rows), "test": len(test_rows)},
        "vocabulary_size": len(vocabulary),
        "vocabulary_source": "training split only",
        "files": {
            name: str(paths[name].relative_to(paths["directory"]))
            for name in ("vocab", "train", "validation", "test")
        },
    }
    with paths["manifest"].open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    return manifest


def load_processed(
    config: dict[str, Any], project_root: str | Path
) -> tuple[Vocabulary, dict[str, TokenDataset], dict[str, list[dict[str, str]]]]:
    data_config = config["data"]
    paths = processed_paths(project_root, data_config)
    if not paths["manifest"].exists():
        prepare_data(config, project_root)
    with paths["vocab"].open("r", encoding="utf-8") as handle:
        vocabulary = Vocabulary.from_dict(json.load(handle))

    datasets: dict[str, TokenDataset] = {}
    texts: dict[str, list[dict[str, str]]] = {}
    for split_name, source_key in (
        ("train", "train"),
        ("validation", "validation"),
        ("test", "test"),
    ):
        rows: list[dict[str, str]] = []
        source_ids: list[list[int]] = []
        target_ids: list[list[int]] = []
        with paths[source_key].open("r", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                rows.append(row)
                source_ids.append(
                    vocabulary.encode(tokenize(row["source"]), int(data_config["max_source_length"]))
                )
                target_ids.append(
                    vocabulary.encode(tokenize(row["target"]), int(data_config["max_target_length"]))
                )
        texts[split_name] = rows
        datasets[split_name] = TokenDataset(source_ids, target_ids)
    return vocabulary, datasets, texts


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the Multi30k data without changing official splits.")
    parser.add_argument("command", choices=["prepare"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--project-root", default="artifacts")
    args = parser.parse_args()
    config = load_config(args.config)
    manifest = prepare_data(config, args.project_root)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
