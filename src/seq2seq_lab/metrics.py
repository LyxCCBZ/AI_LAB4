from __future__ import annotations

from typing import Iterable

import numpy as np
from rouge_score import rouge_scorer
import sacrebleu


def corpus_bleu(candidates: list[str], references: list[str], order: int) -> float:
    metric = sacrebleu.metrics.BLEU(
        max_ngram_order=order,
        smooth_method="exp",
    )
    result = metric.corpus_score(candidates, [references])
    return float(result.score)


def rouge_l(candidates: list[str], references: list[str]) -> tuple[float, list[float]]:
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    scores = [
        float(scorer.score(reference, candidate)["rougeL"].fmeasure)
        for candidate, reference in zip(candidates, references)
    ]
    return float(np.mean(scores)), scores


def bert_score_f1(
    candidates: list[str],
    references: list[str],
    model_type: str,
    batch_size: int,
) -> tuple[float, list[float]]:
    from bert_score import score

    _, _, f1 = score(
        candidates,
        references,
        model_type=model_type,
        batch_size=batch_size,
        verbose=False,
    )
    values = f1.detach().cpu().tolist()
    return float(np.mean(values)), values


def evaluate_corpus(
    candidates: list[str],
    references: list[str],
    bertscore_model: str,
    bertscore_batch_size: int,
    include_bertscore: bool = True,
) -> tuple[dict[str, float], dict[str, list[float]]]:
    metrics = {
        "bleu_1": corpus_bleu(candidates, references, 1),
        "bleu_2": corpus_bleu(candidates, references, 2),
        "bleu_4": corpus_bleu(candidates, references, 4),
    }
    metrics["rouge_l"], rouge_values = rouge_l(candidates, references)
    per_example: dict[str, list[float]] = {"rouge_l": rouge_values}
    if include_bertscore:
        metrics["bertscore_f1"], bert_values = bert_score_f1(
            candidates, references, bertscore_model, bertscore_batch_size
        )
        per_example["bertscore_f1"] = bert_values
    else:
        metrics["bertscore_f1"] = float("nan")
        per_example["bertscore_f1"] = [float("nan")] * len(candidates)
    return metrics, per_example
