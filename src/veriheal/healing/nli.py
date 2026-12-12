"""Local entailment, neutral and contradiction triage. No remote inference."""

import re
from functools import cached_property

MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
REV = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"


class Deberta:
    def __init__(self, cache_dir=None):
        self.cache_dir = cache_dir

    @cached_property
    def assets(self):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        args = {"revision": REV, "local_files_only": True, "cache_dir": self.cache_dir}
        tokenizer = AutoTokenizer.from_pretrained(MODEL, **args)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL, **args)
        model.train(False)
        labels = [model.config.id2label[i].lower() for i in range(3)]
        if set(labels) != {"entailment", "neutral", "contradiction"}:
            raise ValueError("Unexpected three-class NLI labels")
        return tokenizer, model, labels

    def predict(self, pairs):
        import torch

        if not pairs:
            return []
        tokenizer, model, labels = self.assets
        output = []
        with torch.inference_mode():
            for offset in range(0, len(pairs), 4):
                batch = pairs[offset : offset + 4]
                # Preserve the complete hypothesis and cover long premises with windows.
                inputs = tokenizer(
                    [a for a, _ in batch],
                    [b for _, b in batch],
                    truncation="only_first",
                    max_length=512,
                    padding=True,
                    return_overflowing_tokens=True,
                    stride=48,
                    return_tensors="pt",
                )
                mapping = inputs.pop("overflow_to_sample_mapping").tolist()
                scores = model(**inputs).logits.softmax(-1).tolist()
                for i in range(len(batch)):
                    windows = [
                        dict(zip(labels, row, strict=True))
                        for j, row in zip(mapping, scores, strict=True)
                        if j == i
                    ]
                    output.append(max(windows, key=lambda r: r["contradiction"]))
        return output


def pattern(sentence):
    s = sentence.lower().replace("−", "-")
    neg = bool(re.search(r"\b(?:not|never|no|prohibited|forbidden|cannot|mustn't|mayn't)\b", s))
    s = re.sub(
        r"\b(?:cannot|may|shall|must|can|not|never|no|prohibited|forbidden|is|are|permitted|allowed|the|a|an)\b",
        " ",
        s,
    )
    numbers = re.findall(r"(?<!\w)\d[\d,]*(?:\.\d+)?", s)
    words = re.findall(r"[a-z]+|[%$£₹€]", s)
    return words, tuple(n.replace(",", "").rstrip(",") for n in numbers), neg


def delta(premise, claim):
    """Independent conservative override only for aligned wording."""
    terms, values, neg = pattern(claim)
    for clause in re.split(r"[;\n]|(?<=[.!?])\s+", premise):
        words, numbers, negative = pattern(clause)
        if len(terms) >= 2 and terms == words:
            if negative != neg and values == numbers:
                return "polarity"
            if neg == negative and len(values) == len(numbers) == 1 and values != numbers:
                return "numeric"
    return None


def contradiction(premise, claim, scores, tau):
    if not 0 <= tau <= 1:
        raise ValueError("Invalid contradiction threshold")
    if reason := delta(premise, claim):
        return reason
    if scores["contradiction"] >= tau and scores["contradiction"] > max(
        scores["neutral"], scores["entailment"]
    ):
        return "nli"
    return None
