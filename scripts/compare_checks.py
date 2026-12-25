"""
Two questions the hallucination report leaves open. Prints only, writes nothing.

1. Is Model A better than Model B on the same labelled sentences (paired difference)?
2. Were the sentences with one changed fact already flagged before the change?

Offline: needs the embedder and models/hallucination_detector.pkl, not the database or the LLM.

Usage:
    python scripts/compare_checks.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import settings
from evaluation.hallucination_dataset import DATASETS_DIR, load_jsonl
from evaluation.hallucination_metrics import paired_bootstrap_difference
from evaluation.hallucination_report import claim_rows, predict_all
from models.baseline.models import get_baseline_models
from models.hallucination.detector import HallucinationDetector
from pipeline.embeddings import get_embedder

NAMES = {"model_a": "Model A", "model_b": "Model B"}


def main() -> int:
    real = load_jsonl(DATASETS_DIR / "hallucination_real.jsonl")
    changed = load_jsonl(DATASETS_DIR / "hallucination_synthetic.jsonl")
    answers = {a["query_id"]: a for a in load_jsonl(DATASETS_DIR / "hallucination_answers.jsonl")}
    detector = HallucinationDetector(os.path.join(settings.MODELS_DIR, "hallucination_detector.pkl"))
    checks = detector, get_baseline_models()["hallucination"], get_embedder()

    claims = claim_rows(real)
    flags = predict_all(claims, answers, *checks)
    diff, lo, hi = paired_bootstrap_difference(
        [r["query_id"] for r in claims], [r["label"] == "unsupported" for r in claims],
        flags["model_a"], flags["model_b"], "f1")
    print(f"[INFO] F1, Model A minus Model B: {100 * diff:+.1f} points [{100 * lo:+.1f}, {100 * hi:+.1f}], n={len(claims)}")

    originals = {(r["query_id"], r["sentence_idx"]): r for r in real}
    before = predict_all([originals[r["query_id"], r["sentence_idx"]] for r in changed], answers, *checks)
    after = predict_all(changed, answers, *checks)
    for key, name in NAMES.items():
        already = sum(b and a for b, a in zip(before[key], after[key]))
        print(f"[INFO] {name}: flags {sum(after[key])} of {len(changed)} changed sentences, {already} of them flagged before the change too")
    return 0


if __name__ == "__main__":
    sys.exit(main())
