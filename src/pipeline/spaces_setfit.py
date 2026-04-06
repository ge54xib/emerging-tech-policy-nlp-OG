"""Few-shot TH space classification using SetFit (Tunstall et al. 2022).

Three-stage workflow
--------------------
Stage 1 — Sample sentences for annotation:
    python src/pipeline/spaces_setfit.py --sample

    Writes data/processed/step3/spaces_annotation.json with ~100 sentences
    (25 per space, stratified by current NLI predictions).
    Fill in the ``"space"`` field for each entry.
    Valid labels: knowledge_space, innovation_space, consensus_space, public_space

Stage 2 — Train SetFit:
    python src/pipeline/spaces_setfit.py --train

    Reads the annotated JSON, trains a SetFit sentence-transformer classifier,
    saves the model to data/processed/step3/setfit_spaces_model/.

Stage 3 — Predict (re-classify all pairs):
    python src/pipeline/spaces_setfit.py --predict

    Loads the trained model, re-classifies all unique sentences in
    cooccurrence.jsonl, writes data/processed/step3/cooccurrence_setfit.jsonl
    with a new ``th_space_setfit`` field added to every row.

Reference
---------
Tunstall, L. et al. (2022). Efficient Few-Shot Learning Without Prompts.
arXiv:2209.11055.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

SPACE_LABELS = ["knowledge_space", "innovation_space", "consensus_space", "public_space"]
N_PER_SPACE = 25
RANDOM_SEED = 42
SETFIT_MODEL_ID = "sentence-transformers/all-mpnet-base-v2"


def _config():
    from src import config
    return config


def _annotation_path() -> Path:
    return _config().STEP3_DIR / "spaces_annotation.json"


def _model_path() -> Path:
    return _config().STEP3_DIR / "setfit_spaces_model"


def _output_path() -> Path:
    return _config().STEP3_DIR / "cooccurrence_setfit.jsonl"


def _load_sent_texts() -> dict[tuple[str, int, int], str]:
    """Load sent_text keyed by (doc_id, paragraph_id, sentence_id) from cooccurrence.jsonl."""
    cfg = _config()
    cache: dict[tuple[str, int, int], str] = {}
    with cfg.FILE_COOCCURRENCE.open(encoding="utf-8") as fh:
        for line in fh:
            token = line.strip()
            if not token:
                continue
            row = json.loads(token)
            key = (str(row["doc_id"]), int(row["paragraph_id"]), int(row["sentence_id"]))
            if key not in cache:
                cache[key] = row.get("sent_text", "")
    return cache


# ---------------------------------------------------------------------------
# Stage 1: sample
# ---------------------------------------------------------------------------

def sample_cmd() -> None:
    cfg = _config()

    if not cfg.FILE_COOCCURRENCE.exists():
        raise FileNotFoundError(f"Missing co-occurrence file: {cfg.FILE_COOCCURRENCE}")

    print("[SetFit] Scanning co-occurrence file …")
    by_space: dict[str, list[dict]] = defaultdict(list)
    seen: set[tuple[str, int, int]] = set()

    with cfg.FILE_COOCCURRENCE.open(encoding="utf-8") as fh:
        for line in fh:
            token = line.strip()
            if not token:
                continue
            row = json.loads(token)
            doc_id = str(row["doc_id"])
            para_id = int(row["paragraph_id"])
            sent_id = int(row["sentence_id"])
            key = (doc_id, para_id, sent_id)
            if key in seen:
                continue
            seen.add(key)

            space = row.get("th_space", "")
            if space not in SPACE_LABELS:
                continue

            sent_text = row.get("sent_text", "")
            if len(sent_text) < 30:
                continue

            by_space[space].append({
                "doc_id": doc_id,
                "paragraph_id": para_id,
                "sentence_id": sent_id,
                "sentence": sent_text,
                "entity_1": row.get("entity_1", ""),
                "h1": row.get("h1", ""),
                "entity_2": row.get("entity_2", ""),
                "h2": row.get("h2", ""),
                "nli_predicted_space": space,
                "space": "",
            })

    print("[SetFit] Sampling …")
    random.seed(RANDOM_SEED)
    samples: list[dict] = []
    for space in SPACE_LABELS:
        candidates = by_space[space]
        random.shuffle(candidates)
        taken = candidates[:N_PER_SPACE]
        samples.extend(taken)
        print(f"  {space}: {len(candidates)} candidates → sampled {len(taken)}")

    random.shuffle(samples)

    annotation_path = _annotation_path()
    annotation_path.write_text(
        json.dumps(samples, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\n[SetFit] Wrote {len(samples)} entries to {annotation_path}")
    print('[SetFit] Open the file and fill in the "space" field for each entry.')
    print(f"[SetFit] Valid labels: {', '.join(SPACE_LABELS)}")


# ---------------------------------------------------------------------------
# Stage 2: train
# ---------------------------------------------------------------------------

def train_cmd() -> None:
    try:
        from setfit import SetFitModel, Trainer, TrainingArguments
        from datasets import Dataset
    except ImportError as exc:
        raise ImportError(
            "setfit and datasets are required. Install with: pip install setfit"
        ) from exc

    annotation_path = _annotation_path()
    if not annotation_path.exists():
        raise FileNotFoundError(
            f"Annotation file not found: {annotation_path}\nRun --sample first."
        )

    raw = json.loads(annotation_path.read_text(encoding="utf-8"))

    texts: list[str] = []
    labels: list[int] = []
    for entry in raw:
        space = str(entry.get("space", "")).strip()
        if space not in SPACE_LABELS:
            continue
        sentence = str(entry.get("sentence", "")).strip()
        if not sentence:
            continue
        texts.append(sentence)
        labels.append(SPACE_LABELS.index(space))

    if len(texts) < len(SPACE_LABELS):
        raise RuntimeError(
            f"Only {len(texts)} annotated examples found (need at least {len(SPACE_LABELS)}, "
            "one per class). Annotate more entries in the JSON file."
        )

    from collections import Counter
    counts = Counter(labels)
    print(f"[SetFit] Training on {len(texts)} annotated examples:")
    for i, space in enumerate(SPACE_LABELS):
        print(f"  {space}: {counts[i]}")

    dataset = Dataset.from_dict({"text": texts, "label": labels})

    print(f"[SetFit] Loading base model '{SETFIT_MODEL_ID}' …")
    model = SetFitModel.from_pretrained(SETFIT_MODEL_ID, labels=SPACE_LABELS)

    args = TrainingArguments(
        batch_size=16,
        num_epochs=1,
        seed=RANDOM_SEED,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
    )
    print("[SetFit] Training …")
    trainer.train()

    model_path = _model_path()
    model.save_pretrained(str(model_path))
    print(f"[SetFit] Model saved to {model_path}")


# ---------------------------------------------------------------------------
# Stage 3: predict
# ---------------------------------------------------------------------------

def predict_cmd() -> None:
    try:
        from setfit import SetFitModel
    except ImportError as exc:
        raise ImportError(
            "setfit is required. Install with: pip install setfit"
        ) from exc

    cfg = _config()
    model_path = _model_path()
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}\nRun --train first."
        )

    print(f"[SetFit] Loading model from {model_path} …")
    model = SetFitModel.from_pretrained(str(model_path))

    print("[SetFit] Loading sentence texts from co-occurrence file …")
    rows: list[dict] = []
    sentence_cache: dict[tuple[str, int, int], str] = {}

    with cfg.FILE_COOCCURRENCE.open(encoding="utf-8") as fh:
        for line in fh:
            token = line.strip()
            if not token:
                continue
            row = json.loads(token)
            rows.append(row)
            doc_id = str(row["doc_id"])
            para_id = int(row["paragraph_id"])
            sent_id = int(row["sentence_id"])
            key = (doc_id, para_id, sent_id)
            if key not in sentence_cache:
                sentence_cache[key] = row.get("sent_text", "")

    unique_keys = list(sentence_cache.keys())
    unique_texts = [sentence_cache[k] for k in unique_keys]

    print(f"[SetFit] Predicting {len(unique_texts)} unique sentences …")
    raw_predictions = model.predict(unique_texts)

    space_by_key: dict[tuple[str, int, int], str] = {}
    for key, pred in zip(unique_keys, raw_predictions):
        # pred may be a string label or int index depending on setfit version
        if isinstance(pred, str):
            space_by_key[key] = pred
        else:
            idx = int(pred)
            space_by_key[key] = SPACE_LABELS[idx] if 0 <= idx < len(SPACE_LABELS) else ""

    from collections import Counter
    space_counter: Counter = Counter()
    output_path = _output_path()

    with output_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            doc_id = str(row["doc_id"])
            para_id = int(row["paragraph_id"])
            sent_id = int(row["sentence_id"])
            key = (doc_id, para_id, sent_id)
            setfit_space = space_by_key.get(key, "")
            row["th_space_setfit"] = setfit_space
            space_counter[setfit_space] += 1
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    total = len(rows)
    print(f"[SetFit] Wrote {output_path} ({total} rows)")
    print("[SetFit] Space distribution (SetFit):")
    for space in SPACE_LABELS:
        count = space_counter[space]
        print(f"  {space}: {count} ({count / total * 100:.1f}%)")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Few-shot TH space classification with SetFit (Tunstall et al. 2022)"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--sample", action="store_true",
        help="Sample sentences for manual annotation → spaces_annotation.json",
    )
    group.add_argument(
        "--train", action="store_true",
        help="Train SetFit on annotated examples → setfit_spaces_model/",
    )
    group.add_argument(
        "--predict", action="store_true",
        help="Re-classify all pairs → cooccurrence_setfit.jsonl",
    )
    args = parser.parse_args()

    if args.sample:
        sample_cmd()
    elif args.train:
        train_cmd()
    elif args.predict:
        predict_cmd()


if __name__ == "__main__":
    main()
