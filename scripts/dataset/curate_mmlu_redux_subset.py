from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def _load_rows(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL row {line_no} in {path}: {exc.msg}") from exc
            if not isinstance(obj, dict):
                raise ValueError("Expected every dataset row to be a JSON object.")
            rows.append(obj)
    return rows


def curate_rows(rows: list[dict[str, object]], *, target_size: int, seed: int) -> list[dict[str, object]]:
    by_subject: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        subject = str(row.get("subject", "")).strip()
        if not subject:
            raise ValueError("Every row must carry a non-empty subject for stratified curation.")
        by_subject[subject].append(row)

    subjects = sorted(by_subject)
    rng = random.Random(seed)
    for subject in subjects:
        rng.shuffle(by_subject[subject])

    if target_size <= len(subjects):
        shuffled_subjects = list(subjects)
        rng.shuffle(shuffled_subjects)
        selected_subjects = sorted(shuffled_subjects[:target_size])
        curated = [by_subject[subject][0] for subject in selected_subjects]
        curated.sort(key=lambda row: (str(row.get("subject", "")), str(row.get("id", row.get("question", "")))))
        if len(curated) != target_size:
            raise RuntimeError(f"Expected {target_size} rows after curation, found {len(curated)}.")
        return curated

    base_quota = target_size // len(subjects)
    remainder = target_size - base_quota * len(subjects)

    quotas = {subject: min(len(by_subject[subject]), base_quota) for subject in subjects}
    remaining_capacity = sorted(
        subjects,
        key=lambda subject: (-(len(by_subject[subject]) - quotas[subject]), subject),
    )
    for subject in remaining_capacity:
        if remainder <= 0:
            break
        if quotas[subject] >= len(by_subject[subject]):
            continue
        quotas[subject] += 1
        remainder -= 1

    if remainder != 0:
        raise RuntimeError("Failed to allocate the requested subset size across subjects.")

    curated: list[dict[str, object]] = []
    for subject in subjects:
        curated.extend(by_subject[subject][: quotas[subject]])

    curated.sort(key=lambda row: (str(row.get("subject", "")), str(row.get("id", row.get("question", "")))))
    if len(curated) != target_size:
        raise RuntimeError(f"Expected {target_size} rows after curation, found {len(curated)}.")
    return curated


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a stratified MMLU Redux subset with deterministic subject-balanced sampling.")
    parser.add_argument("--input", default="data/mmlu_redux_ok.jsonl")
    parser.add_argument("--output", default="data/mmlu_redux_ok_500.jsonl")
    parser.add_argument("--target-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    rows = _load_rows(input_path)
    curated = curate_rows(rows, target_size=int(args.target_size), seed=int(args.seed))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as handle:
        for row in curated:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


if __name__ == "__main__":
    main()
