from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.eval.summary import (
    build_prediction_summary,
    finalize_per_subject,
    finalize_summary_state,
)
from src.utils.io import write_json


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=str, required=True)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--detailed_summary", action="store_true")
    return parser.parse_args()


def _load_prediction_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def main() -> None:
    args = _parse_args()
    preds_path = Path(args.predictions)
    if not preds_path.exists():
        raise FileNotFoundError(f"predictions file not found: {preds_path}")

    rows = _load_prediction_rows(preds_path)
    global_state, per_subject_state = build_prediction_summary(rows)
    summary = {
        "schema_version": 2,
        "summary_format": "detailed" if args.detailed_summary else "compact",
        "run_info": {
            "predictions": str(preds_path),
            "rows": len(rows),
        },
        "global": finalize_summary_state(global_state, detailed=bool(args.detailed_summary)),
        "per_subject": finalize_per_subject(per_subject_state, detailed=bool(args.detailed_summary)),
    }

    out_path = Path(args.out) if args.out else preds_path.parent / "recomputed_summary.json"
    write_json(out_path, summary)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
