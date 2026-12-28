#!/usr/bin/env python3
"""Build static GitHub Pages bundle for Twitter Aggression Project (v2.0).

Uses only the Python standard library so GitHub Actions can build docs/
quickly without needing to install the full Flask/scikit-learn runtime.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    docs_dir = root / "docs"
    data_dir = docs_dir / "data"
    figures_dir = docs_dir / "assets" / "figures"

    data_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    exp_path = root / "reports" / "experiment_results.json"
    exp = json.loads(exp_path.read_text(encoding="utf-8"))
    exp["built_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    (data_dir / "experiment_results.json").write_text(
        json.dumps(exp, indent=2) + "\n", encoding="utf-8"
    )

    src_figures = root / "reports" / "figures"
    copied = 0
    if src_figures.exists():
        for png in sorted(src_figures.glob("*.png")):
            shutil.copy2(png, figures_dir / png.name)
            copied += 1

    print(f"Built docs/ ({copied} figures copied)")


if __name__ == "__main__":
    main()
