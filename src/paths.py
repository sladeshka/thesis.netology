from __future__ import annotations

import os
from pathlib import Path
from typing import Dict


def find_project_root(start: Path | None = None) -> Path:
    current = (start or Path.cwd()).resolve()

    for candidate in [current, *current.parents]:
        has_src = (candidate / "src").is_dir()
        has_packaging = (candidate / "setup.py").exists() or (candidate / "pyproject.toml").exists()
        if has_src and has_packaging:
            return candidate

    raise RuntimeError(
        f"Не найден корень проекта (ожидаются src/ и setup.py), старт от {current}"
    )


PROJECT_ROOT = find_project_root()
_ENV_ARTIFACTS = os.getenv("ANALOG_ARTIFACTS_DIR")


def build_paths(root: Path) -> Dict[str, Path]:
    artifacts = Path(_ENV_ARTIFACTS) if _ENV_ARTIFACTS else root / "artifacts"

    return {
        "root": root,
        "data_raw": root / "data" / "raw",
        "data_processed": root / "data" / "processed",
        "artifacts": artifacts,
        "features": artifacts / "features",
        "models": artifacts / "models",
        "metrics": artifacts / "metrics",
        "reports": artifacts / "reports",
        "visualizations": artifacts / "visualizations",
        "splits": artifacts / "splits",
    }

CATALOG_FILE = PROJECT_ROOT / "data" / "raw" / "catalog_products.json"
QUERY_SPLIT_FILE = build_paths(PROJECT_ROOT)["splits"] / "query_split_v1.json"
PIPELINE_MANIFEST_FILE = build_paths(PROJECT_ROOT)["models"] / "final_pipeline_manifest.json"
