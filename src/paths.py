from __future__ import annotations

import os
from pathlib import Path
from typing import Dict


def find_project_root(start: Path | None = None) -> Path:
    """
    Находит корень проекта по src/ и packaging-файлу.
    """
    current = (start or Path.cwd()).resolve()

    for candidate in [current, *current.parents]:
        has_src = (candidate / "src").is_dir()
        has_packaging = (candidate / "setup.py").exists() or (candidate / "pyproject.toml").exists()

        if has_src and has_packaging:
            return candidate

    raise RuntimeError(
        f"Не найден корень проекта. Ожидаются src/ и setup.py, старт от {current}"
    )


PROJECT_ROOT = find_project_root()
_ENV_ARTIFACTS = os.getenv("ANALOG_ARTIFACTS_DIR")


def build_paths(root: Path | None = None) -> Dict[str, Path]:
    """
    Пути проекта.
    """
    root = Path(root or PROJECT_ROOT)
    artifacts = Path(_ENV_ARTIFACTS) if _ENV_ARTIFACTS else root / "artifacts"

    return {
        "root": root,
        "artifacts": artifacts,
        "data_raw": root / "data" / "raw",
        "data_processed": root / "data" / "processed",
        "features": artifacts / "features",
        "models": artifacts / "models",
        "metrics": artifacts / "metrics",
        "reports": artifacts / "reports",
        "visualizations": artifacts / "visualizations",
        "splits": artifacts / "splits",
        "logs": artifacts / "logs",
    }


PATHS = build_paths(PROJECT_ROOT)

CATALOG_FILE = PATHS["data_raw"] / "catalog_products.json"
QUERY_SPLIT_FILE = PATHS["splits"] / "query_split_v1.json"
PIPELINE_MANIFEST_FILE = PATHS["models"] / "final_pipeline_manifest.json"
