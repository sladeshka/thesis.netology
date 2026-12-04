import json
import logging
import os
import platform
import random
import sys
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np


def setup_logging(level: str = "INFO", log_dir: Path = Path("artifacts/logs")) -> logging.Logger:
    logger = logging.getLogger("analog_pipeline")
    logger.setLevel(getattr(logging, level, logging.INFO))

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    log_dir.mkdir(parents=True, exist_ok=True)

    file_handler = logging.FileHandler(
        log_dir / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


LOGGER = setup_logging()


def set_global_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def save_json(obj: Any, path: Union[str, Path]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    def default(value: Any) -> Any:
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, datetime):
            return value.isoformat()
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, (set, frozenset)):
            return sorted(list(value))
        if isinstance(value, Decimal):
            return str(value)
        return str(value)

    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=default)

    LOGGER.info("JSON saved: %s", p)
    return p


def load_optional_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None

    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        LOGGER.warning("Не удалось загрузить %s: %s", path, exc)
        return None


def ensure_output_layout(output_dir: str) -> Dict[str, Path]:
    base = Path(output_dir)

    paths = {
        "root": base,
        "models": base / "models",
        "metrics": base / "metrics",
        "reports": base / "reports",
        "data": base / "data",
        "features": base / "features",
        "visualizations": base / "visualizations",
        "logs": base / "logs",
    }

    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)

    return paths


def project_root_from_cwd() -> Path:
    root = Path.cwd()
    while not (root / "src").exists():
        root = root.parent
    return root
