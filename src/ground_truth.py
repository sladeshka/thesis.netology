from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Set

import pandas as pd

from src.common import LOGGER, save_json
from src.config import CONFIG, AnalogConfig
from src.scoring import (
    BusinessContext,
    build_analog_ground_truth,
    build_business_context,
    choose_analogs_validation_mode,
    compute_analogs_source_quality,
)

CONTRACT_FILENAME = "ground_truth_contract.json"
EVALUABLE_GT_FILENAME = "evaluable_ground_truth.json"

VALID_GT_VARIANTS = {"evaluable", "full"}


@dataclass
class CanonicalDataset:

    full_ground_truth: Dict[str, Set[str]]
    evaluable_ground_truth: Dict[str, Set[str]]
    variant: str

    source_quality: Dict[str, Any] = field(default_factory=dict)
    mode_info: Dict[str, Any] = field(default_factory=dict)
    contract: Dict[str, Any] = field(default_factory=dict)

    @property
    def ground_truth(self) -> Dict[str, Set[str]]:
        if self.variant == "full":
            return self.full_ground_truth
        return self.evaluable_ground_truth


def _load_evaluable_cache(path: Path) -> Optional[Dict[str, Set[str]]]:
    if not path.exists():
        return None

    import json

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        LOGGER.warning("Не удалось прочитать кэш evaluable GT %s: %s", path, exc)
        return None

    return {str(qid): {str(x) for x in analogs} for qid, analogs in raw.items()}


def build_canonical_dataset(
    feature_df: pd.DataFrame,
    config: Optional[AnalogConfig] = None,
    ctx: Optional[BusinessContext] = None,
    threshold: float = 0.60,
    variant: str = "evaluable",
    artifacts_root: Optional[Path] = None,
    use_cache: bool = True,
) -> CanonicalDataset:
    if variant not in VALID_GT_VARIANTS:
        raise ValueError(
            f"Неизвестный variant={variant!r}. Доступно: {sorted(VALID_GT_VARIANTS)}"
        )

    config = config or CONFIG
    ctx = ctx or build_business_context(config)

    from src.paths import build_paths

    root = Path(artifacts_root) if artifacts_root else Path(config.OUTPUT_DIR)
    metrics_dir = root / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    full_ground_truth = build_analog_ground_truth(feature_df)

    evaluable_path = metrics_dir / EVALUABLE_GT_FILENAME

    if use_cache:
        evaluable_ground_truth = _load_evaluable_cache(evaluable_path)
    else:
        evaluable_ground_truth = None

    if evaluable_ground_truth is None:
        source_quality_result = compute_analogs_source_quality(
            df=feature_df,
            ground_truth=full_ground_truth,
            ctx=ctx,
            threshold=threshold,
        )

        source_quality = source_quality_result["source_quality_metrics"]
        evaluable_ground_truth = source_quality_result["evaluable_ground_truth"]

        save_json(
            {
                qid: sorted(ids)
                for qid, ids in evaluable_ground_truth.items()
            },
            evaluable_path,
        )

        save_json(
            {
                "source_quality_metrics": source_quality,
                "all_pairs_validation": source_quality_result["all_pairs_validation"],
                "evaluable_pairs_validation": source_quality_result[
                    "evaluable_pairs_validation"
                ],
                "evaluable_stats": source_quality_result["evaluable_stats"],
            },
            metrics_dir / "analogs_source_quality.json",
        )
    else:
        source_quality_result = compute_analogs_source_quality(
            df=feature_df,
            ground_truth=full_ground_truth,
            ctx=ctx,
            threshold=threshold,
        )
        source_quality = source_quality_result["source_quality_metrics"]

    mode_info = choose_analogs_validation_mode(source_quality)

    contract = {
        "gt_variant": variant,
        "gt_reason": (
            "Полный Analogs содержит ~43% пар без перекрывающихся технических "
            "признаков, по ним невозможно ни калибровать допуск, ни оценивать "
            "ранжирование. Целевым объявлен технически проверяемый subset."
            if variant == "evaluable"
            else "Используется полный Analogs без отсечения непроверяемых пар."
        ),
        "threshold": float(threshold),
        "business_weights_source": "config",
        "full_queries": int(len(full_ground_truth)),
        "full_pairs": int(sum(len(v) for v in full_ground_truth.values())),
        "evaluable_queries": int(len(evaluable_ground_truth)),
        "evaluable_pairs": int(
            sum(len(v) for v in evaluable_ground_truth.values())
        ),
        "selected_mode": mode_info["selected_mode"],
        "selected_mode_reason": mode_info["reason"],
        "source_quality": source_quality,
    }

    save_json(contract, metrics_dir / CONTRACT_FILENAME)

    LOGGER.info(
        "Canonical ground truth: variant=%s, queries=%s, pairs=%s, mode=%s",
        variant,
        len(contract["full_queries" if False else "evaluable_queries"])
        if False
        else len(evaluable_ground_truth),
        sum(len(v) for v in evaluable_ground_truth.values()),
        mode_info["selected_mode"],
    )

    return CanonicalDataset(
        full_ground_truth=full_ground_truth,
        evaluable_ground_truth=evaluable_ground_truth,
        variant=variant,
        source_quality=source_quality,
        mode_info=mode_info,
        contract=contract,
    )


def get_ground_truth_contract(artifacts_root: Path) -> Dict[str, Any]:
    import json

    path = Path(artifacts_root) / "metrics" / CONTRACT_FILENAME

    if not path.exists():
        raise FileNotFoundError(
            f"Контракт целевого набора не найден: {path}. "
            "Сначала выполни ноутбук 04_split_and_baseline — "
            "он фиксирует канонический ground truth."
        )

    return json.loads(path.read_text(encoding="utf-8"))
