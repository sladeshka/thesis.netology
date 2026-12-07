from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

import numpy as np

from src.common import LOGGER

SPLIT_NAMES = ("calibration", "selection", "holdout")

DEFAULT_RATIOS: Dict[str, float] = {
    "calibration": 0.60,
    "selection": 0.20,
    "holdout": 0.20,
}

SPLIT_VERSION = "query_split_v1"


@dataclass
class QuerySplit:

    query_ids: Dict[str, List[str]]
    seed: int
    ratios: Dict[str, float]
    universe_size: int
    version: str
    fingerprint: str

    @property
    def calibration(self) -> List[str]:
        return self.query_ids["calibration"]

    @property
    def selection(self) -> List[str]:
        return self.query_ids["selection"]

    @property
    def holdout(self) -> List[str]:
        return self.query_ids["holdout"]

    def get(self, name: str) -> List[str]:
        if name not in self.query_ids:
            raise KeyError(f"Неизвестный сплит: {name}. Доступно: {SPLIT_NAMES}")
        return self.query_ids[name]

    def to_dict(self) -> Dict[str, object]:
        return {
            "version": self.version,
            "seed": self.seed,
            "ratios": self.ratios,
            "universe_size": self.universe_size,
            "fingerprint": self.fingerprint,
            "sizes": {name: len(ids) for name, ids in self.query_ids.items()},
            "query_ids": {name: sorted(ids) for name, ids in self.query_ids.items()},
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, object]) -> "QuerySplit":
        query_ids = {name: [str(x) for x in raw["query_ids"][name]] for name in SPLIT_NAMES}
        return cls(
            query_ids=query_ids,
            seed=int(raw["seed"]),
            ratios=dict(raw["ratios"]),
            universe_size=int(raw["universe_size"]),
            version=str(raw.get("version", SPLIT_VERSION)),
            fingerprint=str(raw["fingerprint"]),
        )


def _fingerprint(split: QuerySplit) -> str:
    payload = json.dumps(
        {
            "seed": split.seed,
            "ratios": split.ratios,
            "ids": {name: sorted(ids) for name, ids in split.query_ids.items()},
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _pair_bucket(n_true_analogs: int) -> str:
    if n_true_analogs <= 1:
        return "b_1"
    if n_true_analogs <= 4:
        return "b_2_4"
    if n_true_analogs <= 9:
        return "b_5_9"
    return "b_10_plus"


def build_query_split(
    universe_ids: Sequence[str],
    ground_truth: Optional[Dict[str, Set[str]]] = None,
    seed: int = 42,
    ratios: Optional[Dict[str, float]] = None,
    stratify: bool = True,
) -> QuerySplit:

    ratios = dict(ratios or DEFAULT_RATIOS)

    total_ratio = sum(ratios.values())
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Сумма долей должна быть 1.0, получено {total_ratio}")

    rng = np.random.default_rng(seed)
    unique_ids = sorted({str(x).strip() for x in universe_ids if str(x).strip()})

    if stratify and ground_truth:
        buckets: Dict[str, List[str]] = {}
        for qid in unique_ids:
            bucket = _pair_bucket(len(ground_truth.get(qid, set())))
            buckets.setdefault(bucket, []).append(qid)
    else:
        buckets = {"all": unique_ids}

    assignment: Dict[str, List[str]] = {name: [] for name in SPLIT_NAMES}

    for bucket_name in sorted(buckets.keys()):
        ids = np.array(buckets[bucket_name], dtype=object)
        rng.shuffle(ids)

        n_total = len(ids)
        cuts = []
        acc = 0.0
        for name in SPLIT_NAMES[:-1]:
            acc += ratios[name]
            cuts.append(int(round(acc * n_total)))
        cuts.append(n_total)

        prev = 0
        for name, end in zip(SPLIT_NAMES, cuts):
            chunk = [str(x) for x in ids[prev:end]]
            assignment[name].extend(chunk)
            prev = end

    split = QuerySplit(
        query_ids=assignment,
        seed=seed,
        ratios=ratios,
        universe_size=len(unique_ids),
        version=SPLIT_VERSION,
        fingerprint="",
    )
    split.fingerprint = _fingerprint(split)

    validate_split(split)
    return split


def validate_split(split: QuerySplit) -> None:
    seen: Dict[str, str] = {}

    for name in SPLIT_NAMES:
        ids = split.get(name)
        if not ids:
            raise ValueError(f"Сплит {name} пуст — проверь ratios и universe")

        for qid in ids:
            if qid in seen:
                raise ValueError(
                    f"Утечка: query_id {qid} попал и в {seen[qid]}, и в {name}"
                )
            seen[qid] = name

    if len(seen) != split.universe_size:
        raise ValueError(
            f"Сплиты покрывают {len(seen)} из {split.universe_size} запросов — есть потери"
        )


def restrict_ground_truth(
    ground_truth: Dict[str, Set[str]],
    query_ids: Sequence[str],
) -> Dict[str, Set[str]]:
    allowed = {str(q) for q in query_ids}
    return {
        str(qid): set(ids)
        for qid, ids in ground_truth.items()
        if str(qid) in allowed
    }


def split_pair_stats(
    ground_truth: Dict[str, Set[str]],
    split: QuerySplit,
) -> Dict[str, Dict[str, int]]:
    stats: Dict[str, Dict[str, int]] = {}

    for name in SPLIT_NAMES:
        subset = restrict_ground_truth(ground_truth, split.get(name))
        stats[name] = {
            "queries": int(len(subset)),
            "true_pairs": int(sum(len(v) for v in subset.values())),
        }

    total_pairs = sum(s["true_pairs"] for s in stats.values())
    for name, values in stats.items():
        values["pair_share"] = round(values["true_pairs"] / max(total_pairs, 1), 4)

    return stats


def save_query_split(split: QuerySplit, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(split.to_dict(), f, ensure_ascii=False, indent=2)

    LOGGER.info(
        "Query split saved: %s (fingerprint=%s, sizes=%s)",
        path,
        split.fingerprint,
        split.to_dict()["sizes"],
    )
    return path


def load_query_split(path: str | Path) -> QuerySplit:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Сплит не найден: {path}. Сначала выполни ячейку построения сплита "
            f"в ноутбуке 04_split_and_baseline."
        )

    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    split = QuerySplit.from_dict(raw)
    validate_split(split)
    return split
