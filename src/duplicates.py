from __future__ import annotations

import re
from typing import Dict, List

import pandas as pd


def build_card_signature(row: pd.Series) -> str:
    name = str(row.get("normalized_name", "")).strip()
    name = re.sub(r"\([^)]*\)", "", name).strip()

    def _rounded(field: str, ndigits: int) -> str:
        value = row.get(field)
        if value is None or pd.isna(value):
            return "na"
        return f"{round(float(value), ndigits):g}"

    parts = [
        name,
        _rounded("cooling_power_kw", 1),
        _rounded("area_m2", 0),
        _rounded("noise_indoor_db", 0),
    ]

    return "|".join(parts)


def build_group_map(feature_df: pd.DataFrame) -> Dict[str, str]:
    signatures = feature_df.apply(build_card_signature, axis=1)

    unique_signatures = sorted(signatures.unique())
    signature_to_group = {
        signature: f"group_{idx:05d}"
        for idx, signature in enumerate(unique_signatures)
    }

    return {
        str(pid): signature_to_group[sig]
        for pid, sig in zip(feature_df["id"].astype(str), signatures)
    }


def deduplicate_ranking(
    predicted_ids: List[str],
    group_map: Dict[str, str],
    k: int,
) -> List[str]:

    seen_groups = set()
    result: List[str] = []

    for pid in predicted_ids:
        group = group_map.get(str(pid), str(pid))
        if group in seen_groups:
            continue
        seen_groups.add(group)
        result.append(str(pid))

        if len(result) >= k:
            break

    return result


def group_aware_hit_rate_at_k(
    true_ids: set,
    predicted_ids: List[str],
    group_map: Dict[str, str],
    k: int,
) -> float:

    true_groups = {group_map.get(str(pid), str(pid)) for pid in true_ids}
    top_k = predicted_ids[:k]
    predicted_groups = {group_map.get(str(pid), str(pid)) for pid in top_k}

    return float(bool(true_groups & predicted_groups))
