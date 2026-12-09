from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.features import CORE_NUMERIC_FIELDS

SUPPORTED_METRICS = ("cosine", "euclidean", "manhattan")

DISTANCE_TO_SIMILARITY_METHODS = ("euclidean", "manhattan")


def build_scaled_numeric_matrix(
        df: pd.DataFrame,
        fields: Optional[Sequence[str]] = None,
        method: str = "robust",
) -> Tuple[np.ndarray, List[str]]:
    """
    Строит нормализованную матрицу числовых признаков.
    """
    fields = list(fields) if fields else list(CORE_NUMERIC_FIELDS)
    available = [f for f in fields if f in df.columns]

    X = df[available].apply(pd.to_numeric, errors="coerce").astype(float)

    medians = X.median(numeric_only=True)
    X = X.fillna(medians).fillna(0.0)

    values = X.to_numpy(dtype=np.float64)

    if method == "robust":
        q25 = np.percentile(values, 25, axis=0)
        q75 = np.percentile(values, 75, axis=0)
        scale = q75 - q25
        scale[scale < 1e-8] = 1.0
        centered = values - medians.to_numpy(dtype=np.float64)
    elif method == "minmax":
        mins = values.min(axis=0)
        maxs = values.max(axis=0)
        scale = maxs - mins
        scale[scale < 1e-8] = 1.0
        centered = values - mins
    elif method == "standard":
        mean = values.mean(axis=0)
        scale = values.std(axis=0)
        scale[scale < 1e-8] = 1.0
        centered = values - mean
    else:
        raise ValueError(f"Неизвестный метод нормализации: {method}")

    return (centered / scale).astype(np.float32), available


def compute_distance_matrix(
        X: np.ndarray,
        method: str = "euclidean",
        chunk_size: int = 512,
) -> np.ndarray:
    """
    Полная матрица расстояний во float32.
    """
    if method not in SUPPORTED_METRICS:
        raise ValueError(f"Неизвестная метрика: {method}. Доступно: {SUPPORTED_METRICS}")

    n = X.shape[0]
    out = np.zeros((n, n), dtype=np.float32)

    X_f64 = X.astype(np.float64)

    if method == "cosine":
        norms = np.linalg.norm(X_f64, axis=1, keepdims=True)
        norms[norms < 1e-12] = 1.0
        Xn = X_f64 / norms

        for start in range(0, n, chunk_size):
            stop = min(start + chunk_size, n)
            sim = Xn[start:stop] @ Xn.T
            out[start:stop] = (1.0 - sim).astype(np.float32)

        return np.clip(out, 0.0, 2.0)

    if method == "euclidean":
        sq = (X_f64 ** 2).sum(axis=1)

        for start in range(0, n, chunk_size):
            stop = min(start + chunk_size, n)
            d2 = (
                    sq[start:stop, None]
                    + sq[None, :]
                    - 2.0 * (X_f64[start:stop] @ X_f64.T)
            )

            np.maximum(d2, 0.0, out=d2)
            out[start:stop] = np.sqrt(d2).astype(np.float32)

        return out

    if method == "manhattan":
        for start in range(0, n, chunk_size):
            stop = min(start + chunk_size, n)

            diff = np.abs(
                X_f64[start:stop, None, :] - X_f64[None, :, :]
            ).sum(axis=2)

            out[start:stop] = diff.astype(np.float32)

        return out

    raise ValueError(f"Неизвестная метрика: {method}")


def distance_to_similarity(
        distances: np.ndarray,
        method: str,
) -> np.ndarray:
    """
    Перевод расстояния в оценку близости из [0, 1].
    """
    if method == "cosine":
        return np.clip(1.0 - distances, 0.0, 1.0).astype(np.float32)

    return (1.0 / (1.0 + distances.astype(np.float64))).astype(np.float32)


def top_k_by_distance(
        X: np.ndarray,
        k: int,
        method: str = "euclidean",
        query_positions: Optional[Sequence[int]] = None,
        chunk_size: int = 256,
) -> np.ndarray:
    """
    Возвращает индексы top-k соседей по расстоянию без построения полной матрицы.
    """
    if method not in SUPPORTED_METRICS:
        raise ValueError(f"Неизвестная метрика: {method}")

    n = X.shape[0]

    positions = (
        list(range(n))
        if query_positions is None
        else [int(p) for p in query_positions]
    )

    out = np.full((len(positions), k), -1, dtype=np.int32)

    X_f64 = X.astype(np.float64)

    if method == "cosine":
        norms = np.linalg.norm(X_f64, axis=1, keepdims=True)
        norms[norms < 1e-12] = 1.0
        Xn = X_f64 / norms

        for i, pos in enumerate(positions):
            sim = Xn[pos] @ Xn.T
            sim[pos] = -np.inf

            top = np.argpartition(-sim, kth=min(k, n - 1))[:k]
            top = top[np.argsort(-sim[top], kind="mergesort")]

            out[i, : len(top)] = top.astype(np.int32)

        return out

    if method == "euclidean":
        sq = (X_f64 ** 2).sum(axis=1)

        for i, pos in enumerate(positions):
            d2 = sq[pos] + sq - 2.0 * (X_f64[pos] @ X_f64.T)
            np.maximum(d2, 0.0, out=d2)
            d = np.sqrt(d2)
            d[pos] = np.inf

            top = np.argpartition(d, kth=min(k, n - 1))[:k]
            top = top[np.argsort(d[top], kind="mergesort")]

            out[i, : len(top)] = top.astype(np.int32)

        return out

    if method == "manhattan":
        for start in range(0, len(positions), chunk_size):
            block_positions = positions[start: start + chunk_size]
            idx = np.asarray(block_positions)

            diff = np.abs(X_f64[idx, None, :] - X_f64[None, :, :]).sum(axis=2)

            for row_offset, pos in enumerate(block_positions):
                d = diff[row_offset].copy()
                d[pos] = np.inf

                top = np.argpartition(d, kth=min(k, n - 1))[:k]
                top = top[np.argsort(d[top], kind="mergesort")]

                out[start + row_offset, : len(top)] = top.astype(np.int32)

        return out

    raise ValueError(f"Неизвестная метрика: {method}")


def make_distance_ranker(
        df: pd.DataFrame,
        X: np.ndarray,
        method: str = "euclidean",
        id_to_pos: Optional[Dict[str, int]] = None,
):
    """
    Возвращает ранкер с той же сигнатурой, что и другие ранкеры в проекте
    """
    ids = df["id"].astype(str).tolist()
    id_to_pos = id_to_pos or {pid: i for i, pid in enumerate(ids)}

    k_cache: Dict[int, Dict[int, List[str]]] = {}

    def ranker(query_id: str, k: int) -> List[str]:
        query_id = str(query_id)

        if query_id not in id_to_pos:
            return []

        pos = id_to_pos[query_id]
        neighbors = top_k_by_distance(
            X=X,
            k=k,
            method=method,
            query_positions=[pos],
        )[0]

        result = [ids[int(p)] for p in neighbors if ids[int(p)] != query_id]

        return result[:k]

    return ranker
