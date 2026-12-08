from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.common import LOGGER
from src.scoring import BusinessContext
from src.tolerance_calibration import (
    FPR_LIMIT,
    PRECISION3_TARGET,
    bool_mismatch,
    category_mismatch,
    energy_class_gap,
    numeric_diff_fraction,
)


POLICY_RU = {
    "current_business": "Текущая",
    "data_driven_youden": "По данным (Юден)",
    "business_safe_floor": "Безопасная",
    "precision_limited_fpr_20": "Огранич. FPR 20%",
}

METRIC_RU = {
    "top1_hit_rate": "Доля Top-1",
    "mrr": "MRR",
    "recall@3": "Полнота@3",
    "precision@3": "Точность@3",
    "business_auc": "AUC бизнес-оценки",
}

DIFF_FUNCTIONS = {
    "numeric_relative": numeric_diff_fraction,
    "temp_relative": numeric_diff_fraction,
    "bool": bool_mismatch,
    "energy_class": energy_class_gap,
    "category_exact": category_mismatch,
}

_POLICY_TOLERANCE_COLUMN_CANDIDATES = {
    "Текущий": [
        "current_tolerance_percent",
    ],
    "По данным (Юден)": [
        "data_driven_tolerance_percent",
    ],
    "Безопасный": [
        "business_safe_tolerance_percent",
    ],
    "Огранич. FPR 20%": [
        f"precision_limited_tolerance_fpr_{FPR_LIMIT:.2f}_percent",
        f"precision_limited_tolerance_percent_fpr_{FPR_LIMIT:.2f}",
    ],
    "С защитой recall": [
        "recall_protected_tolerance_percent",
    ],
    "Итоговый рекомендуемый": [
        "final_recommended_tolerance_percent",
    ],
}


def _metrics_at_tolerance(
    positive_diffs: List[float],
    negative_diffs: List[float],
    tolerance_percent: Optional[float],
) -> Tuple[float, float]:
    """Считает TPR и FPR для заданного tolerance в процентах."""
    if tolerance_percent is None:
        return np.nan, np.nan

    try:
        if pd.isna(tolerance_percent):
            return np.nan, np.nan
    except Exception:
        pass

    tolerance_fraction = float(tolerance_percent) / 100.0

    if len(positive_diffs) == 0 or len(negative_diffs) == 0:
        return np.nan, np.nan

    tpr = float(np.mean([d <= tolerance_fraction for d in positive_diffs]))
    fpr = float(np.mean([d <= tolerance_fraction for d in negative_diffs]))

    return tpr, fpr


def build_final_policy_before_after(
    pair_values_control: pd.DataFrame,
    business_context: BusinessContext,
    final_ctx: BusinessContext,
    fields: List[str],
) -> pd.DataFrame:
    """Строит таблицу TPR/FPR до и после применения финальной tolerance policy."""
    rows = []

    for field_name in fields:
        kind = business_context.field_to_kind.get(field_name, "")
        diff_fn = DIFF_FUNCTIONS.get(kind, category_mismatch)

        q_col = f"q_{field_name}"
        c_col = f"c_{field_name}"

        if q_col not in pair_values_control.columns or c_col not in pair_values_control.columns:
            continue

        raw_diffs = [
            diff_fn(qv, cv)
            for qv, cv in zip(
                pair_values_control[q_col],
                pair_values_control[c_col],
            )
        ]

        valid_mask = [d is not None for d in raw_diffs]

        if not any(valid_mask):
            continue

        diffs = [d for d, ok in zip(raw_diffs, valid_mask) if ok]
        labels = pair_values_control["label"].values[valid_mask]

        positive_diffs = [d for d, y in zip(diffs, labels) if y == 1]
        negative_diffs = [d for d, y in zip(diffs, labels) if y == 0]

        if not positive_diffs or not negative_diffs:
            continue

        current_tolerance_percent = business_context.field_to_tolerance.get(field_name)
        final_tolerance_percent = final_ctx.field_to_tolerance.get(field_name)

        current_tpr, current_fpr = _metrics_at_tolerance(
            positive_diffs,
            negative_diffs,
            current_tolerance_percent,
        )

        final_tpr, final_fpr = _metrics_at_tolerance(
            positive_diffs,
            negative_diffs,
            final_tolerance_percent,
        )

        rows.append(
            {
                "field": field_name,
                "kind": kind,
                "current_tolerance_percent": current_tolerance_percent,
                "final_tolerance_percent": final_tolerance_percent,
                "current_tpr": current_tpr,
                "current_fpr": current_fpr,
                "final_tpr": final_tpr,
                "final_fpr": final_fpr,
            }
        )

    return pd.DataFrame(rows)


def plot_policy_comparison_bars(
    policy_table: pd.DataFrame,
    final_policy_name: str,
    output_path: Path,
    precision3_target: float = PRECISION3_TARGET,
    final_recommendations_df: Optional[pd.DataFrame] = None,
) -> None:
    """Три панели: Top-1 по политикам, Precision@3 по политикам, допуски до и после."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    policy_metrics_df = policy_table.reset_index()

    if policy_metrics_df.empty:
        for ax in axes:
            ax.text(0.5, 0.5, "Нет данных для сравнения политик", ha="center", va="center")
            ax.axis("off")

        plt.suptitle("Итоговые рекомендуемые допуски: выбор политики и сравнение")
        plt.tight_layout(rect=[0, 0, 1, 0.95])

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.show()
        return

    if "top1_hit_rate" in policy_metrics_df.columns:
        top1_df = policy_metrics_df[["policy", "top1_hit_rate"]].copy()
        top1_df["top1_percent"] = top1_df["top1_hit_rate"].fillna(0) * 100.0
        top1_df["policy_ru"] = top1_df["policy"].map(POLICY_RU).fillna(top1_df["policy"])

        colors_top1 = [
            "#d62728" if policy == final_policy_name else "#9ecae1"
            for policy in top1_df["policy"]
        ]

        axes[0].bar(top1_df["policy_ru"], top1_df["top1_percent"], color=colors_top1)
        axes[0].set_title("Доля Top-1 по политикам")
        axes[0].set_ylabel("%")
        axes[0].tick_params(axis="x", rotation=20)
        axes[0].grid(axis="y", alpha=0.3)
    else:
        axes[0].text(
            0.5,
            0.5,
            "Нет данных: top1_hit_rate",
            ha="center",
            va="center",
        )
        axes[0].axis("off")

    if "precision@3" in policy_metrics_df.columns:
        precision_df = policy_metrics_df[["policy", "precision@3"]].copy()
        precision_df["precision_percent"] = precision_df["precision@3"].fillna(0) * 100.0
        precision_df["policy_ru"] = precision_df["policy"].map(POLICY_RU).fillna(
            precision_df["policy"]
        )

        colors_precision = [
            "#d62728" if policy == final_policy_name else "#9ecae1"
            for policy in precision_df["policy"]
        ]

        axes[1].bar(
            precision_df["policy_ru"],
            precision_df["precision_percent"],
            color=colors_precision,
        )

        axes[1].axhline(
            precision3_target * 100.0,
            color="black",
            linestyle="--",
            label=f"Целевое значение = {precision3_target:.0%}",
        )

        axes[1].set_title("Точность@3 по политикам")
        axes[1].set_ylabel("%")
        axes[1].tick_params(axis="x", rotation=20)
        axes[1].legend()
        axes[1].grid(axis="y", alpha=0.3)
    else:
        axes[1].text(
            0.5,
            0.5,
            "Нет данных: precision@3",
            ha="center",
            va="center",
        )
        axes[1].axis("off")

    third_panel_drawn = False

    if final_recommendations_df is not None and not final_recommendations_df.empty:
        required_columns = [
            "field",
            "current_tolerance_percent",
            "final_recommended_tolerance_percent",
        ]

        if all(col in final_recommendations_df.columns for col in required_columns):
            field_plot_df = final_recommendations_df[required_columns].copy()

            for col in ["current_tolerance_percent", "final_recommended_tolerance_percent"]:
                field_plot_df[col] = pd.to_numeric(field_plot_df[col], errors="coerce")

            field_plot_df = field_plot_df.dropna(how="all")

            melted_fields = field_plot_df.melt(
                id_vars=["field"],
                value_vars=[
                    "current_tolerance_percent",
                    "final_recommended_tolerance_percent",
                ],
                var_name="variant",
                value_name="tolerance_percent",
            )

            melted_fields = melted_fields.dropna()

            if not melted_fields.empty:
                melted_fields["variant"] = (
                    melted_fields["variant"]
                    .map(
                        {
                            "current_tolerance_percent": "Текущий",
                            "final_recommended_tolerance_percent": "Итоговый рекомендуемый",
                        }
                    )
                    .fillna(melted_fields["variant"])
                )

                sns.barplot(
                    data=melted_fields,
                    x="field",
                    y="tolerance_percent",
                    hue="variant",
                    ax=axes[2],
                    palette={
                        "Текущий": "#bcbd22",
                        "Итоговый рекомендуемый": "#1f77b4",
                    },
                )

                third_panel_drawn = True
            else:
                axes[2].text(
                    0.5,
                    0.5,
                    "Нет значений допуска для построения",
                    ha="center",
                    va="center",
                )
                axes[2].axis("off")
        else:
            axes[2].text(
                0.5,
                0.5,
                "Нет данных для графика допусков",
                ha="center",
                va="center",
            )
            axes[2].axis("off")
    else:
        axes[2].text(
            0.5,
            0.5,
            "Нет данных для графика допусков",
            ha="center",
            va="center",
        )
        axes[2].axis("off")

    axes[2].set_title("Допуск: текущий vs рекомендуемый")
    axes[2].set_ylabel("Допуск, %")
    axes[2].tick_params(axis="x", rotation=30)

    if third_panel_drawn:
        axes[2].legend()
        axes[2].grid(axis="y", alpha=0.3)

    plt.suptitle("Итоговые рекомендуемые допуски: выбор политики и сравнение")
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.show()


def _get_cmap(index: int):
    """Цвет из палитры tab10. plt.cm.tab10 удалён в matplotlib >= 3.9."""
    try:
        from matplotlib import colormaps

        return colormaps["tab10"](index)
    except Exception:
        return plt.get_cmap("tab10")(index)


def _normalize_radar_values(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Нормализация метрик в диапазон [0.2, 1.0].
    """
    min_vals = df.min(axis=0)
    max_vals = df.max(axis=0)

    safe_range = (max_vals - min_vals).replace(0, 1.0)

    normalized = 0.2 + 0.8 * (df - min_vals) / safe_range

    constant_metrics = [
        metric
        for metric in df.columns
        if float(max_vals[metric] - min_vals[metric]) == 0.0
    ]

    return normalized, constant_metrics


def plot_policy_metrics_radar(
    policy_table: pd.DataFrame,
    final_policy_name: str,
    output_path: Path,
    fallback_output_path: Optional[Path] = None,
) -> Optional[Path]:
    """
    Радар-диаграмма по метрикам политик допусков.
    """
    if policy_table is None or policy_table.empty:
        LOGGER.warning("policy_table пуст — radar chart не построен")
        return None

    radar_metrics_requested = [
        "top1_hit_rate",
        "mrr",
        "recall@3",
        "precision@3",
        "business_auc",
    ]

    radar_metrics = [
        metric
        for metric in radar_metrics_requested
        if metric in policy_table.columns
    ]

    if not radar_metrics:
        LOGGER.warning(
            "Не найдено ни одной метрики для radar chart. "
            "Колонки в таблице: %s",
            list(policy_table.columns),
        )
        return None

    radar_df = (
        policy_table[radar_metrics]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
    )

    if len(radar_metrics) < 3:
        plot_df = radar_df.reset_index().melt(
            id_vars="policy",
            var_name="metric",
            value_name="value",
        )

        plot_df["policy"] = plot_df["policy"].map(POLICY_RU).fillna(plot_df["policy"])
        plot_df["metric"] = plot_df["metric"].map(METRIC_RU).fillna(plot_df["metric"])

        fallback_path = Path(fallback_output_path if fallback_output_path else output_path)
        fallback_path.parent.mkdir(parents=True, exist_ok=True)

        fig, ax = plt.subplots(figsize=(10, 5))

        sns.barplot(
            data=plot_df,
            x="policy",
            y="value",
            hue="metric",
            ax=ax,
        )

        ax.set_title("Метрики политик (запасной вариант: метрик меньше трёх)")
        ax.set_ylabel("Значение метрики")
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

        fig.tight_layout()
        fig.savefig(fallback_path, dpi=150, bbox_inches="tight")
        plt.show()

        LOGGER.info("Fallback bar plot сохранён: %s", fallback_path)

        return fallback_path

    radar_normalized, constant_metrics = _normalize_radar_values(radar_df)

    if constant_metrics:
        LOGGER.warning(
            "По метрикам %s политики не различаются — на радаре они плоские. "
            "Обычно это значит, что расчёт не прошёл.",
            constant_metrics,
        )

    angles = np.linspace(0, 2 * np.pi, len(radar_metrics), endpoint=False).tolist()
    angles_closed = angles + angles[:1]

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))

    for idx, policy in enumerate(radar_normalized.index):
        values = radar_normalized.loc[policy].tolist()
        values += values[:1]

        is_final = policy == final_policy_name
        color = "#d62728" if is_final else _get_cmap(idx)

        ax.plot(
            angles_closed,
            values,
            label=POLICY_RU.get(policy, policy),
            color=color,
            linewidth=3.0 if is_final else 1.6,
        )

        ax.fill(
            angles_closed,
            values,
            color=color,
            alpha=0.25 if is_final else 0.08,
        )

    ax.set_xticks(angles)
    ax.set_xticklabels(
        [METRIC_RU.get(metric, metric) for metric in radar_metrics],
        fontsize=10,
    )

    ax.set_ylim(0, 1.15)
    ax.set_title(
        "Радар-диаграмма: нормализованные метрики политик\n"
        "Значения приведены к [0.2, 1.0] внутри каждой метрики",
        pad=24,
        fontsize=12,
    )

    ax.legend(
        loc="upper right",
        bbox_to_anchor=(1.35, 0.10),
        frameon=True,
    )

    ax.grid(alpha=0.3)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.show()

    LOGGER.info("Radar chart сохранён: %s", output_path)

    return output_path


def plot_policy_radar_safe(
    policy_table: pd.DataFrame,
    final_policy_name: str,
    output_path: Path,
    fallback_output_path: Optional[Path] = None,
) -> Optional[Path]:
    """Обёртка над plot_policy_metrics_radar, не дающая упасть ноутбуку из-за графика."""
    if policy_table is None or policy_table.empty:
        LOGGER.warning("policy_table пуст — radar chart пропущен")
        return None

    try:
        return plot_policy_metrics_radar(
            policy_table=policy_table,
            final_policy_name=final_policy_name,
            output_path=output_path,
            fallback_output_path=fallback_output_path,
        )
    except Exception as exc:
        LOGGER.warning(
            "Не удалось построить radar chart: %s (%s). Продолжаем без графика.",
            exc,
            type(exc).__name__,
        )

        return None


def _resolve_policy_column(
    heatmap_df: pd.DataFrame,
    column_candidates: List[str],
) -> Optional[str]:
    """Возвращает первое существующее имя колонки из списка кандидатов."""
    for column in column_candidates:
        if column in heatmap_df.columns:
            return column

    return None


def build_tolerance_policy_heatmap_df(
    tolerance_summary_extended_df: pd.DataFrame,
    final_percent_map: Dict[str, Optional[float]],
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Готовит матрицу «признак × политика» для heatmap.
    """
    if tolerance_summary_extended_df is None or tolerance_summary_extended_df.empty:
        return pd.DataFrame(), []

    heatmap_df = tolerance_summary_extended_df.copy()

    heatmap_df["final_recommended_tolerance_percent"] = pd.to_numeric(
        heatmap_df["field"].map(final_percent_map),
        errors="coerce",
    )

    matrix: Dict[str, pd.Series] = {}
    skipped_policies: List[str] = []

    for policy_label, column_candidates in _POLICY_TOLERANCE_COLUMN_CANDIDATES.items():
        column = _resolve_policy_column(heatmap_df, column_candidates)

        if column is None:
            skipped_policies.append(policy_label)
            continue

        matrix[policy_label] = heatmap_df.set_index("field")[column].astype(float)

    if not matrix:
        return pd.DataFrame(), skipped_policies

    return pd.DataFrame(matrix).sort_index(), skipped_policies


def plot_tolerance_policy_heatmap(
    tolerance_summary_extended_df: pd.DataFrame,
    final_percent_map: Dict[str, Optional[float]],
    output_path: Path,
) -> Optional[Path]:
    """
    Heatmap сравнения допусков по политикам.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    matrix, skipped_policies = build_tolerance_policy_heatmap_df(
        tolerance_summary_extended_df=tolerance_summary_extended_df,
        final_percent_map=final_percent_map,
    )

    if matrix.empty:
        LOGGER.warning(
            "Нет ни одной колонки с допусками — heatmap не построен. "
            "Колонки таблицы: %s",
            list(tolerance_summary_extended_df.columns)
            if tolerance_summary_extended_df is not None
            else [],
        )

        return None

    if skipped_policies:
        LOGGER.warning(
            "Политики не найдены в таблице и выпали из heatmap: %s",
            skipped_policies,
        )

    annot_df = matrix.round(1).where(matrix.notna(), "—")
    mask = matrix.isna()

    fig, ax = plt.subplots(figsize=(12, 7))

    flat_values = matrix.to_numpy(dtype=float).ravel()
    finite_values = flat_values[np.isfinite(flat_values)]

    vmax = float(finite_values.max()) if finite_values.size else 1.0

    if matrix.notna().any().any():
        sns.heatmap(
            matrix,
            annot=annot_df,
            fmt="",
            cmap="YlGnBu",
            mask=mask,
            linewidths=0.5,
            linecolor="#dddddd",
            cbar_kws={"label": "Допуск, %"},
            vmin=0,
            vmax=vmax,
            ax=ax,
        )
    else:
        ax.text(
            0.5,
            0.5,
            "Нет значений допуска для построения",
            ha="center",
            va="center",
        )
        ax.axis("off")

    ax.set_title("Сравнение допусков по политикам", pad=16, fontsize=13)
    ax.set_xlabel("")
    ax.set_ylabel("")

    plt.xticks(rotation=30, horizontalalignment="right")
    plt.yticks(rotation=0)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.show()

    LOGGER.info("Heatmap допусков сохранён: %s", output_path)

    return output_path


def ensure_business_auc(
    policy_comparison_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    pair_df: pd.DataFrame,
    policy_contexts: Dict[str, BusinessContext],
    config: Any,
    max_pairs: int = 30000,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Добавляет в таблицу сравнения политик столбец business_auc.
    """
    from src.scoring import evaluate_business_score_auc

    if policy_comparison_df is None or policy_comparison_df.empty:
        return policy_comparison_df

    if "business_auc" not in policy_comparison_df.columns:
        policy_comparison_df = policy_comparison_df.copy()
        policy_comparison_df["business_auc"] = np.nan

    for policy_name in policy_comparison_df.index:
        ctx = policy_contexts.get(policy_name)

        if ctx is None:
            continue

        auc_result = evaluate_business_score_auc(
            df=feature_df,
            pair_df=pair_df,
            ctx=ctx,
            max_pairs=max_pairs,
            random_state=random_state,
        )

        policy_comparison_df.loc[policy_name, "business_auc"] = (
            auc_result.get("roc_auc_score")
        )

    return policy_comparison_df


def plot_final_policy_control_before_after(
    before_after_df: pd.DataFrame,
    final_policy_name: str,
    output_path: Path,
) -> None:
    """До/после TPR и FPR на контрольном сплите."""
    if before_after_df is None or before_after_df.empty:
        LOGGER.warning("before_after_df пуст. Пропускаем before/after plot.")
        return

    plot_df = before_after_df.dropna(
        subset=["current_tpr", "current_fpr", "final_tpr", "final_fpr"]
    )

    if plot_df.empty:
        LOGGER.warning(
            "No fields with valid before/after control TPR/FPR. "
            "Skipping before/after plot."
        )
        return

    x = np.arange(len(plot_df))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharex=True)

    axes[0].bar(
        x - width / 2,
        plot_df["current_tpr"] * 100.0,
        width,
        label="До (текущая)",
        color="#bcbd22",
    )

    axes[0].bar(
        x + width / 2,
        plot_df["final_tpr"] * 100.0,
        width,
        label="После (финальная политика)",
        color="#1f77b4",
    )

    axes[0].set_title("TPR на контроле: текущая vs финальная политика")
    axes[0].set_ylabel("%")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend()
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(plot_df["field"], rotation=30, ha="right")

    axes[1].bar(
        x - width / 2,
        plot_df["current_fpr"] * 100.0,
        width,
        label="До (текущая)",
        color="#bcbd22",
    )

    axes[1].bar(
        x + width / 2,
        plot_df["final_fpr"] * 100.0,
        width,
        label="После (финальная политика)",
        color="#1f77b4",
    )

    axes[1].set_title("FPR на контроле: текущая vs финальная политика")
    axes[1].set_ylabel("%")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend()
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(plot_df["field"], rotation=30, ha="right")

    plt.suptitle(
        f"Метрики до/после на контроле для политики: "
        f"{POLICY_RU.get(final_policy_name, final_policy_name)}",
        fontsize=14,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.94])

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.show()
