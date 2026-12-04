# src/tolerance_reporting.py
"""
Визуализация и итоговые таблицы по tolerance policy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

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


def _metrics_at_tolerance(
    positive_diffs: List[float],
    negative_diffs: List[float],
    tolerance_percent: Optional[float],
) -> Tuple[float, float]:
    """
    Считает TPR и FPR для заданного tolerance в процентах.
    """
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
    """
    Строит таблицу TPR/FPR до и после применения финальной tolerance policy.
    """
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
    """
    Три панели:
    1) Top-1 по политикам
    2) Precision@3 по политикам
    3) Допуск: текущий vs рекомендуемый
    """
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

    # ------------------------------------------------------------
    # Панель 1: Top-1
    # ------------------------------------------------------------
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

    # ------------------------------------------------------------
    # Панель 2: Precision@3
    # ------------------------------------------------------------
    if "precision@3" in policy_metrics_df.columns:
        precision_df = policy_metrics_df[["policy", "precision@3"]].copy()
        precision_df["precision_percent"] = precision_df["precision@3"].fillna(0) * 100.0
        precision_df["policy_ru"] = precision_df["policy"].map(POLICY_RU).fillna(precision_df["policy"])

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

    # ------------------------------------------------------------
    # Панель 3: Допуск: текущий vs рекомендуемый
    # ------------------------------------------------------------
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
                melted_fields["variant"] = melted_fields["variant"].map(
                    {
                        "current_tolerance_percent": "Текущий",
                        "final_recommended_tolerance_percent": "Итоговый рекомендуемый",
                    }
                ).fillna(melted_fields["variant"])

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


def plot_policy_metrics_radar(
    policy_table: pd.DataFrame,
    final_policy_name: str,
    output_path: Path,
    fallback_output_path: Optional[Path] = None,
) -> None:
    """
    Радар-диаграмма по метрикам политик.

    Если метрик меньше 3 — рисует fallback bar plot.
    Если fallback_output_path не задан, fallback сохраняется в тот же output_path.
    """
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
        raise ValueError(
            "Для radar chart не найдено ни одной метрики в policy_table."
        )

    radar_df = policy_table[radar_metrics].copy().fillna(0.0)

    # ------------------------------------------------------------
    # Fallback: bar plot
    # ------------------------------------------------------------
    if len(radar_metrics) < 3:
        plot_df = (
            radar_df
            .reset_index()
            .melt(
                id_vars="policy",
                var_name="metric",
                value_name="value",
            )
        )
        plot_df["policy"] = plot_df["policy"].map(POLICY_RU).fillna(plot_df["policy"])
        plot_df["metric"] = plot_df["metric"].map(METRIC_RU).fillna(plot_df["metric"])

        plt.figure(figsize=(10, 5))
        sns.barplot(data=plot_df, x="policy", y="value", hue="metric")
        plt.title("Метрики политик (запасной вариант)")
        plt.ylabel("Значение метрики")
        plt.xticks(rotation=20)
        plt.tight_layout()

        fallback_path = Path(fallback_output_path) if fallback_output_path else Path(output_path)
        fallback_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(fallback_path, dpi=150, bbox_inches="tight")
        plt.show()
        return

    # ------------------------------------------------------------
    # Radar plot
    # ------------------------------------------------------------
    min_vals = radar_df.min(axis=0)
    max_vals = radar_df.max(axis=0)
    safe_range = (max_vals - min_vals).replace(0, 1)
    radar_norm = 0.2 + 0.8 * (radar_df - min_vals) / safe_range

    angles = np.linspace(0, 2 * np.pi, len(radar_metrics), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))

    for idx, policy in enumerate(radar_norm.index):
        values = radar_norm.loc[policy].tolist()
        values += values[:1]

        color = "#d62728" if policy == final_policy_name else plt.cm.tab10(idx)

        ax.plot(
            angles,
            values,
            label=POLICY_RU.get(policy, policy),
            color=color,
            linewidth=3 if policy == final_policy_name else 1.6,
        )
        ax.fill(
            angles,
            values,
            color=color,
            alpha=0.25 if policy == final_policy_name else 0.08,
        )

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(
        [METRIC_RU.get(metric, metric) for metric in radar_metrics],
        fontsize=10,
    )
    ax.set_ylim(0, 1.15)
    ax.set_title("Радар-диаграмма: нормализованные метрики политик", pad=24)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1))

    plt.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_tolerance_policy_heatmap(
    tolerance_summary_extended_df: pd.DataFrame,
    final_percent_map: Dict[str, Optional[float]],
    output_path: Path,
) -> None:
    """
    Heatmap сравнения допусков по политикам.
    """
    heatmap_df = tolerance_summary_extended_df.copy()

    heatmap_df["final_recommended_tolerance_percent"] = pd.to_numeric(
        heatmap_df["field"].map(final_percent_map),
        errors="coerce",
    )

    policy_columns = {
        "Текущий": "current_tolerance_percent",
        "По данным (Юден)": "data_driven_tolerance_percent",
        "Безопасный": "business_safe_tolerance_percent",
        "Огранич. FPR 20%": f"precision_limited_tolerance_percent_fpr_{FPR_LIMIT:.2f}",
        "Итоговый рекомендуемый": "final_recommended_tolerance_percent",
    }

    existing_policy_columns = {
        name: column
        for name, column in policy_columns.items()
        if column in heatmap_df.columns
    }

    fig, ax = plt.subplots(figsize=(12, 7))

    if not existing_policy_columns:
        ax.text(
            0.5,
            0.5,
            "Нет столбцов допусков для построения heatmap",
            ha="center",
            va="center",
        )
        ax.axis("off")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.show()
        return

    matrix = heatmap_df.set_index("field")[list(existing_policy_columns.values())]
    matrix.columns = list(existing_policy_columns.keys())
    matrix = matrix.sort_index()

    annot_df = matrix.round(1).where(matrix.notna(), "-")
    mask = matrix.isna()

    if matrix.empty or not matrix.notna().any().any():
        ax.text(
            0.5,
            0.5,
            "Нет значений допуска для построения",
            ha="center",
            va="center",
        )
        ax.axis("off")
    else:
        flat_values = matrix.to_numpy(dtype=float).ravel()
        finite_values = flat_values[np.isfinite(flat_values)]
        vmax = float(finite_values.max()) if finite_values.size else 1.0

        sns.heatmap(
            matrix,
            annot=annot_df,
            fmt="",
            cmap="YlGnBu",
            mask=mask,
            linewidths=0.5,
            cbar_kws={"label": "Допуск, %"},
            vmin=0,
            vmax=vmax,
            ax=ax,
        )

    ax.set_title("Сравнение допусков по политикам", pad=16)
    plt.xticks(rotation=30, horizontalalignment="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_final_policy_control_before_after(
    before_after_df: pd.DataFrame,
    final_policy_name: str,
    output_path: Path,
) -> None:
    """
    До/после TPR и FPR на контрольном сплите.
    """
    if before_after_df is None or before_after_df.empty:
        LOGGER.warning("before_after_df пуст. Пропускаем before/after plot.")
        return

    plot_df = before_after_df.dropna(
        subset=["current_tpr", "current_fpr", "final_tpr", "final_fpr"]
    )

    if plot_df.empty:
        LOGGER.warning(
            "No fields with valid before/after control TPR/FPR. Skipping before/after plot."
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
        f"Метрики до/после на контроле для политики: {POLICY_RU.get(final_policy_name, final_policy_name)}",
        fontsize=14,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.show()
