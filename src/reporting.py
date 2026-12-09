from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional, Set, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from src.common import LOGGER


def _is_scalar_value(value: Any) -> bool:
    return isinstance(value, (str, int, float, bool, type(None)))


def flatten_json_to_table(
    obj: Any,
    max_list_items: int = 5,
    max_string_len: int = 180,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            if not node:
                rows.append({"section": path or "root", "value": "{}", "kind": "empty_dict"})
                return

            for key, value in node.items():
                new_path = f"{path}.{key}" if path else str(key)
                walk(value, new_path)

        elif isinstance(node, (list, tuple, set, frozenset)):
            items = list(node)

            if not items:
                rows.append({"section": path or "root", "value": "[]", "kind": "empty_list"})
                return

            if all(isinstance(x, dict) for x in items):
                keys = sorted({k for d in items for k in d.keys()})
                sample = keys[:10]
                rows.append({
                    "section": path or "root",
                    "value": f"list[dict] keys={sample}",
                    "kind": f"list_len={len(items)}",
                })
                return

            sample = items[:max_list_items]
            sample_text = ", ".join(str(x)[:max_string_len] for x in sample)
            if len(items) > max_list_items:
                sample_text += ", ..."

            rows.append({
                "section": path or "root",
                "value": sample_text,
                "kind": f"list_len={len(items)}",
            })
            return

        else:
            value = node
            if isinstance(value, float):
                value = round(float(value), 6)
            elif isinstance(value, str) and len(value) > max_string_len:
                value = value[:max_string_len] + "..."

            rows.append({
                "section": path or "root",
                "value": value,
                "kind": type(value).__name__,
            })

    walk(obj, "")
    return pd.DataFrame(rows, columns=["section", "value", "kind"])


def show_json_like_table(
    obj: Any,
    exclude_sections: Optional[Set[str]] = None,
    max_list_items: int = 5,
) -> None:
    df = flatten_json_to_table(obj, max_list_items=max_list_items)

    if exclude_sections:
        df = df[
            ~df["section"].apply(
                lambda s: any(str(s).startswith(prefix) for prefix in exclude_sections)
            )
        ]

    display(df)


def show_scalar_metric_table(obj: Dict[str, Any]) -> None:
    rows = []
    for key, value in obj.items():
        if _is_scalar_value(value):
            rows.append({"metric": key, "value": value})

    display(pd.DataFrame(rows, columns=["metric", "value"]))


def show_examples_table(
    examples: List[Dict[str, Any]],
    max_rows: int = 10,
    columns: Optional[List[str]] = None,
) -> None:
    if not examples:
        display(pd.DataFrame({"note": ["no examples"]}))
        return

    df = pd.DataFrame(examples)

    if columns:
        df = df[[c for c in columns if c in df.columns]]

    display(df.head(max_rows))

QUALITY_PLOT_COLUMNS = [
    "valid_share",
    "nullish_share",
    "garbage_share",
]


def _prepare_quality_plot_df(
    quality_df: pd.DataFrame,
    field_order: Optional[Dict[str, int]] = None,
) -> pd.DataFrame:
    """
    Подготовка таблицы качества для отрисовки.
    """
    if quality_df.empty:
        return quality_df.copy()

    out = quality_df.copy()

    if "field" not in out.columns:
        raise ValueError("quality_df должен содержать колонку 'field'.")

    if "characteristic_name" in out.columns:
        out["label"] = out["characteristic_name"].fillna(out["field"])
    else:
        out["label"] = out["field"]

    if field_order is None:
        out["_order"] = pd.factorize(out["field"])[0]
    else:
        out["_order"] = out["field"].map(field_order).fillna(len(field_order))

    out = (
        out
        .sort_values(["_order", "field"])
        .reset_index(drop=True)
    )

    for col in QUALITY_PLOT_COLUMNS:
        if col not in out.columns:
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)

    return out


def _draw_quality_stacked_bars(
    ax: plt.Axes,
    plot_df: pd.DataFrame,
) -> None:
    """
    Рисует stacked horizontal bars:
    valid -> nullish -> garbage
    """
    y_pos = np.arange(len(plot_df))

    ax.barh(
        y_pos,
        plot_df["valid_share"],
        height=0.65,
        label="valid after parser",
        color="#2ca02c",
    )

    ax.barh(
        y_pos,
        plot_df["nullish_share"],
        left=plot_df["valid_share"],
        height=0.65,
        label="nullish",
        color="#7f7f7f",
    )

    ax.barh(
        y_pos,
        plot_df["garbage_share"],
        left=plot_df["valid_share"] + plot_df["nullish_share"],
        height=0.65,
        label="garbage / unparsed",
        color="#d62728",
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["label"])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Доля записей")
    ax.grid(axis="x", alpha=0.3)


def plot_quality_single(
    quality_df: pd.DataFrame,
    output_path: Union[str, Path],
    title: str = "Качество бизнес-характеристик",
    field_order: Optional[Dict[str, int]] = None,
) -> Optional[Path]:
    """
    График качества для одного состояния:
    - до нормализации
    - или после нормализации
    """
    if quality_df.empty:
        return None

    plot_df = _prepare_quality_plot_df(quality_df, field_order)

    fig, ax = plt.subplots(figsize=(16, 7))

    _draw_quality_stacked_bars(ax, plot_df)

    ax.set_title(title)
    ax.set_ylabel("")

    ax.legend(
        title="Статус значения",
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=True,
    )

    fig.tight_layout(rect=[0, 0, 0.86, 1])

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.show()

    return out_path


def plot_quality_before_after(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    output_path: Union[str, Path],
    title: str = "Качество бизнес-характеристик: до и после нормализации",
    field_order: Optional[Dict[str, int]] = None,
) -> Optional[Path]:
    """
    Сравнительный график:
    - слева: до нормализации
    - справа: после нормализации

    Легенда общая и вынесена сверху, чтобы не перекрывать графики.
    """
    if raw_df.empty or clean_df.empty:
        return None

    raw_plot = _prepare_quality_plot_df(raw_df, field_order)
    clean_plot = _prepare_quality_plot_df(clean_df, field_order)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(18, 7),
        sharey=True,
    )

    _draw_quality_stacked_bars(axes[0], raw_plot)
    _draw_quality_stacked_bars(axes[1], clean_plot)

    axes[0].set_title("До нормализации")
    axes[1].set_title("После нормализации")

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        title="Статус значения",
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        frameon=True,
    )

    fig.suptitle(title, y=1.05)

    fig.tight_layout(rect=[0, 0, 1, 0.94])

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.show()

    return out_path

def build_report_poster(
    output_path: Union[str, Path],
    kpis: Optional[List[Dict[str, Any]]] = None,
    coverage: Optional[Dict[str, float]] = None,
    weights: Optional[Dict[str, float]] = None,
    robustness_delta: Optional[pd.DataFrame] = None,
    tolerance_comparison: Optional[pd.DataFrame] = None,
    policy_metrics: Optional[pd.DataFrame] = None,
    title: str = "Мониторинг системы подбора аналогов",
    subtitle: str = "",
) -> Optional[Path]:
    """
    Один сводный график для раздела «Результаты» пояснительной записки.
    """
    panels: List[Tuple[str, Any]] = []

    if kpis:
        panels.append(("Ключевые показатели", ("kpis", kpis)))

    if coverage:
        panels.append(("Покрытие признаков валидными значениями", ("bars", coverage)))

    if weights:
        panels.append(("Веса бизнес-признаков", ("bars", weights)))

    if robustness_delta is not None and not robustness_delta.empty:
        panels.append(("Падение метрик под возмущениями", ("frame", robustness_delta)))

    if tolerance_comparison is not None and not tolerance_comparison.empty:
        panels.append(("Допуски: текущие и итоговые", ("frame", tolerance_comparison)))

    if policy_metrics is not None and not policy_metrics.empty:
        panels.append(("Сравнение политик", ("frame", policy_metrics)))

    if not panels:
        return None

    n = len(panels)
    n_cols = 2 if n > 1 else 1
    n_rows = int(np.ceil(n / n_cols))

    fig = plt.figure(figsize=(9 * n_cols, 5.2 * n_rows))

    gs = fig.add_gridspec(
        n_rows + 1,
        n_cols,
        height_ratios=[0.35] + [1.0] * n_rows,
        hspace=0.45,
        wspace=0.35,
    )

    header = fig.add_subplot(gs[0, :])
    header.axis("off")

    header_text = title

    if subtitle:
        header_text += f"\n{subtitle}"

    header.text(
        0.5,
        0.5,
        header_text,
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
    )

    for idx, (panel_title, spec) in enumerate(panels):
        kind, payload = spec

        ax = fig.add_subplot(gs[idx // n_cols + 1, idx % n_cols])

        if kind == "kpis":
            _draw_kpi_panel(ax, payload)
        elif kind == "bars":
            _draw_simple_bar_panel(ax, payload, panel_title)
        else:
            _draw_frame_panel(ax, payload, panel_title)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    LOGGER.info("Сводный график сохранён: %s", out_path)

    return out_path


def _draw_kpi_panel(ax: plt.Axes, kpis: List[Dict[str, Any]]) -> None:
    """Плитка KPI-карточек внутри оси."""
    ax.axis("off")

    n = max(len(kpis), 1)
    n_cols = 4
    n_rows = int(np.ceil(n / n_cols))

    for idx, kpi in enumerate(kpis):
        row = idx // n_cols
        col = idx % n_cols

        x = (col + 0.5) / n_cols
        y = 1.0 - (row + 0.5) / n_rows

        value = kpi.get("value")
        value_type = kpi.get("value_type")

        if value is None:
            value_text = "—"
        elif value_type == "percent":
            value_text = f"{float(value):.1f}%"
        elif value_type == "score":
            value_text = f"{float(value):.3f}"
        else:
            value_text = str(value)

        ax.text(
            x, y + 0.14,
            str(kpi.get("label", "")),
            ha="center", va="center",
            fontsize=9,
            color="#6b7280",
        )

        ax.text(
            x, y - 0.06,
            value_text,
            ha="center", va="center",
            fontsize=17,
            fontweight="bold",
            color="#1f2937",
        )


def _draw_simple_bar_panel(
    ax: plt.Axes,
    mapping: Dict[str, Any],
    title: str,
) -> None:
    """Горизонтальные бары из словаря field -> value."""
    import matplotlib.ticker as ticker

    items = [
        (key, float(value))
        for key, value in mapping.items()
        if value is not None and not pd.isna(value)
    ]

    if not items:
        ax.axis("off")
        ax.set_title(title)
        return

    labels = [key for key, _ in items]
    values = [value for _, value in items]

    order = np.argsort(values)
    labels = [labels[i] for i in order]
    values = [values[i] for i in order]

    y = np.arange(len(labels))

    ax.barh(y, values, color="#4c72b0")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0, max(values) * 1.25 if max(values) > 0 else 1.0)
    ax.set_title(title, fontsize=11)
    ax.grid(axis="x", alpha=0.3)

    for row, value in zip(y, values):
        ax.text(
            value + 0.01, row,
            f"{value:.2f}",
            va="center",
            fontsize=8,
        )


def _draw_frame_panel(
    ax: plt.Axes,
    frame: pd.DataFrame,
    title: str,
) -> None:
    """Табличная панель: первые строки датафрейма."""
    ax.axis("off")

    show = frame.head(8).copy()

    if "field" in show.columns:
        show = show.set_index("field")
    elif "mode" in show.columns:
        show = show.set_index("mode")

    show = show.round(3)

    table = ax.table(
        cellText=show.values.astype(str),
        colLabels=show.columns,
        rowLabels=show.index,
        loc="center",
        cellLoc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.35)

    ax.set_title(title, fontsize=11, pad=14)