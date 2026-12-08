from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

import pandas as pd

# --------------------------------------------------------------------------
# Реестр обязательных артефактов
# --------------------------------------------------------------------------

REQUIRED_ARTIFACTS: List[Dict[str, str]] = [
    {"name": "raw_quality_table.json", "dir": "metrics", "notebook": "01_eda"},
    {"name": "numeric_correlation.json", "dir": "metrics", "notebook": "01_eda"},
    {"name": "catalog_duplicates.json", "dir": "metrics", "notebook": "01_eda"},

    {"name": "raw_quality_same_population_table.csv", "dir": "reports", "notebook": "02_data_cleaning"},
    {"name": "cleaning_summary.json", "dir": "metrics", "notebook": "02_data_cleaning"},

    {"name": "feature_summary.json", "dir": "metrics", "notebook": "03_feature_engineering"},

    {"name": "ground_truth_contract.json", "dir": "metrics", "notebook": "04_split_and_baseline"},
    {"name": "evaluable_ground_truth.json", "dir": "metrics", "notebook": "04_split_and_baseline"},
    {"name": "canonical_split_summary.json", "dir": "metrics", "notebook": "04_split_and_baseline"},
    {"name": "analogs_source_quality.json", "dir": "metrics", "notebook": "04_split_and_baseline"},
    {"name": "distance_metric_ablation_selection.csv", "dir": "metrics", "notebook": "04_split_and_baseline"},
    {"name": "selected_retrieval_weights.json", "dir": "metrics", "notebook": "04_split_and_baseline"},

    {"name": "tolerance_calibration_roc_youden_summary.csv", "dir": "metrics", "notebook": "05_calibration"},
    {"name": "policy_comparison_selection.csv", "dir": "metrics", "notebook": "05_calibration"},
    {"name": "final_recommended_tolerances.csv", "dir": "metrics", "notebook": "05_calibration"},
    {"name": "final_pipeline_manifest.json", "dir": "models", "notebook": "05_calibration"},
    {"name": "analysis_plan.json", "dir": "metrics", "notebook": "05_calibration"},

    {"name": "final_holdout_report.json", "dir": "metrics", "notebook": "06_final_holdout"},
    {"name": "holdout_baseline_comparison.csv", "dir": "reports", "notebook": "06_final_holdout"},

    {"name": "robustness_retrieval_impact.csv", "dir": "metrics", "notebook": "07_robustness"},
]

DEFAULT_SEARCH_DIRS: List[str] = [
    "metrics",
    "reports",
    "models",
    "splits",
    "features",
    "data",
    ".",
]

PLACEHOLDER_RE = re.compile(r"@@([a-zA-Z_][a-zA-Z0-9_]*)@@")
TABLE_LINE_RE = re.compile(r"^\s*(\|.*\||_нет данных_)\s*$")


# --------------------------------------------------------------------------
# Загрузка артефактов
# --------------------------------------------------------------------------

def load_json(path: Path) -> Optional[Any]:
    """Читает JSON, возвращает None если файла нет или он битый."""
    path = Path(path)

    if not path.exists():
        return None

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_csv(path: Path, **kwargs) -> Optional[pd.DataFrame]:
    """Читает CSV, возвращает None если файла нет."""
    path = Path(path)

    if not path.exists():
        return None

    kwargs.setdefault("encoding", "utf-8-sig")

    return pd.read_csv(path, **kwargs)


class ArtifactCollection:
    """
    Доступ к артефактам проекта.
    """

    def __init__(
        self,
        artifacts_root: Union[str, Path],
        search_dirs: Optional[Iterable[str]] = None,
    ):
        self.root = Path(artifacts_root)
        self.search_dirs = list(search_dirs) if search_dirs else list(DEFAULT_SEARCH_DIRS)

    def resolve(self, name: str) -> Optional[Path]:
        """Ищет файл по имени во всех папках artifacts/."""
        raw = Path(str(name))

        candidates: List[Path] = [self.root / raw]
        candidates.extend(self.root / d / raw.name for d in self.search_dirs)
        candidates.append(self.root / raw.name)

        for candidate in candidates:
            if candidate.is_file():
                return candidate

        return None

    def missing_paths(self, required: Optional[List[Dict[str, str]]] = None) -> List[str]:
        """Список отсутствующих артефактов."""
        missing: List[str] = []

        for spec in required if required is not None else REQUIRED_ARTIFACTS:
            name = spec["name"]
            expected = self.root / spec.get("dir", "metrics") / name

            if expected.is_file():
                continue

            if self.resolve(name) is not None:
                continue

            missing.append(
                f"{spec.get('notebook', '?')}: {spec.get('dir', 'metrics')}/{name}"
            )

        return missing

    @property
    def metrics(self) -> Path:
        return self.root / "metrics"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def visualizations(self) -> Path:
        return self.root / "visualizations"

    def get_json(self, name: str) -> Optional[Any]:
        """JSON из любой папки artifacts/ или None."""
        path = self.resolve(name)

        return load_json(path) if path else None

    def get_csv(self, name: str, **kwargs) -> Optional[pd.DataFrame]:
        """CSV из любой папки artifacts/ или None."""
        path = self.resolve(name)

        return load_csv(path, **kwargs) if path else None

    def require_json(self, name: str) -> Any:
        """JSON с понятной ошибкой, если артефакта нет."""
        path = self.resolve(name)

        if path is None:
            raise FileNotFoundError(
                f"Не найден артефакт '{name}'. "
                f"Искал в {self.root} и подпапках {', '.join(self.search_dirs)}.\n"
                "Запусти ноутбуки по порядку: 01 -> 07, затем собери ПЗДП."
            )

        data = load_json(path)

        if data is None:
            raise ValueError(f"Артефакт '{path}' не читается как JSON")

        return data

    def require_csv(self, name: str, **kwargs) -> pd.DataFrame:
        """CSV с понятной ошибкой, если артефакта нет."""
        path = self.resolve(name)

        if path is None:
            raise FileNotFoundError(
                f"Не найден артефакт '{name}'. "
                f"Искал в {self.root} и подпапках {', '.join(self.search_dirs)}.\n"
                "Запусти ноутбуки по порядку: 01 -> 07, затем собери ПЗДП."
            )

        return load_csv(path, **kwargs)

    def require_manifest(self) -> Dict[str, Any]:
        """Манифест боевой конфигурации."""
        return self.require_json("final_pipeline_manifest.json")


def check_artifacts(
    artifacts: ArtifactCollection,
    strict: bool = True,
) -> List[str]:
    """
    Проверяет наличие обязательных артефактов.
    """
    missing = artifacts.missing_paths()

    if not missing or not strict:
        return missing

    by_notebook: Dict[str, List[str]] = {}

    for item in missing:
        notebook = item.split(":", 1)[0]
        by_notebook.setdefault(notebook, []).append(item)

    lines = ["Не хватает артефактов для сборки ПЗДП:"]

    for notebook, items in sorted(by_notebook.items()):
        lines.append(f"  {notebook}:")
        for item in items:
            lines.append(f"    - {item}")

    lines.append("")
    lines.append("Докрути указанные ноутбуки (Restart & Run All) и повтори сборку.")

    raise FileNotFoundError("\n".join(lines))


# --------------------------------------------------------------------------
# Плейсхолдеры и рендер
# --------------------------------------------------------------------------

def find_placeholders(text: str) -> List[str]:
    """Все плейсхолдеры @@key@@ в тексте."""
    return sorted(set(PLACEHOLDER_RE.findall(text)))


def _escape_cell(value: Any) -> str:
    """
    Экранирует значение для markdown-таблицы.
    """
    text = "" if value is None else str(value)

    return text.replace("|", "\\|").replace("\n", " ").strip()


def md_table(rows: List[Dict[str, Any]]) -> str:
    """Markdown-таблица из списка словарей."""
    if not rows:
        return "_нет данных_"

    headers = [_escape_cell(h) for h in rows[0].keys()]

    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]

    for row in rows:
        lines.append(
            "| " + " | ".join(_escape_cell(row.get(key)) for key in rows[0].keys()) + " |"
        )

    return "\n".join(lines)


def _normalize_table_spacing(text: str) -> str:
    """
    Гарантирует пустые строки вокруг markdown-таблиц.
    """
    lines = text.splitlines()
    result: List[str] = []

    for line in lines:
        is_table_line = bool(TABLE_LINE_RE.match(line))
        prev_is_table_line = bool(result) and bool(TABLE_LINE_RE.match(result[-1]))

        # Пустая строка перед началом таблицы
        if is_table_line and not prev_is_table_line and result and result[-1].strip():
            result.append("")

        result.append(line)

        # Пустая строка после окончания таблицы
        if is_table_line and prev_is_table_line:
            continue

        if not is_table_line and prev_is_table_line:
            result.append("")

    # Схлопываем три и более пустых строки
    normalized = re.sub(r"\n{3,}", "\n\n", "\n".join(result))

    return normalized


def render_pzdp_template(template: str, context: Dict[str, Any]) -> str:
    """
    Подставляет контекст в шаблон ПЗДП.
    """
    known_keys = set(context.keys())
    template_keys = set(find_placeholders(template))

    missing_keys = sorted(template_keys - known_keys)

    if missing_keys:
        raise KeyError(
            "В шаблоне есть плейсхолдеры без данных в контексте: "
            f"{missing_keys}\n"
            "Добавь их в collect_pzdp_context() в src/report_tables.py."
        )

    rendered = PLACEHOLDER_RE.sub(
        lambda match: str(context[match.group(1)]),
        template,
    )

    residual = find_placeholders(rendered)

    if residual:
        raise RuntimeError(f"После рендера остались плейсхолдеры: {residual}")

    return _normalize_table_spacing(rendered)


def estimate_pages(markdown_text: str, chars_per_page: int = 2400) -> float:
    """Оценка числа страниц (эвристика для контроля)."""
    return len(markdown_text) / chars_per_page


# --------------------------------------------------------------------------
# Форматирование
# --------------------------------------------------------------------------

def fmt_int(value: Any) -> str:
    """Целое с разделителями разрядов."""
    if value is None:
        return "—"

    try:
        if pd.isna(value):
            return "—"
    except Exception:
        pass

    return f"{int(value):,}".replace(",", " ")


def fmt_pct(value: Any, digits: int = 1) -> str:
    """Доля из [0..1] в процентах."""
    if value is None:
        return "—"

    try:
        if pd.isna(value):
            return "—"
    except Exception:
        pass

    return f"{float(value) * 100:.{digits}f}%"


def fmt_score(value: Any, digits: int = 3) -> str:
    """Score или метрика ранжирования."""
    if value is None:
        return "—"

    try:
        if pd.isna(value):
            return "—"
    except Exception:
        pass

    return f"{float(value):.{digits}f}"


def fmt_percent_points(value: Any, digits: int = 1) -> str:
    """Значение, уже выраженное в процентах."""
    if value is None:
        return "—"

    try:
        if pd.isna(value):
            return "—"
    except Exception:
        pass

    return f"{float(value):.{digits}f}%"


# --------------------------------------------------------------------------
# Таблицы для ПЗДП
# --------------------------------------------------------------------------

def build_split_table(artifacts: ArtifactCollection) -> str:
    """Разбиение выборок и описание целевого набора."""
    summary = artifacts.require_json("canonical_split_summary.json")
    contract = artifacts.require_json("ground_truth_contract.json")

    stats = summary["split_stats"]

    rows = [
        {
            "Выборка": name,
            "Запросы": fmt_int(stats[name]["queries"]),
            "Истинные проверяемые пары": fmt_int(stats[name]["true_pairs"]),
        }
        for name in ("calibration", "selection", "holdout")
    ]

    rows.append(
        {
            "Выборка": "Всего",
            "Запросы": fmt_int(summary["universe_queries"]),
            "Истинные проверяемые пары": fmt_int(
                sum(s["true_pairs"] for s in stats.values())
            ),
        }
    )

    return (
        f"{md_table(rows)}\n\n"
        f"Fingerprint сплита: `{summary['split_fingerprint']}`, "
        f"версия `{summary['split_version']}`.\n\n"
        f"Целевой набор — `{contract['gt_variant']}`: "
        f"{fmt_int(contract['full_pairs'])} пар полного `Analogs`, из них "
        f"{fmt_int(contract['evaluable_pairs'])} технически проверяемых. "
        f"Режим валидации определён автоматически: `{contract['selected_mode']}`."
    )


def build_source_quality_table(artifacts: ArtifactCollection) -> str:
    """Качество источника разметки Analogs."""
    sq = artifacts.require_json("analogs_source_quality.json")["source_quality_metrics"]

    rows = [
        {"Метрика": "Всего пар `Analogs`", "Значение": fmt_int(sq["total_pairs"])},
        {"Метрика": "Технически проверяемых пар", "Значение": fmt_int(sq["evaluable_pairs"])},
        {"Метрика": "Непроверяемых пар", "Значение": fmt_int(sq["uncheckable_pairs"])},
        {"Метрика": "`evaluable_rate`", "Значение": fmt_pct(sq["evaluable_rate"])},
        {"Метрика": "`pass_rate_all`", "Значение": fmt_pct(sq["pass_rate_all"])},
        {"Метрика": "`pass_rate_evaluable`", "Значение": fmt_pct(sq["pass_rate_evaluable"])},
        {"Метрика": "Средний score проверяемых пар", "Значение": fmt_score(sq["mean_score_evaluable"])},
        {"Метрика": "Средний confidence проверяемых пар", "Значение": fmt_score(sq["mean_confidence_evaluable"])},
    ]

    return md_table(rows)


def build_data_quality_table(artifacts: ArtifactCollection) -> str:
    """Качество сырых характеристик на одной популяции."""
    df = artifacts.get_csv("raw_quality_same_population_table.csv")

    if df is None:
        raw = artifacts.get_json("raw_quality_same_population_table.json")

        if raw is None:
            return "_нет данных_"

        df = pd.DataFrame(raw)

    rows = [
        {
            "Признак": row["field"],
            "Характеристика": row["characteristic_name"],
            "Валидных": fmt_pct(row["valid_share"]),
            "Пропусков": fmt_pct(row["nullish_share"]),
            "Мусор": fmt_pct(row["garbage_share"]),
        }
        for _, row in df.sort_values("valid_share", ascending=False).iterrows()
    ]

    return md_table(rows)


def build_duplicates_table(artifacts: ArtifactCollection) -> str:
    """Дубли карточек каталога."""
    report = artifacts.require_json("catalog_duplicates.json")

    rows = [
        {"Показатель": "Карточек в каталоге", "Значение": fmt_int(report.get("n_cards"))},
        {"Показатель": "Уникальных физических товаров", "Значение": fmt_int(report.get("n_groups"))},
        {"Показатель": "Карточек-дублей", "Значение": fmt_int(report.get("n_duplicated_cards"))},
        {"Показатель": "Доля дублей", "Значение": fmt_pct(report.get("dup_share"))},
        {"Показатель": "Крупнейшая группа", "Значение": fmt_int(report.get("max_group_size"))},
    ]

    body = md_table(rows)

    size_dist = report.get("group_size_distribution", {})

    if size_dist:
        dist_rows = [
            {"Карточек в группе": str(k), "Таких групп": fmt_int(v)}
            for k, v in sorted(size_dist.items(), key=lambda x: int(x[0]))
        ]

        body += "\n\n" + md_table(dist_rows)

    return body


def build_correlation_table(artifacts: ArtifactCollection) -> str:
    """Зависимости между числовыми признаками."""
    payload = artifacts.require_json("numeric_correlation.json")
    findings = payload.get("findings", [])

    if not findings:
        return "_нет данных_"

    rows = [
        {
            "Пара признаков": item["pair"],
            "Spearman": fmt_score(item["spearman_rho"], 3),
            "Интерпретация": item["interpretation"],
        }
        for item in findings
    ]

    return (
        f"{md_table(rows)}\n\n"
        f"Метод: {payload.get('method', 'spearman')}, "
        f"строк с полностью заполненными признаками: "
        f"{fmt_int(payload.get('n_rows_used'))} "
        f"({fmt_pct(payload.get('share_of_catalog'))} каталога)."
    )


def build_tolerances_table(artifacts: ArtifactCollection) -> str:
    """Политики допусков и итоговые значения."""
    df = artifacts.require_csv("final_recommended_tolerances.csv")
    manifest = artifacts.require_manifest()

    rows = []

    for _, row in df.sort_values("field").iterrows():
        rows.append(
            {
                "Признак": row["field"],
                "Тип": row.get("kind", ""),
                "Экспертный": fmt_percent_points(row.get("current_tolerance_percent")),
                "По Юдену": fmt_percent_points(row.get("data_driven_tolerance_percent")),
                "FPR-лимит": fmt_percent_points(row.get("precision_limited_tolerance_fpr_0.20_percent")),
                "Итоговый": fmt_percent_points(row.get("final_recommended_tolerance_percent")),
            }
        )

    tolerances = manifest.get("tolerances_percent") or {}

    manifest_text = ", ".join(
        f"`{field}` = {float(value):g}%"
        for field, value in sorted(tolerances.items())
        if value is not None
    )

    return (
        f"{md_table(rows)}\n\n"
        f"Выбранная политика: `{manifest.get('policy_name', '—')}`, "
        f"fingerprint `{manifest.get('fingerprint', '—')}`. "
        f"Допуски в боевой конфигурации: {manifest_text or '—'}."
    )


def build_policy_table(artifacts: ArtifactCollection) -> str:
    """Сравнение политик на selection-сплите."""
    df = artifacts.require_csv("policy_comparison_selection.csv", index_col=0)

    ru_names = {
        "current_business": "Экспертная",
        "data_driven_youden": "По данным (Юден)",
        "business_safe_floor": "Консервативная",
        "precision_limited_fpr_20": "Ограничение FPR",
    }

    rows = [
        {
            "Политика": ru_names.get(str(name), str(name)),
            "Top-1 Hit Rate": fmt_pct(row.get("top1_hit_rate")),
            "MRR": fmt_score(row.get("mrr")),
            "Precision@3": fmt_pct(row.get("precision@3")),
            "Precision@5": fmt_pct(row.get("precision@5")),
            "AUC": fmt_score(row.get("business_auc")),
        }
        for name, row in df.iterrows()
    ]

    return md_table(rows)


def build_distance_ablation_table(artifacts: ArtifactCollection) -> str:
    """Сравнение метрик близости."""
    df = artifacts.get_csv("distance_metric_ablation_selection.csv", index_col=0)

    if df is None:
        return "_нет данных_"

    ru_names = {
        "distance_cosine": "Косинус по признакам",
        "distance_euclidean": "Евклидово",
        "distance_manhattan": "Манхэттенское",
        "text_cosine_tfidf": "Косинус по названию (TF-IDF)",
    }

    rows = [
        {
            "Метод": ru_names.get(str(name), str(name)),
            "MRR": fmt_score(row.get("mrr")),
            "HitRate@5": fmt_pct(row.get("hitrate@5")),
            "HitRate@10": fmt_pct(row.get("hitrate@10")),
            "Precision@10": fmt_pct(row.get("precision@10")),
        }
        for name, row in df.iterrows()
    ]

    return md_table(rows)


def build_holdout_table(artifacts: ArtifactCollection) -> str:
    """Метрики на holdout: по карточкам и по логическим группам."""
    report = artifacts.require_json("final_holdout_report.json")

    by_id = report["holdout_ranking_metrics"]
    by_group = report.get("holdout_ranking_metrics_dedup", {})

    def row(label: str, key: str, percent: bool = False) -> Dict[str, str]:
        formatter = fmt_pct if percent else fmt_score

        return {
            "Метрика": label,
            "По карточкам": formatter(by_id.get(key)),
            "По группам": formatter(by_group.get(key)),
        }

    rows = [
        row("MRR", "mrr"),
        row("HitRate@1", "hitrate@1", percent=True),
        row("HitRate@5", "hitrate@5", percent=True),
        row("HitRate@10", "hitrate@10", percent=True),
        row("Precision@3", "precision@3", percent=True),
        row("Precision@10", "precision@10", percent=True),
        row("Recall@10", "recall@10", percent=True),
    ]

    summary = report["final_summary"]

    extra = (
        f"\n\nДополнительно на holdout "
        f"({fmt_int(summary['holdout_queries'])} запросов, "
        f"{fmt_int(summary['holdout_true_pairs'])} истинных пар):\n\n"
        f"- Candidate Recall = {fmt_pct(summary['candidate_recall'])}\n"
        f"- Покрытие истинных пар кандидатным слоем = {fmt_pct(summary['true_analog_pair_coverage'])}\n"
        f"- Business Pass Rate = {fmt_pct(summary['business_pass_rate_on_candidates'])}\n"
        f"- Critical Reject Rate = {fmt_pct(summary['critical_reject_rate_on_candidates'])}\n"
        f"- Top-1 Pass Rate = {fmt_pct(summary['top1_pass_rate'])}\n"
    )

    return md_table(rows) + extra


def build_baseline_table(artifacts: ArtifactCollection) -> str:
    """Сравнение итоговой системы с базовыми решениями."""
    report = artifacts.require_json("final_holdout_report.json")
    ours = report["holdout_ranking_metrics"]

    df = artifacts.get_csv("holdout_baseline_comparison.csv", index_col=0)

    rows = []

    if df is not None:
        for name, row in df.iterrows():
            rows.append(
                {
                    "Метод": str(name),
                    "MRR": fmt_score(row.get("mrr")),
                    "HitRate@5": fmt_pct(row.get("hitrate@5")),
                    "HitRate@10": fmt_pct(row.get("hitrate@10")),
                    "Precision@10": fmt_pct(row.get("precision@10")),
                }
            )

    rows.append(
        {
            "Метод": "Гибридная система (итог)",
            "MRR": fmt_score(ours["mrr"]),
            "HitRate@5": fmt_pct(ours["hitrate@5"]),
            "HitRate@10": fmt_pct(ours["hitrate@10"]),
            "Precision@10": fmt_pct(ours["precision@10"]),
        }
    )

    return md_table(rows)


def build_robustness_table(artifacts: ArtifactCollection) -> str:
    """Падение метрик по сценариям возмущений."""
    df = artifacts.get_csv("robustness_retrieval_impact.csv")

    if df is None:
        return "_нет данных_"

    non_baseline = df[df["mode"] != "baseline"]

    if non_baseline.empty:
        return "_нет данных_"

    summary = (
        non_baseline
        .groupby("mode", as_index=False)
        .agg(
            worst_coverage=("coverage_delta_vs_baseline", "min"),
            worst_mrr=("mrr_delta_vs_baseline", "min"),
            mean_coverage=("coverage_delta_vs_baseline", "mean"),
        )
        .sort_values("worst_coverage")
    )

    ru = {
        "positive_noise": "Завышение значений",
        "negative_noise": "Занижение значений",
        "symmetric_noise": "Симметричный шум",
        "missing_noise": "Пропуски",
        "unit_error": "Ошибка единиц измерения",
        "outliers": "Выбросы",
    }

    rows = [
        {
            "Сценарий": ru.get(str(row["mode"]), str(row["mode"])),
            "Худшее падение покрытия": fmt_pct(row["worst_coverage"]),
            "Среднее падение покрытия": fmt_pct(row["mean_coverage"]),
            "Худшее падение MRR": fmt_score(row["worst_mrr"]),
        }
        for _, row in summary.iterrows()
    ]

    return md_table(rows)


def build_code_map_table() -> str:
    """Карта раздел, код, артефакт."""
    rows = [
        {
            "Раздел": "2. Анализ данных",
            "Код": "`notebooks/01_eda.ipynb`, `src/quality.py`",
            "Артефакты": "`metrics/raw_quality_table.json`, `metrics/numeric_correlation.json`",
        },
        {
            "Раздел": "3. Очистка и нормализация",
            "Код": "`notebooks/02_data_cleaning.ipynb`, `src/cleaning.py`, `src/normalization.py`",
            "Артефакты": "`metrics/quality_before_after_same_population.json`",
        },
        {
            "Раздел": "4. Признаки и дедупликация",
            "Код": "`notebooks/03_feature_engineering.ipynb`, `src/features.py`, `src/duplicates.py`",
            "Артефакты": "`features/feature_matrix.parquet`, `metrics/catalog_duplicates.json`",
        },
        {
            "Раздел": "5. Целевой набор и сплиты",
            "Код": "`notebooks/04_split_and_baseline.ipynb`, `src/ground_truth.py`, `src/splits.py`",
            "Артефакты": "`metrics/ground_truth_contract.json`, `splits/query_split_v1.json`",
        },
        {
            "Раздел": "6. Калибровка допусков",
            "Код": "`notebooks/05_calibration_and_policy_selection.ipynb`, `src/tolerance_calibration.py`",
            "Артефакты": "`metrics/final_recommended_tolerances.csv`, `models/final_pipeline_manifest.json`",
        },
        {
            "Раздел": "7. Holdout и робастность",
            "Код": "`notebooks/06_final_holdout.ipynb`, `notebooks/07_robustness_and_expert_sample.ipynb`, `src/evaluation.py`, `src/robustness.py`",
            "Артефакты": "`metrics/final_holdout_report.json`, `metrics/robustness_retrieval_impact.csv`",
        },
        {
            "Раздел": "8. REST API",
            "Код": "`src/api.py`, `src/service.py`",
            "Артефакты": "`models/final_pipeline_manifest.json`",
        },
    ]

    return md_table(rows)


def build_theme_match_table() -> str:
    """Соответствие результата утверждённой теме диплома."""
    rows = [
        {"Блок темы": "Парсинг и нормализация данных", "Статус": "Реализовано", "Где": "`01_eda`, `02_data_cleaning`, `src/normalization.py`"},
        {"Блок темы": "Параметризатор: числовые признаки", "Статус": "Реализовано", "Где": "`src/normalization.py`"},
        {"Блок темы": "Параметризатор: категории", "Статус": "Реализовано", "Где": "Словари синонимов и RAL-коды в `src/normalization.py`"},
        {"Блок темы": "Параметризатор: бренд и серия", "Статус": "Отложено", "Где": "Требуется внешний справочник брендов"},
        {"Блок темы": "Сравнение названий", "Статус": "Реализовано", "Где": "TF-IDF в `src/features.py`"},
        {"Блок темы": "Сравнение характеристик", "Статус": "Реализовано", "Где": "`src/scoring.py`, `src/retrieval.py`"},
        {"Блок темы": "Евклидово и манхэттенское расстояния", "Статус": "Реализовано и сравнено", "Где": "`src/distance.py`, ablation в `04_split_and_baseline`"},
        {"Блок темы": "Гибридный подход", "Статус": "Реализовано", "Где": "Веса фиксируются в манифестах"},
        {"Блок темы": "Analogs как эталон разметки", "Статус": "Опровергнуто", "Где": "`evaluable_rate` ниже порога, источник переведён в слабый"},
        {"Блок темы": "Метрики Precision@K, Recall@K, MRR", "Статус": "Реализовано", "Где": "`src/retrieval.py`, `src/evaluation.py`"},
        {"Блок темы": "Экспертная оценка аналогов", "Статус": "Выборка сформирована", "Где": "`reports/expert_analog_review_sample.csv`"},
        {"Блок темы": "REST API подбора аналогов", "Статус": "Реализовано, есть BI-дашборд", "Где": "`src/api.py`, `src/dashboard.py`"},
    ]

    return md_table(rows)


# --------------------------------------------------------------------------
# Сборка контекста
# --------------------------------------------------------------------------

def collect_pzdp_context(artifacts: ArtifactCollection) -> Dict[str, Any]:
    """Собирает все подстановки для шаблона ПЗДП."""
    holdout = artifacts.require_json("final_holdout_report.json")
    manifest = artifacts.require_manifest()
    contract = artifacts.require_json("ground_truth_contract.json")
    source_quality = artifacts.require_json("analogs_source_quality.json")

    duplicates = artifacts.get_json("catalog_duplicates.json") or {}
    cleaning_summary = artifacts.get_json("cleaning_summary.json") or {}

    summary = holdout["final_summary"]
    weights = manifest.get("retrieval_weights", {})
    sq = source_quality.get("source_quality_metrics", {})

    return {
        # Таблицы
        "tbl_split": build_split_table(artifacts),
        "tbl_data_quality": build_data_quality_table(artifacts),
        "tbl_duplicates": build_duplicates_table(artifacts),
        "tbl_correlation": build_correlation_table(artifacts),
        "tbl_source_quality": build_source_quality_table(artifacts),
        "tbl_tolerances": build_tolerances_table(artifacts),
        "tbl_policy": build_policy_table(artifacts),
        "tbl_distance_ablation": build_distance_ablation_table(artifacts),
        "tbl_holdout": build_holdout_table(artifacts),
        "tbl_baseline": build_baseline_table(artifacts),
        "tbl_robustness": build_robustness_table(artifacts),
        "tbl_code_map": build_code_map_table(),
        "tbl_theme_match": build_theme_match_table(),

        # Данные
        "catalog_raw_records": fmt_int(cleaning_summary.get("raw_records")),
        "catalog_core_rows": fmt_int(cleaning_summary.get("core_rows")),
        "catalog_physical_products": fmt_int(duplicates.get("n_groups")),
        "catalog_duplicate_share": fmt_pct(duplicates.get("dup_share")),

        # Идентификаторы конфигурации
        "gt_variant": str(contract.get("gt_variant", "—")),
        "selected_mode": str(contract.get("selected_mode", "—")),
        "manifest_policy": str(manifest.get("policy_name", "—")),
        "manifest_fingerprint": str(manifest.get("fingerprint", "—")),
        "split_fingerprint": str(
            (artifacts.get_json("canonical_split_summary.json") or {}).get(
                "split_fingerprint", "—"
            )
        ),

        # Веса retrieval
        "w_text": fmt_score(weights.get("text"), 2),
        "w_business": fmt_score(weights.get("business"), 2),
        "w_core_presence": fmt_score(weights.get("core_presence"), 2),
        "w_critical_penalty": fmt_score(weights.get("critical_penalty"), 2),

        # Качество источника
        "full_pairs": fmt_int(sq.get("total_pairs")),
        "evaluable_pairs": fmt_int(sq.get("evaluable_pairs")),
        "evaluable_rate": fmt_pct(sq.get("evaluable_rate")),
        "pass_rate_all": fmt_pct(sq.get("pass_rate_all")),
        "pass_rate_evaluable": fmt_pct(sq.get("pass_rate_evaluable")),

        # Holdout
        "m_holdout_queries": fmt_int(summary.get("holdout_queries")),
        "m_holdout_pairs": fmt_int(summary.get("holdout_true_pairs")),
        "m_mrr": fmt_score(summary.get("mrr")),
        "m_hitrate1": fmt_pct(summary.get("hitrate@1")),
        "m_hitrate5": fmt_pct(summary.get("hitrate@5")),
        "m_hitrate10": fmt_pct(summary.get("hitrate@10")),
        "m_mrr_dedup": fmt_score(summary.get("mrr_dedup")),
        "m_hitrate10_dedup": fmt_pct(summary.get("hitrate@10_dedup")),
        "m_precision3": fmt_pct(summary.get("precision@3")),
        "m_precision10": fmt_pct(summary.get("precision@10")),
        "m_recall10": fmt_pct(summary.get("recall@10")),
        "m_candidate_recall": fmt_pct(summary.get("candidate_recall")),
        "m_pair_coverage": fmt_pct(summary.get("true_analog_pair_coverage")),
        "m_pass_rate": fmt_pct(summary.get("business_pass_rate_on_candidates")),
        "m_critical_reject": fmt_pct(summary.get("critical_reject_rate_on_candidates")),
        "m_top1_pass": fmt_pct(summary.get("top1_pass_rate")),
        "m_parity_match_rate": fmt_pct(summary.get("parity_match_rate"), 2),
    }