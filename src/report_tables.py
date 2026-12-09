from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

import pandas as pd

from src.duplicates import DUPLICATE_REPORT_SCOPES


CANONICAL_EXAMPLES_MAX_ROWS = 6
DATA_IMPROVEMENT_MAX_ROWS = 8

DATA_IMPROVEMENT_FIELDS = [
    "cooling_power_kw",
    "heating_power_kw",
    "area_m2",
    "noise_indoor_db",
    "min_operating_temp_c",
    "color_inner_body",
    "refrigerant",
    "energy_class",
]

DATA_IMPROVEMENT_BOOL_FIELDS = ["is_inverter", "has_wifi_module", "has_wifi_app_control"]

NON_TOLERANCE_FIELDS_NOTE = (
    "По признакам `is_inverter`, `has_wifi_module`, `has_wifi_app_control`, "
    "`color_inner_body`, `refrigerant`, `energy_class` процентный допуск не "
    "применяется: сравнение идёт по строгому совпадению канонического значения."
)


REQUIRED_ARTIFACTS: List[Dict[str, str]] = [
    {"name": "raw_quality_table.json", "dir": "metrics", "notebook": "01_eda"},
    {"name": "numeric_correlation.json", "dir": "metrics", "notebook": "01_eda"},
    {"name": "catalog_duplicates.json", "dir": "metrics", "notebook": "01_eda"},

    {"name": "raw_quality_same_population_table.csv", "dir": "reports", "notebook": "02_data_cleaning"},
    {"name": "cleaning_summary.json", "dir": "metrics", "notebook": "02_data_cleaning"},
    {"name": "data_canonicalization_table.csv", "dir": "reports", "notebook": "02_data_cleaning"},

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
    {"name": "deployment_coverage_estimate.json", "dir": "metrics", "notebook": "06_final_holdout"},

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

DUPLICATE_SOURCE_PREFERENCE = [
    "cleaning_duplicate_stats.json",
    "catalog_duplicates.json",
]

REQUIRED_HOLDOUT_SUMMARY_KEYS = [
    "holdout_queries",
    "holdout_true_pairs",
    "candidate_recall",
    "true_analog_pair_coverage",
    "business_pass_rate_on_candidates",
    "critical_reject_rate_on_candidates",
    "top1_by_score_pass_rate",
]

REQUIRED_CONTRACT_KEYS = [
    "gt_variant",
    "selected_mode",
    "full_pairs",
    "evaluable_pairs",
]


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


def _require_keys(payload: Dict[str, Any], keys: Iterable[str], context: str) -> None:
    """
    Явная проверка схемы артефакта.
    """
    if not isinstance(payload, dict):
        raise TypeError(f"Артефакт {context} должен быть словарём, получен {type(payload)}")

    missing = [key for key in keys if key not in payload]

    if missing:
        raise KeyError(
            f"В артефакте {context} нет обязательных ключей: {missing}.\n"
            f"Присутствуют: {sorted(payload.keys())}.\n"
            "Это расхождение схемы между ноутбуком-производителем и сборщиком ПЗДП."
        )


class ArtifactCollection:
    """Доступ к артефактам проекта."""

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

    def _missing_artifact_message(self, name: str) -> str:
        return (
            f"Не найден артефакт '{name}'. "
            f"Искал в {self.root} и подпапках {', '.join(self.search_dirs)}.\n"
            "Запусти ноутбуки по порядку: 01 -> 07, затем собери ПЗДП."
        )

    def require_json(self, name: str) -> Any:
        """JSON с понятной ошибкой, если артефакта нет."""
        path = self.resolve(name)

        if path is None:
            raise FileNotFoundError(self._missing_artifact_message(name))

        data = load_json(path)

        if data is None:
            raise ValueError(f"Артефакт '{path}' не читается как JSON")

        return data

    def require_csv(self, name: str, **kwargs) -> pd.DataFrame:
        """CSV с понятной ошибкой, если артефакта нет."""
        path = self.resolve(name)

        if path is None:
            raise FileNotFoundError(self._missing_artifact_message(name))

        data = load_csv(path, **kwargs)

        if data is None:
            raise ValueError(f"Артефакт '{path}' не читается как CSV")

        return data

    def require_manifest(self) -> Dict[str, Any]:
        """Манифест боевой конфигурации."""
        manifest = self.require_json("final_pipeline_manifest.json")

        _require_keys(
            manifest,
            ["policy_name", "fingerprint", "split_fingerprint", "tolerances_percent"],
            "models/final_pipeline_manifest.json",
        )

        return manifest


def check_artifacts(
    artifacts: ArtifactCollection,
    strict: bool = True,
) -> List[str]:
    """Проверяет наличие обязательных артефактов."""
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


def find_placeholders(text: str) -> List[str]:
    """Все плейсхолдеры @@key@@ в тексте."""
    return sorted(set(PLACEHOLDER_RE.findall(text)))


def _escape_cell(value: Any) -> str:
    """Экранирует значение для markdown-таблицы."""
    text = "" if value is None else str(value)

    return text.replace("|", "\\|").replace("\n", " ").strip()


def md_table(rows: List[Dict[str, Any]]) -> str:
    """Markdown-таблица из списка словарей."""
    if not rows:
        return "_нет данных_"

    headers = [_escape_cell(header) for header in rows[0].keys()]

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
    """Гарантирует пустые строки вокруг markdown-таблиц."""
    lines = text.splitlines()
    result: List[str] = []

    for line in lines:
        is_table_line = bool(TABLE_LINE_RE.match(line))
        prev_is_table_line = bool(result) and bool(TABLE_LINE_RE.match(result[-1]))

        if is_table_line and not prev_is_table_line and result and result[-1].strip():
            result.append("")

        result.append(line)

        if is_table_line and prev_is_table_line:
            continue

        if not is_table_line and prev_is_table_line:
            result.append("")

    normalized = re.sub(r"\n{3,}", "\n\n", "\n".join(result))

    return normalized


def render_pzdp_template(template: str, context: Dict[str, Any]) -> str:
    """Подставляет контекст в шаблон ПЗДП."""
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
    """
    Оценка числа страниц.
    """
    return len(markdown_text) / chars_per_page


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


def _fmt_pct_or_dash(value: Any, digits: int = 1) -> str:
    """Проценты с явным标志 отсутствия допуска."""
    if value is None:
        return "не применяется"

    try:
        if pd.isna(value):
            return "не применяется"
    except Exception:
        return "не применяется"

    return fmt_percent_points(value, digits)


def build_split_table(artifacts: ArtifactCollection) -> str:
    """Разбиение выборок и описание целевого набора."""
    summary = artifacts.require_json("canonical_split_summary.json")
    contract = artifacts.require_json("ground_truth_contract.json")

    _require_keys(
        summary,
        ["split_stats", "universe_queries", "split_fingerprint", "split_version"],
        "metrics/canonical_split_summary.json",
    )
    _require_keys(contract, REQUIRED_CONTRACT_KEYS, "metrics/ground_truth_contract.json")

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
    payload = artifacts.require_json("analogs_source_quality.json")
    sq = payload["source_quality_metrics"]

    _require_keys(
        sq,
        [
            "total_pairs",
            "evaluable_pairs",
            "uncheckable_pairs",
            "evaluable_rate",
            "uncheckable_rate",
            "pass_rate_all",
            "pass_rate_evaluable",
            "mean_score_evaluable",
            "mean_confidence_evaluable",
        ],
        "metrics/analogs_source_quality.json::source_quality_metrics",
    )

    rows = [
        {"Метрика": "Всего пар `Analogs`", "Значение": fmt_int(sq["total_pairs"])},
        {"Метрика": "Технически проверяемых пар", "Значение": fmt_int(sq["evaluable_pairs"])},
        {"Метрика": "Непроверяемых пар", "Значение": fmt_int(sq["uncheckable_pairs"])},
        {"Метрика": "`evaluable_rate`", "Значение": fmt_pct(sq["evaluable_rate"])},
        {"Метрика": "`uncheckable_rate`", "Значение": fmt_pct(sq["uncheckable_rate"])},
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


def load_duplicate_report(artifacts: ArtifactCollection) -> Dict[str, Any]:
    """
    Берёт сводку по дублям, отдавая приоритет сводке по целевой категории.
    """
    for name in DUPLICATE_SOURCE_PREFERENCE:
        report = artifacts.get_json(name)

        if isinstance(report, dict) and report:
            report = dict(report)
            report.setdefault(
                "scope",
                "target_category" if "cleaning" in name else "full_catalog",
            )
            report["_source_file"] = name

            return report

    return {}


def build_duplicates_table(artifacts: ArtifactCollection) -> str:
    """Дубли карточек: отдельно по целевой категории и по всему каталогу."""
    catalog_report = artifacts.require_json("catalog_duplicates.json")

    _require_keys(
        catalog_report,
        ["n_cards", "n_groups", "dup_share", "group_size_distribution"],
        "metrics/catalog_duplicates.json",
    )

    category_report = load_duplicate_report(artifacts)

    scope_catalog = DUPLICATE_REPORT_SCOPES.get(
        catalog_report.get("scope", "full_catalog"),
        catalog_report.get("scope_label", "Весь каталог"),
    )

    scope_category = DUPLICATE_REPORT_SCOPES.get(
        category_report.get("scope", "target_category"),
        category_report.get("scope_label", "Целевая категория"),
    )

    def row(label: str, key: str, formatter=fmt_int) -> Dict[str, str]:
        return {"Показатель": label, "Значение": formatter(category_report.get(key))}

    rows = [
        row("Карточек в наборе", "n_cards"),
        row("Уникальных физических товаров", "n_groups"),
        row("Групп, где больше одной карточки", "n_duplicated_groups"),
        row("Карточек, входящих в группы-дубли", "n_duplicated_cards"),
        row("Одиночных групп", "n_singleton_groups"),
        row("Крупнейшая группа", "max_group_size"),
        row("Доля дублей", "dup_share", fmt_pct),
    ]

    body = (
        f"**Популяция отчёта:** {scope_category}.\n\n"
        + md_table(rows)
    )

    if category_report:
        body += (
            "\n\nSource: `"
            + str(category_report.get("_source_file", DUPLICATE_SOURCE_PREFERENCE[0]))
            + "`"
        )

    body += (
        f"\n\nДля сравнения, по всему каталогу до фильтрации "
        f"({scope_catalog.lower()}): {fmt_int(catalog_report.get('n_cards'))} карточек, "
        f"{fmt_int(catalog_report.get('n_groups'))} уникальных товаров, "
        f"доля дублей {fmt_pct(catalog_report.get('dup_share'))}."
    )

    size_dist = category_report.get("group_size_distribution") or {}

    if size_dist:
        dist_rows = [
            {
                "Карточек в группе": str(key),
                "Таких групп": fmt_int(value),
            }
            for key, value in sorted(size_dist.items(), key=lambda item: int(item[0]))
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
    """
    Политика допусков: только признаки, к которым допуск применим.
    """
    df = artifacts.require_csv("final_recommended_tolerances.csv")
    manifest = artifacts.require_manifest()

    has_applies_flag = "tolerance_applies" in df.columns

    if has_applies_flag:
        applicable = df[df["tolerance_applies"].astype(bool)]
        not_applicable = df[~df["tolerance_applies"].astype(bool)]
    else:
        applicable = df
        not_applicable = df.iloc[0:0]

    rows = []

    for _, row in applicable.sort_values("field").iterrows():
        rows.append(
            {
                "Признак": row["field"],
                "Тип": row.get("kind", ""),
                "Экспертный": _fmt_pct_or_dash(row.get("current_tolerance_percent")),
                "По Юдену": _fmt_pct_or_dash(row.get("data_driven_tolerance_percent")),
                "Итоговый": (
                    _fmt_pct_or_dash(row.get("final_recommended_tolerance_percent"))
                ),
            }
        )

    body = md_table(rows)

    if not not_applicable.empty:
        skipped_fields = ", ".join(f"`{f}`" for f in sorted(not_applicable["field"]))

        body += (
            f"\n\n{NON_TOLERANCE_FIELDS_NOTE} Перечень: {skipped_fields}. "
            f"Полная таблица со всеми политиками: "
            f"`metrics/tolerance_summary_extended.csv`."
        )

    tolerances = manifest.get("tolerances_percent") or {}

    manifest_text = ", ".join(
        f"`{field}` = {float(value):g}%"
        for field, value in sorted(tolerances.items())
        if value is not None
    )

    body += (
        f"\n\nВыбранная политика: `{manifest.get('policy_name', '—')}`, "
        f"fingerprint `{manifest.get('fingerprint', '—')}`. "
        f"Допуски в боевой конфигурации: {manifest_text or '—'}."
    )

    return body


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

    body = md_table(rows)

    best = artifacts.get_json("best_policy_selection.json") or {}

    if best.get("best_policy"):
        target = best.get("precision3_target")

        body += (
            f"\n\nПравило выбора: `{best.get('selection_rule', '—')}`. "
            f"Целевой ориентир Precision@3 = {fmt_pct(target) if target is not None else '—'} "
            f"не достигнут ни одной политикой, поэтому выбор сделан по максимуму Top-1 Hit Rate. "
            f"Итог: `{best['best_policy']}`."
        )

    return body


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

    _require_keys(
        report,
        ["holdout_ranking_metrics", "final_summary"],
        "metrics/final_holdout_report.json",
    )

    summary = report["final_summary"]

    _require_keys(summary, REQUIRED_HOLDOUT_SUMMARY_KEYS, "final_holdout_report.json::final_summary")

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

    extra = (
        f"\n\nДополнительно на holdout "
        f"({fmt_int(summary['holdout_queries'])} запросов, "
        f"{fmt_int(summary['holdout_true_pairs'])} истинных пар):\n\n"
        f"- Candidate Recall = {fmt_pct(summary['candidate_recall'])}\n"
        f"- Покрытие истинных пар кандидатным слоем = {fmt_pct(summary['true_analog_pair_coverage'])}\n"
        f"- Business Pass Rate = {fmt_pct(summary['business_pass_rate_on_candidates'])}\n"
        f"- Critical Reject Rate = {fmt_pct(summary['critical_reject_rate_on_candidates'])}\n"
        f"- Top-1 Pass Rate = {fmt_pct(summary['top1_by_score_pass_rate'])}\n"
    )

    dedup_note = ""

    if by_group:
        dedup_note = (
            "\n\nКолонка «по карточкам» соответствует выдаче без дедупликации, "
            "колонка «по группам» — с оставлением одной карточки на логический дубль."
        )

    return md_table(rows) + extra + dedup_note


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
            mean_mrr=("mrr_delta_vs_baseline", "mean"),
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
            "Δ MRR (худшая)": fmt_score(row["worst_mrr"]),
            "Δ MRR (средняя)": fmt_score(row["mean_mrr"]),
        }
        for _, row in summary.iterrows()
    ]

    return (
        md_table(rows)
        + "\n\nПокрытие — детерминированная величина и основной содержательный сигнал. "
          "Δ MRR на выборке робастности не имеет доверительного интервала и не трактуется как тренд."
    )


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
            "Артефакты": "`metrics/quality_before_after_same_population.json`, "
                         "`reports/data_canonicalization_table.csv`",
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
            "Код": "`notebooks/06_final_holdout.ipynb`, `notebooks/07_robustness_and_expert_sample.ipynb`, "
                   "`src/evaluation.py`, `src/robustness.py`",
            "Артефакты": "`metrics/final_holdout_report.json`, `metrics/robustness_retrieval_impact.csv`",
        },
        {
            "Раздел": "9. REST API",
            "Код": "`src/api.py`, `src/service.py`, `src/pipeline.py`",
            "Артефакты": "`models/final_pipeline_manifest.json`",
        },
    ]

    return md_table(rows)


def build_theme_match_table() -> str:
    """
    Соответствие результата утверждённой теме.
    """
    rows = [
        {
            "Блок темы": "1. Парсинг и нормализация данных",
            "Статус": "Реализовано",
            "Где": "`01_eda`, `02_data_cleaning`, `src/normalization.py`",
        },
        {
            "Блок темы": "2. Параметризатор: единый вектор признаков",
            "Статус": "Реализовано; бренд — упрощённо, серия — отложена",
            "Где": (
                "`src/normalization.py`: числовые признаки, unit-aware парсер мощности, "
                "словари синонимов и разбор RAL-кодов, `extract_brand_like` "
                "(первый значимый токен названия, внешний справочник не подключён)"
            ),
        },
        {
            "Блок темы": "3. Сравнение названий и характеристик",
            "Статус": "Реализовано",
            "Где": (
                "TF-IDF в `src/features.py`, параметрический скоринг в `src/scoring.py`, "
                "retrieval в `src/retrieval.py`; вклад текстового слоя измерен в ablation"
            ),
        },
        {
            "Блок темы": "3. Евклидово и манхэттенское расстояния",
            "Статус": "Реализовано и сравнено",
            "Где": "`src/distance.py`, ablation метрик в `04_split_and_baseline`",
        },
        {
            "Блок темы": "3. Гибридный подход",
            "Статус": "Реализовано",
            "Где": "Веса зафиксированы в `models/final_pipeline_manifest.json`",
        },
        {
            "Блок темы": "4. Analogs как эталон разметки",
            "Статус": "Опровергнуто с обоснованием",
            "Где": (
                "`evaluable_rate` ниже порога; поле переведено в positive-сигнал "
                "при калибровке, но не признаётся эталоном качества"
            ),
        },
        {
            "Блок темы": "4. Метрики, экспертная оценка, A/B",
            "Статус": "Метрики реализованы; выборка сформирована; A/B отложен",
            "Где": (
                "`src/retrieval.py`, `src/evaluation.py`, метрики по логическим группам; "
                "`reports/expert_analog_review_sample.csv`; A/B требует трафика магазина"
            ),
        },
        {
            "Блок темы": "5. REST API подбора аналогов",
            "Статус": "Реализовано, есть BI-дашборд",
            "Где": "`src/api.py`, `src/dashboard.py`, `src/pipeline.py`",
        },
    ]

    return md_table(rows)

def _distance_matrix_mb(duplicates_report: Dict[str, Any]) -> str:
    """
    Размер плотной матрицы расстояний во float32, МБ.
    """
    n_cards = int(duplicates_report.get("n_cards") or 0)

    if not n_cards:
        return "—"

    size_mb = n_cards ** 2 * 4 / 1024 / 1024

    return f"{size_mb:.0f}"

def collect_pzdp_context(artifacts: ArtifactCollection) -> Dict[str, Any]:
    """Собирает все подстановки для шаблона ПЗДП."""
    holdout = artifacts.require_json("final_holdout_report.json")
    manifest = artifacts.require_manifest()
    contract = artifacts.require_json("ground_truth_contract.json")
    source_quality = artifacts.require_json("analogs_source_quality.json")

    duplicates = artifacts.get_json("catalog_duplicates.json") or {}
    duplicates_category = load_duplicate_report(artifacts) or {}
    cleaning_summary = artifacts.get_json("cleaning_summary.json") or {}
    split_summary = artifacts.get_json("canonical_split_summary.json") or {}

    _require_keys(contract, REQUIRED_CONTRACT_KEYS, "metrics/ground_truth_contract.json")

    summary = holdout["final_summary"]

    _require_keys(summary, REQUIRED_HOLDOUT_SUMMARY_KEYS, "final_holdout_report.json::final_summary")

    weights = manifest.get("retrieval_weights", {})
    sq = source_quality.get("source_quality_metrics", {})

    return {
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
        "tbl_data_improvement": build_data_improvement_table(artifacts),
        "tbl_canonical_examples": build_canonicalization_examples_table(artifacts),
        "tbl_deployment": build_deployment_table(artifacts),
        "tbl_annotating_plan": build_annotating_plan_table(artifacts),

        "distance_matrix_mb": _distance_matrix_mb(duplicates_category),

        "catalog_raw_records": fmt_int(cleaning_summary.get("raw_records")),
        "catalog_core_rows": fmt_int(cleaning_summary.get("core_rows")),
        "catalog_physical_products": fmt_int(duplicates_category.get("n_groups")),
        "catalog_duplicated_cards": fmt_int(duplicates_category.get("n_duplicated_cards")),
        "catalog_duplicate_share": fmt_pct(duplicates_category.get("dup_share")),
        "catalog_catalog_groups": fmt_int(duplicates.get("n_groups")),

        "gt_variant": str(contract.get("gt_variant", "—")),
        "selected_mode": str(contract.get("selected_mode", "—")),
        "manifest_policy": str(manifest.get("policy_name", "—")),
        "manifest_fingerprint": str(manifest.get("fingerprint", "—")),
        "split_fingerprint": str(split_summary.get("split_fingerprint", "—")),

        "w_text": fmt_score(weights.get("text"), 2),
        "w_business": fmt_score(weights.get("business"), 2),
        "w_core_presence": fmt_score(weights.get("core_presence"), 2),
        "w_critical_penalty": fmt_score(weights.get("critical_penalty"), 2),

        "full_pairs": fmt_int(sq.get("total_pairs")),
        "evaluable_pairs": fmt_int(sq.get("evaluable_pairs")),
        "evaluable_rate": fmt_pct(sq.get("evaluable_rate")),
        "pass_rate_all": fmt_pct(sq.get("pass_rate_all")),
        "pass_rate_evaluable": fmt_pct(sq.get("pass_rate_evaluable")),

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
        "m_top1_by_score_pass": fmt_pct(summary.get("top1_by_score_pass_rate")),
        "m_top1_pass": fmt_pct(summary.get("top1_by_score_pass_rate")),
        "m_parity_match_rate": fmt_pct(summary.get("parity_match_rate"), 2),

        "metric_definitions": (
            "`top1_by_score_pass_rate` — доля запросов, у которых кандидат с "
            "максимальным бизнес-скором прошёл порог 0.60. Это метрика "
            "бизнес-валидности, а не попадания в истинный аналог: попадание "
            "измеряется в `hitrate@1`."
        ),

        "dep_products_without_analogs": fmt_int(
            (holdout.get("deployment_coverage") or {}).get("products_without_analogs_total")
        ),
        "dep_coverage_rate": fmt_pct(
            (holdout.get("deployment_coverage") or {}).get("coverage_rate")
        ),
        "dep_extrapolated": fmt_int(
            (holdout.get("deployment_coverage") or {}).get("extrapolated_products_covered")
        ),
    }


def build_data_improvement_table(artifacts: ArtifactCollection) -> str:
    """
    Что именно улучшила нормализация.
    """
    df = artifacts.get_csv("data_canonicalization_table.csv")

    if df is None:
        raw = artifacts.get_json("data_canonicalization_table.json")

        if raw is None:
            return "_нет данных_"

        df = pd.DataFrame(raw)

    if df.empty:
        return "_нет данных_"

    df = df.copy()

    def pick(fields: List[str]) -> pd.DataFrame:
        return df[df["field"].isin(fields)]

    visible = pick(DATA_IMPROVEMENT_FIELDS)
    hidden_bools = pick(DATA_IMPROVEMENT_BOOL_FIELDS)

    rows = [
        {
            "Признак": row["field"],
            "Тип": row.get("kind", ""),
            "Разных сырых написаний": fmt_int(row["n_raw_distinct"]),
            "Канонических значений": fmt_int(row["n_clean_distinct"]),
            "Сжатие": fmt_score(row["compression_ratio"], 3),
            "Приведено единиц": fmt_int(row["n_unit_normalized"]),
            "Изменено значений": fmt_pct(row["share_changed"]),
        }
        for _, row in visible.iterrows()
    ]

    body = md_table(rows)

    total_changed = int(df["n_changed"].sum()) if "n_changed" in df.columns else 0
    total_unit = int(df["n_unit_normalized"].sum()) if "n_unit_normalized" in df.columns else 0

    body += (
        f"\n\nИтого нормализация изменила **{fmt_int(total_changed)}** значений, "
        f"из них {fmt_int(total_unit)} — приведением единиц измерения. "
        f"Сравнение выполнено регистронезависимо, поэтому в счёт не попадают "
        f"чисто косметические различия в регистре."
    )

    if not hidden_bools.empty:
        bool_bits = ", ".join(
            f"`{row['field']}` — {fmt_pct(row['share_changed'])}"
            for _, row in hidden_bools.iterrows()
        )

        body += (
            f"\n\nПо булевым признакам ({bool_bits}) нормализация изменила "
            f"до 100% значений: часть состояний была приведена к `True`/`False`, "
            f"часть — к `None`. Полная таблица: "
            f"`reports/data_canonicalization_table.csv`."
        )

    return body



def build_canonicalization_examples_table(artifacts: ArtifactCollection) -> str:
    """Примеры канонизации: сырое значение → каноническое."""
    df = artifacts.get_csv("data_canonicalization_examples.csv")

    if df is None or df.empty:
        return "_нет данных_"

    df = df.copy()
    raw = df["raw_value"].astype(str).str.strip()
    canonical = df["canonical_values"].astype(str).str.strip()
    changed = df[raw.str.lower() != canonical.str.lower()].copy()
    if changed.empty:
        return "_нет данных_"
    changed["_raw_len"] = changed["raw_value"].astype(str).str.len()
    best_per_field = (
        changed.sort_values("_raw_len", ascending=False)
        .groupby("field", as_index=False, sort=False)
        .first()
    )
    best_per_field = best_per_field.sort_values("n_total", ascending=False)
    rows = [
        {
            "Признак": row["field"],
            "Сырое значение": str(row["raw_value"])[:60],
            "Каноническое": str(row["canonical_values"])[:80],
            "Число записей": fmt_int(row["n_total"]),
        }
        for _, row in best_per_field.head(CANONICAL_EXAMPLES_MAX_ROWS).iterrows()
    ]
    body = md_table(rows)

    body += (
        "\n\nВ таблице — по одному примеру на признак, где канонизация "
        "реально изменила значение. Полная версия сгруппированных примеров: "
        "`reports/data_canonicalization_examples.csv`."
    )
    return body


def build_deployment_table(artifacts: ArtifactCollection) -> str:
    """Область применения: сколько товаров без аналогов система может снабдить."""
    report = artifacts.require_json("deployment_coverage_estimate.json")

    _require_keys(
        report,
        [
            "products_without_analogs_total",
            "sampled",
            "coverage_rate",
            "extrapolated_products_covered",
        ],
        "metrics/deployment_coverage_estimate.json",
    )

    rows = [
        {
            "Показатель": "Товаров без заполненного `Analogs`",
            "Значение": fmt_int(report.get("products_without_analogs_total")),
        },
        {
            "Показатель": "Доля каталога",
            "Значение": fmt_pct(report.get("share_of_catalog_without_analogs")),
        },
        {
            "Показатель": "Проверено товаров (выборка)",
            "Значение": fmt_int(report.get("sampled")),
        },
        {
            "Показатель": "Получили хотя бы один аналог",
            "Значение": fmt_int(report.get("got_at_least_one_analog")),
        },
        {
            "Показатель": "Покрытие по выборке",
            "Значение": fmt_pct(report.get("coverage_rate")),
        },
        {
            "Показатель": "Среднее число аналогов на товар",
            "Значение": fmt_score(report.get("mean_n_analogs"), 1),
        },
        {
            "Показатель": "Экстраполяция на каталог",
            "Значение": fmt_int(report.get("extrapolated_products_covered")),
        },
    ]

    body = md_table(rows)

    body += (
        f"\n\nОценка получена при пороге бизнес-скора "
        f"`min_score = {float(report.get('min_score_threshold', 0.6)):.2f}` "
        f"и политике `{report.get('policy_name', '—')}`. "
        f"Покрытие по выборке из {fmt_int(report.get('sampled'))} товаров "
        f"экстраполировано на все "
        f"{fmt_int(report.get('products_without_analogs_total'))} товаров без аналогов."
    )

    return body

ANNOTATION_CANDIDATES_PER_PRODUCT = 5
ANNOTATION_SECONDS_PER_PRODUCT = 90
WORKING_HOURS_PER_DAY = 6
CONFIRMATION_SCENARIOS = (0.30, 0.50, 0.70)


def build_annotating_plan_table(artifacts: ArtifactCollection) -> str:
    """
    План разметки товаров без аналогов: объём, трудоёмкость, результат.
    """
    report = artifacts.require_json("deployment_coverage_estimate.json")

    _require_keys(
        report,
        [
            "products_without_analogs_total",
            "sampled",
            "coverage_rate",
            "extrapolated_products_covered",
        ],
        "metrics/deployment_coverage_estimate.json",
    )

    n_products = int(report.get("products_without_analogs_total") or 0)
    n_candidates = ANNOTATION_CANDIDATES_PER_PRODUCT

    total_pairs = n_products * n_candidates
    total_hours = n_products * ANNOTATION_SECONDS_PER_PRODUCT / 3600.0
    total_days = total_hours / WORKING_HOURS_PER_DAY

    from src.ground_truth import get_ground_truth_contract

    try:
        contract = get_ground_truth_contract(artifacts.root)
        current_queries = int(contract.get("evaluable_queries") or 0)
    except Exception:
        current_queries = 0

    growth_text = "—"

    if current_queries:
        projected = current_queries + n_products
        growth_pct = (projected - current_queries) / current_queries * 100.0
        growth_text = (
            f"{fmt_int(current_queries)} → {fmt_int(projected)} "
            f"запросов (+{growth_pct:.1f} %)"
        )

    confirmed_text = " / ".join(
        fmt_int(int(total_pairs * scenario))
        for scenario in CONFIRMATION_SCENARIOS
    )

    rows = [
        {
            "Показатель": "Товаров без аналогов",
            "Значение": fmt_int(n_products),
        },
        {
            "Показатель": "Пар к разметке",
            "Значение": (
                f"{fmt_int(total_pairs)} "
                f"({fmt_int(n_products)} × {n_candidates} кандидатов)"
            ),
        },
        {
            "Показатель": "Оценка трудоёмкости",
            "Значение": (
                f"~{total_hours:.0f} ч ≈ {total_days:.0f} рабочих дней "
                f"(при {ANNOTATION_SECONDS_PER_PRODUCT} с на товар)"
            ),
        },
        {
            "Показатель": "Подтверждённых пар при конверсии 30 / 50 / 70 %",
            "Значение": confirmed_text,
        },
        {
            "Показатель": "Ground truth: было → станет",
            "Значение": growth_text,
        },
        {
            "Показатель": "Что даёт",
            "Значение": (
                "Честный Precision@K и пересчёт индекса Юдена вне "
                "circular-разметки"
            ),
        },
        {
            "Показатель": "Чего не даёт",
            "Значение": (
                "Несмещённой оценки: эксперт видит только найденных "
                "системой кандидатов"
            ),
        },
    ]

    body = md_table(rows)

    body += (
        f"\n\nОценка получена при политике `{report.get('policy_name', '—')}` "
        f"и пороге бизнес-скора "
        f"`min_score = {float(report.get('min_score_threshold', 0.6)):.2f}`. "
        f"Трудоёмкость и конверсия — допущения, проверяемые пилотом "
        f"на 100 товарах (≈2.5 ч работы)."
    )

    return body
