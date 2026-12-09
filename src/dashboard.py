from __future__ import annotations

import html
import math
from datetime import datetime
from typing import Any, Dict, List, Optional

__all__ = ["build_dashboard_payload", "render_dashboard_html"]


def build_dashboard_payload(service: Any) -> Dict[str, Any]:
    if service is None:
        return _empty_payload()

    stats = service.get_stats() if hasattr(service, "get_stats") else {}

    if not isinstance(stats, dict):
        stats = {}

    if not stats.get("initialized", False):
        payload = _empty_payload()
        payload["selected_mode"] = stats.get("selected_mode") or payload["selected_mode"]
        payload["mode_reason"] = stats.get("mode_reason") or payload["mode_reason"]
        return payload

    specs = _get_specs(service)

    return {
        "initialized": True,
        "generated_at": datetime.now().isoformat(),
        "catalog_size": _safe_int(stats.get("catalog_size")) or 0,
        "selected_mode": stats.get("selected_mode"),
        "mode_reason": stats.get("mode_reason"),
        "final_policy_name": stats.get("final_policy_name"),
        "kpis": _build_kpis(stats, specs),
        "charts": {
            "business_weights": _business_weights_chart(stats, specs),
            "valid_coverage": _valid_coverage_chart(stats, specs),
            "source_quality_rates": _source_quality_rates_chart(stats),
            "source_quality_scores": _source_quality_scores_chart(stats),
        },
        "tables": {
            "business_weights": _business_weights_table(stats, specs),
            "valid_coverage": _valid_coverage_table(stats, specs),
            "source_quality": _source_quality_table(stats),
            "analogs_diagnostics": _analogs_diagnostics_table(stats),
        },
    }


def render_dashboard_html(payload: Dict[str, Any]) -> str:
    payload = payload or {}

    if not payload.get("initialized", False):
        return _render_unavailable_html(payload)

    kpi_cards = []

    for kpi in payload.get("kpis", []):
        label = html.escape(str(kpi.get("label", "")))
        value = kpi.get("value")
        value_type = kpi.get("value_type")
        hint = kpi.get("hint")

        if value is None:
            value_text = "—"
        elif value_type == "percent":
            value_text = f"{float(value):.2f}%"
        elif value_type == "score":
            value_text = f"{float(value):.3f}"
        else:
            value_text = html.escape(str(value))

        hint_html = ""
        if hint:
            hint_html = f'<div class="kpi-hint">{html.escape(str(hint))}</div>'

        kpi_cards.append(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value_text}</div>'
            f"{hint_html}"
            f"</div>"
        )

    charts_html = []

    for chart_id, chart in payload.get("charts", {}).items():
        if not isinstance(chart, dict):
            continue

        items = chart.get("items", [])

        if not items:
            continue

        title = html.escape(str(chart.get("title", chart_id)))
        rows = []

        for item in items:
            label = html.escape(str(item.get("label", "")))
            value_text = html.escape(str(item.get("value_text", "")))
            percent = _safe_float(item.get("percent"))

            if percent is None:
                percent = _safe_float(item.get("value"))

            width = 0.0 if percent is None else max(0.0, min(100.0, percent))

            rows.append(
                f'<div class="chart-row">'
                f'<div class="chart-label">{label}</div>'
                f'<div class="chart-bar">'
                f'<div class="chart-fill" style="width:{width:.2f}%"></div>'
                f"</div>"
                f'<div class="chart-value">{value_text}</div>'
                f"</div>"
            )

        charts_html.append(
            f'<section class="panel">'
            f"<h2>{title}</h2>"
            f'<div class="chart-list">'
            + "\n".join(rows)
            + "</div>"
              f"</section>"
        )

    tables_html = []

    for table_id, table in payload.get("tables", {}).items():
        if not table:
            continue

        title = html.escape(str(_table_title(table_id)))
        tables_html.append(
            f'<section class="panel">'
            f"<h2>{title}</h2>"
            + _render_table_html(table)
            + "</section>"
        )

    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BI Dashboard | Ventilation Analog Finder</title>
<style>
:root {{
  color-scheme: light;
  --bg: #f5f7fb;
  --panel: #ffffff;
  --border: #e3e8f0;
  --text: #1f2937;
  --muted: #6b7280;
  --accent: #2563eb;
  --accent-soft: #dbeafe;
  --good: #16a34a;
  --warning: #d97706;
}}

* {{
  box-sizing: border-box;
}}

body {{
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: Inter, Arial, Helvetica, sans-serif;
}}

.page {{
  max-width: 1280px;
  margin: 0 auto;
  padding: 24px;
}}

.header {{
  display: flex;
  flex-wrap: wrap;
  gap: 16px;
  align-items: flex-start;
  justify-content: space-between;
  margin-bottom: 20px;
}}

.header h1 {{
  margin: 0;
  font-size: 28px;
}}

.header p {{
  margin: 6px 0 0;
  color: var(--muted);
}}

.meta {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}}

.badge {{
  background: var(--accent-soft);
  color: #1e40af;
  border: 1px solid #bfdbfe;
  border-radius: 999px;
  padding: 6px 12px;
  font-size: 13px;
  font-weight: 600;
}}

.kpi-grid {{
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 16px;
  margin-bottom: 20px;
}}

.kpi-card {{
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 16px;
  box-shadow: 0 8px 24px rgba(15, 23, 42, 0.04);
}}

.kpi-label {{
  color: var(--muted);
  font-size: 13px;
  margin-bottom: 8px;
}}

.kpi-value {{
  font-size: 26px;
  font-weight: 700;
}}

.kpi-hint {{
  margin-top: 8px;
  font-size: 12px;
  color: var(--muted);
}}

.grid {{
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 16px;
}}

.panel {{
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 18px;
  box-shadow: 0 8px 24px rgba(15, 23, 42, 0.04);
}}

.panel h2 {{
  margin: 0 0 14px;
  font-size: 18px;
}}

.chart-list {{
  display: flex;
  flex-direction: column;
  gap: 12px;
}}

.chart-row {{
  display: grid;
  grid-template-columns: minmax(180px, 1fr) minmax(120px, 2fr) 90px;
  gap: 12px;
  align-items: center;
}}

.chart-label {{
  font-size: 14px;
}}

.chart-bar {{
  height: 12px;
  border-radius: 999px;
  background: #eef2ff;
  overflow: hidden;
}}

.chart-fill {{
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, #60a5fa, #2563eb);
}}

.chart-value {{
  text-align: right;
  font-size: 13px;
  color: var(--muted);
}}

table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 14px;
}}

th,
td {{
  text-align: left;
  padding: 10px 12px;
  border-bottom: 1px solid var(--border);
  vertical-align: top;
}}

th {{
  color: var(--muted);
  font-weight: 600;
}}

tr:last-child td {{
  border-bottom: none;
}}

.unavailable {{
  max-width: 720px;
  margin: 80px auto;
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 24px;
  text-align: center;
}}

.unavailable h1 {{
  margin-top: 0;
}}

@media (max-width: 1024px) {{
  .kpi-grid {{
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }}

  .grid {{
    grid-template-columns: 1fr;
  }}
}}

@media (max-width: 640px) {{
  .kpi-grid {{
    grid-template-columns: 1fr;
  }}

  .chart-row {{
    grid-template-columns: 1fr;
    gap: 6px;
  }}

  .chart-value {{
    text-align: left;
  }}
}}
</style>
</head>
<body>
<div class="page">
  <div class="header">
    <div>
      <h1>BI Dashboard</h1>
      <p>Статистика каталога, качество аналогов и параметры бизнес-скоринга.</p>
    </div>
    <div class="meta">
      <span class="badge">Каталог: {html.escape(str(payload.get('catalog_size', 0)))}</span>
      <span class="badge">Режим: {html.escape(str(payload.get('selected_mode', '—')))}</span>
      <span class="badge">Политика: {html.escape(str(payload.get('final_policy_name') or 'default'))}</span>
    </div>
  </div>

  <div class="kpi-grid">
    {chr(10).join(kpi_cards)}
  </div>

  <div class="grid">
    {chr(10).join(charts_html)}
  </div>

  <div class="grid" style="margin-top: 16px;">
    {chr(10).join(tables_html)}
  </div>
</div>
</body>
</html>
"""


def _empty_payload() -> Dict[str, Any]:
    return {
        "initialized": False,
        "generated_at": datetime.now().isoformat(),
        "catalog_size": 0,
        "selected_mode": "not_initialized",
        "mode_reason": "Сервис не инициализирован",
        "final_policy_name": None,
        "kpis": [],
        "charts": {},
        "tables": {},
    }


def _render_unavailable_html(payload: Dict[str, Any]) -> str:
    mode = html.escape(str(payload.get("selected_mode", "not_initialized")))
    reason = html.escape(str(payload.get("mode_reason") or "Сервис не инициализирован"))

    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BI Dashboard | Ventilation Analog Finder</title>
<style>
body {{
  margin: 0;
  font-family: Inter, Arial, Helvetica, sans-serif;
  background: #f5f7fb;
  color: #1f2937;
}}

.unavailable {{
  max-width: 720px;
  margin: 80px auto;
  background: #ffffff;
  border: 1px solid #e3e8f0;
  border-radius: 16px;
  padding: 24px;
  text-align: center;
}}

h1 {{
  margin-top: 0;
}}

.badge {{
  display: inline-block;
  margin-top: 12px;
  padding: 6px 12px;
  border-radius: 999px;
  background: #dbeafe;
  color: #1e40af;
  font-size: 13px;
  font-weight: 600;
}}
</style>
</head>
<body>
<div class="unavailable">
  <h1>Дашборд недоступен</h1>
  <p>{reason}</p>
  <span class="badge">Режим: {mode}</span>
</div>
</body>
</html>
"""


def _get_specs(service: Any) -> List[Dict[str, Any]]:
    ctx = getattr(service, "ctx", None)
    specs = getattr(ctx, "specs", [])

    if not isinstance(specs, list):
        return []

    result = []

    for spec in specs:
        if isinstance(spec, dict):
            result.append(spec)

    return result


def _build_kpis(stats: Dict[str, Any], specs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    source_quality = stats.get("source_quality") or {}
    diagnostics = stats.get("analogs_diagnostics") or {}

    return [
        {
            "id": "catalog_size",
            "label": "Товаров в каталоге",
            "value": _safe_int(stats.get("catalog_size")),
            "value_type": "number",
            "hint": None,
        },
        {
            "id": "selected_mode",
            "label": "Режим работы",
            "value": stats.get("selected_mode"),
            "value_type": "text",
            "hint": stats.get("mode_reason"),
        },
        {
            "id": "final_policy",
            "label": "Политика допусков",
            "value": stats.get("final_policy_name") or "default",
            "value_type": "text",
            "hint": None,
        },
        {
            "id": "analog_pass_rate",
            "label": "Pass rate Analogs",
            "value": _percent(source_quality.get("pass_rate_all")),
            "value_type": "percent",
            "hint": "Доля всех пар Analogs, прошедших бизнес-проверку",
        },
        {
            "id": "evaluable_rate",
            "label": "Проверяемость Analogs",
            "value": _percent(source_quality.get("evaluable_rate")),
            "value_type": "percent",
            "hint": "Доля пар, по которым можно сравнить технические признаки",
        },
        {
            "id": "mean_score_evaluable",
            "label": "Средний score проверяемых пар",
            "value": _safe_float(source_quality.get("mean_score_evaluable")),
            "value_type": "score",
            "hint": None,
        },
        {
            "id": "products_with_analogs",
            "label": "Товаров с аналогами",
            "value": _safe_int(diagnostics.get("products_with_any_analogs")),
            "value_type": "number",
            "hint": None,
        },
        {
            "id": "unique_analog_targets",
            "label": "Уникальных целей аналогов",
            "value": _safe_int(diagnostics.get("unique_analog_targets")),
            "value_type": "number",
            "hint": None,
        },
    ]


def _business_weights_chart(stats: Dict[str, Any], specs: List[Dict[str, Any]]) -> Dict[str, Any]:
    weights = stats.get("business_weights") or {}
    items = _weighted_items(weights, specs, "weight")

    return {
        "title": "Веса бизнес-признаков",
        "unit": "percent",
        "items": items,
        "labels": [item["label"] for item in items],
        "values": [item["value"] for item in items],
    }


def _valid_coverage_chart(stats: Dict[str, Any], specs: List[Dict[str, Any]]) -> Dict[str, Any]:
    coverage = stats.get("valid_coverage") or {}
    items = _weighted_items(coverage, specs, "coverage")

    return {
        "title": "Покрытие валидными значениями",
        "unit": "percent",
        "items": items,
        "labels": [item["label"] for item in items],
        "values": [item["value"] for item in items],
    }


def _source_quality_rates_chart(stats: Dict[str, Any]) -> Dict[str, Any]:
    source_quality = stats.get("source_quality") or {}

    metric_map = [
        ("evaluable_rate", "Проверяемость"),
        ("uncheckable_rate", "Непроверяемость"),
        ("pass_rate_all", "Pass rate: все пары"),
        ("pass_rate_evaluable", "Pass rate: проверяемые пары"),
    ]

    items = []

    for key, label in metric_map:
        value = _safe_float(source_quality.get(key))

        if value is None:
            continue

        percent = value * 100.0

        items.append(
            {
                "label": label,
                "field": key,
                "value": round(value, 4),
                "percent": round(percent, 2),
                "value_text": f"{percent:.2f}%",
            }
        )

    return {
        "title": "Качество источника Analogs",
        "unit": "percent",
        "items": items,
        "labels": [item["label"] for item in items],
        "values": [item["value"] for item in items],
    }


def _source_quality_scores_chart(stats: Dict[str, Any]) -> Dict[str, Any]:
    source_quality = stats.get("source_quality") or {}

    metric_map = [
        ("mean_score_all", "Средний score: все пары"),
        ("mean_score_evaluable", "Средний score: проверяемые пары"),
        ("mean_confidence_all", "Средний confidence: все пары"),
        ("mean_confidence_evaluable", "Средний confidence: проверяемые пары"),
    ]

    items = []

    for key, label in metric_map:
        value = _safe_float(source_quality.get(key))

        if value is None:
            continue

        percent = value * 100.0

        items.append(
            {
                "label": label,
                "field": key,
                "value": round(value, 4),
                "percent": round(percent, 2),
                "value_text": f"{value:.3f}",
            }
        )

    return {
        "title": "Средние метрики скоринга",
        "unit": "score",
        "items": items,
        "labels": [item["label"] for item in items],
        "values": [item["value"] for item in items],
    }


def _business_weights_table(stats: Dict[str, Any], specs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    weights = stats.get("business_weights") or {}

    rows = []

    for field, value in weights.items():
        spec = _find_spec(specs, field)
        display_name = spec.get("Name") if spec else field
        weight = _safe_float(value)

        rows.append(
            {
                "field": field,
                "display_name": display_name,
                "weight": weight,
                "weight_percent": _percent(weight),
            }
        )

    rows.sort(key=lambda row: (row["weight"] is None, -(row["weight"] or 0.0)))
    return rows


def _valid_coverage_table(stats: Dict[str, Any], specs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    coverage = stats.get("valid_coverage") or {}

    rows = []

    for field, value in coverage.items():
        spec = _find_spec(specs, field)
        display_name = spec.get("Name") if spec else field
        coverage_value = _safe_float(value)

        rows.append(
            {
                "field": field,
                "display_name": display_name,
                "coverage": coverage_value,
                "coverage_percent": _percent(coverage_value),
            }
        )

    rows.sort(key=lambda row: (row["coverage"] is None, -(row["coverage"] or 0.0)))
    return rows


def _source_quality_table(stats: Dict[str, Any]) -> List[Dict[str, Any]]:
    source_quality = stats.get("source_quality") or {}

    rows = []

    for key, value in source_quality.items():
        rows.append(
            {
                "key": key,
                "label": _source_quality_label(key),
                "value": value,
                "value_text": _format_value(key, value),
            }
        )

    return rows


def _analogs_diagnostics_table(stats: Dict[str, Any]) -> List[Dict[str, Any]]:
    diagnostics = stats.get("analogs_diagnostics") or {}

    label_map = {
        "products_with_any_analogs": "Товаров с хотя бы одним аналогом",
        "products_with_valid_analogs": "Товаров с валидными аналогами",
        "total_analog_references": "Всего ссылок на аналоги",
        "unique_analog_targets": "Уникальных целей аналогов",
        "products_with_merge_conflicts": "Товаров с конфликтами при merge",
    }

    rows = []

    for key, value in diagnostics.items():
        rows.append(
            {
                "key": key,
                "label": label_map.get(key, key),
                "value": value,
                "value_text": _format_value(key, value),
            }
        )

    return rows


def _weighted_items(
        values: Dict[str, Any],
        specs: List[Dict[str, Any]],
        value_key: str,
) -> List[Dict[str, Any]]:
    items = []

    for field, raw_value in values.items():
        spec = _find_spec(specs, field)
        display_name = spec.get("Name") if spec else field
        value = _safe_float(raw_value)

        if value is None:
            continue

        percent = value * 100.0

        items.append(
            {
                "label": display_name,
                "field": field,
                "value": round(value, 4),
                "percent": round(percent, 2),
                "value_text": f"{percent:.2f}%",
            }
        )

    items.sort(key=lambda item: (item["value"] is None, -item["value"]))
    return items


def _find_spec(specs: List[Dict[str, Any]], field: str) -> Optional[Dict[str, Any]]:
    for spec in specs:
        if spec.get("Field") == field:
            return spec

    return None


def _source_quality_label(key: str) -> str:
    label_map = {
        "threshold": "Порог pass",
        "total_pairs": "Всего пар",
        "evaluable_pairs": "Проверяемые пары",
        "uncheckable_pairs": "Непроверяемые пары",
        "evaluable_rate": "Проверяемость",
        "uncheckable_rate": "Непроверяемость",
        "passed_all": "Pass: все пары",
        "pass_rate_all": "Pass rate: все пары",
        "passed_evaluable": "Pass: проверяемые пары",
        "pass_rate_evaluable": "Pass rate: проверяемые пары",
        "failed_score_all": "Не прошли по score: все пары",
        "failed_hard_fail_all": "Hard fail: все пары",
        "failed_no_valid_feature_data_all": "Нет валидных признаков: все пары",
        "failed_low_confidence_all": "Низкий confidence: все пары",
        "failed_score_evaluable": "Не прошли по score: проверяемые пары",
        "failed_hard_fail_evaluable": "Hard fail: проверяемые пары",
        "failed_no_valid_feature_data_evaluable": "Нет валидных признаков: проверяемые пары",
        "failed_low_confidence_evaluable": "Низкий confidence: проверяемые пары",
        "mean_score_all": "Средний score: все пары",
        "mean_confidence_all": "Средний confidence: все пары",
        "mean_score_evaluable": "Средний score: проверяемые пары",
        "mean_confidence_evaluable": "Средний confidence: проверяемые пары",
    }

    return label_map.get(key, key)


def _table_title(table_id: str) -> str:
    title_map = {
        "business_weights": "Веса бизнес-признаков",
        "valid_coverage": "Покрытие валидными значениями",
        "source_quality": "Метрики качества Analogs",
        "analogs_diagnostics": "Диагностика аналогов",
    }

    return title_map.get(table_id, table_id)


def _render_table_html(table: Any) -> str:
    if isinstance(table, list):
        if not table:
            return '<p class="muted">Нет данных</p>'

        if all(isinstance(row, dict) for row in table):
            columns = list(table[0].keys())
            header_cells = "".join(f"<th>{html.escape(str(column))}</th>" for column in columns)

            body_rows = []

            for row in table:
                cells = []

                for column in columns:
                    value = row.get(column)
                    cells.append(f"<td>{html.escape(_format_table_value(column, value))}</td>")

                body_rows.append("<tr>" + "".join(cells) + "</tr>")

            return (
                "<table>"
                f"<thead><tr>{header_cells}</tr></thead>"
                f"<tbody>{chr(10).join(body_rows)}</tbody>"
                "</table>"
            )

        return (
                "<table>"
                "<thead><tr><th>Значение</th></tr></thead>"
                "<tbody>"
                + "".join(f"<tr><td>{html.escape(str(item))}</td></tr>" for item in table)
                + "</tbody>"
                  "</table>"
        )

    if isinstance(table, dict):
        rows = []

        for key, value in table.items():
            rows.append(
                "<tr>"
                f"<td>{html.escape(str(key))}</td>"
                f"<td>{html.escape(_format_table_value(key, value))}</td>"
                "</tr>"
            )

        return (
            "<table>"
            "<thead><tr><th>Ключ</th><th>Значение</th></tr></thead>"
            f"<tbody>{chr(10).join(rows)}</tbody>"
            "</table>"
        )

    return f"<p>{html.escape(str(table))}</p>"


def _format_table_value(key: str, value: Any) -> str:
    if value is None:
        return "—"

    if isinstance(value, bool):
        return "true" if value else "false"

    if isinstance(value, (dict, list)):
        return str(value)

    return _format_value(key, value)


def _format_value(key: str, value: Any) -> str:
    if value is None:
        return "—"

    key_lower = str(key).lower()

    if isinstance(value, bool):
        return "true" if value else "false"

    if isinstance(value, int):
        return str(value)

    if isinstance(value, float):
        if any(token in key_lower for token in ("rate", "coverage", "weight", "share", "percent", "confidence")):
            return f"{value * 100.0:.2f}%"

        if any(token in key_lower for token in ("score", "threshold")):
            return f"{value:.3f}"

        return f"{value:.3f}"

    return str(value)


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None

    if isinstance(value, bool):
        return None

    try:
        number = float(value)
    except Exception:
        return None

    if math.isnan(number):
        return None

    return number


def _safe_int(value: Any) -> Optional[int]:
    number = _safe_float(value)

    if number is None:
        return None

    return int(number)


def _percent(value: Any) -> Optional[float]:
    number = _safe_float(value)

    if number is None:
        return None

    return round(number * 100.0, 2)
