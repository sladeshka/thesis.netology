"""
Общие фикстуры. Мини-каталог, чтобы тесты не тащили 189 МБ реального JSON.
"""

import json
from pathlib import Path

import pytest

from src.config import CONFIG

CHAR_AREA = "Эффективен для помещ. площадью до"
CHAR_COOLING = "Номинальная производительность охлаждения"
CHAR_HEATING = "Номинальная производительность обогрева"
CHAR_NOISE = "Уровень шума внутр. блока"
CHAR_TEMP = "Мин. рабочая температура воздуха для внешнего блока"
CHAR_INVERTER = "Инверторная технология"
CHAR_COLOR = "Цвет корпуса внутр. блока"
CHAR_REF = "Хладагент"
CHAR_ENERGY = "Класс энергоэффективности"


def _product(pid: str, name: str, code: str, area, cooling, heating,
             noise, temp, inverter, color, refrigerant, energy, analogs=None):
    chars = [
        {"Name": CHAR_AREA, "Value": area},
        {"Name": CHAR_COOLING, "Value": cooling},
        {"Name": CHAR_HEATING, "Value": heating},
        {"Name": CHAR_NOISE, "Value": noise},
        {"Name": CHAR_TEMP, "Value": temp},
        {"Name": CHAR_INVERTER, "Value": inverter},
        {"Name": CHAR_COLOR, "Value": color},
        {"Name": CHAR_REF, "Value": refrigerant},
        {"Name": CHAR_ENERGY, "Value": energy},
    ]
    return {
        "Id": pid,
        "Name": name,
        "Code": code,
        "Characteristics": chars,
        "Analogs": analogs or [],
    }


@pytest.fixture(scope="session")
def tiny_catalog_records():
    return [
        _product("p001", "Сплит-система Alpha 09 White", "A-001",
                 25, 2.6, 2.7, 24, -15, "Да", "Белый", "R32", "A++",
                 analogs=["p002", "p003"]),
        _product("p002", "Сплит-система Alpha 09 Silver", "A-002",
                 25, 2.6, 2.7, 24, -15, "Да", "Серебристый", "R32", "A++"),
        _product("p003", "Сплит-система Beta 09", "B-003",
                 26, 2.65, 2.75, 25, -15, "Да", "Белый", "R32", "A+"),
        _product("p004", "Сплит-система Gamma 12 Black", "C-004",
                 35, 3.5, 3.6, 30, -15, "Да", "Чёрный", "R410A", "A"),
        _product("p005", "Сплит-система Gamma 12 White", "C-005",
                 35, 3.5, 3.6, 31, -15, "Да", "Белый", "R410A", "A",
                 analogs=["p004"]),
        _product("p006", "Сплит-система Delta 18", "D-006",
                 50, 5.3, 5.5, 36, -25, "Нет", "Белый", "R410A", "A"),
        _product("p007", "Кондиционер Delta 18 Inverter", "D-007",
                 50, 5.2, 5.4, 35, -25, "Да", "Белый", "R410A", "A",
                 analogs=["p006"]),
        _product("p008", "Сплит-система Empty", "E-008",
                 None, None, None, None, None, None, None, None, None,
                 analogs=["p001"]),
        _product("p009", "Сплит-система Zeta 25", "F-009",
                 70, 7.0, 7.2, 40, -30, "Да", "Белый", "R32", "A+++"),
        _product("p010", "Сплит-система Zeta 25 Alt", "F-010",
                 72, 7.1, 7.0, 41, -30, "Да", "Белый", "R32", "A++"),
        _product("p011", "Сплит-система Eta 07", "G-011",
                 20, 2.0, 2.1, 22, -15, "Да", "Белый", "R32", "A"),
        _product("p012", "Сплит-система Eta 07 Plus", "G-012",
                 20, 2.1, 2.0, 23, -20, "Да", "Белый", "R22", "B",
                 analogs=["p011"]),
    ]


@pytest.fixture(scope="session")
def tiny_catalog_path(tiny_catalog_records, tmp_path_factory):
    catalog_dir = tmp_path_factory.mktemp("data") / "raw"
    catalog_dir.mkdir(parents=True, exist_ok=True)
    path = catalog_dir / "catalog_products.json"

    with open(path, "w", encoding="utf-8") as f:
        json.dump(tiny_catalog_records, f, ensure_ascii=False)

    return path


@pytest.fixture()
def configured_paths(tiny_catalog_path, tmp_path, monkeypatch):
    from src.paths import ARTIFACT_PATHS as REAL_PATHS

    artifacts = tmp_path / "artifacts"
    for sub in ("data", "processed", "features", "models", "metrics",
                "reports", "visualizations", "root"):
        (artifacts / sub).mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(CONFIG, "DATA_PATH", str(tiny_catalog_path))
    monkeypatch.setattr(CONFIG, "OUTPUT_DIR", str(artifacts))
    monkeypatch.setattr(CONFIG, "ALLOW_DEMO_CATALOG", False)

    return artifacts
