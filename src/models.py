import json
import uuid
from typing import Any, Dict, Iterable, List, Optional

from pydantic import BaseModel, ConfigDict, Field

from src.common import LOGGER
from src.normalization import is_nullish_value, normalize_text


class Characteristic(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    name: Optional[str] = Field(default=None, alias="Name")
    value: Any = Field(default=None, alias="Value")


class AnalogEntry(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    product_id: Optional[str] = Field(default=None, alias="ProductId")
    match_score: Optional[Any] = Field(default=None, alias="MatchScore")
    source: Optional[Any] = Field(default=None, alias="Source")

    def normalized_product_id(self) -> Optional[str]:
        if not self.product_id:
            return None
        return str(self.product_id).strip() or None


class ProductRecord(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    id: Optional[str] = Field(default=None, alias="Id")
    name: Optional[str] = Field(default=None, alias="Name")
    code: Optional[str] = Field(default=None, alias="Code")
    characteristics: List[Characteristic] = Field(default_factory=list, alias="Characteristics")
    analogs: List[AnalogEntry] = Field(default_factory=list, alias="Analogs")

    def normalized_id(self) -> str:
        if self.id:
            return str(self.id).strip()

        raw_key = f"{self.name or ''}|{self.code or ''}"
        return f"fallback_{uuid.uuid5(uuid.NAMESPACE_DNS, raw_key)}"

    def get_analog_ids(self) -> List[str]:
        result = []
        for item in self.analogs:
            pid = item.normalized_product_id()
            if pid:
                result.append(pid)
        return result


def load_records_json(path: str, max_records: Optional[int] = None) -> List[Dict[str, Any]]:
    from pathlib import Path

    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(f"Data file not found: {input_path}")

    file_size_mb = input_path.stat().st_size / 1e6
    LOGGER.info("Loading JSON file: %s (%.2f MB)", input_path, file_size_mb)

    records: List[Dict[str, Any]] = []

    with open(input_path, "r", encoding="utf-8") as f:
        first_char = f.read(1).strip()
        f.seek(0)

        if first_char == "[":
            raw = json.load(f)
            if not isinstance(raw, list):
                raise ValueError("Root JSON object must be a list of records.")
            records = raw
        else:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    LOGGER.warning("Failed to parse line %d: %s", line_no, exc)

    if max_records is not None:
        records = records[:max_records]

    LOGGER.info("Loaded records: %d", len(records))
    return records


def build_characteristic_map(product: ProductRecord) -> Dict[str, Any]:
    char_map: Dict[str, Any] = {}

    for ch in product.characteristics:
        if not ch.name:
            continue

        norm_name = normalize_text(ch.name)
        if not norm_name:
            continue

        if ch.value is None:
            continue

        if norm_name not in char_map:
            char_map[norm_name] = ch.value

    return char_map


def first_non_null_by_aliases(
    char_map: Dict[str, Any],
    aliases: List[str],
) -> Optional[Any]:
    for alias in aliases:
        value = char_map.get(normalize_text(alias))
        if not is_nullish_value(value):
            return value
    return None


def first_raw_by_aliases(
    char_map: Dict[str, Any],
    aliases: List[str],
) -> Optional[Any]:
    for alias in aliases:
        value = char_map.get(normalize_text(alias))
        if value is not None:
            return value
    return None


def build_raw_profiles(records: Iterable[Dict[str, Any]]) -> "pd.DataFrame":
    import pandas as pd

    from src.normalization import CHAR_ALIASES, normalize_text

    rows = []

    for idx, record in enumerate(records):
        try:
            product = ProductRecord.model_validate(record)
            char_map = build_characteristic_map(product)

            row: Dict[str, Any] = {
                "id": product.normalized_id(),
                "name": product.name,
                "normalized_name": normalize_text(product.name),
                "code": product.code,
                "analogs": product.get_analog_ids(),
            }

            for field_name, aliases in CHAR_ALIASES.items():
                row[f"raw_{field_name}"] = first_raw_by_aliases(char_map, aliases)

            rows.append(row)

        except Exception as exc:
            if idx < 5:
                LOGGER.warning("Raw profile extraction failed for record %d: %s", idx, exc)

    return pd.DataFrame(rows)
