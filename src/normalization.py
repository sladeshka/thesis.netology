import math
import re
from typing import Any, Dict, List, Optional, Set

import pandas as pd


def normalize_text(value: Any) -> str:
    if value is None:
        return ""

    text = str(value)
    text = text.replace("\u00a0", " ")
    text = text.replace("’", "'")
    text = text.replace("‘", "'")
    text = text.replace("“", '"')
    text = text.replace("”", '"')
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def parse_number(value: Any) -> Optional[float]:
    if value is None:
        return None

    if isinstance(value, bool):
        return None

    if isinstance(value, (int, float)):
        try:
            num = float(value)
            return None if math.isnan(num) else num
        except Exception:
            return None

    text = str(value)
    text = text.replace("\u00a0", " ")
    text = text.replace("−", "-")
    text = text.replace("–", "-")
    text = text.replace("—", "-")
    text = text.replace(",", ".")
    text = re.sub(r"(\d)\s+(?=\d)", r"\1", text)

    match = re.search(r"(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", text)
    if not match:
        return None

    try:
        num = float(match.group(1))
        return None if math.isnan(num) else num
    except Exception:
        return None


def detect_power_unit(raw: Any) -> Optional[str]:
    if raw is None:
        return None

    if isinstance(raw, (int, float)):
        return None

    text = normalize_text(raw)
    if not text:
        return None

    compact = re.sub(r"[^a-zа-яё0-9]+", "", text)

    if "btu" in compact or "btuh" in compact:
        return "BTU"

    if any(token in compact for token in ["kw", "квт", "киловатт", "kw/h", "kwh", "квт/ч", "квтч"]):
        return "KW"

    if re.search(r"(?<![a-z])(w|вт|ватт)(?![a-z])", text):
        return "W"

    if "вт" in compact and "квт" not in compact:
        return "W"

    return None


def normalize_power_kw(raw: Any) -> Optional[float]:
    """
    Приводит мощность к кВт.
    """
    value = parse_number(raw)

    if value is None or value <= 0:
        return None

    unit = detect_power_unit(raw)

    if unit == "BTU":
        kw = value * BTU_TO_KW
    elif unit == "W":
        kw = value / 1000.0
    elif unit == "KW":
        kw = value
    elif value > POWER_W_LIKELY_MIN:
        kw = value / 1000.0
    else:
        kw = value

    if kw < POWER_KW_MIN or kw > POWER_KW_MAX:
        return None

    return float(kw)


def normalize_area_m2(raw: Any) -> Optional[float]:
    value = parse_number(raw)
    if value is None or value <= 0 or value > 2000:
        return None
    return float(value)


def normalize_noise_db(raw: Any) -> Optional[float]:
    value = parse_number(raw)
    if value is None or value <= 0 or value > 120:
        return None
    return float(value)


def normalize_temp_c(raw: Any) -> Optional[float]:
    value = parse_number(raw)
    if value is None or value < -80 or value > 80:
        return None
    return float(value)


BOOL_NULLISH_EXACT: Set[str] = {
    "",
    "nan",
    "none",
    "null",
    "-",
    "–",
    "—",
    "n/a",
    "na",
    "нет данных",
    "нет информации",
    "не указано",
    "не указан",
    "не указана",
    "не заполнено",
    "не заполнен",
    "неизвестно",
    "неизвестен",
    "неизвестна",
    "не известно",
    "уточнить",
    "уточняется",
    "уточнить у продавца",
    "подтверждается",
    "unknown",
    "tbd",
    "to be determined",
    "under review",
}

CATEGORICAL_NULLISH_TOKENS: Set[str] = {
    "",
    "nan",
    "none",
    "null",
    "-",
    "–",
    "—",
    "n/a",
    "na",
    "нет данных",
    "нет информации",
    "не указано",
    "не указан",
    "не указана",
    "не заполнено",
    "не заполнен",
    "неизвестно",
    "неизвестен",
    "неизвестна",
    "false",
    "нет",
    "no",
    "unknown",
    "?",
}

BOOL_TRUE_EXACT: Set[str] = {
    "true",
    "yes",
    "y",
    "1",
    "on",
    "enabled",
    "available",
    "included",
    "integrated",
    "built-in",
    "builtin",
    "onboard",
    "on board",
    "да",
    "есть",
    "да есть",
    "есть да",
    "имеется",
    "имеет",
    "наличие",
    "присутствует",
    "доступно",
    "доступен",
    "доступна",
    "поддерживается",
    "поддерживает",
    "в наличии",
    "в комплекте",
    "в комплекте поставки",
    "в комплект",
    "встроен",
    "встроенный",
    "встроенная",
    "встроенное",
    "встроенном",
    "встроенной",
    "с функцией",
    "с модулем",
    "есть функция",
    "есть модуль",
}

BOOL_FALSE_EXACT: Set[str] = {
    "false",
    "no",
    "n",
    "0",
    "off",
    "disabled",
    "not available",
    "not included",
    "not supported",
    "missing",
    "absent",
    "off board",
    "offboard",
    "no wifi",
    "нет",
    "не",
    "отсутствует",
    "отсутств",
    "не имеется",
    "не имеет",
    "не имеет функции",
    "не поддерживает",
    "не поддерживается",
    "недоступно",
    "недоступен",
    "недоступна",
    "не в наличии",
    "не в комплекте",
    "не входит в комплект",
    "не входит в комплект поставки",
    "без",
    "без модуля",
    "без функции",
    "нет модуля",
    "нет функции",
    "отключено",
    "отключена",
    "отключён",
}

BOOL_TRUE_PHRASES = [
    "в наличии",
    "в комплекте",
    "в комплекте поставки",
    "поддерживается",
    "поддерживает",
    "доступен",
    "доступна",
    "доступно",
    "имеется",
    "присутствует",
    "встроен",
    "встроенный",
    "встроенная",
    "встроенное",
    "built-in",
    "builtin",
    "on board",
    "onboard",
    "при подключении",
    "с функцией",
    "с модулем",
    "есть функция",
    "есть модуль",
    "есть",
    "да",
]

BOOL_FALSE_PHRASES = [
    "не в наличии",
    "не в комплекте",
    "не входит в комплект",
    "не входит в комплект поставки",
    "не поддерживается",
    "не поддерживает",
    "не имеет",
    "не имеется",
    "недоступно",
    "недоступен",
    "недоступна",
    "отсутствует",
    "отсутств",
    "нет модуля",
    "нет функции",
    "без модуля",
    "без функции",
    "off",
    "off board",
    "offboard",
    "no wifi",
    "не",
    "нет",
]

BTU_TO_KW = 0.00029307107
POWER_KW_MIN = 0.5
POWER_KW_MAX = 40.0
POWER_W_LIKELY_MIN = 100.0


def is_nullish_value(value: Any) -> bool:
    if value is None:
        return True

    if isinstance(value, float) and math.isnan(value):
        return True

    if isinstance(value, str):
        token = normalize_text(value)
        if token in CATEGORICAL_NULLISH_TOKENS:
            return True
        if not token:
            return True

    return False


def is_bool_nullish_value(value: Any) -> bool:
    if value is None:
        return True

    if isinstance(value, float) and math.isnan(value):
        return True

    if isinstance(value, str):
        token = normalize_text(value)
        return token in BOOL_NULLISH_EXACT or not token

    return False


def is_bool_field_present(value: Any) -> bool:
    return not is_bool_nullish_value(value)


def parse_bool_synonyms(value: Any) -> Optional[bool]:
    if value is None:
        return None

    if is_bool_nullish_value(value):
        return None

    if isinstance(value, bool):
        return value

    if isinstance(value, (int, float)):
        try:
            num = float(value)
            if num == 1.0:
                return True
            if num == 0.0:
                return False
        except Exception:
            pass

    text = normalize_text(value)
    if not text:
        return None

    if text in BOOL_TRUE_EXACT:
        return True

    if text in BOOL_FALSE_EXACT:
        return False

    if text in BOOL_NULLISH_EXACT:
        return None

    for phrase in BOOL_FALSE_PHRASES:
        if phrase in text:
            return False

    for phrase in BOOL_TRUE_PHRASES:
        if phrase in text:
            return True

    return None


def parse_bool(value: Any) -> Optional[bool]:
    return parse_bool_synonyms(value)


COLOR_SYNONYM_GROUPS: Dict[str, List[str]] = {
    "Белый": [
        "белый",
        "бел",
        "white",
        "белоснежный",
        "белоснежно-белый",
        "молочный",
        "молочно-белый",
        "молочный белый",
        "off white",
        "off-white",
        "бело-снежный",
        "bianco traffico",
        "ral 9016",
        "ral9016",
        "ral 9003",
        "ral9003",
        "ral 9010",
        "ral9010",
        "signal white",
    ],
    "Чёрный": [
        "черный",
        "чёрный",
        "black",
        "noir sable",
        "noir",
        "matte black",
        "матовый черный",
        "матовый чёрный",
        "черный матовый",
        "чёрный матовый",
        "ral 9005",
        "ral9005",
        "ral 9007",
        "ral9007",
        "jet black",
        "deep black",
    ],
    "Серебристый": [
        "серебристый",
        "silver",
        "silver satin",
        "серебро",
        "серебристый металлик",
        "ss",
        "/ss",
        "aluminium",
        "алюминий",
        "алюминиевый",
        "ral 9006",
        "ral9006",
        "silver metallic",
    ],
    "Серый": [
        "серый",
        "gray",
        "grey",
        "серебряный",
        "стальной",
        "сталь",
        "стальной цвет",
        "steel",
        "graphite",
        "графит",
        "графитовый",
        "металлик",
        "metallic",
        "металлический",
        "metal",
        "ral 7035",
        "ral7035",
        "ral 7040",
        "ral7040",
        "light gray",
        "light grey",
        "dark gray",
        "dark grey",
    ],
    "Слоновая кость": [
        "слоновая кость",
        "ivory",
        "ivoire",
        "ivory white",
        "белоснежная кость",
        "ral 1015",
        "ral1015",
    ],
    "Антрацит": [
        "антрацит",
        "anthracite",
        "anthracite grey",
        "anthracite gray",
        "ral 7016",
        "ral7016",
    ],
    "Бежевый": [
        "бежевый",
        "beige",
        "беж",
        "кремовый",
        "cream",
        "крем",
        "sand",
        "песочный",
        "песочный цвет",
        "camel",
        "камель",
        "tan",
        "тэн",
    ],
    "Коричневый": [
        "коричневый",
        "brown",
        "какао",
        "cocoa",
        "chocolate",
        "шоколадный",
        "coffee",
        "кофейный",
    ],
    "Бронзовый": [
        "бронзовый",
        "bronze",
        "бронза",
        "bronze metallic",
        "бронзовый металлик",
    ],
    "Золотой": [
        "золотой",
        "gold",
        "золотистый",
        "golden",
        "gold metallic",
        "золотой металлик",
        "золоченый",
        "shiny gold",
    ],
    "Синий": ["синий", "blue"],
    "Голубой": ["голубой", "light blue", "sky blue", "голубоватый"],
    "Красный": ["красный", "red", "алый", "crimson"],
    "Бордовый": ["бордовый", "burgundy", "wine", "вишнёвый", "cherry"],
    "Зелёный": [
        "зелёный",
        "зеленый",
        "green",
        "салатовый",
        "lime",
        "лимонно-зелёный",
        "emerald",
        "изумрудный",
    ],
    "Оранжевый": ["оранжевый", "orange", "персиковый", "peach"],
    "Розовый": ["розовый", "pink"],
    "Фиолетовый": ["фиолетовый", "purple", "пурпурный", "violet"],
    "Бирюзовый": ["бирюзовый", "turquoise", "aqua", "аqua"],
    "Титан": [
        "титан",
        "титаниум",
        "titanium",
        "titan",
        "titan gray",
        "titan grey",
        "titan silver",
    ],
    "Чёрно-белый": [
        "чёрно-белый",
        "черно-белый",
        "чёрный и белый",
        "черный и белый",
        "бело-чёрный",
        "бело-черный",
        "белый и черный",
        "белый и чёрный",
        "black white",
        "white black",
        "black/white",
        "white/black",
    ],
}

COLOR_SYNONYMS: Dict[str, str] = {}
for canonical, values in COLOR_SYNONYM_GROUPS.items():
    for value in values:
        if value is None:
            continue
        key = normalize_text(value)
        if not key:
            continue
        COLOR_SYNONYMS[key] = canonical

COLOR_RAL_CODES: Dict[str, str] = {
    "9016": "Белый",
    "9003": "Белый",
    "9010": "Белый",
    "9005": "Чёрный",
    "9007": "Чёрный",
    "9006": "Серебристый",
    "7035": "Серый",
    "7040": "Серый",
    "1015": "Слоновая кость",
    "7016": "Антрацит",
}


def normalize_color_synonyms(value: Any) -> Optional[str]:
    if value is None:
        return None

    if is_nullish_value(value):
        return None

    text = normalize_text(value)
    if not text:
        return None

    if text in COLOR_SYNONYMS:
        return COLOR_SYNONYMS[text]

    ral_match = re.search(r"ral\s*([0-9]{4})", text)
    if ral_match:
        code = ral_match.group(1)
        if code in COLOR_RAL_CODES:
            return COLOR_RAL_CODES[code]

    found_canonicals: List[str] = []
    sorted_keys = sorted(COLOR_SYNONYMS.keys(), key=len, reverse=True)

    for key in sorted_keys:
        if not key:
            continue
        if key in text:
            canonical = COLOR_SYNONYMS[key]
            if canonical == "Чёрно-белый":
                return canonical
            if canonical not in found_canonicals:
                found_canonicals.append(canonical)

    if not found_canonicals:
        tokens = [t for t in re.split(r"\s+", text) if t]
        for token in tokens:
            if token in COLOR_SYNONYMS:
                return COLOR_SYNONYMS[token]

        clean = re.sub(r"[^a-zа-яё0-9\s\-/]+", " ", text)
        clean = re.sub(r"\s+", " ", clean).strip()
        if not clean:
            return None
        return clean.title()

    if len(found_canonicals) == 1:
        return found_canonicals[0]

    return "Смешанный"


def normalize_color(value: Any) -> Optional[str]:
    return normalize_color_synonyms(value)


REFRIGERANT_SYNONYMS: Dict[str, str] = {
    "r410a": "R410A",
    "r-410a": "R410A",
    "r 410a": "R410A",
    "r410": "R410A",
    "r-410": "R410A",
    "r 410": "R410A",
    "410a": "R410A",
    "410": "R410A",
    "hfc-410a": "R410A",
    "hfc410a": "R410A",
    "hfc 410a": "R410A",
    "r32": "R32",
    "r-32": "R32",
    "r 32": "R32",
    "32": "R32",
    "hfc-32": "R32",
    "hfc32": "R32",
    "r22": "R22",
    "r-22": "R22",
    "r 22": "R22",
    "22": "R22",
    "r407c": "R407C",
    "r-407c": "R407C",
    "r 407c": "R407C",
    "407c": "R407C",
    "hfc-407c": "R407C",
    "hfc407c": "R407C",
    "r134a": "R134A",
    "r-134a": "R134A",
    "r 134a": "R134A",
    "134a": "R134A",
    "r290": "R290",
    "r-290": "R290",
    "r 290": "R290",
    "290": "R290",
    "r1234yf": "R1234YF",
    "r-1234yf": "R1234YF",
    "r 1234yf": "R1234YF",
    "1234yf": "R1234YF",
}


def normalize_refrigerant_synonyms(value: Any) -> Optional[str]:
    if value is None:
        return None

    if is_nullish_value(value):
        return None

    text = normalize_text(value)
    if not text:
        return None

    compact = re.sub(r"[\s\-]+", "", text)
    if compact in REFRIGERANT_SYNONYMS:
        return REFRIGERANT_SYNONYMS[compact]

    if text in REFRIGERANT_SYNONYMS:
        return REFRIGERANT_SYNONYMS[text]

    match = re.search(r"r[- ]?(\d+[a-z]?)", text)
    if match:
        candidate = "R" + match.group(1).upper()
        if candidate in {"R410", "R410A", "R410a"}:
            return "R410A"
        if candidate in REFRIGERANT_SYNONYMS.values():
            return candidate

    return text.upper()


ENERGY_CLASS_SYNONYMS: Dict[str, str] = {
    "a+++": "A+++",
    "a +++": "A+++",
    "a+++/a+++": "A+++",
    "a++": "A++",
    "a ++": "A++",
    "a++/a++": "A++",
    "a++/a": "A++",
    "a+/a++": "A++",
    "a+": "A+",
    "a +": "A+",
    "a+/a": "A+",
    "a/a+": "A+",
    "a": "A",
    "a/a": "A",
    "b": "B",
    "b/b": "B",
    "c": "C",
    "c/c": "C",
    "d": "D",
    "d/d": "D",
    "e": "E",
    "e/e": "E",
    "f": "F",
    "f/f": "F",
    "g": "G",
    "g/g": "G",
}


def normalize_energy_class_synonyms(value: Any) -> Optional[str]:
    if value is None:
        return None

    if is_nullish_value(value):
        return None

    text = normalize_text(value)
    if not text:
        return None

    if text in ENERGY_CLASS_SYNONYMS:
        return ENERGY_CLASS_SYNONYMS[text]

    compact = re.sub(r"\s+", "", text)
    if compact in ENERGY_CLASS_SYNONYMS:
        return ENERGY_CLASS_SYNONYMS[compact]

    match = re.search(r"([a-g])\s*(\+*)", text)
    if match:
        letter = match.group(1).upper()
        plus = match.group(2)
        return letter + plus

    return None


def normalize_energy_class(value: Any) -> Optional[str]:
    return normalize_energy_class_synonyms(value)


def normalize_category(value: Any, max_length: int = 80) -> Optional[str]:
    if is_nullish_value(value):
        return None

    text = normalize_text(value)
    if not text or is_nullish_value(text):
        return None

    parsed_bool = parse_bool_synonyms(value)
    if parsed_bool is not None:
        return "true" if parsed_bool else "false"

    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_length:
        text = text[:max_length].strip()

    return text or None


CHAR_ALIASES: Dict[str, List[str]] = {
    "is_inverter": ["инверторная технология"],
    "area_m2": [
        "эффективен для помещ. площадью до",
        "площадь помещения до",
    ],
    "cooling_power_kw": [
        "номинальная производительность охлаждения",
        "макс. производительность охлаждения",
        "макс. производительность",
    ],
    "heating_power_kw": [
        "номинальная производительность обогрева",
        "макс. производительность обогрева",
    ],
    "noise_indoor_db": [
        "уровень шума внутр. блока",
        "уровень шума внутреннего блока",
    ],
    "min_operating_temp_c": [
        "мин. рабочая температура воздуха для внешнего блока",
        "мин. рабочая температура воздуха для наружного блока",
    ],
    "color_inner_body": [
        "цвет корпуса внутр. блока",
        "цвет корпуса внутреннего блока",
    ],
    "has_wifi_module": ["wi-fi модуль"],
    "has_wifi_app_control": ["управление c мобильного приложения по wi-fi"],
    "refrigerant": ["хладагент"],
    "energy_class": ["класс энергоэффективности", "энергоэффективность"],
}

NUMERIC_PARSERS = {
    "area_m2": normalize_area_m2,
    "cooling_power_kw": normalize_power_kw,
    "heating_power_kw": normalize_power_kw,
    "noise_indoor_db": normalize_noise_db,
    "min_operating_temp_c": normalize_temp_c,
}

NAME_STOPWORDS: Set[str] = {
    "сплит", "сплит-система", "система", "системы", "систем",
    "инверторная", "инверторный", "инверторное", "инвертор",
    "инвертора", "кондиционер", "кондиционеры", "кондиционирование",
    "мульти", "мульти-сплит", "мультизональная",
    "канальный", "кассетный", "кассетная", "напольно-потолочный",
    "колонного", "колонтного", "пFlush", "стеновой", "потолочный",
    "внутренний", "внешний", "наружный", "блок", "блока", "блоков",
    "тип", "типа", "модель", "серии", "серия", "бренд",
    "with", "the", "for", "and", "type", "series",
}

MIN_BRAND_TOKEN_LENGTH = 3

def extract_brand_like(name: Any) -> str:
    """
    Достаёт первое значимое слово названия — приближение к бренду.
    """
    if name is None:
        return ""

    text = normalize_text(name)

    if not text:
        return ""

    for token in text.split():
        token = token.strip("-/()")

        if len(token) < MIN_BRAND_TOKEN_LENGTH:
            continue

        if token in NAME_STOPWORDS:
            continue

        if token.isdigit():
            continue

        return token

    return ""