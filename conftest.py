"""
Корневой conftest: гарантирует, что пакет src импортируется
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def pytest_configure(config):
    """Проверяет на ранней стадии, что окружение собрано корректно."""
    try:
        import src  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            f"Пакет src не импортируется: {exc}. "
            f"Выполни из {PROJECT_ROOT}: pip install -e .[dev]"
        ) from exc
