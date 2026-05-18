from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def project_path(*parts: str) -> Path:
    return Path(__file__).resolve().parents[2].joinpath(*parts)

