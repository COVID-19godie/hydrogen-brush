"""Open-Anatomy-3D (Z-Anatomy derived, CC BY 4.0) asset cache & catalog loader."""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

BASE_RAW_URL = "https://raw.githubusercontent.com/MervinR07/open-anatomy-3d/main"

ASSET_FILES: dict[str, str] = {
    "male": "packages/open-anatomy-3d/models/anatomy-male.glb",
    "female": "packages/open-anatomy-3d/models/anatomy-female.glb",
    "catalog": "packages/open-anatomy-3d/catalog.json",
    "attribution": "ATTRIBUTION.md",
}


def default_open_anatomy_dir() -> Path:
    return Path(__file__).resolve().parent.parent.parent / "weights" / "anatomy" / "open_anatomy"


def ensure_open_anatomy_asset(key: str, cache_dir: Path | None = None) -> Path:
    """Download and cache an Open-Anatomy-3D asset if not present locally."""
    if key not in ASSET_FILES:
        raise ValueError(f"Unknown open-anatomy asset '{key}', expected one of {list(ASSET_FILES)}")
    target_dir = (cache_dir or default_open_anatomy_dir()).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    rel = ASSET_FILES[key]
    target = target_dir / Path(rel).name
    if target.exists() and target.stat().st_size > 0:
        return target
    tmp = target.with_suffix(target.suffix + ".part")
    urllib.request.urlretrieve(f"{BASE_RAW_URL}/{rel}", str(tmp))
    tmp.replace(target)
    return target


def ensure_character_anatomy_glb(sex: str = "male", cache_dir: Path | None = None) -> Path:
    """Ensure male or female 3-layer anatomy GLB + catalog + attribution exist."""
    key = "female" if str(sex).lower() == "female" else "male"
    ensure_open_anatomy_asset("attribution", cache_dir=cache_dir)
    ensure_open_anatomy_asset("catalog", cache_dir=cache_dir)
    return ensure_open_anatomy_asset(key, cache_dir=cache_dir)


def load_anatomy_catalog(cache_dir: Path | None = None) -> dict[str, Any]:
    cat_path = ensure_open_anatomy_asset("catalog", cache_dir=cache_dir)
    return json.loads(cat_path.read_text(encoding="utf-8"))
