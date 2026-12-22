"""Fetch MapBiomas Indonesia Collection 4.1 coverage and transition data."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import httpx

BASE_URL = "https://prd.plataforma.mapbiomas.org/api/v1/indonesia"
HEADERS = {"tenant-id": "mapbiomas"}

COVERAGE_SUBTHEME = "coverage-copia-p0wwe2_coverage-wdzhq4"
TRANSITIONS_SUBTHEME = "coverage-copia-p0wwe2_coverage-wdzhq4_transitions-puhdqn"
LEGEND_KEY = "coverage-ge7k3g"
TERRITORY_CATEGORY_ID = 2  # Island Group

ISLANDS = {
    "Java": {"territory_id": "4-2-4", "api_name": "Jawa"},
    "Sumatra": {"territory_id": "4-2-2", "api_name": "Sumatera"},
    "Kalimantan": {"territory_id": "4-2-7", "api_name": "Kalimantan"},
    "Papua": {"territory_id": "4-2-6", "api_name": "Papua"},
}

LEVEL2_PIXELS = [
    3,  # 1.1 Forest Formation
    5,  # 1.2 Mangrove
    76,  # 1.3 Peat Swamp Forest
    64,  # 1.4 Sago
    12,  # 2.1 Savannah
    11,  # 2.2 Wetland
    13,  # 2.3 Other Natural Vegetation
    40,  # 3.1 Rice Paddy
    46,  # 3.2 Coffee
    35,  # 3.3 Oil Palm
    49,  # 3.4 Rubber
    48,  # 3.5 Perennial Crops
    80,  # 3.6 Timber Plantation
    9,  # 3.7 Forest Plantation
    21,  # 3.8 Other Agriculture
    30,  # 4.1 Mining Pit
    24,  # 4.2 Urban Area
    92,  # 4.3 Rocky Surface
    25,  # 4.4 Other Non-Vegetation
    31,  # 5.1 Aquaculture
    33,  # 5.2 River, Lake, Ocean
    27,  # 6.  Not Observed
]

COVERAGE_YEARS = list(range(1999, 2025))
TRANSITION_PERIODS = [
    (1999, 2004),
    (2004, 2009),
    (2009, 2014),
    (2014, 2019),
    (2019, 2024),
]


def get_with_retry(
    client: httpx.Client,
    url: str,
    params: list[tuple[str, str | int]] | None = None,
    retries: int = 3,
) -> dict:
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            last_exc = exc
            print(f"    [attempt {attempt}/{retries} failed: {exc}]", flush=True)
            if attempt < retries:
                time.sleep(3.0 * attempt)
    raise RuntimeError(f"Failed after {retries} attempts: {url}") from last_exc


def fetch_legend(client: httpx.Client) -> dict:
    return get_with_retry(client, f"{BASE_URL}/legends/by/key/{LEGEND_KEY}")


def fetch_coverage(client: httpx.Client, territory_id: str, years: list[int]) -> dict:
    params: list[tuple[str, str | int]] = [
        ("territoryId", territory_id),
        ("territoryCategoryId", TERRITORY_CATEGORY_ID),
        ("subthemeKey", COVERAGE_SUBTHEME),
        ("legendKey", LEGEND_KEY),
    ]
    for y in years:
        params.append(("year", y))
    for px in LEVEL2_PIXELS:
        params.append(("pixelValue", px))
    return get_with_retry(client, f"{BASE_URL}/statistics/area", params=params)


def fetch_transitions(
    client: httpx.Client, territory_id: str, year_from: int, year_to: int
) -> dict:
    params: list[tuple[str, str | int]] = [
        ("territoryId", territory_id),
        ("territoryCategoryId", TERRITORY_CATEGORY_ID),
        ("subthemeKey", TRANSITIONS_SUBTHEME),
        ("legendKey", LEGEND_KEY),
        ("year", year_from),
        ("year", year_to),
    ]
    for px in LEVEL2_PIXELS:
        params.append(("fromPixelValue", px))
        params.append(("toPixelValue", px))
    return get_with_retry(
        client, f"{BASE_URL}/statistics/transitions/area", params=params
    )


def fetch_island(name: str, info: dict, existing: dict | None) -> tuple[str, dict]:
    tid = info["territory_id"]
    entry = (
        dict(existing)
        if existing
        else {
            "territory_id": tid,
            "api_name": info["api_name"],
            "coverage": None,
            "transitions": {},
        }
    )
    with httpx.Client(headers=HEADERS, timeout=300.0) as client:
        existing_cov = entry.get("coverage")
        existing_years = set()
        if existing_cov:
            for s in existing_cov.get("statistic", []):
                y = s["year"]
                existing_years.add(int(y[0] if isinstance(y, list) else y))
        if not set(COVERAGE_YEARS).issubset(existing_years):
            print(
                f"[{name}] fetching coverage {COVERAGE_YEARS[0]}-{COVERAGE_YEARS[-1]}...",
                flush=True,
            )
            entry["coverage"] = fetch_coverage(client, tid, COVERAGE_YEARS)
            print(f"[{name}] coverage done.", flush=True)
        for y0, y1 in TRANSITION_PERIODS:
            key = f"{y0}-{y1}"
            if key not in entry["transitions"] or not entry["transitions"][key]:
                print(f"[{name}] fetching transitions {key}...", flush=True)
                t0 = time.monotonic()
                entry["transitions"][key] = fetch_transitions(client, tid, y0, y1)
                dt = time.monotonic() - t0
                n_items = sum(
                    len(s.get("items", []))
                    for s in entry["transitions"][key].get("statistic", [])
                )
                print(
                    f"[{name}] transitions {key} done ({n_items} items in {dt:.1f}s).",
                    flush=True,
                )
    return name, entry


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_DIR / "mapbiomas_col4_raw.json"

    if out_path.exists():
        result = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        result = {
            "metadata": {
                "source": "MapBiomas Indonesia Collection 4.1 (Platform API)",
                "base_url": BASE_URL,
                "coverage_subtheme": COVERAGE_SUBTHEME,
                "transitions_subtheme": TRANSITIONS_SUBTHEME,
                "legend_key": LEGEND_KEY,
                "fetched_at_utc": datetime.now(UTC).isoformat(),
                "coverage_years": COVERAGE_YEARS,
                "transition_periods": TRANSITION_PERIODS,
            },
            "legend": None,
            "islands": {},
        }

    if not result.get("legend"):
        with httpx.Client(headers=HEADERS, timeout=60.0) as client:
            print("Fetching legend...", flush=True)
            result["legend"] = fetch_legend(client)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {
            pool.submit(fetch_island, name, info, result["islands"].get(name)): name
            for name, info in ISLANDS.items()
        }
        for fut in as_completed(futures):
            name, entry = fut.result()
            result["islands"][name] = entry
            result["metadata"]["fetched_at_utc"] = datetime.now(UTC).isoformat()
            result["metadata"]["coverage_years"] = COVERAGE_YEARS
            result["metadata"]["transition_periods"] = TRANSITION_PERIODS
            out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(f"Checkpoint saved after {name}.", flush=True)

    size_kb = out_path.stat().st_size / 1024
    print(f"All islands fetched! Saved to {out_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
