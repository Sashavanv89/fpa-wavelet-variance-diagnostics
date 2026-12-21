"""
Public U.S. Census Bureau EITS Macro Proxy Loader (`census_loader.py`).

Fetches and caches monthly U.S. economic indicators directly from the Census
Bureau Economic Indicators Time Series JSON API (`api.census.gov/data/timeseries/eits/`).
"""

from __future__ import annotations

import json
import os
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

CENSUS_EITS_BASE = "https://api.census.gov/data/timeseries/eits"


@dataclass(frozen=True)
class CensusSeriesSpec:
    program: str
    category_code: str
    data_type_code: str
    seasonally_adj: str
    series_id: str
    label: str
    adjustment: str
    units: str


DEFAULT_SERIES: tuple[CensusSeriesSpec, ...] = (
    CensusSeriesSpec(
        program="m3",
        category_code="NXA",
        data_type_code="NO",
        seasonally_adj="yes",
        series_id="M3_NXA_NO_SA",
        label="mfg_capgoods_neworders_sa",
        adjustment="SA",
        units="Millions of Dollars",
    ),
    CensusSeriesSpec(
        program="mwts",
        category_code="42",
        data_type_code="SM",
        seasonally_adj="yes",
        series_id="MWTS_42_SM_SA",
        label="wholesale_sales_sa",
        adjustment="SA",
        units="Millions of Dollars",
    ),
    CensusSeriesSpec(
        program="mrts",
        category_code="44000",
        data_type_code="SM",
        seasonally_adj="yes",
        series_id="MRTS_44000_SM_SA",
        label="retail_sales_sa",
        adjustment="SA",
        units="Millions of Dollars",
    ),
    CensusSeriesSpec(
        program="mrts",
        category_code="44000",
        data_type_code="SM",
        seasonally_adj="no",
        series_id="MRTS_44000_SM_NSA",
        label="retail_sales_nsa",
        adjustment="NSA",
        units="Millions of Dollars",
    ),
)


def _default_cache_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "census"


def _build_ssl_context() -> ssl.SSLContext:
    """Use an explicit PEM CA bundle to avoid Windows cert-store ASN1 errors."""
    candidates: list[Path] = []

    env_ca = os.environ.get("SSL_CERT_FILE")
    if env_ca:
        candidates.append(Path(env_ca))

    try:
        import certifi  # type: ignore[import-untyped]

        candidates.append(Path(certifi.where()))
    except ImportError:
        pass

    try:
        from pip._vendor import certifi as pip_certifi  # type: ignore[import-untyped]

        candidates.append(Path(pip_certifi.where()))
    except ImportError:
        pass

    for candidate in candidates:
        if candidate.is_file():
            return ssl.create_default_context(cafile=str(candidate))

    return ssl.create_default_context()


def build_census_url(
    spec: CensusSeriesSpec,
    start_ym: str = "2018-01",
    end_ym: str = "2026-12",
    api_key: str | None = None,
) -> str:
    """Construct an EITS API query URL preserving Census's required literal tokens."""
    url = (
        f"{CENSUS_EITS_BASE}/{spec.program}"
        f"?get=cell_value,error_data,time_slot_id"
        f"&category_code={spec.category_code}"
        f"&data_type_code={spec.data_type_code}"
        f"&seasonally_adj={spec.seasonally_adj}"
        f"&for=us:*"
        f"&time=from+{start_ym}+to+{end_ym}"
    )
    if api_key:
        url += f"&key={api_key}"
    return url


def parse_census_json(json_text: str, spec: CensusSeriesSpec) -> pd.DataFrame:
    """Parse Census EITS list-of-lists JSON onto a continuous monthly ('MS') grid."""
    rows = json.loads(json_text)
    if not isinstance(rows, list) or len(rows) < 2:
        raise ValueError(f"Unexpected or empty Census payload for {spec.series_id}")

    df = pd.DataFrame(rows[1:], columns=rows[0])
    if "time" not in df.columns or "cell_value" not in df.columns:
        raise ValueError(f"Missing expected columns in {spec.series_id}: {list(df.columns)}")

    if "error_data" in df.columns:
        err_flag = df["error_data"].astype(str).str.strip().str.lower()
        if (err_flag == "no").any():
            df = df.loc[err_flag == "no"].copy()

    ym = df["time"].astype(str).str.strip().str.slice(0, 7)
    parsed = pd.DataFrame(
        {
            "date": pd.to_datetime(ym + "-01", errors="coerce"),
            "value": pd.to_numeric(df["cell_value"], errors="coerce"),
        }
    ).dropna(subset=["date"])

    if parsed.empty:
        raise ValueError(f"No valid monthly observations parsed for {spec.series_id}")

    parsed = parsed.sort_values("date").drop_duplicates(subset=["date"], keep="last")

    full_idx = pd.date_range(parsed["date"].min(), parsed["date"].max(), freq="MS")
    reindexed = parsed.set_index("date").reindex(full_idx).rename_axis("date").reset_index()
    reindexed["series_id"] = spec.series_id
    reindexed["was_missing"] = reindexed["value"].isna()
    reindexed["month"] = reindexed["date"].dt.month
    reindexed["label"] = spec.label
    reindexed["adjustment"] = spec.adjustment
    reindexed["units"] = spec.units
    return reindexed


def _download_census_json(
    url: str,
    series_id: str,
    timeout: int = 30,
    retries: int = 2,
) -> str:
    """Fetch Census JSON with fail-fast handling for HTTP 204 / non-429 4xx errors."""
    headers = {
        "User-Agent": "fpa-wavelet-showcase/0.1 (research benchmark)",
        "Accept": "application/json",
        "Connection": "close",
    }
    ctx = _build_ssl_context()
    last_err: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            print(f"  [api]   {series_id} (attempt {attempt}/{retries})...", flush=True)
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                if resp.status == 204:
                    raise RuntimeError(
                        f"HTTP 204 (No Content) for {series_id}. Verify codes/params:\n  {url}"
                    )
                body = resp.read().decode("utf-8").strip()
            if not body:
                raise RuntimeError(
                    f"Empty response body for {series_id}. Verify URL/params:\n  {url}"
                )
            if not body.startswith("["):
                raise RuntimeError(
                    f"Non-JSON response for {series_id} (first 160 chars): {body[:160]}\n  {url}"
                )
            return body
        except urllib.error.HTTPError as exc:
            last_err = exc
            if 400 <= exc.code < 500 and exc.code != 429:
                raise RuntimeError(
                    f"HTTP {exc.code} for {series_id} (not retrying). "
                    f"If Census asks for a key, register free at api.census.gov/data/key_signup.html "
                    f"and set $env:CENSUS_API_KEY.\n  {url}"
                ) from exc
            if attempt < retries:
                wait_s = 2 ** attempt
                print(f"    retrying in {wait_s}s after HTTP {exc.code}", flush=True)
                time.sleep(wait_s)
        except Exception as exc:
            last_err = exc
            if "HTTP 204" in str(exc) or "Non-JSON response" in str(exc):
                raise
            if attempt < retries:
                wait_s = 2 ** attempt
                print(f"    retrying in {wait_s}s after error: {exc}", flush=True)
                time.sleep(wait_s)

    raise RuntimeError(
        f"Failed to download {series_id} after {retries} attempts.\n"
        f"URL: {url}\nLast error: {last_err}"
    ) from last_err


def fetch_census_series(
    spec: CensusSeriesSpec,
    start_ym: str = "2018-01",
    end_ym: str = "2026-12",
    cache_dir: Path | None = None,
    force_refresh: bool = False,
    timeout: int = 30,
    retries: int = 2,
) -> pd.DataFrame:
    """Load one Census EITS series from local cache, or fetch and cache JSON."""
    c_dir = cache_dir if cache_dir is not None else _default_cache_dir()
    c_dir.mkdir(parents=True, exist_ok=True)
    raw_path = c_dir / f"{spec.series_id}.json"

    if raw_path.exists() and raw_path.stat().st_size > 0 and not force_refresh:
        print(f"  [cache] {spec.series_id} -> {raw_path.name}", flush=True)
        json_text = raw_path.read_text(encoding="utf-8")
    else:
        api_key = os.environ.get("CENSUS_API_KEY", "").strip() or None
        url = build_census_url(spec, start_ym=start_ym, end_ym=end_ym, api_key=api_key)
        json_text = _download_census_json(
            url=url, series_id=spec.series_id, timeout=timeout, retries=retries
        )
        raw_path.write_text(json_text, encoding="utf-8")

    return parse_census_json(json_text, spec)


def load_all_census(
    start_ym: str = "2018-01",
    end_ym: str = "2026-12",
    cache_dir: Path | None = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Download/cache all default Census EITS series and save combined panel CSV."""
    c_dir = cache_dir if cache_dir is not None else _default_cache_dir()
    frames = [
        fetch_census_series(
            spec,
            start_ym=start_ym,
            end_ym=end_ym,
            cache_dir=c_dir,
            force_refresh=force_refresh,
        )
        for spec in DEFAULT_SERIES
    ]
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(c_dir / "census_macro_panel.csv", index=False)
    return combined


if __name__ == "__main__":
    panel = load_all_census()
    summary = (
        panel.groupby(["series_id", "label", "adjustment"], as_index=False)
        .agg(
            start_date=("date", "min"),
            end_date=("date", "max"),
            months=("date", "count"),
            missing=("was_missing", "sum"),
            last_value=("value", lambda s: s.dropna().iloc[-1] if s.notna().any() else float("nan")),
        )
    )
    print(f"\nCached Census panel -> {_default_cache_dir() / 'census_macro_panel.csv'}\n")
    print(summary.to_string(index=False))
