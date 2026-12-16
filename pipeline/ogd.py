"""
Shared helpers for MeteoSwiss Open Government Data (OGD) on the federal STAC API (data.geo.admin.ch).

Conventions (opendatadocs.meteoswiss.ch/general/download):
  * station CSVs: ';' separator, '.' decimals, Windows-1252, timestamps 'dd.mm.yyyy HH:MM' in UTC
  * local forecast CSVs: ';' separator, Latin-1, timestamps 'YYYYMMDDHHMM' in UTC
  * granularities t (10 min), h, d, m, y; update frequencies now / recent / historical
  * t and h timestamps mark the END of the interval, d/m/y the START
"""
from __future__ import annotations

import io
import json
import random
import time
from pathlib import Path

import pandas as pd
import requests

STAC = "https://data.geo.admin.ch/api/stac/v1"
DATA = "https://data.geo.admin.ch"
UA = {"User-Agent": "swiss-weather-brief (github.com; open-data dashboard)"}
_session = requests.Session()
_session.headers.update(UA)


def get(url: str, *, method: str = "GET", json_body=None, timeout: int = 60, tries: int = 5, stream=False) -> requests.Response:
    """HTTP with truncated exponential backoff and jitter, as swisstopo asks."""
    for k in range(tries):
        try:
            r = _session.request(method, url, json=json_body, timeout=timeout, stream=stream)
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"{r.status_code} for {url}")
            r.raise_for_status()
            return r
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as e:
            if k == tries - 1 or (isinstance(e, requests.HTTPError) and e.response is not None and e.response.status_code in (403, 404)):
                raise
            time.sleep(min(30, 2 ** k) * (0.5 + random.random()))
    raise RuntimeError("unreachable")


def item_assets(collection: str, item: str) -> dict[str, str]:
    """{asset name: href} for one STAC item, e.g. ('ch.meteoschweiz.ogd-smn', 'sma')."""
    js = get(f"{STAC}/collections/{collection}/items/{item}").json()
    return {k: v["href"] for k, v in js.get("assets", {}).items()}


def search(collection: str, start: str, end: str, limit: int = 100) -> list[dict]:
    """All STAC items of a collection whose datetime falls in [start, end] (ISO strings, UTC)."""
    body = {"collections": [collection], "datetime": f"{start}/{end}", "limit": limit}
    out, url, method = [], f"{STAC}/search", "POST"
    while url:
        js = get(url, method=method, json_body=body).json()
        out += js.get("features", [])
        nxt = [l for l in js.get("links", []) if l.get("rel") == "next"]
        if not nxt:
            break
        url, method = nxt[0]["href"], nxt[0].get("method", "GET")
        body = nxt[0].get("body", body) if method == "POST" else None
    return out


def read_station_csv(content: bytes) -> pd.DataFrame:
    """Parse a station CSV (SMN, NBCN...) into a frame indexed by UTC time."""
    df = pd.read_csv(io.BytesIO(content), sep=";", encoding="cp1252", na_values=["", "-"])
    tcol = "reference_timestamp" if "reference_timestamp" in df.columns else df.columns[1]
    df[tcol] = pd.to_datetime(df[tcol], format="%d.%m.%Y %H:%M", utc=True)
    return df.set_index(tcol).sort_index()


def station_file(collection: str, abbr: str, gran: str, freq: str) -> pd.DataFrame:
    """One station file, e.g. station_file('ch.meteoschweiz.ogd-smn', 'SMA', 't', 'now')."""
    a = abbr.lower()
    short = collection.split(".")[-1]
    url = f"{DATA}/{collection}/{a}/{short}_{a}_{gran}_{freq}.csv"
    try:
        return read_station_csv(get(url).content)
    except requests.HTTPError:  # fall back to the STAC item (file naming can change)
        assets = item_assets(collection, a)
        key = next(k for k in assets if k.endswith(f"_{gran}_{freq}.csv"))
        return read_station_csv(get(assets[key]).content)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False, default=_clean))


def _clean(o):
    try:
        import numpy as np

        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return None if not np.isfinite(o) else float(o)
    except ImportError:
        pass
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    raise TypeError(type(o))


def r1(x, nd=1):
    """Round, mapping NaN/None to None so the JSON stays valid."""
    try:
        if x is None or pd.isna(x):
            return None
        return round(float(x), nd)
    except (TypeError, ValueError):
        return None
