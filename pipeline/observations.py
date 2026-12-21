"""
Ground-based measurements (SwissMetNet, ch.meteoschweiz.ogd-smn) and homogeneous climate series
(Swiss NBCN, ch.meteoschweiz.ogd-nbcn).

Writes into the brief:
  now      current 10-minute values at every automatic station (VQHA80.csv) for the map
  key      last ~30 h at the key stations, and their last 8 days (daily values and anomalies)
  climate  yearly and monthly homogeneous temperature anomalies (vs 1991-2020), year-to-date rank
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd

from geo import STATIONS
from ogd import DATA, get, r1, read_station_csv, station_file

SMN = "ch.meteoschweiz.ogd-smn"
NBCN = "ch.meteoschweiz.ogd-nbcn"
CLIMATE_STATIONS = ["BAS", "BER", "GVE", "SMA", "LUG", "SIO", "DAV", "SAE", "NEU", "SAM", "OTL", "LUZ", "PAY", "JUN"]


# ---------------------------------------------------------------- current values, all stations
def parse_vqha80(content: bytes, meta: pd.DataFrame | None) -> dict:
    df = pd.read_csv(io.BytesIO(content), sep=";", encoding="cp1252", na_values=["", "-"])
    scol, tcol = df.columns[0], df.columns[1]
    df[tcol] = pd.to_datetime(df[tcol].astype(str).str[:12], format="%Y%m%d%H%M", utc=True)
    pts = []
    for _, r in df.iterrows():
        ab = str(r[scol]).strip()
        lat = lon = alt = None
        name = ab
        if meta is not None and ab in meta.index:
            m = meta.loc[ab]
            lat, lon, alt, name = m["station_coordinates_wgs84_lat"], m["station_coordinates_wgs84_lon"], m["station_height_masl"], m["station_name"]
        if lat is None:
            continue
        pts.append({"a": ab, "n": name, "lat": r1(lat, 4), "lon": r1(lon, 4), "z": r1(alt, 0),
                    "T": r1(r.get("tre200s0")), "rr": r1(r.get("rre150z0")), "gust": r1(r.get("fu3010z1"), 0),
                    "rh": r1(r.get("ure200s0"), 0), "sun": r1(r.get("sre000z0"), 0), "p": r1(r.get("pp0qnhs0")),
                    "gr": r1(r.get("gre000z0"), 0)})
    return {"time": df[tcol].max().isoformat(), "points": pts}


def current_all() -> dict:
    meta = pd.read_csv(io.BytesIO(get(f"{DATA}/{SMN}/ogd-smn_meta_stations.csv").content), sep=";", encoding="cp1252").set_index("station_abbr")
    return add_pv(parse_vqha80(get(f"{DATA}/ch.meteoschweiz.messwerte-aktuell/VQHA80.csv").content, meta))


def add_pv(now: dict) -> dict:
    """Potential PV output right now (kW per kWp) at each station measuring global radiation."""
    import solar

    for p in now["points"]:
        if p.get("gr") is not None:
            p["pv"] = r1(float(solar.power([now["time"]], [p["gr"]], [p.get("T")], p["lat"], p["lon"])[0]), 2)
    return now


# ---------------------------------------------------------------- daily climatology (cached)
def daily_climatology(df: pd.DataFrame) -> pd.DataFrame:
    """1991-2020 daily normals by day of year, smoothed with a 31-day circular window."""
    d = df.loc["1991-01-01":"2020-12-31"]
    out = {}
    for col in ("tre200d0", "tre200dx", "tre200dn", "rre150d0", "sre000d0"):
        if col not in d:
            continue
        s = d[col].groupby(d.index.day_of_year).mean().reindex(range(1, 367)).interpolate(limit_direction="both")
        ext = pd.concat([s.iloc[-15:], s, s.iloc[:15]])
        out[col] = ext.rolling(31, center=True).mean().iloc[15:-15].values
    return pd.DataFrame(out, index=range(1, 367))


def climatology_cached(abbr: str, cache: Path) -> pd.DataFrame:
    p = cache / f"clim_daily_{abbr.lower()}.csv"
    if p.exists():
        return pd.read_csv(p, index_col=0)
    c = daily_climatology(station_file(SMN, abbr, "d", "historical"))
    cache.mkdir(parents=True, exist_ok=True)
    c.round(3).to_csv(p)
    return c


def monthly_normals(clim: pd.DataFrame) -> dict:
    """1991-2020 monthly mean temperature (°C) and precipitation total (mm) from the daily normals."""
    month = pd.Series(pd.date_range("2001-01-01", "2001-12-31").month, index=range(1, 366))
    c = clim.loc[1:365]
    out = {}
    if "tre200d0" in c:
        out["T"] = [r1(v) for v in c["tre200d0"].groupby(month).mean()]
    if "rre150d0" in c:
        out["P"] = [r1(v, 0) for v in c["rre150d0"].groupby(month).sum()]
    return out


# ---------------------------------------------------------------- key stations
def key_station(abbr: str, cache: Path, days: int = 8) -> dict:
    now = station_file(SMN, abbr, "t", "now")
    d = station_file(SMN, abbr, "d", "recent")
    clim = climatology_cached(abbr, cache)
    last = now.dropna(subset=[c for c in ("tre200s0",) if c in now]).iloc[-1]
    h = now.resample("30min").last()
    rr = now["rre150z0"].resample("1h").sum(min_count=1) if "rre150z0" in now else None
    tail = d.iloc[-days:]
    doy = np.minimum(np.asarray(tail.index.day_of_year), 366)
    sun_in_minutes = "sre000d0" in d and float(np.nanmax(d["sre000d0"].tail(400).values)) > 24
    out = {
        "a": abbr,
        "time": now.index.max().isoformat(),
        "T": r1(last.get("tre200s0")), "gust": r1(last.get("fu3010z1"), 0), "rh": r1(last.get("ure200s0"), 0),
        "p": r1(last.get("pp0qnhs0")), "snow": r1(last.get("htoauts0"), 0),
        "rr24": r1(now["rre150z0"].iloc[-144:].sum()) if "rre150z0" in now else None,
        "sun24": r1(now["sre000z0"].iloc[-144:].sum() / 60) if "sre000z0" in now else None,
        "t30": [t.isoformat() for t in h.index], "T30": [r1(v) for v in h.get("tre200s0", pd.Series(dtype=float))],
        "th": [t.isoformat() for t in rr.index] if rr is not None else [], "rrh": [r1(v) for v in rr] if rr is not None else [],
        "days": [t.date().isoformat() for t in tail.index],
        "Td": [r1(v) for v in tail.get("tre200d0", [])],
        "Tx": [r1(v) for v in tail.get("tre200dx", [])],
        "Tn": [r1(v) for v in tail.get("tre200dn", [])],
        "rr": [r1(v) for v in tail.get("rre150d0", [])],
        # sunshine is given in minutes; decide on the whole series (a dull day of 20 minutes is not 20 hours)
        "sun": [r1(v / 60 if sun_in_minutes else v) for v in tail.get("sre000d0", [])],
        "gr": [r1(v, 0) for v in tail.get("gre000d0", [])],  # daily mean global radiation, W/m2
        "Tanom": [r1(a - b) for a, b in zip(tail.get("tre200d0", []), clim["tre200d0"].reindex(doy).values)] if "tre200d0" in clim else [],
        "rrnorm": r1(clim["rre150d0"].reindex(doy).sum()) if "rre150d0" in clim else None,
        "sunnorm": r1(clim["sre000d0"].reindex(doy).sum() / (60 if clim["sre000d0"].max() > 24 else 1)) if "sre000d0" in clim else None,
        "mnorm": monthly_normals(clim),
    }
    return out


# ---------------------------------------------------------------- climate (homogeneous NBCN)
PREINDUSTRIAL = (1880, 1940)


def rebase(Y: pd.DataFrame, M: pd.DataFrame, period=PREINDUSTRIAL, min_years: int = 40):
    """Anomalies against a pre-industrial reference instead of 1991-2020. An anomaly series keeps its shape when
    the reference changes, so each station's 1880-1940 mean (per calendar month for monthly values) is
    subtracted. Stations without 40 years in that period are left out; with fewer than 3 left, keep 1991-2020."""
    a, b = period
    yb = Y.loc[(Y.index >= a) & (Y.index <= b)]
    keep = [c for c in Y.columns if yb[c].count() >= min_years and c in M.columns]
    if len(keep) < 3:
        print(f"climate: only {len(keep)} stations cover {a}-{b}, staying with 1991-2020")
        return Y, M, "1991–2020"
    Y2 = Y[keep] - yb[keep].mean()
    mb = M.loc[(M.index.year >= a) & (M.index.year <= b), keep]
    clim = mb.groupby(mb.index.month).mean()
    M2 = M[keep] - clim.reindex(M.index.month).set_axis(M.index)
    return Y2, M2, f"{a}–{b}"


def climate(stations=CLIMATE_STATIONS) -> dict:
    yearly, monthly = {}, {}
    for ab in stations:
        try:
            y = station_file(NBCN, ab, "y", None)
            m = station_file(NBCN, ab, "m", None)
        except Exception as e:
            print(f"climate: {ab} skipped: {e}")
            continue
        if "th9120yv" in y:
            yearly[ab] = y["th9120yv"].groupby(y.index.year).last()
        if "th9120mv" in m:
            monthly[ab] = m["th9120mv"]
    Y = pd.DataFrame(yearly)
    M = pd.DataFrame(monthly)
    if M.empty or Y.empty:
        raise RuntimeError(f"no homogeneous series read (yearly {list(Y.columns)}, monthly {list(M.columns)})")
    Y, M, base = rebase(Y, M)
    # network mean only where at least 2/3 of the stations report
    ymean = Y.mean(axis=1)[Y.count(axis=1) >= max(3, int(0.66 * Y.shape[1]))]
    mmean = M.mean(axis=1)[M.count(axis=1) >= max(3, int(0.66 * M.shape[1]))]
    cur = mmean.index.max()
    year, nmon = cur.year, cur.month
    ytd = mmean[mmean.index.month <= nmon]
    ytd_by_year = ytd.groupby(ytd.index.year).agg(["mean", "count"])
    ytd_by_year = ytd_by_year[ytd_by_year["count"] == nmon]["mean"]
    rank = int((ytd_by_year > ytd_by_year.get(year, np.nan)).sum() + 1) if year in ytd_by_year else None
    thisyear = mmean[mmean.index.year == year]
    full = ymean[ymean.index < year]
    return {
        "stations": list(Y.columns), "years": [int(v) for v in full.index], "anom": [r1(v, 2) for v in full.values],
        "year": int(year), "months": [r1(v, 2) for v in thisyear.values], "ytd": r1(ytd_by_year.get(year), 2),
        "rank": rank, "nyears": int(len(ytd_by_year)), "nmon": int(nmon), "base": base,
        "norm9120": r1(ymean.loc[1991:2020].mean(), 2) if base != "1991–2020" else 0.0,
        "ytd_top": [[int(k), r1(v, 2)] for k, v in ytd_by_year.sort_values(ascending=False).head(5).items()],
        "warmest": [[int(k), r1(v, 2)] for k, v in full.sort_values(ascending=False).head(5).items()],
    }


def run(cache: Path) -> dict:
    out = {"now": current_all(), "key": [], "errors": {}}
    for ab, *_ in STATIONS:
        try:
            out["key"].append(key_station(ab, cache))
        except Exception as e:  # one station failing must not stop the page
            out["errors"][ab] = str(e)[:200]
            print(f"key station {ab}: {type(e).__name__}: {e}")
    return out
