"""
Local forecasts (ch.meteoschweiz.ogd-local-forecasting): MeteoSwiss' post-processed point forecasts,
hourly for 9 days, with 10 % and 90 % quantiles, for ~6000 points. We keep the key stations.

Each parameter is one CSV with every point (up to ~33 MB for hourly parameters), so files are read in
chunks and filtered on point_type_id = 1 (weather stations).

The first run of each UTC day is archived in cache/fc_archive.csv so later runs can verify the daily
maximum/minimum temperature and precipitation against what the stations measured.
"""
from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from geo import PLACES, STATIONS
from ogd import DATA, STAC, get, r1

COL = "ch.meteoschweiz.ogd-local-forecasting"
TZ = ZoneInfo("Europe/Zurich")
HOURLY = ["tre200h0", "treq10h0", "treq90h0", "rre150h0", "rreq10h0", "rreq90h0", "fu3010h1", "fu3q90h1",
          "sre000h0", "zprfr0hs", "nprolohs", "npromths", "nprohihs", "dkl010h0", "fu3010h0"]
THREE_H = ["rp0003i0", "jww003i0"]
DAILY = ["tre200px", "tre200pn", "tre200dx", "tre200dn", "rka150p0", "rka150d0", "rreq10p0", "rreq90p0", "jp2000d0"]
SYMBOLS = json.loads((Path(__file__).resolve().parent.parent / "geo" / "symbols_fr.json").read_text())


def latest_run_assets() -> tuple[str, dict[str, str]]:
    today = datetime.now(TZ)
    for d in (today, today - pd.Timedelta(days=1)):
        try:
            js = get(f"{STAC}/collections/{COL}/items/{d.strftime('%Y%m%d')}-ch").json()
        except Exception:
            continue
        assets = {k: v["href"] for k, v in js.get("assets", {}).items()}
        runs = sorted({k.split(".")[2] for k in assets if k.count(".") >= 4})
        for run in reversed(runs):  # newest run with all daily parameters
            sel = {k.split(".")[3]: v for k, v in assets.items() if k.split(".")[2] == run}
            if all(p in sel for p in ("tre200px", "tre200h0", "rre150h0")):
                return run, sel
    raise RuntimeError("no local-forecast run found")


def point_ids(pts: pd.DataFrame) -> dict[tuple[int, int], str]:
    """{(point_type_id, point_id): code} for the key stations (type 1) and the places (type 2, by postal code)."""
    out = {}
    st = pts[(pts["point_type_id"] == 1) & pts["station_abbr"].isin({s[0] for s in STATIONS})]
    for pid, ab in zip(st["point_id"].astype(int), st["station_abbr"]):
        out[(1, pid)] = ab
    if "postal_code" in pts.columns:
        pc = pts[pts["point_type_id"] == 2]
        for code, _, lat, lon, _, plz in PLACES:
            m = pc[pd.to_numeric(pc["postal_code"], errors="coerce") == plz]
            if len(m):
                if len(m) > 1 and "point_coordinates_wgs84_lat" in m:  # several points per postal code: the nearest one
                    d = (m["point_coordinates_wgs84_lat"] - lat) ** 2 + (m["point_coordinates_wgs84_lon"] - lon) ** 2
                    m = m.loc[[d.idxmin()]]
                out[(2, int(m["point_id"].iloc[0]))] = code
            else:
                print(f"local forecast: no point for postal code {plz} ({code})")
    return out


def read_param(href: str, param: str, keys: set[tuple[int, int]]) -> pd.DataFrame:
    rows = []
    types = {k[0] for k in keys}
    ids = {k[1] for k in keys}
    with get(href, stream=True, timeout=300) as r:
        r.raw.decode_content = True
        for ch in pd.read_csv(r.raw, sep=";", encoding="latin-1", chunksize=200_000):
            ch = ch[ch["point_type_id"].isin(types) & ch["point_id"].isin(ids)]
            ch = ch[[(int(a), int(b)) in keys for a, b in zip(ch["point_type_id"], ch["point_id"])]]
            if len(ch):
                rows.append(ch)
    if not rows:
        return pd.DataFrame(columns=["point_type_id", "point_id", "t", param])
    df = pd.concat(rows)
    tcol = next(c for c in df.columns if c.lower() in ("date", "time"))
    df["t"] = pd.to_datetime(df[tcol].astype("int64").astype(str), format="%Y%m%d%H%M", utc=True)
    vcol = param if param in df.columns else df.columns[-2 if df.columns[-1] == "t" else -1]
    return df[["point_type_id", "point_id", "t"]].assign(**{param: pd.to_numeric(df[vcol], errors="coerce")})


def run(cache: Path) -> dict:
    run_id, assets = latest_run_assets()
    pts = pd.read_csv(io.BytesIO(get(f"{DATA}/{COL}/ogd-local-forecasting_meta_point.csv").content), sep=";", encoding="latin-1")
    idmap = point_ids(pts)
    frames = {p: read_param(assets[p], p, set(idmap)) for p in HOURLY + THREE_H + DAILY if p in assets}
    hourly = _merge([frames[p] for p in HOURLY + THREE_H if p in frames])
    daily = _merge([frames[p] for p in DAILY if p in frames])
    points = []
    for (ptype, pid), ab in idmap.items():
        h = hourly[(hourly["point_type_id"] == ptype) & (hourly["point_id"] == pid)].set_index("t").sort_index()
        d = daily[(daily["point_type_id"] == ptype) & (daily["point_id"] == pid)].set_index("t").sort_index()
        points.append(add_pv({"a": ab, **pack_hourly(h), "daily": pack_daily(d)}))
    run_time = datetime.strptime(run_id, "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
    archive(cache, run_time, points)
    return {"run": run_time.isoformat(), "points": points}


def _merge(frames):
    out = None
    for f in frames:
        out = f if out is None else out.merge(f, on=["point_type_id", "point_id", "t"], how="outer")
    return out if out is not None else pd.DataFrame(columns=["point_type_id", "point_id", "t"])


def add_pv(p: dict) -> dict:
    """Potential PV output from the forecast sunshine duration (sunshine minutes are counted over the hour
    ending at the time stamp)."""
    try:
        import solar
        from geo import point

        if not p.get("sun") or all(v is None for v in p["sun"]):
            return p
        _, _, la, lo, _ = point(p["a"])
        t = pd.to_datetime(p["t"], utc=True) - pd.Timedelta(minutes=30)
        p["pv"] = solar.series(t, solar.ghi_from_sunshine(t, p["sun"], la, lo), [np.nan if v is None else v for v in p["T"]], la, lo)
    except Exception as e:
        print(f"local forecast PV {p.get('a')}: {e}")
    return p


def pack_hourly(h: pd.DataFrame) -> dict:
    col = lambda c, nd=1: [r1(v, nd) for v in h[c]] if c in h else []
    return {"t": [t.isoformat() for t in h.index], "T": col("tre200h0"), "T10": col("treq10h0"), "T90": col("treq90h0"),
            "rr": col("rre150h0"), "rr10": col("rreq10h0"), "rr90": col("rreq90h0"), "gust": col("fu3010h1", 0),
            "gust90": col("fu3q90h1", 0), "wind": col("fu3010h0", 0), "wdir": col("dkl010h0", 0), "sun": col("sre000h0", 0),
            "zero": col("zprfr0hs", 0), "pop3": col("rp0003i0", 0), **clouds(h),
            "sym3": [None if pd.isna(v) else int(v) for v in h["jww003i0"]] if "jww003i0" in h else []}


def cloud_percent(v: pd.Series) -> pd.Series:
    """Cloud cover in %, whatever the file's unit: a fraction (0-1), octas (0-8) or per cent."""
    v = pd.to_numeric(v, errors="coerce")
    mx = v.max(skipna=True)
    if pd.isna(mx):
        return v
    return (v * 100 if mx <= 1.0 else v * 12.5 if mx <= 8.0 else v).clip(0, 100)


def clouds(h: pd.DataFrame) -> dict:
    """Low, middle and high cloud cover in %, and the total under random overlap."""
    out, frac = {}, []
    for k, c in (("low", "nprolohs"), ("mid", "npromths"), ("high", "nprohihs")):
        if c in h:
            pc = cloud_percent(h[c])
            out[k] = [r1(v, 0) for v in pc]
            frac.append(pc / 100)
    if frac:
        clear = np.ones(len(h))
        for f in frac:
            clear = clear * (1 - f.fillna(0).values)
        tot = pd.Series(100 * (1 - clear), index=h.index).where(frac[0].notna())
        out["C"] = [r1(v, 0) for v in tot]
    return out


def pack_daily(d: pd.DataFrame) -> list[dict]:
    out = []
    for t, r in d.iterrows():
        code = r.get("jp2000d0")
        code = int(code) if pd.notna(code) else None
        out.append({"d": t.date().isoformat(), "sym": code, "txt": SYMBOLS.get(str(code), "") if code else "",
                    "tx": r1(r.get("tre200px")), "tn": r1(r.get("tre200pn")), "txu": r1(r.get("tre200dx")), "tnu": r1(r.get("tre200dn")),
                    "rr": r1(r.get("rka150p0")), "rru": r1(r.get("rka150d0")), "rr10": r1(r.get("rreq10p0")), "rr90": r1(r.get("rreq90p0"))})
    return out


# ---------------------------------------------------------------- verification archive
def archive(cache: Path, run_time: datetime, points: list[dict]) -> None:
    p = cache / "fc_archive.csv"
    old = pd.read_csv(p) if p.exists() else pd.DataFrame(columns=["run_day", "a", "day", "lead", "tx", "tn", "rr"])
    run_day = run_time.date().isoformat()
    if (old["run_day"] == run_day).any():
        return
    rows = []
    for pt in points:
        for k in pt["daily"]:
            lead = (pd.Timestamp(k["d"]).date() - run_time.date()).days
            if 0 <= lead <= 8:
                rows.append({"run_day": run_day, "a": pt["a"], "day": k["d"], "lead": lead, "tx": k["txu"], "tn": k["tnu"], "rr": k["rru"]})
    new = pd.concat([old, pd.DataFrame(rows)])
    new = new[pd.to_datetime(new["run_day"]) >= pd.Timestamp(run_time.date()) - pd.Timedelta(days=60)]
    cache.mkdir(parents=True, exist_ok=True)
    new.to_csv(p, index=False)


def verify(cache: Path, key: list[dict]) -> dict:
    """Mean absolute error of the daily maximum by lead time, against the stations' daily values."""
    p = cache / "fc_archive.csv"
    if not p.exists():
        return {}
    fc = pd.read_csv(p)
    obs = [{"a": k["a"], "day": d, "otx": tx, "otn": tn} for k in key for d, tx, tn in zip(k.get("days", []), k.get("Tx", []), k.get("Tn", []))]
    if not obs:
        return {}
    m = fc.merge(pd.DataFrame(obs), on=["a", "day"]).dropna(subset=["tx", "otx"])
    if m.empty:
        return {}
    m["etx"] = (m["tx"] - m["otx"]).abs()
    by = m.groupby("lead")["etx"].agg(["mean", "count"]).reset_index()
    return {"lead": [int(v) for v in by["lead"]], "mae": [r1(v, 2) for v in by["mean"]], "n": [int(v) for v in by["count"]],
            "bias": r1((m["tx"] - m["otx"]).mean(), 2), "days": int(m["day"].nunique())}
