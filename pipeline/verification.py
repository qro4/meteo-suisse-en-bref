"""
Verification of past forecasts against the stations' daily measurements.

Each day, the first run of every source is archived as daily values per town and lead time:
  tx, tn  daily maximum and minimum temperature (degC)
  rr      daily precipitation (mm)
  sun     sunshine duration (h)            MeteoSwiss local forecast only
  ghi     daily mean global radiation (W/m2), from the forecast radiation (or from sunshine for MeteoSwiss)
Sources: local (MeteoSwiss local forecast), icon (ICON-CH2-EPS median), ifs, aifs, arome, claef.
Measurements of the key stations are archived as well, so that every forecast can be checked once its day
is over. Errors are summarised by lead time and by month.

Model values come from the nearest grid point without altitude correction, and the IFS/AIFS/ICON series
are 6-hourly, which smooths the daily extremes: part of their error is that, not the model.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ogd import r1

FC = "verif_fc.csv.gz"
OBS = "verif_obs.csv.gz"
VARS = ("tx", "tn", "rr", "sun", "ghi")
KEEP_DAYS = 400
TZ = "Europe/Zurich"
SOURCES = {"local": "Prévision locale MétéoSuisse", "icon": "ICON-CH2-EPS", "ifs": "IFS", "aifs": "AIFS", "arome": "AROME", "claef": "C-LAEF"}


def _daily(t, T=None, P=None, sun=None, ghi=None, accumulated=False) -> pd.DataFrame:
    """Daily values by local day from a time series. P: amounts per step, or accumulated (then differenced)."""
    idx = pd.DatetimeIndex(pd.to_datetime(t, utc=True)).tz_convert(TZ)
    df = pd.DataFrame(index=idx)
    num = lambda a: np.array([np.nan if v is None else v for v in a], float)
    if T is not None and len(T):
        df["T"] = num(T)
    if P is not None and len(P):
        p = num(P)
        if accumulated:
            p = np.diff(np.fmax.accumulate(np.nan_to_num(p)), prepend=0.0)
        df["P"] = p
    if sun is not None and len(sun):
        df["S"] = num(sun)
    if ghi is not None and len(ghi):
        df["G"] = num(ghi)
    if df.empty:
        return pd.DataFrame()
    # precipitation and sunshine are stamped at the end of their interval: count them on the day it ends in
    day_end = (idx - pd.Timedelta(minutes=1)).date
    out = pd.DataFrame(index=sorted(set(idx.date)))
    if "T" in df:
        g = df["T"].groupby(idx.date)
        out["tx"], out["tn"], out["nT"] = g.max(), g.min(), g.count()
    if "P" in df:
        out["rr"] = df["P"].groupby(day_end).sum(min_count=1)
    if "S" in df:
        out["sun"] = df["S"].groupby(day_end).sum(min_count=1) / 60
    if "G" in df:
        out["ghi"] = df["G"].groupby(idx.date).mean()
    return out


def forecast_days(brief: dict) -> list[dict]:
    """Daily forecast values of every source for every town: [{src, a, day, tx, tn, rr, sun, ghi}]."""
    rows = []

    def add(src, a, d: pd.DataFrame, min_t=1):
        for day, r in d.iterrows():
            row = {"src": src, "a": a, "day": day.isoformat()}
            for v in VARS:
                if v in r and np.isfinite(r[v]):
                    row[v] = round(float(r[v]), 2)
            if "nT" in r and r.get("nT", 0) < min_t:  # a day with too few values gives no extremes
                row.pop("tx", None)
                row.pop("tn", None)
            if len(row) > 3:
                rows.append(row)

    lf = (brief.get("local") or {}).get("points") or []
    for p in lf:
        pv = p.get("pv") or {}
        d = _daily(p["t"], p.get("T"), p.get("rr"), p.get("sun"), None)
        if pv.get("ghi"):
            g = _daily(pv["t"], ghi=pv["ghi"])
            d = d.join(g[["ghi"]], how="left") if not g.empty else d
        add("local", p["a"], d, min_t=20)
    ch2 = ((brief.get("icon") or {}).get("ch2") or {})
    if ch2.get("plumes") and ch2.get("ref"):
        ref = pd.Timestamp(ch2["ref"].replace("Z", "")).tz_localize("UTC")
        for a, pl in ch2["plumes"].items():
            tT = [ref + pd.Timedelta(hours=h) for h in pl["T"]["h"]]
            tP = [ref + pd.Timedelta(hours=h) for h in pl["P"]["h"]]
            dT = _daily(tT, pl["T"]["q50"])
            dP = _daily(tP, P=pl["P"]["q50"], accumulated=True)
            add("icon", a, dT.join(dP[["rr"]], how="outer") if not dP.empty else dT, min_t=4)
    ec = (brief.get("ecmwf") or {}).get("points") or {}
    for src in ("ifs", "aifs"):
        for a, q in (ec.get(src) or {}).items():
            if not q.get("t"):
                continue
            d = _daily(q["t"], q.get("T"), q.get("P"))
            pv = q.get("pv") or {}
            if pv.get("ghi"):
                g = _daily(pv["t"], ghi=pv["ghi"])
                d = d.join(g[["ghi"]], how="left") if not g.empty else d
            add(src, a, d, min_t=4)
    for src in ("arome", "claef"):
        pts = ((brief.get("regional") or {}).get(src) or {}).get("points") or {}
        for a, q in pts.items():
            if not q.get("t"):
                continue
            d = _daily(q["t"], q.get("T"), q.get("P"), None, q.get("R"))
            add(src, a, d, min_t=20)
    return rows


def obs_days(key: list[dict]) -> list[dict]:
    rows = []
    for k in key or []:
        days = k.get("days") or []
        for i, day in enumerate(days):
            row = {"a": k["a"], "day": day}
            for v, name in (("tx", "Tx"), ("tn", "Tn"), ("rr", "rr"), ("sun", "sun"), ("ghi", "gr")):
                arr = k.get(name) or []
                if i < len(arr) and arr[i] is not None:
                    row[v] = arr[i]
            rows.append(row)
    return rows


def _read(p: Path, cols) -> pd.DataFrame:
    if p.exists():
        try:
            return pd.read_csv(p)
        except Exception:
            pass
    return pd.DataFrame(columns=cols)


def archive(cache: Path, run_time: datetime, brief: dict) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    run_day = pd.Timestamp(run_time).tz_convert(TZ).date() if pd.Timestamp(run_time).tzinfo else pd.Timestamp(run_time).date()
    fc = _read(cache / FC, ["run_day", "src", "a", "day", "lead", *VARS])
    old = cache / "fc_archive.csv"  # earlier format: MeteoSwiss local forecast only
    if fc.empty and old.exists():
        o = pd.read_csv(old)
        if not o.empty:
            fc = o.assign(src="local")[["run_day", "src", "a", "day", "lead", "tx", "tn", "rr"]]
    have = set(zip(fc["run_day"].astype(str), fc["src"].astype(str))) if not fc.empty else set()
    new = []
    for r in forecast_days(brief):
        if (run_day.isoformat(), r["src"]) in have:
            continue
        lead = (pd.Timestamp(r["day"]).date() - run_day).days
        if 0 <= lead <= 9:
            new.append({"run_day": run_day.isoformat(), "lead": lead, **r})
    if new:
        fc = pd.concat([fc, pd.DataFrame(new)], ignore_index=True)
    fc = fc[pd.to_datetime(fc["run_day"]) >= pd.Timestamp(run_day) - pd.Timedelta(days=KEEP_DAYS)]
    fc.to_csv(cache / FC, index=False, compression="gzip")

    ob = _read(cache / OBS, ["a", "day", *VARS])
    no = pd.DataFrame(obs_days(brief.get("key") or []))
    if not no.empty:
        ob = pd.concat([ob, no], ignore_index=True).drop_duplicates(subset=["a", "day"], keep="last")
    ob = ob[pd.to_datetime(ob["day"]) >= pd.Timestamp(run_day) - pd.Timedelta(days=KEEP_DAYS + 10)]
    ob.to_csv(cache / OBS, index=False, compression="gzip")


def verify(cache: Path) -> dict:
    fc, ob = _read(cache / FC, []), _read(cache / OBS, [])
    if fc.empty or ob.empty:
        return {}
    if "rr" in fc:  # AIFS amounts were archived 1000 times too large before 22 December 2026
        fc.loc[fc["rr"] > 400, "rr"] = np.nan
    m = fc.merge(ob, on=["a", "day"], suffixes=("", "_o"))
    if m.empty:
        return {}
    m["month"] = m["day"].astype(str).str[:7]
    out = {"vars": {}, "sources": {}, "days": int(m["day"].nunique()), "since": str(m["day"].min()), "towns": int(m["a"].nunique())}
    for v in VARS:
        if v not in m or v + "_o" not in m:
            continue
        d = m.dropna(subset=[v, v + "_o"])
        if d.empty:
            continue
        d = d.assign(err=d[v] - d[v + "_o"])
        res = {"by_lead": {}, "by_month": {}}
        for src, g in d.groupby("src"):
            bl = g.groupby("lead")["err"].agg(mae=lambda e: e.abs().mean(), bias="mean", n="count").reset_index()
            entry = {"lead": [int(x) for x in bl["lead"]], "mae": [r1(x, 2) for x in bl["mae"]], "bias": [r1(x, 2) for x in bl["bias"]], "n": [int(x) for x in bl["n"]]}
            if v == "rr":  # right call on rain (>= 1 mm) or no rain
                hit = g.assign(ok=(g[v] >= 1) == (g[v + "_o"] >= 1)).groupby("lead")["ok"].mean()
                entry["hit"] = [r1(100 * hit.get(l, np.nan), 0) for l in entry["lead"]]
            res["by_lead"][src] = entry
            g1 = g[g["lead"] == 1]
            if not g1.empty:
                bm = g1.groupby("month")["err"].agg(mae=lambda e: e.abs().mean(), bias="mean", n="count").reset_index()
                res["by_month"][src] = {"month": list(bm["month"]), "mae": [r1(x, 2) for x in bm["mae"]], "bias": [r1(x, 2) for x in bm["bias"]], "n": [int(x) for x in bm["n"]]}
            out["sources"][src] = SOURCES.get(src, src)
        out["vars"][v] = res
    # the earlier summary (MeteoSwiss maximum temperature), kept for older pages
    tx = out["vars"].get("tx", {}).get("by_lead", {}).get("local")
    if tx:
        out.update({"lead": tx["lead"], "mae": tx["mae"], "n": tx["n"], "bias": r1(float(np.average(tx["bias"], weights=tx["n"])), 2)})
    return out
