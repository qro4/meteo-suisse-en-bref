"""
ECMWF seasonal forecast (SEAS5): monthly anomalies of 2 m temperature and precipitation for the coming
months, averaged over Swiss regions, with the share of members above normal.

Source, in order:
  1. ECMWF open data, stream mmsa (monthly mean anomalies against the SEAS5 model climate), read with
     ecmwf-opendata. Produced on the 1st of each month, published on the 5th.
  2. If that fails: Open-Meteo's seasonal API, which serves the same SEAS5 open data per point.
The forecast resolution is about 1 degree (SEAS5 open data) or 36 km (Open-Meteo), so regions are broad.
"""
from __future__ import annotations

import os
import tempfile
from datetime import date

import numpy as np

from ogd import _session, r1

# a few points per region; the regional value is the mean of the points
REGIONS = {
    "Arc lémanique": [(46.25, 6.25), (46.45, 6.75)],
    "Jura": [(46.95, 6.75), (47.35, 7.30)],
    "Plateau": [(46.80, 7.15), (47.20, 8.20), (47.45, 9.00)],
    "Alpes du nord": [(46.65, 7.70), (46.85, 8.60), (46.95, 9.40)],
    "Valais": [(46.20, 7.30), (46.30, 7.90)],
    "Sud des Alpes": [(46.05, 8.90), (46.30, 9.00)],
    "Grisons": [(46.65, 9.60), (46.60, 10.05)],
}
MONTHS = 6
# MeteoSwiss stations whose 1991-2020 monthly normals turn the anomalies into absolute values on the page
REGION_STATIONS = {"Arc lémanique": ["GVE"], "Jura": ["NEU"], "Plateau": ["PAY", "BER", "SMA", "LUZ"], "Alpes du nord": [],
                   "Valais": ["SIO"], "Sud des Alpes": ["LUG", "OTL"], "Grisons": ["CHU", "DAV", "SAM"]}
REFERENCE = "1993–2016"  # SEAS5 re-forecasts used for the model climate (Johnson et al. 2019)


def init_dates(today: date | None = None) -> list[date]:
    """Most recent start dates to try: the 1st of this month once it is published (the 5th), then the month before."""
    t = today or date.today()
    cur = date(t.year, t.month, 1)
    prev = date(t.year - (t.month == 1), 12 if t.month == 1 else t.month - 1, 1)
    return [cur, prev] if t.day >= 6 else [prev, cur]


def _month(d0: date, k: int) -> str:
    y, m = d0.year + (d0.month - 1 + k) // 12, (d0.month - 1 + k) % 12 + 1
    return f"{y:04d}-{m:02d}"


def days_in(ym: str) -> int:
    y, m = map(int, ym.split("-"))
    return (date(y + (m == 12), m % 12 + 1, 1) - date(y, m, 1)).days


def summarise(per_region: dict[str, dict[str, list]], months: list[str], source: str, init: str) -> dict:
    """per_region[name] = {"T": [members x months] or [months], "P": ...}; P in mm/month."""
    out = {"source": source, "init": init, "months": months, "regions": {}, "stations": REGION_STATIONS, "reference": REFERENCE}
    for name, v in per_region.items():
        row = {}
        for k in ("T", "P"):
            a = np.asarray(v.get(k, []), float)
            if a.size == 0:
                continue
            if a.ndim == 1:
                row[k] = [r1(x, 2 if k == "T" else 0) for x in a]
            else:
                row[k] = [r1(x, 2 if k == "T" else 0) for x in np.nanmean(a, axis=0)]
                row[k + "_above"] = [r1(100 * x, 0) for x in np.nanmean(a > 0, axis=0)]
                row["members"] = int(a.shape[0])
        out["regions"][name] = row
    return out


# ---------------------------------------------------------------- 1. ECMWF open data
def _client():
    """ecmwf-opendata 0.3.x maps stream mmsa to mmsf for the file names, then looks up the URL pattern under
    "mmsf" and falls back to the hourly pattern, which needs a step ("KeyError: 'step'"). Register the monthly
    pattern under that name too."""
    import ecmwf.opendata.client as C

    C.PATTERNS.setdefault("mmsf", C.MONTHLY_PATTERN)
    return C.Client


def from_ecmwf(tmp: str) -> dict:
    Client = _client()
    last = None
    # data.ecmwf.int keeps only the last ~12 runs, so the run of the 1st of the month is gone after three days;
    # the AWS and Google mirrors keep the archive
    for d0 in init_dates():
        for src in ("aws", "google"):
            for resol in ("1p0", "0p25"):
                for typ in ("fcmean", "em"):
                    path = os.path.join(tmp, f"seas_{d0:%Y%m}_{src}_{resol}_{typ}.grib2")
                    try:
                        Client(source=src, model="ifs", resol=resol).retrieve(stream="mmsa", date=d0.strftime("%Y%m%d"), time=0, type=typ,
                                                                             fcmonth=list(range(1, MONTHS + 1)), param=["2t", "tp"], target=path)
                        return _read_mmsa(path, d0)
                    except Exception as e:
                        last = f"{d0:%Y-%m} {src} {resol} {typ}: {type(e).__name__}: {str(e)[:160]}"
                        print(f"seasonal ecmwf {last}")
    raise RuntimeError(f"SEAS5 open data not found ({last})")


def _read_mmsa(path: str, d0: date) -> dict:
    from ecmwf_maps import grib_messages

    idx = None
    vals: dict[tuple[str, int], dict[int, np.ndarray]] = {}
    for md, la, lo, v in grib_messages(path):
        sn = md["shortName"]
        k = "T" if sn in ("2t", "2ta", "t2m") else "P" if sn in ("tp", "tpara", "tprate", "tpa") else None
        if k is None:
            continue
        fm = md["fcmonth"]
        if fm is None:
            fm = round(int(md["endStep"] or 0) / (24 * 30.4)) or 1
        num = int(md["number"] or 0)
        if idx is None:
            lo = np.where(lo > 180, lo - 360, lo)
            idx = {name: [(int(np.argmin(np.abs(la - a))), int(np.argmin(np.abs(lo - b)))) for a, b in pts] for name, pts in REGIONS.items()}
        vals.setdefault((k, int(fm)), {})[num] = np.array([[v[j, i] for j, i in pp] for pp in idx.values()], dtype=object)
    if not vals:
        raise RuntimeError("no 2t/tp fields in the seasonal file")
    months = [_month(d0, m) for m in range(1, MONTHS + 1)]
    per = {}
    for r, name in enumerate(idx):
        row = {}
        for k in ("T", "P"):
            fms = sorted(m for (kk, m) in vals if kk == k)
            if not fms:
                continue
            members = sorted(set().union(*(vals[(k, m)].keys() for m in fms)))
            arr = np.full((len(members), MONTHS), np.nan)
            for a, num in enumerate(members):
                for m in fms:
                    if 1 <= m <= MONTHS and num in vals[(k, m)]:
                        x = float(np.nanmean(np.asarray(vals[(k, m)][num][r], float)))
                        if k == "P":  # m/s -> mm per month
                            x = x * 1000 * 86400 * days_in(months[m - 1])
                        elif x > 100:  # absolute temperature instead of an anomaly: not usable here
                            raise RuntimeError("2t is not an anomaly field")
                        arr[a, m - 1] = x
            row[k] = arr if len(members) > 1 else arr[0]
        per[name] = row
    return summarise(per, months, "ECMWF SEAS5, données ouvertes", d0.isoformat())


# ---------------------------------------------------------------- 2. Open-Meteo (same SEAS5 data, per point)
OM = "https://seasonal-api.open-meteo.com/v1/seasonal"
OM_VARS = [("temperature_2m_anomaly", "precipitation_anomaly"), ("temperature_2m_mean_anomaly", "precipitation_sum_anomaly")]


def from_open_meteo() -> dict:
    pts = [(name, a, b) for name, ps in REGIONS.items() for a, b in ps]
    last = None
    for tv, pv in OM_VARS:
        params = {"latitude": ",".join(f"{a}" for _, a, _ in pts), "longitude": ",".join(f"{b}" for _, _, b in pts),
                  "monthly": f"{tv},{pv}", "timezone": "UTC", "forecast_days": 183}
        try:
            js = _session.get(OM, params=params, timeout=90).json()  # a 400 also carries a JSON "reason"
        except Exception as e:
            last = f"{type(e).__name__}: {str(e)[:200]}"
            print(f"seasonal open-meteo {tv}: {last}")
            continue
        locs = js if isinstance(js, list) else [js]
        if isinstance(js, dict) and js.get("error"):
            last = js.get("reason")
            print(f"seasonal open-meteo {tv}: {last}")
            continue
        return _read_om(locs, pts, tv, pv)
    raise RuntimeError(f"Open-Meteo seasonal failed ({last})")


def _read_om(locs, pts, tv, pv) -> dict:
    months = None
    per: dict[str, dict[str, list]] = {}
    for (name, _, _), loc in zip(pts, locs):
        m = loc.get("monthly") or {}
        tm = [t[:7] for t in m.get("time", [])]
        months = months or tm[:MONTHS]
        for k, var in (("T", tv), ("P", pv)):
            mem = sorted(x for x in m if x.startswith(var + "_member"))
            rows = [m[x][:MONTHS] for x in mem] if mem else ([m[var][:MONTHS]] if var in m else [])
            if not rows:
                continue
            arr = np.array([[np.nan if v is None else v for v in r] for r in rows], float)
            per.setdefault(name, {}).setdefault(k, []).append(arr)
    out = {}
    for name, d in per.items():
        out[name] = {}
        for k, arrs in d.items():
            a = np.nanmean(np.stack(arrs), axis=0)  # mean of the region's points
            out[name][k] = a if a.shape[0] > 1 else a[0]
    if not out:
        raise RuntimeError("no monthly anomalies in the Open-Meteo answer")
    return summarise(out, months or [], "ECMWF SEAS5 via Open-Meteo", (months or [""])[0])


def run() -> dict:
    errors = []
    with tempfile.TemporaryDirectory() as tmp:
        try:
            return from_ecmwf(tmp)
        except Exception as e:
            errors.append(str(e)[:200])
    try:
        out = from_open_meteo()
        out["note"] = "ECMWF direct indisponible : " + errors[0]
        return out
    except Exception as e:
        errors.append(str(e)[:200])
    raise RuntimeError(" ; ".join(errors))
