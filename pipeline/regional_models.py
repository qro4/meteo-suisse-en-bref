"""
Limited-area models at the forecast points, hourly:

  AROME France (Météo-France, 0.025°, to 51 h): open GRIB2 packages (paquet SP1) read with meteofetch,
      from the same public bucket as meteo.data.gouv.fr; the domain (37.5–55.4 N, 12 W–16 E) covers Switzerland.
  C-LAEF (GeoSphere Austria, ALADIN family, 1 km, ~60 h, extended Alpine region): Data Hub timeseries API.

Both return {code: {t, T, P (mm per hour), gust (km/h), wind (km/h), wdir (deg), C (total cloud cover %),
R (global radiation W/m2), pv (potential photovoltaic output)}}; fields a model lacks are left empty.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import solar
from geo import CITIES, point
from ogd import get, r1

GEOSPHERE = "https://dataset.api.hub.geosphere.at/v1/timeseries/forecast"
CLAEF_RESOURCES = ["nwp-v2-1h-1km", "nwp-v2-1h-2500m"]


# ---------------------------------------------------------------- AROME
def pick(d: dict, *names):
    for n in names:
        if n in d:
            return d[n]
    return None


def is_accumulated(a) -> bool:
    """A series accumulated since the start only grows, apart from rounding. An hourly series drops back after
    each shower. Rounding once made an accumulated C-LAEF series look hourly, and adding up the accumulations
    gave 449 mm in a day at Geneva."""
    f = np.asarray(a, float)
    f = f[np.isfinite(f)]
    if len(f) < 3 or np.nanmax(f) <= 0:
        return False
    d = np.diff(f)
    tol = max(0.2, 0.05 * float(np.nanmax(f)))
    return bool(np.all(d >= -tol) and f[-1] >= 0.8 * np.nanmax(f))


def deaccumulate(a, accumulated: bool | None = None) -> np.ndarray:
    """Hourly amounts from a series accumulated since the start; leaves an already hourly series alone.
    accumulated=None decides from the values."""
    a = np.asarray(a, float)
    if accumulated is None:
        accumulated = is_accumulated(a)
    if accumulated:
        b = np.fmax.accumulate(np.where(np.isfinite(a), a, -np.inf))  # rounding dips do not count as rain
        b = np.where(np.isfinite(b), b, 0.0)
        out = np.diff(b, prepend=b[0] if b[0] < 0.05 else 0.0)
        return np.where(np.isfinite(a), np.clip(out, 0, None), np.nan)
    return np.clip(a, 0, None)


def radiation_wm2(a, dt_s: float = 3600) -> np.ndarray:
    """W/m2 from either a flux (left alone) or an energy accumulated since the start in J/m2."""
    a = np.asarray(a, float)
    f = a[np.isfinite(a)]
    if len(f) > 2 and np.nanmax(f) > 5000 and np.all(np.diff(f) >= -0.01 * np.nanmax(f)):
        b = np.fmax.accumulate(np.where(np.isfinite(a), a, -np.inf))
        b = np.where(np.isfinite(b), b, 0.0)
        return np.clip(np.diff(b, prepend=b[0] if b[0] < 5000 else b[0]) / dt_s, 0, None)
    return np.clip(a, 0, None)


def cloud_pct(a) -> list:
    a = np.asarray(a, float)
    if np.nanmax(a) <= 1.0001:
        a = a * 100
    return [r1(v, 0) for v in a]


def wind_dir(u, v) -> np.ndarray:
    return (np.degrees(np.arctan2(-np.asarray(u, float), -np.asarray(v, float))) + 360) % 360


def add_pv(q: dict, code: str) -> dict:
    if not q.get("R") or all(v is None for v in q["R"]):
        return q
    _, _, la, lo, _ = point(code)
    t = pd.to_datetime(q["t"], utc=True) - pd.Timedelta(minutes=30)  # hourly means, stamped at the end of the hour
    T = np.array([np.nan if v is None else v for v in q["T"]], float) if q.get("T") else None
    R = np.array([np.nan if v is None else v for v in q["R"]], float)
    n = min(len(t), len(R), len(T) if T is not None else len(R))
    t, R, T = t[:n], R[:n], (T[:n] if T is not None else None)
    q["pv"] = solar.series(t, R, T, la, lo)
    return q


def arome() -> dict:
    from meteofetch import Arome0025

    ds = Arome0025.get_latest_forecast(paquet="SP1", num_workers=4)
    print(f"AROME fields: {sorted(ds)}")
    T = pick(ds, "t2m", "2t", "t")
    P = pick(ds, "TOT_PREC", "tp", "tirf", "tprate", "rprate")
    G = pick(ds, "efg10", "fg10", "i10fg", "gust", "10fg")
    if G is None and "ugust" in ds and "vgust" in ds:
        G = np.hypot(ds["ugust"], ds["vgust"])
    CL = pick(ds, "CLCT", "tcc", "clct")
    RAD = pick(ds, "DSWRF", "ssrd", "SSRD", "dswrf")
    U, V, WS, WD = pick(ds, "u10", "10u"), pick(ds, "v10", "10v"), pick(ds, "si10", "ws10"), pick(ds, "wdir10")
    if T is None:
        raise RuntimeError(f"no 2 m temperature among {sorted(ds)}")
    print(f"AROME uses T={T.name} P={getattr(P, 'name', None)} gust={getattr(G, 'name', None)} clouds={getattr(CL, 'name', None)} radiation={getattr(RAD, 'name', None)}")
    latn = "latitude" if "latitude" in T.dims or "latitude" in T.coords else "lat"
    lonn = "longitude" if "longitude" in T.dims or "longitude" in T.coords else "lon"
    out = {}
    for code in CITIES:
        _, _, la, lo, _ = point(code)
        s = lambda da: da.sel({latn: la, lonn: lo}, method="nearest") if da is not None else None
        t = s(T)
        tv = t.values - 273.15 if float(np.nanmean(t.values)) > 100 else t.values
        times = pd.to_datetime(t["time"].values if "time" in t.coords else t["valid_time"].values, utc=True)
        # each variable on the time axis of the temperature: radiation, for one, has no value at +0 h
        def on_t(da):
            if da is None:
                return None
            tt = pd.to_datetime(da["time"].values if "time" in da.coords and da["time"].size > 1 else da["valid_time"].values, utc=True)
            return pd.Series(np.asarray(da.values, float).ravel(), index=tt).groupby(level=0).last().reindex(times).values

        p, g = on_t(s(P)), on_t(s(G))
        q = {"t": [x.isoformat() for x in times], "T": [r1(v) for v in tv],
             "P": [r1(v) for v in deaccumulate(p, accumulated=True)] if p is not None else [],
             "gust": [r1(v * 3.6, 0) for v in g] if g is not None else []}
        u, v, ws, wd = on_t(s(U)), on_t(s(V)), on_t(s(WS)), on_t(s(WD))
        if ws is not None:
            q["wind"] = [r1(x * 3.6, 0) for x in ws]
        elif u is not None and v is not None:
            q["wind"] = [r1(x * 3.6, 0) for x in np.hypot(u, v)]
        if wd is not None:
            q["wdir"] = [r1(x, 0) for x in wd]
        elif u is not None and v is not None:
            q["wdir"] = [r1(x, 0) for x in wind_dir(u, v)]
        c = on_t(s(CL))
        if c is not None:
            q["C"] = cloud_pct(c)
        rd = on_t(s(RAD))
        if rd is not None:
            q["R"] = [r1(x, 0) for x in radiation_wm2(rd)]
        out[code] = add_pv(q, code)
    ref = T.attrs.get("GRIB_dataDate") or str(times[0])
    return {"name": "AROME France (Météo-France)", "ref": str(ref), "points": out}


# ---------------------------------------------------------------- C-LAEF (GeoSphere)
def geosphere_params(meta: dict) -> dict:
    """Map our variables to the dataset's parameter names, by name first, then by description and unit.
    The 1 km dataset uses GRIB short names (2t, 10u, tcc, ssrd...). Its "pt" is the precipitation *type*, a
    code without unit: taken for the amount, it gave 1422 mm a day at Crans-Montana."""
    params = meta.get("parameters", [])
    names = {p["name"]: (p.get("long_name", "") + " " + p.get("desc", "")).lower() for p in params}
    units = {p["name"]: str(p.get("unit", "")).strip().lower() for p in params}

    def find(cands, *words, avoid=(), unit_ok=None):
        for c in cands:
            if c in names:
                return c
        for n, d in names.items():
            if all(w in d for w in words) and not any(a in d for a in avoid) and (unit_ok is None or unit_ok(units.get(n, ""))):
                return n
        return None

    amount = lambda u: u not in ("", "1", "%", "-") and ("kg" in u or "mm" in u or u in ("m",))
    gust = find(["10fg", "fx", "gust"], "gust", avoid=("eastward", "northward", "u gust", "v gust", "u-comp", "v-comp"))
    gu, gv = find(["ugust"], "gust", "eastward"), find(["vgust"], "gust", "northward")
    if gu in (None, gust) or gv in (None, gust) or gu == gv:
        gu = gv = None
    return {"T": find(["t2m", "2t"], "temperature", "2"),
            "P": find(["tp", "rr_acc", "rr", "precip", "tot_prec"], "precipitation", avoid=("type", "probab", "rate"), unit_ok=amount),
            "gust_u": gu, "gust_v": gv, "gust": gust,
            "u": find(["u10m", "u10", "10u"], "10", "eastward"), "v": find(["v10m", "v10", "10v"], "10", "northward"),
            "C": find(["tcc", "clct", "cc"], "total", "cloud"), "R": find(["grad", "glob", "ssrd"], "global", "radiation")}


def parse_geosphere(js: dict, pm: dict, codes: list[str]) -> dict:
    ts = pd.to_datetime(js["timestamps"], utc=True)
    out = {}
    for code, feat in zip(codes, js["features"]):
        pr = feat["properties"]["parameters"]
        g = lambda k: np.asarray(pr[pm[k]]["data"], float) if pm.get(k) and pm[k] in pr else None
        T, P = g("T"), g("P")
        if pm.get("gust_u") and pm.get("gust_v") and g("gust_u") is not None:
            G = np.hypot(g("gust_u"), g("gust_v")) * 3.6
        else:
            G = g("gust") * 3.6 if g("gust") is not None else None
        q = {"t": [x.isoformat() for x in ts], "T": [r1(v) for v in T] if T is not None else [],
             "P": [r1(v) for v in deaccumulate(P, accumulated=True if "acc" in (pm.get("P") or "") else None)] if P is not None else [],
             "gust": [r1(v, 0) for v in G] if G is not None else []}
        u, v = g("u"), g("v")
        if u is not None and v is not None:
            q["wind"] = [r1(x * 3.6, 0) for x in np.hypot(u, v)]
            q["wdir"] = [r1(x, 0) for x in wind_dir(u, v)]
        if g("C") is not None:
            q["C"] = cloud_pct(g("C"))
        if g("R") is not None:
            q["R"] = [r1(x, 0) for x in radiation_wm2(g("R"))]
        out[code] = add_pv(q, code)
    return out


def claef() -> dict:
    last = None
    for res in CLAEF_RESOURCES:
        try:
            meta = get(f"{GEOSPHERE}/{res}/metadata").json()
            pm = geosphere_params(meta)
            units = {p["name"]: p.get("unit", "") for p in meta.get("parameters", [])}
            print(f"C-LAEF {res}: " + ", ".join(f"{k}={v} [{units.get(v, '')}]" for k, v in pm.items() if v))
            print(f"C-LAEF {res} offers: " + "; ".join(f"{p['name']} ({p.get('long_name', '')}, {p.get('unit', '')})" for p in meta.get("parameters", []))[:3000])
            if not pm.get("P"):
                print("C-LAEF: no precipitation amount among the parameters, rain left out")
            want = [v for v in pm.values() if v]
            q = "&".join([f"parameters={p}" for p in dict.fromkeys(want)] + [f"lat_lon={point(c)[2]},{point(c)[3]}" for c in CITIES])
            js = get(f"{GEOSPHERE}/{res}?{q}&output_format=geojson").json()
            return {"name": "C-LAEF (GeoSphere Austria, famille ALADIN)", "resource": res, "ref": js.get("reference_time") or js["timestamps"][0],
                    "points": parse_geosphere(js, pm, CITIES)}
        except Exception as e:
            last = e
            print(f"C-LAEF {res}: {e}")
    raise RuntimeError(f"C-LAEF unavailable: {last}")


def run() -> dict:
    out = {}
    for k, f in (("arome", arome), ("claef", claef)):
        try:
            out[k] = f()
        except Exception as e:
            import traceback

            traceback.print_exc()
            out[k] = {"error": f"{type(e).__name__}: {e}"[:300]}
    return out
