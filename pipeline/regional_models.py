"""
Limited-area models at the forecast points, hourly:

  AROME France (Météo-France, 0.025°, to 51 h): open GRIB2 packages (paquet SP1) read with meteofetch,
      from the same public bucket as meteo.data.gouv.fr; the domain (37.5–55.4 N, 12 W–16 E) covers Switzerland.
  C-LAEF (GeoSphere Austria, ALADIN family, 1 km, ~60 h, extended Alpine region): Data Hub timeseries API.

Both return {code: {t, T, P (mm per hour), gust (km/h)}}.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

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


def deaccumulate(a: np.ndarray) -> np.ndarray:
    """Hourly amounts from a series accumulated since the start; leaves an already hourly series alone."""
    a = np.asarray(a, float)
    if len(a) > 2 and np.all(np.diff(a[np.isfinite(a)]) >= -1e-6) and np.nanmax(a) > 0:
        return np.clip(np.diff(a, prepend=a[0] if a[0] == 0 else 0.0), 0, None)
    return np.clip(a, 0, None)


def arome() -> dict:
    from meteofetch import Arome0025

    ds = Arome0025.get_latest_forecast(paquet="SP1", num_workers=4)
    print(f"AROME fields: {sorted(ds)}")
    T = pick(ds, "t2m", "2t", "t")
    P = pick(ds, "tp", "tirf", "tprate", "rprate")
    G = pick(ds, "efg10", "fg10", "i10fg", "gust", "10fg")
    if G is None and "ugust" in ds and "vgust" in ds:
        G = np.hypot(ds["ugust"], ds["vgust"])
    if T is None:
        raise RuntimeError(f"no 2 m temperature among {sorted(ds)}")
    latn = "latitude" if "latitude" in T.dims or "latitude" in T.coords else "lat"
    lonn = "longitude" if "longitude" in T.dims or "longitude" in T.coords else "lon"
    out = {}
    for code in CITIES:
        _, _, la, lo, _ = point(code)
        s = lambda da: da.sel({latn: la, lonn: lo}, method="nearest") if da is not None else None
        t = s(T)
        tv = t.values - 273.15 if float(np.nanmean(t.values)) > 100 else t.values
        times = pd.to_datetime(t["time"].values if "time" in t.coords else t["valid_time"].values, utc=True)
        p = s(P)
        g = s(G)
        out[code] = {"t": [x.isoformat() for x in times], "T": [r1(v) for v in tv],
                     "P": [r1(v) for v in deaccumulate(p.values)] if p is not None else [],
                     "gust": [r1(v * 3.6, 0) for v in g.values] if g is not None else []}
    ref = T.attrs.get("GRIB_dataDate") or str(times[0])
    return {"name": "AROME France (Météo-France)", "ref": str(ref), "points": out}


# ---------------------------------------------------------------- C-LAEF (GeoSphere)
def geosphere_params(meta: dict) -> dict:
    """Map our variables to the dataset's parameter names, by name first, then by description."""
    params = meta.get("parameters", [])
    names = {p["name"]: (p.get("long_name", "") + " " + p.get("desc", "")).lower() for p in params}

    def find(cands, *words):
        for c in cands:
            if c in names:
                return c
        for n, d in names.items():
            if all(w in d for w in words):
                return n
        return None

    return {"T": find(["t2m"], "temperature", "2"), "P": find(["rr_acc", "rr"], "precipitation"),
            "gust_u": find(["ugust"], "gust", "u"), "gust_v": find(["vgust"], "gust", "v"), "gust": find(["fx", "gust"], "gust")}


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
        out[code] = {"t": [x.isoformat() for x in ts], "T": [r1(v) for v in T] if T is not None else [],
                     "P": [r1(v) for v in deaccumulate(P)] if P is not None else [],
                     "gust": [r1(v, 0) for v in G] if G is not None else []}
    return out


def claef() -> dict:
    last = None
    for res in CLAEF_RESOURCES:
        try:
            meta = get(f"{GEOSPHERE}/{res}/metadata").json()
            pm = geosphere_params(meta)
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
