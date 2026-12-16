"""
Atmosphere: the latest Payerne radiosounding (ch.meteoschweiz.ogd-radiosounding).

Column names are looked up in the collection's parameter metadata by their English description,
so the script keeps working if identifiers are added. Derived: 0 °C level(s), the strongest
inversion in the lowest 3 km, and the 850 and 500 hPa values.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from ogd import DATA, STAC, get, r1, read_station_csv, search

COL = "ch.meteoschweiz.ogd-radiosounding"


def find_columns(meta: pd.DataFrame, cols) -> dict:
    d = meta.set_index("parameter_shortname")["parameter_description_en"].str.lower()
    d = d[d.index.isin(cols)]

    def pick(*must, avoid=()):
        for k, s in d.items():
            if all(m in s for m in must) and not any(a in s for a in avoid):
                return k
        return None

    return {
        "p": pick("pressure"), "z": pick("geopotential") or pick("altitude") or pick("height"),
        "T": pick("temperature", avoid=("dew",)), "Td": pick("dew"),
        "ws": pick("wind speed") or pick("wind", "speed"), "wd": pick("wind direction") or pick("wind", "direction"),
        "rh": pick("humidity"),
    }


def last_sounding(df: pd.DataFrame) -> pd.DataFrame:
    """If a file holds several ascents, keep the last one (split at gaps over 2 h)."""
    t = df.index.to_series()
    grp = (t.diff() > pd.Timedelta(hours=2)).cumsum()
    return df[grp == grp.iloc[-1]]


def profile(df: pd.DataFrame, c: dict) -> dict:
    p = df[c["p"]].astype(float).values
    order = np.argsort(-p)
    g = lambda k: df[c[k]].astype(float).values[order] if c.get(k) else np.full(len(p), np.nan)
    p, z, T, Td, ws, wd = p[order], g("z"), g("T"), g("Td"), g("ws"), g("wd")
    if np.all(np.isnan(Td)) and c.get("rh"):
        rh = g("rh")
        a, b = 17.62, 243.12
        gam = np.log(np.clip(rh, 1, 100) / 100) + a * T / (b + T)
        Td = b * gam / (a - gam)
    ok = np.isfinite(p) & np.isfinite(T) & (p >= 100)
    p, z, T, Td, ws, wd = (v[ok] for v in (p, z, T, Td, ws, wd))
    # 0 degC crossings (from warm to cold going up)
    zero = [float(np.interp(0, [T[i + 1], T[i]], [z[i + 1], z[i]])) for i in range(len(T) - 1) if T[i] >= 0 > T[i + 1] and np.isfinite(z[i])]
    # strongest inversion in the lowest 3 km above the ground
    low = z <= z[0] + 3000
    inv = None
    if low.sum() > 3:
        Tl, zl = T[low], z[low]
        base = None
        best = (0, None, None)
        for i in range(1, len(Tl)):
            if Tl[i] > Tl[i - 1]:
                base = i - 1 if base is None else base
                dT = Tl[i] - Tl[base]
                if dT > best[0]:
                    best = (dT, zl[base], zl[i])
            else:
                base = None
        if best[0] >= 1:
            inv = {"dT": r1(best[0]), "base": r1(best[1], 0), "top": r1(best[2], 0)}
    # top of the saturated layer next to the ground (stratus / fog), if it lies under an inversion
    rh = 100 * np.exp(17.62 * Td / (243.12 + Td) - 17.62 * T / (243.12 + T))
    moist_top = None
    k = 0
    while k < len(rh) and np.isfinite(rh[k]) and rh[k] >= 93 and z[k] <= z[0] + 3000:
        k += 1
    if 0 < k < len(rh) and inv and inv["top"] is not None and z[k] <= inv["top"] + 300:
        moist_top = r1(z[k], 0)
    lev = lambda pp, v: r1(np.interp(-pp, -p, v)) if p.min() <= pp <= p.max() else None
    keep = np.unique(np.r_[np.linspace(0, len(p) - 1, min(len(p), 160)).astype(int)])
    return {
        "p": [r1(v) for v in p[keep]], "z": [r1(v, 0) for v in z[keep]], "T": [r1(v) for v in T[keep]],
        "Td": [r1(v) for v in Td[keep]], "ws": [r1(v) for v in ws[keep]], "wd": [r1(v, 0) for v in wd[keep]],
        "zero": [round(v) for v in zero], "inv": inv, "moist_top": moist_top,
        "T850": lev(850, T), "T500": lev(500, T), "z500": lev(500, z), "ws300": lev(300, ws), "sfcz": r1(z[0], 0),
    }


def run() -> dict:
    meta = pd.read_csv(io.BytesIO(get(f"{DATA}/{COL}/ogd-radiosounding_meta_parameters.csv").content), sep=";", encoding="cp1252")
    from datetime import datetime, timedelta, timezone

    now = datetime.now(timezone.utc)
    items = search(COL, (now - timedelta(days=4)).strftime("%Y-%m-%dT00:00:00Z"), now.strftime("%Y-%m-%dT23:59:59Z"))
    if not items:
        items = get(f"{STAC}/collections/{COL}/items?limit=100").json().get("features", [])
    assets, seen = [], {}
    for it in items:
        al = it.get("assets") or {}
        if not any(str(v.get("href", k)).lower().endswith(".csv") for k, v in al.items()):
            # search results can come without the file list: ask the item itself
            js = get(f"{STAC}/collections/{COL}/items/{it['id']}").json()
            al = js.get("assets") or {}
            it.setdefault("properties", js.get("properties", {}))
        seen[it["id"]] = list(al)[:6]
        for k, v in al.items():
            name = v.get("href", k).rsplit("/", 1)[-1].lower()
            if name.endswith(".csv") and "_meta_" not in name:
                assets.append((name, v, it.get("properties", {}).get("datetime") or ""))
    print(f"sounding: {len(items)} items, assets {seen}, csv e.g. {[a[0] for a in assets][:6]}")
    if not assets:
        raise RuntimeError(f"no sounding csv among {len(items)} items (assets: {seen}); "
                           "MeteoSwiss lists radio soundings as arriving by the end of January 2027")
    rank = lambda a: (("_now" in a[0]) * 2 + ("_recent" in a[0]), a[2], a[1].get("updated", ""), a[0])
    key, a, _ = max(assets, key=rank)
    df = last_sounding(read_station_csv(get(a["href"]).content))
    c = find_columns(meta, df.columns)
    if not c["p"] or not c["T"]:
        raise RuntimeError(f"sounding columns not found in {list(df.columns)[:12]}")
    out = profile(df, c)
    out["time"] = df.index.min().isoformat()
    out["file"] = key
    return out
