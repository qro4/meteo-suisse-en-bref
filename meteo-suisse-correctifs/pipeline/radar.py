"""
Radar (ch.meteoschweiz.ogd-radar-precip), ODIM HDF5 on the Swiss LV95 grid.

  * CombiPrecip (CPC, radar merged with rain gauges): hourly totals summed over the last 24 h and 7 days
  * PRECIP (RZC): the latest 5-minute rain rate
"""
from __future__ import annotations

import io
import re
from datetime import datetime, timedelta, timezone

import numpy as np

from geo import PRECIP_COLORS, PRECIP_LEVELS, draw_map, wgs84_to_lv95
from ogd import STAC, get, search

COL = "ch.meteoschweiz.ogd-radar-precip"
# MeteoSwiss Cartesian radar grid in LV95 when the file does not say otherwise (710 x 640 km at 1 km)
DEFAULT_EXTENT = (2255000.0, 2965000.0, 840000.0, 1480000.0)


def read_odim(content: bytes):
    """Return (field, extent) from an ODIM HDF5 composite: field in physical units, NaN = no data."""
    import h5py

    with h5py.File(io.BytesIO(content), "r") as f:
        ds = f["dataset1"]
        d = ds["data1"]
        raw = d["data"][()].astype(float)
        what = dict(d["what"].attrs) if "what" in d else dict(ds["what"].attrs)
        gain, offset = float(what.get("gain", 1.0)), float(what.get("offset", 0.0))
        nodata, undetect = what.get("nodata"), what.get("undetect")
        field = raw * gain + offset
        if nodata is not None:
            field[raw == float(nodata)] = np.nan
        if undetect is not None:
            field[raw == float(undetect)] = 0.0
        where = dict(f["where"].attrs) if "where" in f else {}
    ny, nx = field.shape
    if {"UL_x", "UL_y", "xscale", "yscale"} <= where.keys():
        x0, y1 = float(where["UL_x"]), float(where["UL_y"])
        extent = (x0, x0 + nx * float(where["xscale"]), y1 - ny * float(where["yscale"]), y1)
        if extent[0] < 1e6:  # LV03 -> LV95
            extent = (extent[0] + 2e6, extent[1] + 2e6, extent[2] + 1e6, extent[3] + 1e6)
    elif {"LL_lat", "LL_lon", "UR_lat", "UR_lon"} <= where.keys():
        e0, n0 = wgs84_to_lv95(float(where["LL_lat"]), float(where["LL_lon"]))
        e1, n1 = wgs84_to_lv95(float(where["UR_lat"]), float(where["UR_lon"]))
        extent = (float(e0), float(e1), float(n0), float(n1))
    else:
        extent = DEFAULT_EXTENT
    return field, extent


PAT = re.compile(r"^(?P<prod>[A-Z]{3})(?P<yy>\d{2})(?P<jjj>\d{3})(?P<hhmm>\d{4})(?P<q>\w)?_?(?P<acc>\d{5})?")


def file_time(name: str) -> datetime | None:
    m = PAT.match(name.split("/")[-1].upper())
    if not m:
        return None
    t = datetime(2000 + int(m["yy"]), 1, 1, tzinfo=timezone.utc) + timedelta(days=int(m["jjj"]) - 1)
    return t + timedelta(hours=int(m["hhmm"][:2]), minutes=int(m["hhmm"][2:]))


def list_assets(days: int = 8) -> dict[str, str]:
    now = datetime.now(timezone.utc)
    items = search(COL, (now - timedelta(days=days)).strftime("%Y-%m-%dT00:00:00Z"), (now + timedelta(days=1)).strftime("%Y-%m-%dT23:59:59Z"))
    out = {}
    for it in items:
        assets = it.get("assets") or {}
        if not assets:  # some APIs leave assets out of search results
            try:
                assets = get(f"{STAC}/collections/{COL}/items/{it['id']}").json().get("assets", {})
            except Exception:
                assets = {}
        for k, v in assets.items():
            out[(v.get("href", k).rsplit("/", 1)[-1]).upper()] = v["href"]
    print(f"radar: {len(items)} items ({[it['id'] for it in items][:10]}), {len(out)} assets, e.g. {sorted(out)[:3]} ... {sorted(out)[-3:]}")
    return out


def hourly_cpc(assets: dict[str, str]) -> dict[datetime, str]:
    """One CPC 60-minute file per full hour (highest quality code if duplicated)."""
    best: dict[datetime, tuple[str, str]] = {}
    for k, href in assets.items():
        if not k.upper().startswith("CPC") or "_00060" not in k:
            continue
        t = file_time(k)
        if t is None or t.minute != 0:
            continue
        if t not in best or k > best[t][0]:
            best[t] = (k, href)
    return {t: v[1] for t, v in sorted(best.items())}


def run() -> dict:
    assets = list_assets()
    cpc = hourly_cpc(assets)
    if not cpc:
        raise RuntimeError("no CombiPrecip files found")
    tlast = max(cpc)
    acc24 = acc7 = None
    extent = DEFAULT_EXTENT
    n24 = n7 = 0
    for t, href in cpc.items():
        if t <= tlast - timedelta(days=7):
            continue
        f, extent = read_odim(get(href).content)
        f = np.where(np.isfinite(f), f, 0.0)
        acc7 = f if acc7 is None else acc7 + f
        n7 += 1
        if t > tlast - timedelta(hours=24):
            acc24 = f if acc24 is None else acc24 + f
            n24 += 1
    rzc_keys = sorted(k for k in assets if k.startswith("RZC"))
    rzc_png = rzc_time = None
    if rzc_keys:
        fz, ez = read_odim(get(assets[rzc_keys[-1]]).content)
        rzc_png = draw_map(fz, ez, levels=[0.1, 0.5, 1, 2, 5, 10, 20, 50, 1e9], colors=PRECIP_COLORS[:8], label="mm/h")
        rzc_time = file_time(rzc_keys[-1]).isoformat()
    return summarise(acc24, acc7, extent, tlast, n24, n7) | {"rzc_png": rzc_png, "rzc_time": rzc_time}


def summarise(acc24, acc7, extent, tlast, n24, n7) -> dict:
    from geo import ch_mask

    ny, nx = acc24.shape
    e = np.linspace(extent[0], extent[1], nx, endpoint=False) + (extent[1] - extent[0]) / nx / 2
    n = np.linspace(extent[3], extent[2], ny, endpoint=False) - (extent[3] - extent[2]) / ny / 2
    EE, NN = np.meshgrid(e, n)
    inside = ch_mask(EE, NN)
    j, i = np.unravel_index(np.nanargmax(np.where(inside, acc7, -1)), acc7.shape)
    from geo import lv95_to_wgs84

    plat, plon = lv95_to_wgs84(EE[j, i], NN[j, i])
    return {
        "time": tlast.isoformat(), "hours24": n24, "hours7": n7,
        "cpc24_png": draw_map(acc24, extent, levels=PRECIP_LEVELS, colors=PRECIP_COLORS, label="mm"),
        "cpc7_png": draw_map(acc7, extent, levels=PRECIP_LEVELS, colors=PRECIP_COLORS, label="mm"),
        "ch_mean24": round(float(np.nanmean(acc24[inside])), 1), "ch_mean7": round(float(np.nanmean(acc7[inside])), 1),
        "wet7_pct": round(float(np.mean(acc7[inside] >= 10) * 100), 0),
        "max7": round(float(acc7[j, i]), 0), "max7_lat": round(float(plat), 3), "max7_lon": round(float(plon), 3),
    }
