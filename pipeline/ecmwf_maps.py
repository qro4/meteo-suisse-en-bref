"""
ECMWF open data (CC BY 4.0): IFS (physics model, 9 km, published at 0.25°) and AIFS Single (machine-learning
model, 0.25°), through the ecmwf-opendata package.

  maps    Europe charts every 6 h to 144 h for both models, written as PNG files under <site>/maps/:
          mslp_jet (MSLP + 250 hPa wind), z500_t850, precip (6 h precipitation + MSLP), t2m
  points  6-hourly 2 m temperature, precipitation, 10 m wind and direction, total cloud cover and solar
          radiation (with the potential photovoltaic output) at the forecast points, to 240 h
  profile IFS vertical profile above Payerne at +0 to +48 h, standing in for the radio sounding until
          MeteoSwiss publishes it
  solar   daily potential photovoltaic yield over Switzerland (kWh per kWp) for the next days, from IFS
  soil    IFS volumetric soil moisture of the top layer over Switzerland, now and in 5 days
  inversion  estimated top of the moist layer under an inversion above the Plateau (Payerne), from IFS
             relative humidity and temperature at 1000/925/850/700 hPa: a coarse proxy for the stratus top
"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

import solar
from geo import CITIES, EUROPE, WIN, draw_map, point, regrid_nearest, target_grid
from ogd import r1

BOX = (-20.0, 40.0, 33.0, 68.0)  # lon0, lon1, lat0, lat1
MAP_STEPS = list(range(0, 145, 6))
PT_STEPS = list(range(0, 241, 6))
ASPECT = (BOX[3] - BOX[2]) / np.cos(np.deg2rad(50)) / (BOX[1] - BOX[0])  # height / width of the map
# colour scales, shared with the page legend
SCALES = {
    "mslp_jet": {"levels": [30, 40, 50, 60, 70, 80, 100, 130], "colors": ["#d7e9f5", "#a9d0eb", "#74afd9", "#4a86c2", "#7b62b0", "#b0479b", "#d6286c"], "unit": "m/s, vent à 250 hPa"},
    "z500_t850": {"levels": list(range(-30, 31, 3)), "cmap": "RdBu_r", "unit": "°C à 850 hPa"},
    "precip": {"levels": [0.2, 1, 2, 5, 10, 20, 40, 80], "colors": ["#cfe8d8", "#8fd0a8", "#4cae79", "#1f8a5b", "#f2c94c", "#e8862a", "#c0392b"], "unit": "mm en 6 h"},
    "t2m": {"levels": list(range(-24, 37, 3)), "cmap": "RdBu_r", "unit": "°C à 2 m"},
}


def scale_colors(prod: str) -> list[str]:
    sc = SCALES[prod]
    if "colors" in sc:
        return sc["colors"]
    import matplotlib

    cm = matplotlib.colormaps[sc["cmap"]]
    n = len(sc["levels"]) - 1
    return [matplotlib.colors.to_hex(cm(i / max(1, n - 1))) for i in range(n)]


PRODUCTS = {
    "mslp_jet": "Pression au niveau de la mer et courant-jet à 250 hPa",
    "z500_t850": "Géopotentiel à 500 hPa et température à 850 hPa",
    "precip": "Précipitations sur 6 h et pression",
    "t2m": "Température à 2 m",
}
MODELS = {"ifs": ("ifs", "IFS (ECMWF)"), "aifs": ("aifs-single", "AIFS Single (ECMWF, IA)")}
SFC = ["msl", "2t", "tp", "10u", "10v"]
ACCUMULATED = ("tp", "ssrd")
SFC_OPTIONAL = ["tcc", "ssrd", "2d", "sp"]  # requested separately: a model without one of them must not fail
MAP_LEVELS = [250, 500, 700, 850, 925, 1000]
PROFILE_LEVELS = [100, 150, 200, 300, 400, 600]  # added to MAP_LEVELS for the Payerne profile (IFS only)
PROFILE_STEPS = [0, 12, 24, 36, 48]
PAYERNE = (46.81, 6.94, 491)


# ---------------------------------------------------------------- download and read
def retrieve(model: str, target: str, resol: str = "0p25", **req):
    from ecmwf.opendata import Client

    c = Client(source="ecmwf", model=model, resol=resol)
    return c.retrieve(type="fc", target=target, **req)


class standard_definitions:
    """ICON-CH needs the COSMO definitions in front of the standard ones (icon_eps.set_cosmo_definitions), and
    with them ecCodes renames ECMWF fields ("t" becomes "T"). ECMWF files are read with the standard set."""

    def __enter__(self):
        import eccodes

        self.saved = os.environ.get("ECCODES_DEFINITION_PATH")
        cur = str(eccodes.codes_definition_path())
        std = ":".join(p for p in cur.split(":") if "cosmo" not in p.lower()) or cur
        if std != cur:
            eccodes.codes_set_definitions_path(std)
            os.environ["ECCODES_DEFINITION_PATH"] = std
        self.cur, self.std = cur, std
        return self

    def __exit__(self, *exc):
        import eccodes

        if self.std != self.cur:
            eccodes.codes_set_definitions_path(self.cur)
            if self.saved is None:
                os.environ.pop("ECCODES_DEFINITION_PATH", None)
            else:
                os.environ["ECCODES_DEFINITION_PATH"] = self.saved
        return False


def grib_messages(path: str):
    with standard_definitions():
        yield from _grib_messages(path)


def _grib_messages(path: str):
    """Yield (metadata dict, lat axis, lon axis, 2D values) for each message of a regular lat-lon GRIB file.
    Read with ecCodes directly: earthkit-data changed its reading interface between versions
    ("'GribData' object is not iterable" with 1.2.5), ecCodes has not."""
    import eccodes

    keys = ("shortName", "level", "typeOfLevel", "step", "endStep", "startStep", "units", "number", "fcmonth", "dataDate", "dataTime")
    with open(path, "rb") as fh:
        while True:
            h = eccodes.codes_grib_new_from_file(fh)
            if h is None:
                break
            try:
                md = {}
                for k in keys:
                    try:
                        md[k] = eccodes.codes_get(h, k) if eccodes.codes_is_defined(h, k) else None
                    except Exception:
                        md[k] = None
                ni, nj = eccodes.codes_get(h, "Ni"), eccodes.codes_get(h, "Nj")
                la1, la2 = eccodes.codes_get(h, "latitudeOfFirstGridPointInDegrees"), eccodes.codes_get(h, "latitudeOfLastGridPointInDegrees")
                lo1, lo2 = eccodes.codes_get(h, "longitudeOfFirstGridPointInDegrees"), eccodes.codes_get(h, "longitudeOfLastGridPointInDegrees")
                if lo2 < lo1:
                    lo2 += 360
                v = np.asarray(eccodes.codes_get_values(h), "float64")
                miss = eccodes.codes_get(h, "missingValue") if eccodes.codes_is_defined(h, "missingValue") else None
                if miss is not None and eccodes.codes_get(h, "bitmapPresent"):
                    v[v == miss] = np.nan
                yield md, np.linspace(la1, la2, nj), np.linspace(lo1, lo2, ni), v.reshape(nj, ni)
            finally:
                eccodes.codes_release(h)


def read_fields(path: str, box=BOX):
    """{(shortName, level, step): 2D array} cropped to box, plus lat/lon 1D axes (lat descending, lon ascending in -180..180)."""
    out, lat, lon, sel, intervals = {}, None, None, None, {}
    for md, la1, lo1, v in grib_messages(path):
        if sel is None or len(la1) != sel[2] or len(lo1) != sel[3]:
            lo1 = np.where(lo1 > 180, lo1 - 360, lo1)
            order = np.argsort(lo1)
            rows = np.argsort(-la1)
            jj = rows[(la1[rows] >= box[2]) & (la1[rows] <= box[3])]
            ii = order[(lo1[order] >= box[0]) & (lo1[order] <= box[1])]
            lat, lon, sel = la1[jj], lo1[ii], (jj, ii, len(la1), len(lo1))
        step = md["endStep"] if md["endStep"] is not None else md["step"]
        try:
            step = int(step)
        except (TypeError, ValueError):
            step = int(str(step).split("-")[-1])
        lev = int(md["level"] or 0) if md["typeOfLevel"] in ("isobaricInhPa", "soilLayer", "depthBelowLandLayer") else 0
        arr = v[np.ix_(sel[0], sel[1])].astype("float32")
        name = md["shortName"]
        if name == "tp" and str(md.get("units") or "").replace(" ", "") in ("kgm**-2", "kgm-2", "mm"):
            arr = arr / 1000.0  # AIFS gives precipitation in kg m-2 (mm); everything downstream expects metres like IFS
        out[(name, lev, step)] = arr
        try:
            start = int(md.get("startStep") or 0)
        except (TypeError, ValueError):
            start = 0
        if name in ACCUMULATED and 0 < start < step:
            intervals.setdefault((name, lev), set()).add(step)
    if not out:
        raise RuntimeError(f"no GRIB message in {os.path.basename(path)}")
    # AIFS accumulates over each output interval (e.g. 6-12 h), IFS since the start: turn intervals into running totals
    for (name, lev), ends in intervals.items():
        run = None
        for st in sorted(k[2] for k in out if k[0] == name and k[1] == lev):
            run = out[(name, lev, st)] if run is None else run + out[(name, lev, st)]
            out[(name, lev, st)] = run
    return out, lat, lon


def fetch_model(key: str, steps: list[int], tmp: str):
    model = MODELS[key][0]
    sfc = os.path.join(tmp, f"{key}_sfc.grib2")
    pl = os.path.join(tmp, f"{key}_pl.grib2")
    res = retrieve(model, sfc, step=steps, param=SFC)
    a, lat, lon = read_fields(sfc)
    missing = []
    for prm in SFC_OPTIONAL:
        path = os.path.join(tmp, f"{key}_{prm}.grib2")
        try:
            retrieve(model, path, step=steps, param=[prm])
            a.update(read_fields(path)[0])
        except Exception as e:
            missing.append(prm)
            print(f"ecmwf {key}: no {prm} ({type(e).__name__}: {str(e)[:120]})")
    params_pl = ["gh", "t", "u", "v", "r"] if key == "ifs" else ["gh", "t", "u", "v"]
    retrieve(model, pl, step=[s for s in steps if s <= max(MAP_STEPS)], param=params_pl, levtype="pl", levelist=MAP_LEVELS)
    a.update(read_fields(pl)[0])
    if key == "ifs":
        prof = os.path.join(tmp, f"{key}_prof.grib2")
        try:
            retrieve(model, prof, step=PROFILE_STEPS, param=params_pl, levtype="pl", levelist=PROFILE_LEVELS)
            a.update(read_fields(prof)[0])
        except Exception as e:
            print(f"ecmwf {key}: no upper levels for the profile ({type(e).__name__}: {str(e)[:120]})")
    ref = res.datetime if hasattr(res, "datetime") else None
    if ref is not None and getattr(ref, "tzinfo", None) is None:
        ref = ref.replace(tzinfo=timezone.utc)  # ECMWF run times are UTC; without a zone browsers read local time
    return a, lat, lon, ref, missing


# ---------------------------------------------------------------- maps
def _fig(lat, lon):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # the figure has exactly the map's aspect, so the axes fill it and the page can turn a pixel into lat/lon
    w = 8.4
    fig = plt.figure(figsize=(w, round(w * ASPECT, 3)), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(BOX[0], BOX[1])
    ax.set_ylim(BOX[2], BOX[3])
    ax.set_aspect("auto")
    ax.axis("off")
    return fig, ax, plt


def _outline(ax):
    for p in EUROPE["polys"]:
        r = np.array(p["r"])
        ax.plot(r[:, 0], r[:, 1], color="#333" if p["c"] == "CHE" else "#555", lw=1.2 if p["c"] == "CHE" else 0.45, zorder=4)


def render(fields, lat, lon, step: int, product: str, path: Path) -> bool:
    g = lambda s, lev=0: fields.get((s, lev, step))
    fig, ax, plt = _fig(lat, lon)
    X, Y = np.meshgrid(lon, lat)
    msl = g("msl")
    try:
        if product == "mslp_jet":
            u, v = g("u", 250), g("v", 250)
            if u is None or msl is None:
                return False
            ws = np.hypot(u, v)
            ax.contourf(X, Y, ws, levels=SCALES["mslp_jet"]["levels"], colors=scale_colors("mslp_jet"), zorder=1)
        elif product == "z500_t850":
            t = g("t", 850)
            if t is None:
                return False
            t = t - 273.15 if np.nanmean(t) > 100 else t
            ax.contourf(X, Y, t, levels=SCALES["z500_t850"]["levels"], colors=scale_colors("z500_t850"), extend="both", zorder=1)
            z = g("gh", 500)
            if z is not None:
                cs = ax.contour(X, Y, z / 10, levels=np.arange(480, 600, 6), colors="#111", linewidths=0.9, zorder=3)
                ax.clabel(cs, fmt="%d", fontsize=7)
            msl = None
        elif product == "precip":
            a, b = g("tp"), fields.get(("tp", 0, step - 6))
            if a is None or step == 0:
                return False
            pr = (a - (b if b is not None else 0)) * 1000
            ax.contourf(X, Y, pr, levels=SCALES["precip"]["levels"], colors=scale_colors("precip"), extend="max", zorder=1)
        elif product == "t2m":
            t = g("2t")
            if t is None:
                return False
            t = t - 273.15 if np.nanmean(t) > 100 else t
            ax.contourf(X, Y, t, levels=SCALES["t2m"]["levels"], colors=scale_colors("t2m"), extend="both", zorder=1)
            ax.contour(X, Y, t, levels=[0], colors="#1f5fa8", linewidths=1.2, zorder=2)
            msl = None
        if msl is not None:
            m = msl / 100 if np.nanmean(msl) > 2000 else msl
            cs = ax.contour(X, Y, m, levels=np.arange(940, 1060, 4), colors="#111", linewidths=0.7, zorder=3)
            ax.clabel(cs, fmt="%d", fontsize=6.5)
        _outline(ax)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, format="png", dpi=100)
        return True
    finally:
        plt.close(fig)


# ---------------------------------------------------------------- points and diagnostics
def nearest(lat, lon, plat, plon):
    return int(np.abs(lat - plat).argmin()), int(np.abs(lon - plon).argmin())


def _c(v):
    return float(v) - 273.15 if v > 100 else float(v)


def point_series(fields, lat, lon, ref, steps) -> dict:
    out = {}
    for code in CITIES:
        _, name, plat, plon, _ = point(code)
        j, i = nearest(lat, lon, plat, plon)
        T, P, W, D, C, R, t = [], [], [], [], [], [], []
        prev, prev_r, prev_s = 0.0, 0.0, 0
        for s in steps:
            t2, tp, u, v, cc, sr = (fields.get((k, 0, s)) for k in ("2t", "tp", "10u", "10v", "tcc", "ssrd"))
            if t2 is None:
                continue
            t.append((ref + timedelta(hours=s)).isoformat() if ref else s)
            T.append(r1(_c(t2[j, i])))
            acc = float(tp[j, i]) * 1000 if tp is not None else None
            P.append(r1(max(0.0, acc - prev)) if acc is not None else None)
            prev = acc if acc is not None else prev
            if u is not None and v is not None:
                W.append(r1(np.hypot(u[j, i], v[j, i]) * 3.6, 0))
                D.append(r1((np.degrees(np.arctan2(-u[j, i], -v[j, i])) + 360) % 360, 0))  # direction the wind comes from
            else:
                W.append(None)
                D.append(None)
            C.append(r1(cc[j, i] * (100 if cc[j, i] <= 1.0001 else 1), 0) if cc is not None else None)
            if sr is not None and s > prev_s:  # accumulated J/m2 -> mean W/m2 over the interval
                R.append(r1(max(0.0, (float(sr[j, i]) - prev_r) / ((s - prev_s) * 3600)), 0))
                prev_r = float(sr[j, i])
            else:
                R.append(None if sr is None else 0.0)
            prev_s = s
        q = {"t": t, "T": T, "P": P, "wind": W, "wdir": D, "C": C, "R": R}
        q["pv"] = pv_from_six_hourly(t, R, T, plat, plon)
        if q["pv"] is None:
            del q["pv"]
        out[code] = q
    return out


def pv_from_six_hourly(t, R, T, plat, plon):
    """Potential PV output from 6-hourly mean radiation (R[k] is the mean over the 6 h ending at t[k])."""
    if not any(x is not None for x in R[1:]):
        return None
    try:
        th, gh = solar.hourly_from_means(t[1:], [np.nan if x is None else x for x in R[1:]], 6, plat, plon)
        tt = pd_times(t[1:]).asi8
        temp = np.interp(th.asi8, tt, [x if x is not None else np.nan for x in T[1:]])
        return solar.series(th, gh, temp, plat, plon)
    except Exception as e:
        return {"error": str(e)[:120]}


def pd_times(t):
    import pandas as pd

    return pd.DatetimeIndex(pd.to_datetime(t, utc=True))


def stratus_top(prof: dict) -> float | None:
    """prof: {level hPa: (z m, T degC, RH %)}. Top of the moist layer (RH >= 90 %) under a temperature inversion,
    interpolated half-way to the first dry level; None when there is no capped moist layer."""
    levs = sorted(prof, reverse=True)  # 1000, 925, 850, 700
    top = None
    for k in range(len(levs) - 1):
        lo, hi = prof[levs[k]], prof[levs[k + 1]]
        if lo[2] >= 90 and hi[2] < 90:
            if hi[1] >= lo[1] - 1.0:  # warmer, or nearly so, above: capped
                top = (lo[0] + hi[0]) / 2
            break
    return top


def inversion_series(fields, lat, lon, ref, steps, plat=46.81, plon=6.94) -> dict:
    j, i = nearest(lat, lon, plat, plon)
    t_out, tops, dT = [], [], []
    for s in steps:
        prof = {}
        for lev in (1000, 925, 850, 700):
            z, t, r = (fields.get((k, lev, s)) for k in ("gh", "t", "r"))
            if z is None or t is None or r is None:
                continue
            prof[lev] = (float(z[j, i]), float(t[j, i]) - (273.15 if t[j, i] > 100 else 0), float(r[j, i]))
        if len(prof) < 3:
            continue
        t_out.append((ref + timedelta(hours=s)).isoformat() if ref else s)
        top = stratus_top(prof)
        tops.append(r1(top, 0) if top is not None else None)
        dT.append(r1(prof[850][1] - prof[925][1]) if 850 in prof and 925 in prof else None)
    return {"t": t_out, "top": tops, "dT_850_925": dT}


def hover_values(fields, lat, lon, steps) -> dict:
    """Values on a 1-degree grid at each map step, for the page's mouse-over readout (loaded on demand)."""
    glat = np.arange(BOX[3], BOX[2] - 0.01, -1.0)
    glon = np.arange(BOX[0], BOX[1] + 0.01, 1.0)
    jj = [int(np.argmin(np.abs(lat - a))) for a in glat]
    ii = [int(np.argmin(np.abs(lon - b))) for b in glon]
    pick = lambda a: a[np.ix_(jj, ii)]
    out = {"lat": glat.tolist(), "lon": glon.tolist(), "steps": [], "v": {}}
    def put(name, step, arr, nd=1):
        out["v"].setdefault(name, {})[str(step)] = [[None if not np.isfinite(x) else round(float(x), nd) for x in row] for row in arr]
    for s in steps:
        g = lambda k, lev=0: fields.get((k, lev, s))
        ok = False
        if g("msl") is not None:
            m = g("msl"); put("msl", s, pick(m / 100 if np.nanmean(m) > 2000 else m), 0); ok = True
        if g("2t") is not None:
            put("t2m", s, pick(g("2t")) - 273.15); ok = True
        if g("t", 850) is not None:
            put("t850", s, pick(g("t", 850)) - 273.15)
        if g("gh", 500) is not None:
            put("z500", s, pick(g("gh", 500)) / 10, 0)
        if g("u", 250) is not None and g("v", 250) is not None:
            put("ws250", s, pick(np.hypot(g("u", 250), g("v", 250))) * 3.6, 0)
        if g("tp") is not None and s >= 6:
            b = fields.get(("tp", 0, s - 6))
            put("tp6", s, np.clip(pick(g("tp") - (b if b is not None else 0)) * 1000, 0, None))
        if ok:
            out["steps"].append(s)
    return out


def dewpoint(t_c, rh):
    rh = np.clip(rh, 1, 100)
    a, b = 17.62, 243.12
    g = np.log(rh / 100) + a * t_c / (b + t_c)
    return b * g / (a - g)


def profile_payerne(fields, lat, lon, ref, steps=PROFILE_STEPS) -> dict:
    """Profiles in the same form as atmosphere.profile(), from IFS pressure levels (plus 2 m values) above Payerne."""
    plat, plon, zs = PAYERNE
    j, i = nearest(lat, lon, plat, plon)
    levels = sorted(set(MAP_LEVELS + PROFILE_LEVELS), reverse=True)
    out = []
    for s in steps:
        rows = []
        t2, d2, sp = (fields.get((k, 0, s)) for k in ("2t", "2d", "sp"))
        if t2 is not None:
            tc = _c(t2[j, i])
            rows.append((float(sp[j, i]) / 100 if sp is not None else np.nan, float(zs), tc, _c(d2[j, i]) if d2 is not None else np.nan, np.nan, np.nan))
        for lev in levels:
            z, t, r, u, v = (fields.get((k, lev, s)) for k in ("gh", "t", "r", "u", "v"))
            if z is None or t is None or float(z[j, i]) <= zs + 20:
                continue
            tc = _c(t[j, i])
            rows.append((float(lev), float(z[j, i]), tc, float(dewpoint(tc, float(r[j, i]))) if r is not None else np.nan,
                         float(np.hypot(u[j, i], v[j, i])) if u is not None else np.nan,
                         float((np.degrees(np.arctan2(-u[j, i], -v[j, i])) + 360) % 360) if u is not None else np.nan))
        if len(rows) < 6:
            continue
        import pandas as pd

        from atmosphere import profile

        df = pd.DataFrame(rows, columns=["p", "z", "T", "Td", "ws", "wd"]).sort_values("z")
        if not np.isfinite(df["p"].iloc[0]):  # no surface pressure: hydrostatic guess from the first level
            df.iloc[0, 0] = df["p"].iloc[1] * np.exp((df["z"].iloc[1] - zs) / 8000)
        pr = profile(df, {k: k for k in ("p", "z", "T", "Td", "ws", "wd")})
        pr["time"] = (ref + timedelta(hours=s)).isoformat() if ref else None
        pr["step"] = s
        pr["source"] = "IFS"
        out.append(pr)
    if not out:
        raise RuntimeError("no IFS profile above Payerne")
    return {"ref": ref.isoformat() if ref else None, "profiles": out}


def solar_maps(fields, lat, lon, ref, points: dict) -> dict:
    """Daily potential PV yield over Switzerland for the next three local days. Daily irradiation comes from
    IFS ssrd; the factor from irradiation to yield (tilt gain, temperature, losses) is taken from the nearest
    forecast point, which is close enough for a regional map."""
    import pandas as pd

    keys = sorted(k[2] for k in fields if k[0] == "ssrd")
    if len(keys) < 5 or ref is None:
        raise RuntimeError("no ssrd field")
    box = (5.0, 11.5, 45.2, 48.5)
    jj = np.where((lat >= box[2]) & (lat <= box[3]))[0]
    ii = np.where((lon >= box[0]) & (lon <= box[1]))[0]
    sl, so = lat[jj], lon[ii]
    LA, LO = np.meshgrid(sl, so, indexing="ij")
    EE, NN, glat, glon = target_grid(2000)
    ext = (WIN[0], WIN[1], WIN[2], WIN[3])
    tz = "Europe/Zurich"
    today = pd.Timestamp.now(tz=tz).normalize()
    levels = [0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 7, 8]  # from 0, so dull winter days are coloured too, never white
    colors = ["#24272c", "#2f3238", "#3b3f46", "#5a5e66", "#7d7f73", "#a39a6a", "#c9b45a", "#e6c840", "#f2b705", "#f29a05", "#e8762a"]
    days = []
    for d in range(3):
        d0 = today + pd.Timedelta(days=d)
        # whole local day 00-24 h: interpolate the accumulation to the day bounds
        r0 = pd.Timestamp(ref)
        r0 = r0.tz_localize("UTC") if r0.tzinfo is None else r0.tz_convert("UTC")
        h0 = (d0.tz_convert("UTC") - r0) / pd.Timedelta(hours=1)
        h1 = h0 + 24
        if h1 > keys[-1]:
            break
        acc = np.stack([fields[("ssrd", 0, k)][np.ix_(jj, ii)] for k in keys])
        kk = np.asarray(keys, float)

        def at(h):  # linear interpolation of the accumulation in time, whole grid at once
            n = int(np.clip(np.searchsorted(kk, h) - 1, 0, len(kk) - 2))
            w = (h - kk[n]) / (kk[n + 1] - kk[n])
            return acc[n] * (1 - w) + acc[n + 1] * w

        kwh_m2 = np.clip(at(h1) - at(max(h0, 0.0)), 0, None) / 3.6e6
        key = d0.date().isoformat()
        ratios = []
        for code, q in points.items():
            pv = q.get("pv") or {}
            if pv.get("day", {}).get(key) is not None:
                _, _, plat, plon, _ = point(code)
                a, b = nearest(sl, so, plat, plon)
                if kwh_m2[a, b] > 0.05:
                    ratios.append(pv["day"][key] / kwh_m2[a, b])
        ratio = float(np.median(ratios)) if ratios else 1.0
        yld = kwh_m2 * ratio
        g = regrid_nearest(LA.ravel(), LO.ravel(), yld.ravel(), glat, glon, max_km=20)
        days.append({"d": key, "partial": bool(h0 < 0), "png": draw_map(g, ext, levels=levels, colors=colors, label="kWh/kWc"), "ch_mean": r1(float(np.nanmean(yld)), 2), "ratio": r1(ratio, 2)})
    return {"days": days, "levels": levels, "colors": colors}


SOIL_LAYERS = {1: "0–7 cm", 2: "7–28 cm", 3: "28–100 cm", 4: "100–289 cm"}


def smooth_to_grid(lat, lon, field, glat, glon):
    """Bilinear interpolation from the model's lat/lon grid to the Swiss 2 km grid (instead of nearest neighbour,
    which showed every 10 km model cell as a block)."""
    from scipy.interpolate import RegularGridInterpolator

    la, lo, f = np.asarray(lat), np.asarray(lon), np.asarray(field, float)
    if la[0] > la[-1]:
        la, f = la[::-1], f[::-1]
    it = RegularGridInterpolator((la, lo), f, method="linear", bounds_error=False, fill_value=np.nan)
    return it(np.column_stack([np.ravel(glat), np.ravel(glon)])).reshape(np.shape(glat))


def soil(tmp: str) -> dict:
    """IFS volumetric soil moisture over Switzerland, every layer published, at +0 h and +120 h."""
    last = None
    for resol in ("0p1", "0p25"):
        for req in ({"param": ["vsw"], "levtype": "sol", "levelist": [1, 2, 3, 4]}, {"param": ["vsw"], "levtype": "sol", "levelist": [1]},
                    {"param": ["swvl1", "swvl2", "swvl3", "swvl4"]}):
            path = os.path.join(tmp, f"soil_{resol}.grib2")
            try:
                res = retrieve("ifs", path, resol=resol, step=[0, 120], **req)
                f, lat, lon = read_fields(path, box=(4.5, 12.0, 44.8, 48.9))
            except Exception as e:
                last = e
                print(f"soil {resol} {req['param'][0]}: {type(e).__name__}: {str(e)[:150]}")
                continue
            # one entry per layer: (name, level) -> {step: field}
            layers: dict[int, dict[int, np.ndarray]] = {}
            for (name, lev, step), v in f.items():
                k = int(name[-1]) if name.startswith("swvl") else (lev if lev in SOIL_LAYERS else None)
                if k is None:  # unknown level numbering: order the levels found
                    k = sorted({l for (_, l, _) in f}).index(lev) + 1
                layers.setdefault(k, {})[step] = v
            layers = {k: v for k, v in layers.items() if len(v) >= 2}
            if not layers:
                continue
            EE, NN, glat, glon = target_grid(2000)
            ext = (WIN[0], WIN[1], WIN[2], WIN[3])
            levels = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
            colors = ["#8c510a", "#bf812d", "#dfc27d", "#f6e8c3", "#c7eae5", "#80cdc1", "#35978f", "#01665e"]
            dlev = [-0.08, -0.04, -0.02, -0.005, 0.005, 0.02, 0.04, 0.08]
            dcol = ["#8c510a", "#bf812d", "#dfc27d", "#f5f5f5", "#c7eae5", "#5ab4ac", "#01665e"]
            out_layers = []
            for k in sorted(layers):
                st = sorted(layers[k])
                now, later = layers[k][st[0]], layers[k][st[-1]]
                gn = smooth_to_grid(lat, lon, now, glat, glon)
                gl = smooth_to_grid(lat, lon, later, glat, glon)
                pts = {}
                for code in CITIES:
                    _, _, plat, plon, _ = point(code)
                    j, i = nearest(lat, lon, plat, plon)
                    pts[code] = [r1(now[j, i], 3), r1(later[j, i], 3)]
                out_layers.append({"layer": k, "depth": SOIL_LAYERS.get(k, f"couche {k}"),
                                   "now_png": draw_map(gn, ext, levels=levels, colors=colors, label="m3/m3", mask_outside=True),
                                   "d5_png": draw_map(np.clip(gl - gn, -0.0799, 0.0799), ext, levels=dlev, colors=dcol, label="Δ", mask_outside=True),
                                   "points": pts})
            first = out_layers[0]
            return {"ref": res.datetime.isoformat() if hasattr(res, "datetime") else None, "resol": resol, "param": req["param"][0],
                    "levels": levels, "colors": colors, "dlevels": dlev, "dcolors": dcol, "layers": out_layers,
                    # the first layer at the top level, for older pages
                    "now_png": first["now_png"], "d5_png": first["d5_png"], "points": first["points"]}
    raise RuntimeError(f"no soil moisture field ({last})")


# ---------------------------------------------------------------- run
def run(site_dir: Path) -> dict:
    site_dir = Path(site_dir)  # arrives as text when run through isolated.run
    out = {"products": PRODUCTS, "models": {}, "points": {}, "box": list(BOX), "aspect": ASPECT,
           "scales": {p: {"levels": SCALES[p]["levels"], "colors": scale_colors(p), "unit": SCALES[p]["unit"]} for p in SCALES}}
    with tempfile.TemporaryDirectory() as tmp:
        for key, (model, label) in MODELS.items():
            try:
                f, lat, lon, ref, missing = fetch_model(key, PT_STEPS, tmp)
            except Exception as e:
                out["models"][key] = {"name": label, "error": f"{type(e).__name__}: {e}"[:300]}
                print(f"ecmwf {key}: {e}")
                continue
            frames = {}
            for prod in PRODUCTS:
                ok = []
                for s in MAP_STEPS:
                    try:
                        if render(f, lat, lon, s, prod, site_dir / "maps" / key / f"{prod}_{s:03d}.png"):
                            ok.append(s)
                    except Exception as e:  # one bad frame must not take the model, the points and the soil with it
                        print(f"ecmwf {key} {prod} +{s} h: {type(e).__name__}: {e}")
                frames[prod] = ok
            out["models"][key] = {"name": label, "ref": ref.isoformat() if ref else None, "frames": frames, "missing": missing}
            try:
                hv = hover_values(f, lat, lon, MAP_STEPS)
                (site_dir / "maps" / key).mkdir(parents=True, exist_ok=True)
                (site_dir / "maps" / key / "values.json").write_text(json.dumps(hv, separators=(",", ":")))
                out["models"][key]["values"] = f"maps/{key}/values.json"
            except Exception as e:
                print(f"ecmwf {key} hover values: {e}")
            print(f"ecmwf {key}: {len(f)} fields, frames " + ", ".join(f"{p}={len(v)}" for p, v in frames.items()) + (f", missing {missing}" if missing else ""))
            try:
                out["points"][key] = point_series(f, lat, lon, ref, PT_STEPS)
            except Exception as e:
                print(f"ecmwf {key} points: {type(e).__name__}: {e}")
                out["points"][key] = {}
            if key == "ifs":
                for name, fn in (("inversion", lambda: inversion_series(f, lat, lon, ref, [s for s in MAP_STEPS if s <= 72])),
                                 ("profile", lambda: profile_payerne(f, lat, lon, ref)),
                                 ("solar", lambda: solar_maps(f, lat, lon, ref, out["points"].get("ifs", {})))):
                    try:
                        out[name] = fn()
                    except Exception as e:
                        out[name] = {"error": f"{type(e).__name__}: {e}"[:200]}
            del f
        try:
            out["soil"] = soil(tmp)
        except Exception as e:
            out["soil"] = {"error": f"{type(e).__name__}: {e}"[:300]}
    return out
