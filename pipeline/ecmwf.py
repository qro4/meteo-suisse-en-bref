"""
ECMWF open data (CC BY 4.0): IFS (physics model, 9 km, published at 0.25°) and AIFS Single (machine-learning
model, 0.25°), through the ecmwf-opendata package.

  maps    Europe charts every 6 h to 144 h for both models, written as PNG files under <site>/maps/:
          mslp_jet (MSLP + 250 hPa wind), z500_t850, precip (6 h precipitation + MSLP), t2m
  points  6-hourly 2 m temperature, precipitation and 10 m wind at the forecast points, to 240 h
  soil    IFS volumetric soil moisture of the top layer over Switzerland, now and in 5 days
  inversion  estimated top of the moist layer under an inversion above the Plateau (Payerne), from IFS
             relative humidity and temperature at 1000/925/850/700 hPa: a coarse proxy for the stratus top
"""
from __future__ import annotations

import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from geo import CITIES, EUROPE, WIN, draw_map, point, regrid_nearest, target_grid
from ogd import r1

BOX = (-20.0, 40.0, 33.0, 68.0)  # lon0, lon1, lat0, lat1
MAP_STEPS = list(range(0, 145, 6))
PT_STEPS = list(range(0, 241, 6))
PRODUCTS = {
    "mslp_jet": "Pression au niveau de la mer et courant-jet à 250 hPa",
    "z500_t850": "Géopotentiel à 500 hPa et température à 850 hPa",
    "precip": "Précipitations sur 6 h et pression",
    "t2m": "Température à 2 m",
}
MODELS = {"ifs": ("ifs", "IFS (ECMWF)"), "aifs": ("aifs-single", "AIFS Single (ECMWF, IA)")}


# ---------------------------------------------------------------- download and read
def retrieve(model: str, target: str, resol: str = "0p25", **req):
    from ecmwf.opendata import Client

    c = Client(source="ecmwf", model=model, resol=resol)
    return c.retrieve(type="fc", target=target, **req)


def read_fields(path: str, box=BOX):
    """{(shortName, level, step): 2D array} cropped to box, plus lat/lon 1D axes (lat descending)."""
    import earthkit.data as ekd

    fl = ekd.from_source("file", path)
    out, lat, lon, sel = {}, None, None, None
    for f in fl:
        if lat is None:
            ll = f.to_latlon()
            la, lo = np.asarray(ll["lat"]), np.asarray(ll["lon"])
            la1, lo1 = (la[:, 0], lo[0, :]) if la.ndim == 2 else (np.unique(la)[::-1], np.unique(lo))
            lo1 = np.where(lo1 > 180, lo1 - 360, lo1)
            order = np.argsort(lo1)
            jj = np.where((la1 >= box[2]) & (la1 <= box[3]))[0]
            ii = order[(lo1[order] >= box[0]) & (lo1[order] <= box[1])]
            lat, lon, sel = la1[jj], lo1[ii], (jj, ii)
        v = np.asarray(f.to_numpy()).reshape(len(la1), len(lo1))[np.ix_(sel[0], sel[1])]
        md = f.metadata
        step = md("endStep") if md("endStep", default=None) is not None else md("step")
        out[(md("shortName"), int(md("level", default=0) or 0), int(step))] = v.astype("float32")
    return out, lat, lon


def fetch_model(key: str, steps: list[int], tmp: str):
    model = MODELS[key][0]
    sfc = os.path.join(tmp, f"{key}_sfc.grib2")
    pl = os.path.join(tmp, f"{key}_pl.grib2")
    res = retrieve(model, sfc, step=steps, param=["msl", "2t", "tp", "10u", "10v"])
    params_pl = ["gh", "t", "u", "v", "r"] if key == "ifs" else ["gh", "t", "u", "v"]
    retrieve(model, pl, step=[s for s in steps if s <= max(MAP_STEPS)], param=params_pl, levtype="pl", levelist=[250, 500, 700, 850, 925, 1000])
    a, lat, lon = read_fields(sfc)
    b, _, _ = read_fields(pl)
    a.update(b)
    ref = res.datetime if hasattr(res, "datetime") else None
    return a, lat, lon, ref


# ---------------------------------------------------------------- maps
def _fig(lat, lon):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(8.4, 6.0), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(BOX[0], BOX[1])
    ax.set_ylim(BOX[2], BOX[3])
    ax.set_aspect(1 / np.cos(np.deg2rad(50)))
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
            ax.contourf(X, Y, ws, levels=[30, 40, 50, 60, 70, 80, 100, 130], colors=["#d7e9f5", "#a9d0eb", "#74afd9", "#4a86c2", "#7b62b0", "#b0479b", "#d6286c"], zorder=1)
        elif product == "z500_t850":
            t = g("t", 850)
            if t is None:
                return False
            t = t - 273.15 if np.nanmean(t) > 100 else t
            ax.contourf(X, Y, t, levels=np.arange(-30, 31, 3), cmap="RdBu_r", extend="both", zorder=1)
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
            ax.contourf(X, Y, pr, levels=[0.2, 1, 2, 5, 10, 20, 40, 80], colors=["#cfe8d8", "#8fd0a8", "#4cae79", "#1f8a5b", "#f2c94c", "#e8862a", "#c0392b"], extend="max", zorder=1)
        elif product == "t2m":
            t = g("2t")
            if t is None:
                return False
            t = t - 273.15 if np.nanmean(t) > 100 else t
            ax.contourf(X, Y, t, levels=np.arange(-24, 37, 3), cmap="RdBu_r", extend="both", zorder=1)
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


def point_series(fields, lat, lon, ref, steps) -> dict:
    out = {}
    for code in CITIES:
        _, name, plat, plon, _ = point(code)
        j, i = nearest(lat, lon, plat, plon)
        T, P, W, t = [], [], [], []
        prev = 0.0
        for s in steps:
            t2, tp, u, v = (fields.get((k, 0, s)) for k in ("2t", "tp", "10u", "10v"))
            if t2 is None:
                continue
            t.append((ref + timedelta(hours=s)).isoformat() if ref else s)
            T.append(r1(t2[j, i] - 273.15 if t2[j, i] > 100 else t2[j, i]))
            acc = float(tp[j, i]) * 1000 if tp is not None else None
            P.append(r1(max(0.0, acc - prev)) if acc is not None else None)
            prev = acc if acc is not None else prev
            W.append(r1(np.hypot(u[j, i], v[j, i]) * 3.6, 0) if u is not None else None)
        out[code] = {"t": t, "T": T, "P": P, "wind": W}
    return out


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


def soil(tmp: str) -> dict:
    """IFS top-layer volumetric soil moisture over Switzerland at +0 h and +120 h."""
    last = None
    for resol in ("0p1", "0p25"):
        for req in ({"param": ["vsw"], "levtype": "sol", "levelist": [1]}, {"param": ["swvl1"]}):
            path = os.path.join(tmp, f"soil_{resol}.grib2")
            try:
                res = retrieve("ifs", path, resol=resol, step=[0, 120], **req)
                f, lat, lon = read_fields(path, box=(5.0, 11.5, 45.2, 48.5))
            except Exception as e:
                last = e
                continue
            keys = sorted(f, key=lambda k: k[2])
            if len(keys) < 2:
                continue
            EE, NN, glat, glon = target_grid(2000)
            LA, LO = np.meshgrid(lat, lon, indexing="ij")
            ext = (WIN[0], WIN[1], WIN[2], WIN[3])
            levels = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
            colors = ["#8c510a", "#bf812d", "#dfc27d", "#f6e8c3", "#c7eae5", "#80cdc1", "#35978f", "#01665e"]
            now, later = f[keys[0]], f[keys[-1]]
            gn = regrid_nearest(LA.ravel(), LO.ravel(), now.ravel(), glat, glon, max_km=20)
            gl = regrid_nearest(LA.ravel(), LO.ravel(), later.ravel(), glat, glon, max_km=20)
            pts = {}
            for code in CITIES:
                _, _, plat, plon, _ = point(code)
                j, i = nearest(lat, lon, plat, plon)
                pts[code] = [r1(now[j, i], 3), r1(later[j, i], 3)]
            return {"ref": res.datetime.isoformat() if hasattr(res, "datetime") else None, "resol": resol, "param": keys[0][0],
                    "now_png": draw_map(gn, ext, levels=levels, colors=colors, label="m3/m3"),
                    "d5_png": draw_map(gl - gn + 0.25, ext, levels=[0.15, 0.20, 0.23, 0.245, 0.255, 0.27, 0.30, 0.35], colors=["#8c510a", "#bf812d", "#dfc27d", "#f5f5f5", "#c7eae5", "#5ab4ac", "#01665e"], label="Δ"),
                    "levels": levels, "colors": colors, "points": pts}
    raise RuntimeError(f"no soil moisture field ({last})")


# ---------------------------------------------------------------- run
def run(site_dir: Path) -> dict:
    out = {"products": PRODUCTS, "models": {}, "points": {}}
    with tempfile.TemporaryDirectory() as tmp:
        for key, (model, label) in MODELS.items():
            try:
                f, lat, lon, ref = fetch_model(key, PT_STEPS, tmp)
            except Exception as e:
                out["models"][key] = {"name": label, "error": f"{type(e).__name__}: {e}"[:300]}
                print(f"ecmwf {key}: {e}")
                continue
            frames = {}
            for prod in PRODUCTS:
                ok = [s for s in MAP_STEPS if render(f, lat, lon, s, prod, site_dir / "maps" / key / f"{prod}_{s:03d}.png")]
                frames[prod] = ok
            out["models"][key] = {"name": label, "ref": ref.isoformat() if ref else None, "frames": frames}
            out["points"][key] = point_series(f, lat, lon, ref, PT_STEPS)
            if key == "ifs":
                try:
                    out["inversion"] = inversion_series(f, lat, lon, ref, [s for s in MAP_STEPS if s <= 72])
                except Exception as e:
                    out["inversion"] = {"error": str(e)[:200]}
            del f
        try:
            out["soil"] = soil(tmp)
        except Exception as e:
            out["soil"] = {"error": f"{type(e).__name__}: {e}"[:300]}
    return out
