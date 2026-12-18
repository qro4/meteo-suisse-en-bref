"""
Ensemble model forecasts: ICON-CH2-EPS (2.1 km, 21 members, 120 h) and ICON-CH1-EPS (1 km, 11 members, 33 h).

Data come from the STAC API through earthkit-data's "meteoswiss-opendata" source (as in MeteoSwiss'
opendata-nwp-demos). ICON runs on an unstructured triangular grid; fields are mapped to a regular
LV95 grid by nearest neighbour for drawing, and point plumes take the nearest cell.

Products
  ch2.days    probability of more than 10 mm in each 24 h window (days 1-5), and the ensemble median
  ch2.total   ensemble median and 90th percentile of the 5-day total
  ch2.plumes  every member's 2 m temperature and accumulated precipitation at the key cities
  ch1         probability of more than 1 mm and of more than 10 mm in the next 24 h, at 1 km
"""
from __future__ import annotations

import os
from datetime import timedelta

import numpy as np

from geo import CITIES, PRECIP_COLORS, PRECIP_LEVELS, PROB_COLORS, PROB_LEVELS, WIN, draw_map, nearest_index, point, regrid_nearest, target_grid
from ogd import r1

MEMBER_DIMS = ("number", "member", "realization", "eps")


def set_cosmo_definitions() -> None:
    """ICON-CH GRIB files need the COSMO definitions in front of the standard ecCodes ones."""
    try:
        import eccodes
        import eccodes_cosmo_resources
    except ImportError:
        return
    cosmo = str(eccodes_cosmo_resources.get_definitions_path())
    current = str(eccodes.codes_definition_path())
    if cosmo not in current.split(":"):
        path = f"{cosmo}:{current}"
        os.environ["ECCODES_DEFINITION_PATH"] = path
        eccodes.codes_set_definitions_path(path)


def fetch(collection: str, variable: str, hours: list[int], members: str = "all"):
    """Return (values[member, step, cell], lat[cell], lon[cell], ref_time, steps_h) for control + perturbed
    (members="control": the control run only)."""
    import earthkit.data as ekd

    set_cosmo_definitions()
    ekd.config.set("cache-policy", "temporary")
    parts, lat = [], None
    for pert in ((False,) if members == "control" else (False, True)):
        ds = ekd.from_source("meteoswiss-opendata", collection=collection, variable=variable, ref_time="latest",
                             perturbed=pert, lead_time=[timedelta(hours=h) for h in hours])
        x = ds.to_xarray(time_dims=["forecast_reference_time", "step"], squeeze=False)
        da = x[variable] if variable in x else x[list(x.data_vars)[0]]
        mdim = next((d for d in da.dims if d in MEMBER_DIMS), None)
        if mdim is None:
            da = da.expand_dims("member")
            mdim = "member"
        da = da.isel(forecast_reference_time=-1) if "forecast_reference_time" in da.dims else da
        sdim = "step"
        cdims = [d for d in da.dims if d not in (mdim, sdim)]
        arr = da.transpose(mdim, sdim, *cdims).values.reshape(da.sizes[mdim], da.sizes[sdim], -1)
        parts.append(arr)
        if lat is None:
            lat = np.asarray(x["latitude"].values).ravel()
            lon = np.asarray(x["longitude"].values).ravel()
            ref = str(np.asarray(x["forecast_reference_time"].values).ravel()[-1])[:16] + "Z"
            steps = [int(s / np.timedelta64(1, "h")) for s in np.asarray(x["step"].values).ravel()]
    return np.concatenate(parts, axis=0), lat, lon, ref, steps


# ---------------------------------------------------------------- pure functions (tested)
def window_totals(acc: np.ndarray, steps: list[int], length: int = 24) -> list[tuple[int, int, np.ndarray]]:
    """Totals over consecutive windows from an accumulated-since-start field acc[member, step, cell]."""
    out = []
    for a in range(0, max(steps), length):
        b = a + length
        if a in steps and b in steps:
            out.append((a, b, np.clip(acc[:, steps.index(b)] - acc[:, steps.index(a)], 0, None)))
    return out


def prob_exceed(x: np.ndarray, thr: float) -> np.ndarray:
    """Percentage of members above thr (axis 0 = member)."""
    return (x > thr).mean(axis=0) * 100


def plume(values: np.ndarray, lat, lon, steps, plat: float, plon: float, nd=1) -> dict:
    i = nearest_index(lat, lon, plat, plon)
    v = values[:, :, i]
    q = np.nanpercentile(v, [10, 50, 90], axis=0)
    return {"h": steps, "m": [[r1(x, nd) for x in row] for row in v], "q10": [r1(x, nd) for x in q[0]],
            "q50": [r1(x, nd) for x in q[1]], "q90": [r1(x, nd) for x in q[2]]}


# ---------------------------------------------------------------- products
def ch2() -> dict:
    hours = list(range(0, 121, 6))
    P, lat, lon, ref, steps = fetch("ogd-forecasting-icon-ch2", "TOT_PREC", hours)
    T, tlat, tlon, _, tsteps = fetch("ogd-forecasting-icon-ch2", "T_2M", hours)
    if np.nanmean(T) > 150:
        T = T - 273.15
    EE, NN, glat, glon = target_grid(2000)
    ext = (WIN[0], WIN[1], WIN[2], WIN[3])
    days = []
    for a, b, tot in window_totals(P, steps):
        g = regrid_nearest(lat, lon, tot, glat, glon)
        days.append({"from": a, "to": b, "png": draw_map(prob_exceed(g, 10), ext, levels=PROB_LEVELS, colors=PROB_COLORS, label="%"),
                     "med_png": draw_map(np.nanmedian(g, axis=0), ext, levels=PRECIP_LEVELS, colors=PRECIP_COLORS, label="mm"),
                     "pmax": r1(np.nanmax(prob_exceed(tot, 10)), 0)})
    total = np.clip(P[:, steps.index(max(steps))] - P[:, 0], 0, None)
    gt = regrid_nearest(lat, lon, total, glat, glon)
    try:  # total cloud cover, for the weather symbols
        CL, clat, clon, _, csteps = fetch("ogd-forecasting-icon-ch2", "CLCT", hours)
        if np.nanmax(CL) <= 1.0001:
            CL = CL * 100
    except Exception as e:
        print(f"ICON ch2 CLCT: {type(e).__name__}: {e}")
        CL = None
    plumes = {}
    for ab in CITIES:
        _, name, plat, plon, _ = point(ab)
        plumes[ab] = {"T": plume(T, tlat, tlon, tsteps, plat, plon), "P": plume(P - P[:, :1], lat, lon, steps, plat, plon)}
        if CL is not None:
            c = plume(CL, clat, clon, csteps, plat, plon, nd=0)
            plumes[ab]["C"] = {"h": c["h"], "q50": c["q50"]}
    return {"ref": ref, "members": int(P.shape[0]), "days": days,
            "total_med_png": draw_map(np.nanmedian(gt, axis=0), ext, levels=PRECIP_LEVELS, colors=PRECIP_COLORS, label="mm"),
            "total_q90_png": draw_map(np.nanpercentile(gt, 90, axis=0), ext, levels=PRECIP_LEVELS, colors=PRECIP_COLORS, label="mm"),
            "plumes": plumes}


def ch1() -> dict:
    P, lat, lon, ref, steps = fetch("ogd-forecasting-icon-ch1", "TOT_PREC", [0, 24])
    tot = np.clip(P[:, 1] - P[:, 0], 0, None)
    EE, NN, glat, glon = target_grid(1000)
    g = regrid_nearest(lat, lon, tot, glat, glon, max_km=2.5)
    ext = (WIN[0], WIN[1], WIN[2], WIN[3])
    return {"ref": ref, "members": int(P.shape[0]),
            "p1_png": draw_map(prob_exceed(g, 1), ext, levels=PROB_LEVELS, colors=PROB_COLORS, label="%"),
            "p10_png": draw_map(prob_exceed(g, 10), ext, levels=PROB_LEVELS, colors=PROB_COLORS, label="%")}


def run() -> dict:
    out = {}
    for k, f in (("ch2", ch2), ("ch1", ch1)):
        try:
            out[k] = f()
        except Exception as e:
            import traceback

            traceback.print_exc()
            out[k] = {"error": f"{type(e).__name__}: {e}"[:300]}
    return out
