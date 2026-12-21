"""
Example data in exactly the schema the real pipeline writes, for previewing the page without network
access to data.geo.admin.ch. Every value here is invented and the page says so in a banner.

Scenario (mid-December): a high-pressure week with fog on the Plateau and mild air in the mountains,
then a cold front with snow down to the lowlands.
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import json

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geo import CITIES, PLACES, point, PRECIP_COLORS, PRECIP_LEVELS, PROB_COLORS, PROB_LEVELS, STATIONS, WIN, ch_mask, draw_map, target_grid, wgs84_to_lv95  # noqa: E402
from ogd import r1, save_json  # noqa: E402

rng = np.random.default_rng(16)
NOW = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
ALT = {s[0]: s[4] for s in STATIONS}
SOUTH = {"LUG", "OTL"}


def smooth_field(EE, NN, centres, base=0.0):
    f = np.full(EE.shape, base)
    for e, n, amp, sx, sy in centres:
        f += amp * np.exp(-(((EE - e) / sx) ** 2 + ((NN - n) / sy) ** 2))
    return f


def alps(EE, NN):
    """Crude orographic weight: high along the main Alpine ridge, low on the Plateau."""
    lon = [6.7, 7.4, 8.1, 8.8, 9.5, 10.4]
    lat = [46.0, 46.25, 46.5, 46.55, 46.6, 46.65]
    e, n = wgs84_to_lv95(np.array(lat), np.array(lon))
    ridge = np.interp(EE, e, n)
    return np.clip(1 - np.abs(NN - ridge) / 45000, 0, 1) ** 1.3


def key_stations():
    days = [(NOW - timedelta(days=k)).date().isoformat() for k in range(8, 0, -1)]
    out = []
    for ab, name, lat, lon, z, reg in STATIONS:
        high = z > 1200
        fog = not high and ab not in SOUTH and ab not in ("SIO", "CHU")
        tanom = (np.r_[0.5, -0.2, -0.8, -1.5, -1.9, -1.6, -1.2, -0.9] if fog else np.r_[1.2, 2.5, 3.8, 4.6, 4.9, 4.1, 3.3, 2.0] if high else np.r_[0.3, 0.9, 1.6, 1.9, 2.2, 1.8, 1.4, 0.8])
        tanom = tanom + rng.normal(0, 0.4, 8)
        norm = 1.4 - 0.0058 * (z - 400) + (1.5 if ab in SOUTH else 0)
        Td = norm + tanom
        amp = 2.0 if fog else 6.5 if ab in SOUTH or ab in ("SIO", "CHU") else 4.0
        rr = np.zeros(8)
        rr[1] = rng.uniform(2, 9) if ab not in SOUTH else 0
        rr[2] = rng.uniform(0, 3) if ab not in SOUTH else 0
        sun = np.clip(rng.normal(0.4 if fog else 6.8, 0.5, 8), 0, 8.2)
        hours = [NOW - timedelta(minutes=30 * k) for k in range(60, -1, -1)]
        T30 = [r1(Td[-1] + (amp / 2) * np.sin((h.hour + h.minute / 60 - 9) / 24 * 2 * np.pi) + rng.normal(0, 0.15)) for h in hours]
        out.append({"a": ab, "time": NOW.isoformat(), "T": T30[-1], "gust": r1(rng.uniform(5, 18) if not high else rng.uniform(20, 45), 0),
                    "rh": r1(98 if fog else 45, 0), "p": r1(1036 - (lat - 46.5) * 2, 1),
                    "snow": r1(0 if z < 1000 else {1594: 38, 1708: 31, 2502: 190, 3571: None}.get(z), 0),
                    "rr24": 0.0, "sun24": r1(0.3 if fog else 6.9),
                    "t30": [h.isoformat() for h in hours], "T30": T30, "th": [], "rrh": [],
                    "days": days, "Td": [r1(v) for v in Td], "Tx": [r1(v + amp / 2) for v in Td], "Tn": [r1(v - amp / 2) for v in Td],
                    "rr": [r1(v) for v in rr], "sun": [r1(v) for v in sun], "Tanom": [r1(v) for v in tanom],
                    "rrnorm": r1(16 if ab not in SOUTH else 13), "sunnorm": r1(12 if fog else 30),
                    "mnorm": {"T": [r1(9.8 - 0.0058 * (z - 400) - 9.5 * np.cos(2 * np.pi * (m - 0.6) / 12) + (1.5 if ab in SOUTH else 0)) for m in range(12)],
                              "P": [r1((75 if ab not in SOUTH else 90) + 35 * np.sin(np.pi * m / 11), 0) for m in range(12)]}})
    return out


def now_points(key):
    import observations

    return observations.add_pv({"time": NOW.isoformat(), "points": [{"a": k["a"], "n": s[1], "lat": s[2], "lon": s[3], "z": s[4], "T": k["T"], "rr": 0.0,
                                                 "gust": k["gust"], "rh": k["rh"], "sun": 0, "p": k["p"],
                                                 "gr": r1(60 if k["rh"] > 90 else 310, 0)} for k, s in zip(key, STATIONS)]})


def radar():
    EE, NN, *_ = target_grid(1000)
    ext = (WIN[0], WIN[1], WIN[2], WIN[3])
    a = alps(EE, NN)
    e1, n1 = wgs84_to_lv95(47.0, 6.6)
    e2, n2 = wgs84_to_lv95(46.9, 9.4)
    acc7 = smooth_field(EE, NN, [(e1, n1, 9, 60000, 40000), (e2, n2, 14, 70000, 40000)]) * (0.5 + 1.2 * a) + rng.gamma(0.6, 0.6, EE.shape)
    acc24 = acc7 * 0.04
    inside = ch_mask(EE, NN)
    j, i = np.unravel_index(np.argmax(np.where(inside, acc7, -1)), acc7.shape)
    from geo import lv95_to_wgs84

    la, lo = lv95_to_wgs84(EE[j, i], NN[j, i])
    return {"time": NOW.replace(minute=0).isoformat(), "hours24": 24, "hours7": 168,
            "cpc24_png": draw_map(acc24, ext, levels=PRECIP_LEVELS, colors=PRECIP_COLORS, label="mm"),
            "cpc7_png": draw_map(acc7, ext, levels=PRECIP_LEVELS, colors=PRECIP_COLORS, label="mm"),
            "ch_mean24": r1(acc24[inside].mean()), "ch_mean7": r1(acc7[inside].mean()), "wet7_pct": r1((acc7[inside] >= 10).mean() * 100, 0),
            "max7": r1(acc7[j, i], 0), "max7_lat": r1(la, 3), "max7_lon": r1(lo, 3), "rzc_png": None, "rzc_time": None}


def sounding():
    z = np.r_[np.linspace(491, 3000, 70), np.linspace(3050, 16000, 90)]
    T = np.where(z < 900, 0.8 - (z - 491) * 0.002, np.where(z < 1150, 0.0 + (z - 900) * 0.026, 6.5 - (z - 1150) * 0.0062))
    T = np.where(z > 11200, T[np.searchsorted(z, 11200)], T) + rng.normal(0, 0.15, len(z))
    Td = np.where(z < 900, T - 0.3, T - np.clip(8 + (z - 1150) / 300, 8, 40))
    p = 1013.25 * (1 - 2.25577e-5 * z) ** 5.25588 + 22
    ws = np.clip(2 + z / 600 + rng.normal(0, 1, len(z)), 0, None)
    wd = (40 + z / 120) % 360
    zero = [round(float(np.interp(0, T[::-1][T[::-1] > -60], z[::-1][T[::-1] > -60])))]
    lev = lambda pp, v: r1(np.interp(-pp, -p, v))
    return {"p": [r1(v) for v in p], "z": [r1(v, 0) for v in z], "T": [r1(v) for v in T], "Td": [r1(v) for v in Td], "ws": [r1(v) for v in ws],
            "wd": [r1(v, 0) for v in wd], "zero": [2190], "inv": {"dT": 6.5, "base": 900, "top": 1150}, "moist_top": 910, "T850": lev(850, T), "T500": lev(500, T),
            "z500": lev(500, z), "ws300": lev(300, ws), "sfcz": 491, "time": NOW.replace(hour=0).isoformat(), "file": "exemple"}


def local_forecast():
    t0 = NOW.replace(minute=0)
    hrs = [t0 + timedelta(hours=k) for k in range(0, 9 * 24)]
    fh = np.arange(len(hrs))
    front = 60  # hours until the front
    pts = []
    for ab in [s[0] for s in STATIONS] + [p[0] for p in PLACES]:
        z = ALT.get(ab) or point(ab)[4]
        south = ab in SOUTH
        base = 1.2 - 0.0058 * (z - 400) + (2 if south else 0)
        amp = 2 if z < 1000 and not south else 5
        trend = np.where(fh < front, 0.0, -4.5 * (1 - np.exp(-(fh - front) / 18))) + np.where(fh > 140, 2.5 * (1 - np.exp(-(fh - 140) / 30)), 0)
        diurnal = amp / 2 * np.sin(((np.array([h.hour for h in hrs]) + 1) - 9) / 24 * 2 * np.pi)
        T = base + trend + diurnal + rng.normal(0, 0.2, len(fh))
        spread = 0.6 + fh / 60
        rr = np.where((fh > front - 4) & (fh < front + 30), np.exp(-((fh - front - 10) / 9) ** 2) * (1.6 if not south else 0.3) * (1 + z / 1500), 0)
        rr += np.where((fh > 150) & (fh < 190), 0.4 * np.exp(-((fh - 168) / 10) ** 2), 0)
        rr = np.clip(rr + rng.normal(0, 0.05, len(fh)) * (rr > 0), 0, None)
        sun = np.where(np.array([8 <= h.hour + 1 <= 16 for h in hrs]), np.where(fh < front - 8, 5 if (z > 1000 or south) else 0, np.where(fh > front + 40, 35, 0)), 0)
        zero = np.where(fh < front, 2300, 2300 - 1700 * (1 - np.exp(-(fh - front) / 12))) + np.where(fh > 140, 600, 0)
        gust = np.clip(12 + 45 * np.exp(-((fh - front - 6) / 10) ** 2) * (1.6 if z > 2000 else 1) + rng.normal(0, 3, len(fh)), 0, None)
        daily = []
        for d in range(9):
            sl = slice(d * 24, d * 24 + 24)
            day = (t0 + timedelta(days=d)).date().isoformat()
            r = rr[sl].sum()
            snow = zero[sl].mean() - 300 < z + 200
            sym = (27 if not (z > 1000 or south) else 1) if r < 0.3 and d < 2 else (19 if snow and r > 2 else 17 if r > 2 else 16 if snow and r > 0.3 else 4)
            from local_forecast import SYMBOLS  # noqa

            daily.append({"d": day, "sym": sym, "txt": SYMBOLS.get(str(sym), ""), "tx": r1(T[sl].max()), "tn": r1(T[sl].min()), "txu": r1(T[sl].max()),
                          "tnu": r1(T[sl].min()), "rr": r1(r), "rru": r1(r), "rr10": r1(r * 0.3), "rr90": r1(r * 1.9 + 0.2 * d)})
        from local_forecast import add_pv as _lf_pv

        lowc = np.array([95 if (fh_ < front and z < 1000 and not south) else 40 for fh_ in fh])
        C = np.where(rr > 0.1, 100, np.where(lowc > 90, 98, np.where(sun > 20, 15, 55)))
        sym3 = []
        for k, h in enumerate(hrs):
            if h.hour % 3:
                sym3.append(None)
                continue
            r3, s3 = rr[max(0, k - 2):k + 1].sum(), sun[max(0, k - 2):k + 1].sum()
            snow3 = zero[k] - 300 < z + 200
            code = (19 if snow3 else 17) if r3 > 0.3 else 27 if lowc[k] > 90 else 1 if s3 > 60 else 2 if s3 > 0 else 4
            sym3.append(code + (100 if not 8 <= h.hour <= 17 else 0))

        pts.append(_lf_pv({"a": ab, "t": [h.isoformat() for h in hrs], "T": [r1(v) for v in T], "T10": [r1(v - 1.28 * s) for v, s in zip(T, spread)],
                    "T90": [r1(v + 1.28 * s) for v, s in zip(T, spread)], "rr": [r1(v) for v in rr], "rr10": [r1(v * 0.2) for v in rr],
                    "rr90": [r1(v * 2.2 + (0.1 if f > 100 and f % 7 == 0 else 0)) for v, f in zip(rr, fh)], "gust": [r1(v, 0) for v in gust],
                    "gust90": [r1(v * 1.3, 0) for v in gust], "wind": [r1(v * 0.45, 0) for v in gust], "wdir": [r1(50 if f_ < front - 6 else 230 if f_ < front + 40 else 300, 0) for f_ in fh],
                    "sun": [r1(v, 0) for v in sun], "zero": [r1(v, 0) for v in zero], "low": [r1(v, 0) for v in lowc], "C": [r1(v, 0) for v in C], "sym3": sym3,
                    "pop3": [r1(min(100, v * 120), 0) for v in rr], "daily": daily}))
    return {"run": t0.isoformat(), "points": pts}


def icon(lf):
    EE, NN, glat, glon = target_grid(2000)
    ext = (WIN[0], WIN[1], WIN[2], WIN[3])
    a = alps(EE, NN)
    ejura, njura = wgs84_to_lv95(47.1, 7.0)
    days = []
    probs = [2, 5, 62, 28, 4]
    for d, pk in enumerate(probs):
        prob = np.clip(pk * (0.3 + 0.95 * a) + smooth_field(EE, NN, [(ejura, njura, pk * 0.4, 50000, 40000)]) + rng.normal(0, 2, EE.shape), 0, 100)
        med = prob / 100 * (6 + 22 * a) * (1 if d in (2, 3) else 0.3)
        days.append({"from": 24 * d, "to": 24 * d + 24, "png": draw_map(prob, ext, levels=PROB_LEVELS, colors=PROB_COLORS, label="%"),
                     "med_png": draw_map(med, ext, levels=PRECIP_LEVELS, colors=PRECIP_COLORS, label="mm"), "pmax": r1(prob.max(), 0)})
    tot = 4 + 38 * a + smooth_field(EE, NN, [(ejura, njura, 12, 50000, 40000)])
    plumes = {}
    pts = {p["a"]: p for p in lf["points"]}
    steps = list(range(0, 121, 12))
    for ab in CITIES:
        p = pts[ab]
        Tbase = np.array([p["T"][min(h, len(p["T"]) - 1)] for h in steps], float)
        Tm = np.array([Tbase + rng.normal(0, 0.3 + h / 70, len(steps)).cumsum() * 0.35 for h in [0] * 21])
        cum = np.cumsum([0] + [sum(x or 0 for x in p["rr"][a:b]) for a, b in zip(steps[:-1], steps[1:])])
        Pm = np.array([np.maximum.accumulate(cum * rng.lognormal(0, 0.45) + rng.gamma(0.4, 1.2) * (np.array(steps) > 70)) for _ in range(21)])
        mk = lambda M: {"h": steps, "m": [[r1(x) for x in row] for row in M], "q10": [r1(x) for x in np.percentile(M, 10, 0)],
                        "q50": [r1(x) for x in np.percentile(M, 50, 0)], "q90": [r1(x) for x in np.percentile(M, 90, 0)]}
        fogc = point(ab)[4] < 1000 and ab not in SOUTH
        C = [r1(95 if (h < 54 and fogc) else 20 if h < 54 else 100 if h < 84 else 45, 0) for h in steps]
        plumes[ab] = {"T": mk(Tm), "P": mk(Pm), "C": {"h": steps, "q50": C}}
    ch2 = {"ref": (NOW.replace(hour=6) - timedelta(hours=0)).isoformat()[:16] + "Z", "members": 21, "days": days,
           "total_med_png": draw_map(tot, ext, levels=PRECIP_LEVELS, colors=PRECIP_COLORS, label="mm"),
           "total_q90_png": draw_map(tot * 1.6, ext, levels=PRECIP_LEVELS, colors=PRECIP_COLORS, label="mm"), "plumes": plumes}
    EE1, NN1, *_ = target_grid(1000)
    a1 = alps(EE1, NN1)
    ch1 = {"ref": NOW.replace(hour=6).isoformat()[:16] + "Z", "members": 11,
           "p1_png": draw_map(np.clip(8 + 20 * a1 + rng.normal(0, 3, EE1.shape), 0, 100), ext, levels=PROB_LEVELS, colors=PROB_COLORS, label="%"),
           "p10_png": draw_map(np.clip(2 * a1 + rng.normal(0, 1, EE1.shape), 0, 100), ext, levels=PROB_LEVELS, colors=PROB_COLORS, label="%")}
    return {"ch2": ch2, "ch1": ch1}


def climate():
    years = list(range(1864, 2026))
    trend = np.array([-1.55 + (0.35 if y > 1940 else 0) * (min(y, 1985) - 1940) / 45 + max(0, y - 1985) * 0.058 for y in years])
    anom = trend + rng.normal(0, 0.45, len(years))
    yr = np.array(years)
    base = anom[(yr >= 1880) & (yr <= 1940)].mean()
    anom = anom - base  # against 1880-1940, as the pipeline does
    norm9120 = float(anom[(yr >= 1991) & (yr <= 2020)].mean())
    months = [round(v + norm9120, 2) for v in (1.9, 0.8, 1.6, 0.9, 0.4, 1.7, 0.6, 1.2, 1.5, 0.8, 1.1)]
    full = dict(zip(years, anom))
    ytd = float(np.mean(months))
    return {"stations": [s[0] for s in STATIONS], "years": years, "anom": [r1(v, 2) for v in anom], "year": 2026, "months": months,
            "ytd": r1(ytd, 2), "rank": 3, "nyears": 163, "nmon": 11, "base": "1880–1940", "norm9120": r1(norm9120, 2),
            "ytd_top": [[2022, r1(1.34 + norm9120, 2)], [2024, r1(1.21 + norm9120, 2)], [2026, r1(ytd, 2)], [2023, r1(1.05 + norm9120, 2)], [2018, r1(0.98 + norm9120, 2)]],
            "warmest": [[int(k), r1(v, 2)] for k, v in sorted(full.items(), key=lambda kv: -kv[1])[:5]]}


def ecmwf_demo(lf, site: Path):
    """IFS/AIFS-like series from the local forecast with model-specific offsets, plus synthetic Europe maps."""
    import ecmwf_maps as ecmwf

    pts = {p["a"]: p for p in lf["points"]}
    t0 = datetime.fromisoformat(lf["run"]).replace(hour=0)
    out = {"products": ecmwf.PRODUCTS, "models": {}, "points": {}}
    lat = np.arange(68, 32.9, -0.5)
    lon = np.arange(-20, 40.1, 0.5)
    X, Y = np.meshgrid(lon, lat)
    for key, dT, wet in (("ifs", 0.4, 1.0), ("aifs", -0.3, 0.8)):
        series = {}
        for code in CITIES:
            p = pts[code]
            hrs = list(range(0, 241, 6))
            T, P = [], []
            for h in hrs:
                k = min(h, len(p["T"]) - 1)
                T.append(r1((p["T"][k] if h < len(p["T"]) else p["T"][-1] - 0.02 * (h - len(p["T"]))) + dT + 0.6 * np.sin(h / 17)))
                P.append(r1(sum(x or 0 for x in p["rr"][max(0, h - 6):h]) * wet if h < len(p["rr"]) else (0.4 if 170 < h < 200 else 0)))
            tt = [(t0 + timedelta(hours=h)).isoformat() for h in hrs]
            _, _, plat, plon, z = point(code)
            fogc = z < 1000 and code not in SOUTH
            C = [r1(92 if (h < 54 and fogc) else 15 if h < 54 else 100 if h < 84 else 40 + 20 * np.sin(h / 11), 0) for h in hrs]
            import solar
            import pandas as pd

            R = [0.0]
            for h0, h1, c in zip(hrs[:-1], hrs[1:], C[1:]):
                th = pd.date_range(t0 + timedelta(hours=h0, minutes=30), periods=6, freq="1h")
                R.append(r1(float(solar.clear_sky(th, plat, plon).mean()) * (1 - 0.75 * (c / 100) ** 2.5), 0))
            series[code] = {"t": tt, "T": T, "P": P, "wind": [r1(15 + 5 * np.sin(h / 9), 0) for h in hrs],
                            "wdir": [r1(60 if h < 54 else 240 if h < 100 else 300, 0) for h in hrs], "C": C, "R": R,
                            "pv": ecmwf.pv_from_six_hourly(tt, R, T, plat, plon)}
        out["points"][key] = series
        frames = {pr: [] for pr in ecmwf.PRODUCTS}
        allf = {}
        for st in range(0, 145, 12):
            ph = st / 24 * 0.6
            cx = -5 + st * 0.12
            msl = 101300 - 2600 * np.exp(-(((X - cx) / 9) ** 2 + ((Y - 57) / 6) ** 2)) + 1800 * np.exp(-(((X - 15) / 12) ** 2 + ((Y - 45) / 8) ** 2))
            f = {("msl", 0, st): msl, ("2t", 0, st): 273.15 + 22 - 0.55 * (Y - 30) - 4 * np.exp(-(((X - cx) / 10) ** 2)) * (st > 40) + dT,
                 ("tp", 0, st): np.clip(0.004 * st / 24 * np.exp(-(((X - cx - 4) / 5) ** 2 + ((Y - 50 + 0.3 * (X - cx)) / 4) ** 2)) * wet, 0, None) + 0.0005 * st / 24,
                 ("tp", 0, st - 6): np.clip(0.004 * (st - 6) / 24 * np.exp(-(((X - cx - 4) / 5) ** 2 + ((Y - 50 + 0.3 * (X - cx)) / 4) ** 2)) * wet, 0, None) + 0.0005 * (st - 6) / 24,
                 ("u", 250, st): 25 + 45 * np.exp(-((Y - 48 - 4 * np.sin((X - cx) / 9 + ph)) / 4) ** 2), ("v", 250, st): 12 * np.cos((X - cx) / 9 + ph) * np.exp(-((Y - 48) / 6) ** 2),
                 ("t", 850, st): 273.15 + 14 - 0.7 * (Y - 30) + 3 * np.sin((X - cx) / 10 + ph) + dT, ("gh", 500, st): 5800 - 9 * (Y - 30) * 10 / 9 * 1.0 + 60 * np.sin((X - cx) / 10 + ph) - 90 * np.exp(-(((X - cx) / 8) ** 2 + ((Y - 58) / 6) ** 2))}
            for pr in ecmwf.PRODUCTS:
                if ecmwf.render(f, lat, lon, st, pr, site / "maps" / key / f"{pr}_{st:03d}.png"):
                    frames[pr].append(st)
            allf.update(f)
        out["models"][key] = {"name": ecmwf.MODELS[key][1], "ref": t0.isoformat(), "frames": frames, "values": f"maps/{key}/values.json"}
        import json as _json

        (site / "maps" / key / "values.json").write_text(_json.dumps(ecmwf.hover_values(allf, lat, lon, list(range(0, 145, 12))), separators=(",", ":")))
    out.update({"box": list(ecmwf.BOX), "aspect": ecmwf.ASPECT,
                "scales": {p: {"levels": ecmwf.SCALES[p]["levels"], "colors": ecmwf.scale_colors(p), "unit": ecmwf.SCALES[p]["unit"]} for p in ecmwf.SCALES}})
    out["profile"] = profile_demo(ecmwf, t0)
    out["solar"] = solar_demo(out["points"]["ifs"], t0)
    hrs = list(range(0, 73, 6))
    out["inversion"] = {"t": [(t0 + timedelta(hours=h)).isoformat() for h in hrs], "top": [r1(1100 + 60 * np.sin(h / 10), 0) if h < 54 else None for h in hrs],
                        "dT_850_925": [r1(5 - h / 15) for h in hrs]}
    # soil: a coarse 0.1-degree field per layer, through the real interpolation and drawing
    EE, NN, glat, glon = target_grid(2000)
    slat, slon = np.arange(48.9, 44.79, -0.1), np.arange(4.5, 12.01, 0.1)
    SLA, SLO = np.meshgrid(slat, slon, indexing="ij")
    E_, N_ = wgs84_to_lv95(SLA, SLO)
    a_c = alps(E_, N_)
    layers = []
    for k, depth in ecmwf.SOIL_LAYERS.items():
        now = 0.20 + 0.10 * a_c + 0.03 * np.sin(SLO * 2.1) + 0.02 * k
        later = now + (0.03 - 0.012 * k) * np.exp(-((SLO - 7.5) ** 2) / 2) - 0.01 * a_c
        gn, gl = ecmwf.smooth_to_grid(slat, slon, now, glat, glon), ecmwf.smooth_to_grid(slat, slon, later, glat, glon)
        ext = (WIN[0], WIN[1], WIN[2], WIN[3])
        layers.append({"layer": k, "depth": depth,
                       "now_png": draw_map(gn, ext, levels=[0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50], colors=["#8c510a", "#bf812d", "#dfc27d", "#f6e8c3", "#c7eae5", "#80cdc1", "#35978f", "#01665e"], label="m3/m3", mask_outside=True),
                       "d5_png": draw_map(np.clip(gl - gn, -0.0799, 0.0799), ext, levels=[-0.08, -0.04, -0.02, -0.005, 0.005, 0.02, 0.04, 0.08], colors=["#8c510a", "#bf812d", "#dfc27d", "#f5f5f5", "#c7eae5", "#5ab4ac", "#01665e"], label="d", mask_outside=True),
                       "points": {c: [r1(0.22 + 0.02 * k + 0.08 * (point(c)[4] > 1000), 3), r1(0.24 + 0.01 * k + 0.08 * (point(c)[4] > 1000), 3)] for c in CITIES}})
    out["soil"] = {"ref": t0.isoformat(), "resol": "0p1", "param": "vsw", "levels": [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50],
                   "colors": ["#8c510a", "#bf812d", "#dfc27d", "#f6e8c3", "#c7eae5", "#80cdc1", "#35978f", "#01665e"],
                   "dlevels": [-0.08, -0.04, -0.02, -0.005, 0.005, 0.02, 0.04, 0.08], "dcolors": ["#8c510a", "#bf812d", "#dfc27d", "#f5f5f5", "#c7eae5", "#5ab4ac", "#01665e"],
                   "layers": layers, "now_png": layers[0]["now_png"], "d5_png": layers[0]["d5_png"], "points": layers[0]["points"]}
    return out


def profile_demo(ecmwf, t0):
    """IFS-like pressure-level fields above Payerne at +0..+48 h, run through the real profile code."""
    lat, lon = np.array([47.0, 46.75]), np.array([6.75, 7.0])
    snd = sounding()
    z, T, Td, p = (np.array(snd[k], float) for k in ("z", "T", "Td", "p"))
    f = {}
    for s_ in ecmwf.PROFILE_STEPS:
        warm = 1.5 * s_ / 48  # mild air sinking into the Alps over two days
        for lev in sorted(set(ecmwf.MAP_LEVELS + ecmwf.PROFILE_LEVELS)):
            zz = float(np.interp(-lev, -p, z)) if lev < p[0] else 491 - (lev - p[0]) * 8.3
            tt = float(np.interp(zz, z, T)) + (warm if zz > 1150 else 0)
            dd = float(np.interp(zz, z, Td)) + (warm if zz > 1150 else 0)
            rh = 100 * np.exp(17.62 * dd / (243.12 + dd) - 17.62 * tt / (243.12 + tt))
            ws = 2 + zz / 600
            wd = np.radians((40 + zz / 120) % 360)
            f[("gh", lev, s_)] = np.full((2, 2), zz)
            f[("t", lev, s_)] = np.full((2, 2), tt + 273.15)
            f[("r", lev, s_)] = np.full((2, 2), rh)
            f[("u", lev, s_)] = np.full((2, 2), -ws * np.sin(wd))
            f[("v", lev, s_)] = np.full((2, 2), -ws * np.cos(wd))
        f[("2t", 0, s_)] = np.full((2, 2), 273.15 + T[0])
        f[("2d", 0, s_)] = np.full((2, 2), 273.15 + Td[0])
        f[("sp", 0, s_)] = np.full((2, 2), p[0] * 100)
    return ecmwf.profile_payerne(f, lat, lon, t0)


def solar_demo(points, t0):
    EE, NN, glat, glon = target_grid(2000)
    ext = (WIN[0], WIN[1], WIN[2], WIN[3])
    a = alps(EE, NN)
    levels = [0.5, 1, 1.5, 2, 3, 4, 5, 6, 7, 8]
    colors = ["#3b3f46", "#5a5e66", "#7d7f73", "#a39a6a", "#c9b45a", "#e6c840", "#f2b705", "#f29a05", "#e8762a"]
    e_lake, n_lake = wgs84_to_lv95(46.85, 7.3)
    days = []
    for d, (plain, mount) in enumerate(((0.4, 2.6), (0.5, 2.5), (0.2, 0.4))):
        y = plain + (mount - plain) * np.clip(a * 1.6, 0, 1) + 0.2 * np.sin(EE / 50000)
        days.append({"d": (t0 + timedelta(days=d)).date().isoformat(), "partial": d == 0, "png": draw_map(y, ext, levels=levels, colors=colors, label="kWh/kWc"),
                     "ch_mean": r1(float(y.mean()), 2), "ratio": 1.1})
    return {"days": days, "levels": levels, "colors": colors}


def verify_demo():
    """Errors as the verification would report them after a few months (values made up)."""
    leads = list(range(0, 8))
    base = {"local": 0.8, "icon": 1.2, "ifs": 1.4, "aifs": 1.3, "arome": 1.1, "claef": 1.25}
    months = ["2026-09", "2026-10", "2026-11", "2026-12"]
    out = {"vars": {}, "sources": {}, "days": 104, "since": "2026-09-01", "towns": 11}
    for v, scale, bias in (("tx", 1.0, -0.3), ("tn", 1.1, 0.4), ("rr", 2.4, 0.3), ("sun", 1.6, -0.4), ("ghi", 22, 6)):
        res = {"by_lead": {}, "by_month": {}}
        for src, b in base.items():
            if v == "sun" and src != "local":
                continue
            mae = [r1(scale * b * (1 + 0.16 * l) + rng.normal(0, 0.05 * scale), 2) for l in leads]
            entry = {"lead": leads, "mae": mae, "bias": [r1(bias * scale * (0.5 + 0.1 * l) * (1 if src != "aifs" else -1), 2) for l in leads], "n": [11 * 100] * len(leads)}
            if v == "rr":
                entry["hit"] = [r1(90 - 3 * l - 4 * (b - 0.8), 0) for l in leads]
            res["by_lead"][src] = entry
            res["by_month"][src] = {"month": months, "mae": [r1(scale * b * (1.1 + 0.2 * np.sin(i)), 2) for i in range(4)],
                                    "bias": [r1(bias * scale * np.cos(i), 2) for i in range(4)], "n": [300, 310, 300, 180]}
            out["sources"][src] = src
        out["vars"][v] = res
    return out


def seasonal_demo():
    import seasonal

    months = ["2027-01", "2027-02", "2027-03", "2027-04", "2027-05", "2027-06"]
    per = {}
    for k, name in enumerate(seasonal.REGIONS):
        south = name in ("Sud des Alpes", "Grisons")
        T = np.array([[0.9 + 0.3 * np.sin(m + k) + rng.normal(0, 0.8) for m in range(6)] for _ in range(51)])
        P = np.array([[(-8 if south else 6) + 10 * np.sin(m / 2 + k) + rng.normal(0, 25) for m in range(6)] for _ in range(51)])
        per[name] = {"T": T, "P": P}
    return seasonal.summarise(per, months, "ECMWF SEAS5, données ouvertes", "2026-12-01")


def regional_demo(lf):
    import regional_models

    pts = {p["a"]: p for p in lf["points"]}
    out = {}
    for key, name, dT, n in (("arome", "AROME France (Météo-France)", -0.8, 51), ("claef", "C-LAEF (GeoSphere Austria, famille ALADIN)", 0.3, 60)):
        P = {}
        for c in CITIES:
            import solar
            import pandas as pd

            _, _, plat, plon, z = point(c)
            fogc = z < 1000 and c not in SOUTH
            t = pts[c]["t"][:n]
            C = [r1(95 if (i < 54 and fogc) else 10 if i < 54 else 100, 0) for i in range(len(t))]
            cs = solar.clear_sky(pd.to_datetime(t, utc=True) - pd.Timedelta(minutes=30), plat, plon)
            q = {"t": t, "T": [r1(v + dT + 0.3 * np.sin(i / 5)) for i, v in enumerate(pts[c]["T"][:n])],
                 "P": [r1(v * (1.2 if key == "arome" else 0.9)) for v in pts[c]["rr"][:n]], "gust": pts[c]["gust"][:n],
                 "wind": pts[c]["wind"][:n], "wdir": [r1(70 if i < 54 else 230, 0) for i in range(len(t))], "C": C,
                 "R": [r1(g * (1 - 0.75 * (cc / 100) ** 2.5), 0) for g, cc in zip(cs, C)]}
            P[c] = regional_models.add_pv(q, c)
        out[key] = {"name": name, "ref": lf["run"], "points": P}
    return out


def nowcast_demo(site: Path):
    import nowcast

    EE, NN, *_ = target_grid(1000)
    ext = (WIN[0], WIN[1], WIN[2], WIN[3])
    e0, n0 = wgs84_to_lv95(46.6, 6.4)
    frames, obs = [], []
    for k in range(7):
        f = 4 * np.exp(-(((EE - e0 - 4000 * k) / 30000) ** 2 + ((NN - n0 - 1500 * k) / 18000) ** 2)) + 1.5 * np.exp(-(((EE - e0 - 4000 * k + 60000) / 15000) ** 2 + ((NN - n0 - 1500 * k + 20000) / 12000) ** 2))
        obs.append(np.where(f > 0.1, f, 0))
    R = np.stack(obs)
    Rf = nowcast.extrapolate(R, nowcast.N_STEPS)
    d = site / "nowcast"
    d.mkdir(parents=True, exist_ok=True)
    t0 = NOW.replace(minute=0)
    for k in range(4):
        idx = 3 + k
        nowcast._save(draw_map(np.where(R[idx] > 0.1, R[idx], np.nan), ext, levels=nowcast.LEVELS, colors=nowcast.COLORS, label="mm/h"), d / f"obs_{k}.png")
        frames.append({"t": (t0 - timedelta(minutes=5 * (3 - k))).isoformat(), "kind": "obs", "png": f"nowcast/obs_{k}.png"})
    for m in nowcast.FRAME_STEPS:
        name = f"fc_{(m + 1) * 5:03d}.png"
        nowcast._save(draw_map(np.where(Rf[m] > 0.1, Rf[m], np.nan), ext, levels=nowcast.LEVELS, colors=nowcast.COLORS, label="mm/h"), d / name)
        frames.append({"t": (t0 + timedelta(minutes=5 * (m + 1))).isoformat(), "kind": "fc", "png": f"nowcast/{name}"})
    pts = {}
    for c in CITIES:
        j, i = nowcast.point_index(ext, R.shape[1:], point(c)[2], point(c)[3])
        win = lambda a: float(np.nanmax(a[max(0, j - 2):j + 3, max(0, i - 2):i + 3]))
        pts[c] = {"now": r1(win(R[-1])), "fc": [r1(win(Rf[m])) for m in nowcast.POINT_STEPS]}
    return {"blend": {"model": "ICON-CH1-EPS (contrôle)", "ref": t0.isoformat(), "end_min": nowcast.BLEND_END_MIN}, "t0": t0.isoformat(), "fc_min": [5 * (m + 1) for m in nowcast.POINT_STEPS], "frames": frames, "points": pts, "levels": nowcast.LEVELS, "colors": nowcast.COLORS}


def fog_demo():
    import fog

    hs = list(range(0, 73, 3))
    base = {"Bassin lémanique": 70, "Plateau ouest": 92, "Plateau central": 88, "Plateau est": 80, "Bâle et Rhin": 55, "Valais central": 15, "Tessin, plaine de Magadino": 10}
    regions = {r: [r1(max(0, min(100, b * (1 - max(0, h - 54) / 18) + 8 * np.sin(h / 4) + rng.normal(0, 3))), 0) for h in hs] for r, b in base.items()}
    return {"ref": NOW.replace(hour=6, minute=0).isoformat(), "h": hs, "regions": regions, "members": 21, "threshold": fog.THRESH}


def solar_demo_page(brief: dict) -> dict:
    """The installation page from a synthetic installation, run through the real learning code."""
    import tempfile

    import solar_app
    import solar_demo

    w = solar_demo.weather(end=(pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=2)).strftime("%Y-%m-%d"))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "solar" / "production").mkdir(parents=True)
        (root / "solar" / "config.json").write_text(json.dumps({**solar_app.DEFAULT_CONFIG, "kwp": 9, "battery_kwh": 5}))
        solar_demo.export_csv(solar_demo.production(w), root / "solar" / "production" / "export_onduleur_2025-2026.csv")
        orig = solar_app.weather_history
        solar_app.weather_history = lambda station, a, b: w[(w.index >= a - pd.Timedelta(days=1)) & (w.index <= b + pd.Timedelta(days=1))]
        try:
            out = solar_app.run(brief, root, root / "cache")
        finally:
            solar_app.weather_history = orig
    out["demo"] = True
    # no network for the demo: made-up VARIO and market prices with the usual daily shape
    now = pd.Timestamp.now(tz="UTC").floor("h")
    hrs = pd.date_range(now - pd.Timedelta(days=7), now + pd.Timedelta(hours=36), freq="1h")
    loc = hrs.tz_convert("Europe/Zurich").hour.values
    vario = 0.27 + 0.06 * np.exp(-((loc - 8) / 2.0) ** 2) + 0.08 * np.exp(-((loc - 19) / 2.2) ** 2) - 0.07 * np.exp(-((loc - 13) / 3.0) ** 2) - 0.04 * ((loc < 6) | (loc >= 22))
    spot = 0.09 + 0.05 * np.exp(-((loc - 19) / 2.5) ** 2) - 0.05 * np.exp(-((loc - 13) / 2.5) ** 2) + rng.normal(0, 0.005, len(hrs))
    out["prices"]["vario"] = {"t": [x.isoformat() for x in hrs], "v": [round(float(v), 4) for v in vario], "published": now.isoformat()}
    out["prices"]["spot"] = {"t": [x.isoformat() for x in hrs], "v": [round(float(v), 4) for v in spot]}
    return out


def build(out: Path, site: Path | None = None):
    site = site or out.parent.parent / "_site"
    key = key_stations()
    lf = local_forecast()
    brief = {"meta": {"built": NOW.isoformat(), "demo": True, "status": {k: "exemple" for k in ("now", "key", "radar", "sounding", "local", "icon", "climate", "ecmwf", "arome", "claef", "nowcast", "fog")}},
             "now": now_points(key), "key": key, "radar": radar(), "sounding": {"error": "no sounding csv among 1 items (assets: {'pay': []}); MeteoSwiss lists radio soundings as arriving by the end of January 2027"}, "local": lf, "icon": icon(lf), "climate": climate(),
             "ecmwf": ecmwf_demo(lf, site), "regional": regional_demo(lf), "nowcast": nowcast_demo(site), "fog": fog_demo(), "seasonal": seasonal_demo(), "verify": verify_demo()}
    save_json(brief, out)
    save_json(solar_demo_page(brief), out.parent / "solar.json")


if __name__ == "__main__":
    build(Path(sys.argv[1] if len(sys.argv) > 1 else "dashboard_data/brief.json"), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
