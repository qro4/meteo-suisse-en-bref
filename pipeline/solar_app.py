"""
Solar installation at Domdidier: learn how the installation really produces, then forecast its production.

Inputs, in the repository:
  solar/config.json          installation and household settings (defaults written on first run)
  solar/production/*.csv|xlsx  exports of the inverter or the utility: any time step (15 min, hour, day, month),
                             power or energy, Wh or kWh, totals or interval values; a consumption column is used too
  solar/consumption/*.csv|xlsx  optional, the household consumption

Learning, every run:
  1. the measured weather: hourly global radiation, temperature and sunshine at Payerne (MeteoSwiss SwissMetNet,
     7 km from Domdidier) over the period of the production data
  2. a physical model: sun position, split into direct and diffuse light, plane of the panels, cell temperature;
     the tilt, orientation and effective peak power that best explain the production are fitted
  3. machine learning on top (gradient boosting): it learns what the physics misses, such as the shade of a
     neighbouring roof at low sun, inverter clipping, snow or a dirty panel season, from the sun position,
     the clearness of the sky, the temperature and the season
  4. a check on the last months left out of the training (MAE and R2, against the physics alone)

Forecast: the trained model is applied to each forecast source at Domdidier (MeteoSwiss local forecast through
its sunshine duration, IFS, AIFS, AROME, C-LAEF). Losses: each day's production is compared with what the model
expects from the radiation measured at Payerne; days well below are flagged.
"""
from __future__ import annotations

import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import solar
from ogd import r1

TZ = "Europe/Zurich"
SMN = "ch.meteoschweiz.ogd-smn"
DEFAULT_CONFIG = {
    "name": "Mon installation",
    "place": "Domdidier", "code": "DOM", "lat": 46.866, "lon": 7.006, "alt": 442,
    "kwp": 10.0, "tilt": 30, "azimuth": 0,
    "inverter_kw": None,
    "weather_station": "PAY",
    "consumption_kwh_year": 4500, "profile": "menage",
    "battery_kwh": 0, "battery_kw": 3, "battery_eff": 0.92,
    "price_buy": 0.30, "price_sell": 0.10266, "currency": "CHF",
    # Groupe E: "vario" uses the dynamic VARIO price when it is published (else price_buy); "fixe" always price_buy.
    # Sale: until the end of 2026 the quarterly OFEN price (price_sell) plus the guarantee of origin if sold to
    # Groupe E (go_bonus, winter/summer); from 2027 the 15-minute market price, at least sell_min.
    "tariff": "vario", "sell_mode": "auto", "go_bonus": [0.02, 0.005], "sell_min": 0.0, "eur_chf": 0.94,
    "loss_threshold": 0.7,
}
PROD_WORDS = ("prod", "energ", "yield", "ertrag", "erzeug", "solar", "pv", "kwh", "wh", "power", "puissance", "leistung", "gener")
CONS_WORDS = ("consum", "conso", "verbrauch", "bezug", "achat", "import", "load", "charge")
SKIP_WORDS = ("export", "injection", "einspeis", "feed", "grid", "netz", "batter", "soc", "temp", "volt", "current", "courant", "status", "fréquence", "freq")


# ---------------------------------------------------------------- reading production files
def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path)
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            txt = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    lines = txt.splitlines()
    # skip title lines some portals put above the header: start at the first line with the most separators
    counts = [max(l.count(";"), l.count(","), l.count("\t")) for l in lines[:30]]
    start = int(np.argmax([c >= max(counts) * 0.8 and c > 0 for c in counts])) if counts else 0
    body = "\n".join(lines[start:])
    sep = max((";", ",", "\t"), key=lambda c: lines[start].count(c) if start < len(lines) else 0)
    df = pd.read_csv(io.StringIO(body), sep=sep, engine="python")
    # decimal comma: numbers like "1,25" in a ;-separated file
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            v = df[c].astype(str).str.strip().str.replace("\u00a0", "").str.replace("'", "")
            if v.str.fullmatch(r"-?\d+(,\d+)?").mean() > 0.8:
                df[c] = pd.to_numeric(v.str.replace(",", "."), errors="coerce")
            elif v.str.fullmatch(r"-?\d+(\.\d+)?").mean() > 0.8:
                df[c] = pd.to_numeric(v, errors="coerce")
    return df


def _time_column(df: pd.DataFrame) -> tuple[pd.Series, str]:
    best, name = None, None
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]) and not re.search(r"date|time|zeit|heure|jour|tag|day", str(c), re.I):
            continue
        s = df[c].astype(str)
        for dayfirst in (True, False):
            t = pd.to_datetime(s, errors="coerce", dayfirst=dayfirst, format="mixed")
            ok = t.notna().mean()
            if ok > 0.8 and (best is None or ok > best.notna().mean()):
                best, name = t, c
    if best is None:
        raise ValueError("no date column found")
    # a separate time-of-day column next to a date-only column
    if (best.dt.hour == 0).all() and (best.dt.minute == 0).all():
        for c in df.columns:
            if c == name:
                continue
            s = df[c].astype(str)
            if s.str.fullmatch(r"\d{1,2}:\d{2}(:\d{2})?").mean() > 0.8:
                best = pd.to_datetime(df[name].astype(str) + " " + s, errors="coerce", dayfirst=True, format="mixed")
                break
    return best, name


def _score(col: str, words) -> int:
    c = col.lower()
    return sum(w in c for w in words)


def _to_energy(t: pd.Series, v: pd.Series, col: str) -> tuple[pd.Series, str]:
    """kWh per interval from a column that may hold energy (Wh/kWh), power (W/kW) or a meter total."""
    c = col.lower()
    dt_h = t.diff().dt.total_seconds().median() / 3600
    v = pd.to_numeric(v, errors="coerce")
    note = []
    f = v.dropna()
    if len(f) > 10 and (f.diff().dropna() >= -1e-9).mean() > 0.98 and f.iloc[-1] > 20 * f.diff().dropna().median() + f.iloc[0]:
        v = v.diff().clip(lower=0)  # meter total
        note.append("compteur cumulé")
    is_power = ("kw" in c and "kwh" not in c) or (re.search(r"\(w\)|\bw\b|watt", c) and "wh" not in c) or any(w in c for w in ("power", "puissance", "leistung"))
    if is_power and "wh" not in c:
        unit_kw = "kw" in c
        x = v if unit_kw else v / 1000
        if not unit_kw and np.nanmedian(np.abs(f)) < 50 and np.nanmax(f) < 100:  # kW written as W
            x = v
        note.append("puissance")
        return x * dt_h, ", ".join(note + ["kW" if unit_kw else "W"])
    if "kwh" in c or "mwh" in c:
        return v * (1000 if "mwh" in c else 1), ", ".join(note + ["kWh"])
    if "wh" in c:
        return v / 1000, ", ".join(note + ["Wh"])
    # no unit in the name: a residential system makes at most ~1 kWh per kWp and hour
    per_hour = np.nanpercentile(f, 99) / max(dt_h, 1e-6) if len(f) else 0
    if per_hour > 200:
        return v / 1000, ", ".join(note + ["Wh supposés"])
    return v, ", ".join(note + ["kWh supposés"])


def read_energy_file(path: Path, kind: str = "production") -> dict:
    """{"data": DataFrame(index=interval start UTC, kwh, [cons_kwh]), "step_h": float, "info": str}"""
    df = _read_table(path)
    t, tcol = _time_column(df)
    keep = t.notna()
    df, t = df[keep].reset_index(drop=True), t[keep].reset_index(drop=True)
    # the hour that repeats when clocks go back appears twice in local time: in file order, the first one is
    # summer time. Localise before sorting.
    rank = t.groupby(t).cumcount().values
    num = [c for c in df.columns if c != tcol and pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().mean() > 0.5]
    if not num:
        raise ValueError("no numeric column")
    want, other = (PROD_WORDS, CONS_WORDS) if kind == "production" else (CONS_WORDS, PROD_WORDS)
    cand = [c for c in num if not any(w in str(c).lower() for w in SKIP_WORDS)] or num
    main = max(cand, key=lambda c: (_score(str(c), want) - 2 * _score(str(c), other), df[c].abs().sum()))
    step_h = float(t.diff().dt.total_seconds().abs().median() / 3600)
    tl = pd.DatetimeIndex(t)
    if tl.tz is None:
        tl = tl.tz_localize(TZ, ambiguous=rank == 0, nonexistent="shift_forward")
    order = np.argsort(tl.asi8, kind="stable")
    df, t, tl = df.iloc[order].reset_index(drop=True), t.iloc[order].reset_index(drop=True), tl[order]
    step_h = float(pd.Series(tl).diff().dt.total_seconds().median() / 3600)
    # a time stamp at the end of the interval ("00:15" for 00:00-00:15) is moved to its start when the first
    # stamp of each day is not midnight
    if step_h < 24 and (pd.Series(tl.hour * 60 + tl.minute).groupby(tl.date).min() == int(round(step_h * 60))).mean() > 0.7:
        tl = tl - pd.Timedelta(hours=step_h)
    energy, unit = _to_energy(pd.Series(tl), df[main], str(main))
    out = pd.DataFrame({"kwh": energy.values}, index=tl.tz_convert("UTC"))
    info = f"{path.name} : colonne « {main} » ({unit}), pas de {step_label(step_h)}"
    if kind == "production":
        cons = [c for c in cand if c != main and _score(str(c), CONS_WORDS) > 0 and _score(str(c), PROD_WORDS) <= _score(str(c), CONS_WORDS)]
        if cons:
            ce, cu = _to_energy(pd.Series(tl), df[cons[0]], str(cons[0]))
            out["cons_kwh"] = ce.values
            info += f" ; consommation : « {cons[0]} » ({cu})"
    return {"data": out[~out.index.duplicated()].sort_index(), "step_h": step_h, "info": info}


def step_label(h: float) -> str:
    if h < 0.9:
        return f"{round(h * 60)} min"
    if h < 1.5:
        return "1 heure"
    if h < 30:
        return "1 jour"
    return "1 mois"


def load_folder(folder: Path, kind: str) -> dict | None:
    files = sorted([p for p in folder.glob("*") if p.suffix.lower() in (".csv", ".txt", ".xlsx", ".xls")]) if folder.exists() else []
    parts, infos, steps, errors = [], [], [], []
    for p in files:
        try:
            r = read_energy_file(p, kind)
            parts.append(r["data"])
            infos.append(r["info"])
            steps.append(r["step_h"])
        except Exception as e:
            errors.append(f"{p.name} : {e}")
    if not parts:
        return {"files": [p.name for p in files], "errors": errors} if files else None
    d = pd.concat(parts).sort_index()
    d = d[~d.index.duplicated(keep="last")]
    return {"data": d, "step_h": float(np.median(steps)), "infos": infos, "errors": errors, "files": [p.name for p in files]}


def to_hourly(d: pd.DataFrame, step_h: float) -> pd.DataFrame:
    """Hourly energy (kWh) from sub-hourly data; hourly data unchanged."""
    if step_h >= 0.99:
        return d
    g = d.resample("1h")
    n = g["kwh"].count()
    out = g.sum(min_count=1)
    return out[n >= max(1, round(0.75 / step_h))]


# ---------------------------------------------------------------- measured weather at Payerne
def weather_history(station: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Hourly global radiation (W/m2), temperature and sunshine (min) at the station, index = hour start (UTC).
    MeteoSwiss stamps hourly values at the end of the hour."""
    from ogd import station_file

    df = station_file(SMN, station.lower(), "h", None)
    cols = {"gre000h0": "ghi", "tre200h0": "temp", "sre000h0": "sun"}
    df = df[[c for c in cols if c in df.columns]].rename(columns=cols)
    idx = pd.DatetimeIndex(df.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    df.index = idx - pd.Timedelta(hours=1)
    return df[(df.index >= start - pd.Timedelta(days=1)) & (df.index <= end + pd.Timedelta(days=1))]


# ---------------------------------------------------------------- the model
FEATURES = ["phys", "elev", "saz", "kt", "ghi", "temp", "doy_s", "doy_c", "hour_s", "hour_c"]


def features(index_start: pd.DatetimeIndex, ghi, temp, lat, lon, tilt, az_from_south) -> pd.DataFrame:
    """Hourly features at mid-hour. az_from_south: 0 = south, -90 = east, +90 = west."""
    tm = index_start + pd.Timedelta(minutes=30)
    ghi = np.clip(np.asarray(ghi, float), 0, None)
    temp = np.asarray(temp, float)
    cosz, saz, doy = solar.sun(tm, lat, lon)
    cs = solar.clear_sky(tm, lat, lon)
    p = np.zeros(len(tm))
    ok = np.isfinite(ghi)
    poa = np.full(len(tm), np.nan)
    poa[ok] = solar.plane_of_array(tm[ok], ghi[ok], lat, lon, tilt=tilt, azimuth=180 + az_from_south)
    t = np.where(np.isfinite(temp), temp, 10.0)
    tc = t + poa * (solar.NOCT - 20) / 800
    p = np.clip(poa / 1000 * (1 + solar.GAMMA * (tc - 25)) * solar.LOSSES, 0, None)
    hl = tm.tz_convert(TZ)
    hour = hl.hour + hl.minute / 60
    return pd.DataFrame({
        "phys": p, "elev": np.degrees(np.arcsin(np.clip(cosz, -1, 1))), "saz": saz,
        "kt": np.where(cs > 20, np.clip(ghi / np.maximum(cs, 1), 0, 1.5), 0.0), "ghi": ghi, "temp": t,
        "doy_s": np.sin(2 * np.pi * doy / 365.25), "doy_c": np.cos(2 * np.pi * doy / 365.25),
        "hour_s": np.sin(2 * np.pi * hour / 24), "hour_c": np.cos(2 * np.pi * hour / 24),
    }, index=index_start)


def fit_physics(y: pd.Series, w: pd.DataFrame, cfg: dict) -> dict:
    """Tilt, orientation and effective peak power that best explain hourly production (grid search, least squares)."""
    lat, lon = cfg["lat"], cfg["lon"]
    d = pd.concat([y.rename("y"), w], axis=1).dropna(subset=["y", "ghi"])
    d = d[d["ghi"] > 30]
    if len(d) < 200:
        raise ValueError("too few daytime hours with both production and radiation")
    best = None
    for tilt in range(0, 65, 5):
        for az in range(-90, 91, 15):
            f = features(d.index, d["ghi"], d["temp"], lat, lon, tilt, az)["phys"].values
            # robust slope: ignore the worst 10 % (snow, outages) after a first fit
            k = (f * d["y"]).sum() / max((f * f).sum(), 1e-9)
            r = d["y"].values - k * f
            keep = np.abs(r) <= np.nanpercentile(np.abs(r), 90)
            k = (f[keep] * d["y"].values[keep]).sum() / max((f[keep] ** 2).sum(), 1e-9)
            sse = float(((d["y"].values[keep] - k * f[keep]) ** 2).sum())
            if best is None or sse < best[0]:
                best = (sse, tilt, az, k)
    _, tilt, az, k = best
    f = features(d.index, d["ghi"], d["temp"], lat, lon, tilt, az)["phys"].values * k
    ss = float(((d["y"] - d["y"].mean()) ** 2).sum())
    return {"tilt": tilt, "azimuth": az, "kwp_eff": round(float(k), 2), "r2": round(1 - float(((d["y"] - f) ** 2).sum()) / max(ss, 1e-9), 3)}


def _gbm():
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=24, min_samples_leaf=30, l2_regularization=1.0, random_state=0)


def train_hourly(y: pd.Series, w: pd.DataFrame, cfg: dict) -> dict:
    phys = fit_physics(y, w, cfg)
    X = features(w.index, w["ghi"], w["temp"], cfg["lat"], cfg["lon"], phys["tilt"], phys["azimuth"])
    X["phys"] *= phys["kwp_eff"]
    d = pd.concat([X, y.rename("y")], axis=1).dropna(subset=["y", "ghi"])
    day = d[d["elev"] > -2]
    # hold out the last 20 % of the period (at least 30 days) to check the model on data it has not seen
    cut = day.index[int(len(day) * 0.8)] if len(day) > 500 else day.index[-1]
    tr, te = day[day.index < cut], day[day.index >= cut]
    m = _gbm().fit(tr[FEATURES], tr["y"])
    score = {}
    if len(te) > 50:
        pm = np.clip(m.predict(te[FEATURES]), 0, None)
        pp = te["phys"].values
        dd = pd.DataFrame({"y": te["y"], "ml": pm, "ph": pp}).groupby(te.index.tz_convert(TZ).date).sum()
        sst = float(((dd["y"] - dd["y"].mean()) ** 2).sum())
        score = {"test_from": cut.isoformat(), "test_days": int(len(dd)),
                 "mae_day_ml": r1(float((dd["ml"] - dd["y"]).abs().mean()), 2), "mae_day_phys": r1(float((dd["ph"] - dd["y"]).abs().mean()), 2),
                 "r2_day_ml": r1(1 - float(((dd["ml"] - dd["y"]) ** 2).sum()) / max(sst, 1e-9), 3), "r2_day_phys": r1(1 - float(((dd["ph"] - dd["y"]) ** 2).sum()) / max(sst, 1e-9), 3),
                 "mae_hour_ml": r1(float(np.abs(pm - te["y"]).mean()), 3), "mae_hour_phys": r1(float(np.abs(pp - te["y"]).mean()), 3),
                 "bias_ml": r1(float(dd["ml"].sum() / max(dd["y"].sum(), 1e-9) - 1) * 100, 1)}
    m = _gbm().fit(day[FEATURES], day["y"])  # final model on everything
    # what the model learned beyond the physics: ratio by sun position on clear hours (shade, reflections)
    clear = day[(day["kt"] > 0.65) & (day["phys"] > 0.05 * phys["kwp_eff"])]
    shade = None
    if len(clear) > 100:
        az_b = np.arange(45, 316, 15)
        el_b = np.arange(0, 71, 5)
        r = (clear["y"] / clear["phys"]).clip(0, 2)
        H = np.full((len(el_b), len(az_b)), np.nan)
        N = np.zeros_like(H)
        ia = np.clip(np.digitize(clear["saz"], az_b) - 1, 0, len(az_b) - 1)
        ie = np.clip(np.digitize(clear["elev"], el_b) - 1, 0, len(el_b) - 1)
        for a_, e_, v in zip(ia, ie, r):
            H[e_, a_] = v if np.isnan(H[e_, a_]) else H[e_, a_] + v
            N[e_, a_] += 1
        H = np.where(N >= 3, H / np.maximum(N, 1), np.nan)
        shade = {"az": az_b.tolist(), "el": el_b.tolist(), "ratio": [[None if not np.isfinite(v) else round(float(v), 2) for v in row] for row in H], "n": int(len(clear))}
    return {"kind": "hourly", "model": m, "physics": phys, "score": score, "shade": shade}


def train_daily(y_day: pd.Series, w: pd.DataFrame, cfg: dict) -> dict:
    """Daily (or monthly) production: physics with the configured orientation, scaled; a model of the daily ratio."""
    tilt, az = cfg["tilt"], cfg["azimuth"]
    X = features(w.index, w["ghi"], w["temp"], cfg["lat"], cfg["lon"], tilt, az)
    loc = X.index.tz_convert(TZ).date
    D = pd.DataFrame({"phys": X["phys"].groupby(loc).sum(), "kt": X["kt"].where(X["elev"] > 5).groupby(loc).mean(),
                      "temp": X["temp"].groupby(loc).mean(), "ghi": X["ghi"].groupby(loc).mean()})
    D.index = pd.to_datetime(D.index)
    d = D.join(y_day.rename("y"), how="inner").dropna()
    if len(d) < 20:
        raise ValueError("too few days with both production and radiation")
    k = float((d["phys"] * d["y"]).sum() / max((d["phys"] ** 2).sum(), 1e-9))
    d["doy_s"], d["doy_c"] = np.sin(2 * np.pi * d.index.dayofyear / 365.25), np.cos(2 * np.pi * d.index.dayofyear / 365.25)
    d["ratio"] = (d["y"] / (d["phys"] * k).clip(lower=0.05)).clip(0, 2)
    from sklearn.ensemble import HistGradientBoostingRegressor

    cols = ["kt", "temp", "doy_s", "doy_c"]
    m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=10, random_state=0).fit(d[cols], d["ratio"])
    pred = d["phys"] * k * np.clip(m.predict(d[cols]), 0, 2)
    sst = float(((d["y"] - d["y"].mean()) ** 2).sum())
    return {"kind": "daily", "model": m, "cols": cols, "physics": {"tilt": tilt, "azimuth": az, "kwp_eff": round(k, 2), "r2": None},
            "score": {"mae_day_ml": r1(float((pred - d["y"]).abs().mean()), 2), "r2_day_ml": r1(1 - float(((pred - d["y"]) ** 2).sum()) / max(sst, 1e-9), 3),
                      "mae_day_phys": r1(float((d["phys"] * k - d["y"]).abs().mean()), 2), "test_days": int(len(d)), "in_sample": True}, "shade": None}


def train_monthly(y_mon: pd.Series, w: pd.DataFrame, cfg: dict) -> dict:
    X = features(w.index, w["ghi"], w["temp"], cfg["lat"], cfg["lon"], cfg["tilt"], cfg["azimuth"])
    ph = X["phys"].groupby(X.index.tz_convert(TZ).tz_localize(None).to_period("M")).sum()
    ym = y_mon.groupby(y_mon.index.tz_convert(TZ).tz_localize(None).to_period("M")).sum()
    d = pd.DataFrame({"ph": ph, "y": ym}).dropna()
    d = d[d["ph"] > 1]
    if len(d) < 2:
        raise ValueError("too few months with radiation")
    k = float(np.median(d["y"] / d["ph"]))
    return {"kind": "physics", "model": None, "physics": {"tilt": cfg["tilt"], "azimuth": cfg["azimuth"], "kwp_eff": round(k, 2), "r2": None},
            "score": {"mae_month": r1(float((d["ph"] * k - d["y"]).abs().mean()), 0), "months": int(len(d)), "in_sample": True}, "shade": None}


def predict_hourly(M: dict, index_start, ghi, temp, cfg) -> np.ndarray:
    ph = M["physics"]
    X = features(pd.DatetimeIndex(index_start), ghi, temp, cfg["lat"], cfg["lon"], ph["tilt"], ph["azimuth"])
    X["phys"] *= ph["kwp_eff"]
    if M["kind"] == "hourly":
        p = np.clip(M["model"].predict(X[FEATURES].fillna(0)), 0, None)
        p = np.where(X["elev"] > -2, p, 0.0)
    elif M["kind"] == "daily":
        loc = X.index.tz_convert(TZ).date
        kt = X["kt"].where(X["elev"] > 5).groupby(loc).transform("mean").fillna(0.3)
        tmp = X["temp"].groupby(loc).transform("mean")
        doy = X.index.dayofyear
        Z = pd.DataFrame({"kt": kt, "temp": tmp, "doy_s": np.sin(2 * np.pi * doy / 365.25), "doy_c": np.cos(2 * np.pi * doy / 365.25)}, index=X.index)
        p = X["phys"].values * np.clip(M["model"].predict(Z[M["cols"]]), 0, 2)
    else:
        p = X["phys"].values
    if cfg.get("inverter_kw"):
        p = np.minimum(p, float(cfg["inverter_kw"]))
    return np.where(np.isfinite(np.asarray(ghi, float)), p, np.nan)


def physics_only(cfg: dict) -> dict:
    return {"kind": "physics", "model": None, "physics": {"tilt": cfg["tilt"], "azimuth": cfg["azimuth"], "kwp_eff": float(cfg["kwp"]) * 0.97, "r2": None}, "score": {}, "shade": None}


# ---------------------------------------------------------------- forecast sources at Domdidier
def forecast_inputs(brief: dict, code: str) -> dict:
    """{source: (index_start UTC, ghi W/m2, temp degC)} hourly, from the meteo brief."""
    out = {}
    lf = {p["a"]: p for p in (brief.get("local") or {}).get("points", [])}
    if code in lf and (lf[code].get("pv") or {}).get("ghi"):
        pv = lf[code]["pv"]
        out["local"] = (pd.to_datetime(pv["t"], utc=True) - pd.Timedelta(minutes=30), pv["ghi"], pv["temp"])
    for src in ("ifs", "aifs"):
        q = ((brief.get("ecmwf") or {}).get("points") or {}).get(src, {}).get(code) or {}
        pv = q.get("pv") or {}
        if pv.get("ghi"):
            out[src] = (pd.to_datetime(pv["t"], utc=True) - pd.Timedelta(minutes=30), pv["ghi"], pv["temp"])
    for src in ("arome", "claef"):
        q = (((brief.get("regional") or {}).get(src) or {}).get("points") or {}).get(code) or {}
        pv = q.get("pv") or {}
        if pv.get("ghi"):
            out[src] = (pd.to_datetime(pv["t"], utc=True) - pd.Timedelta(minutes=30), pv["ghi"], pv["temp"])
    return out


def weather_series(brief: dict, code: str) -> dict:
    """The models' weather at the point, for the page: temperature, rain, wind, gusts, clouds, radiation."""
    out = {}
    lf = {p["a"]: p for p in (brief.get("local") or {}).get("points", [])}
    if code in lf:
        p = lf[code]
        out["local"] = {k: p.get(k) for k in ("t", "T", "T10", "T90", "rr", "rr90", "wind", "wdir", "gust", "sun", "low", "C", "zero", "sym3")}
        out["local"]["daily"] = p.get("daily")
    ch2 = (brief.get("icon") or {}).get("ch2") or {}
    if code in (ch2.get("plumes") or {}):
        pl, ref = ch2["plumes"][code], pd.Timestamp(ch2["ref"].replace("Z", "")).tz_localize("UTC")
        acc = pl["P"]["q50"]
        out["icon"] = {"t": [(ref + pd.Timedelta(hours=h)).isoformat() for h in pl["T"]["h"]], "T": pl["T"]["q50"], "T10": pl["T"].get("q10"), "T90": pl["T"].get("q90"),
                       "rr": [None] + [r1(max(0.0, b - a), 1) for a, b in zip(acc[:-1], acc[1:])], "C": (pl.get("C") or {}).get("q50"), "step_h": 6}
    for src in ("ifs", "aifs"):
        q = ((brief.get("ecmwf") or {}).get("points") or {}).get(src, {}).get(code)
        if q:
            out[src] = {k: q.get(k) for k in ("t", "T", "P", "wind", "wdir", "C", "R")}
            out[src]["step_h"] = 6
    for src in ("arome", "claef"):
        q = (((brief.get("regional") or {}).get(src) or {}).get("points") or {}).get(code)
        if q:
            out[src] = {k: q.get(k) for k in ("t", "T", "P", "wind", "wdir", "gust", "C", "R")}
            out[src]["step_h"] = 1
    return out


# ---------------------------------------------------------------- the whole step
def load_config(root: Path) -> dict:
    p = root / "solar" / "config.json"
    cfg = dict(DEFAULT_CONFIG)
    if p.exists():
        try:
            cfg.update(json.loads(p.read_text()))
        except Exception as e:
            print(f"solar config unreadable ({e}), defaults used")
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(DEFAULT_CONFIG, ensure_ascii=False, indent=2))
        (root / "solar" / "production").mkdir(exist_ok=True)
        (root / "solar" / "production" / "LISEZ-MOI.txt").write_text(
            "Déposez ici les exports de production de l'installation (CSV ou Excel, par 15 min, heure, jour ou mois).\n")
    return cfg


def household_profile(cfg: dict, cons: pd.DataFrame | None) -> dict:
    """Mean consumption by month, weekday/weekend and hour (kWh), from measured consumption or a standard shape."""
    if cons is not None and "kwh" in cons and cons["kwh"].notna().sum() > 24 * 30:
        c = cons["kwh"]
        if c.index.to_series().diff().median() > pd.Timedelta(hours=1.5):
            cons = None
        else:
            c = c.resample("1h").sum(min_count=1)  # 15-minute values add up to the hour
            loc = c.index.tz_convert(TZ)
            g = c.groupby([loc.month, loc.dayofweek >= 5, loc.hour]).mean()
            prof = [[[r1(float(g.get((m, we, h), np.nan)), 3) for h in range(24)] for we in (False, True)] for m in range(1, 13)]
            return {"source": "mesurée", "kwh": prof, "year_kwh": r1(float(c.resample("1D").sum().mean() * 365), 0)}
    # standard household shape (morning and evening peaks, more in winter)
    base = np.array([.30, .26, .24, .23, .23, .26, .38, .55, .55, .45, .42, .44, .50, .46, .40, .40, .46, .62, .80, .85, .75, .62, .50, .38])
    season = 1 + 0.25 * np.cos(2 * np.pi * (np.arange(12)) / 12)
    tot = base.sum() * 365 * season.mean()
    k = float(cfg.get("consumption_kwh_year") or 4500) / tot
    prof = [[[r1(float(base[h] * season[m] * k * (1.08 if we else 1.0)), 3) for h in range(24)] for we in (False, True)] for m in range(12)]
    return {"source": "profil type", "kwh": prof, "year_kwh": cfg.get("consumption_kwh_year")}


def run(brief: dict, root: Path, cache: Path) -> dict:
    cfg = load_config(root)
    code = cfg.get("code", "DOM")
    out = {"config": {k: v for k, v in cfg.items()}, "point": code}
    prod = load_folder(root / "solar" / "production", "production")
    consf = load_folder(root / "solar" / "consumption", "consumption")
    M = physics_only(cfg)
    hist = None
    if prod and "data" in prod:
        d = prod["data"]
        out["data"] = {"files": prod["files"], "infos": prod["infos"], "errors": prod["errors"], "step": step_label(prod["step_h"]),
                       "from": d.index.min().isoformat(), "to": d.index.max().isoformat(), "total_kwh": r1(float(d["kwh"].sum()), 0)}
        try:
            w = weather_history(cfg.get("weather_station", "PAY"), d.index.min(), d.index.max())
            hist = w
            if prod["step_h"] < 23:
                h = to_hourly(d, prod["step_h"])
                w2 = w.reindex(h.index)
                M = train_hourly(h["kwh"], w2, cfg)
            elif prod["step_h"] < 300:
                day = d["kwh"].copy()
                day.index = pd.to_datetime(day.index.tz_convert(TZ).date)
                M = train_daily(day, w, cfg)
            else:  # monthly totals: only the overall yield can be calibrated
                M = train_monthly(d["kwh"], w, cfg)
        except Exception as e:
            out["train_error"] = f"{type(e).__name__}: {e}"
            print(f"solar: training failed, physics only ({e})")
    elif prod:
        out["data"] = {"files": prod.get("files", []), "errors": prod.get("errors", []), "infos": []}
    out["model"] = {"kind": M["kind"], "physics": M["physics"], "score": M["score"], "shade": M["shade"]}

    # history: measured vs modelled, daily and monthly, and the loss check
    if hist is not None and prod and "data" in prod:
        mod = pd.Series(predict_hourly(M, hist.index, hist["ghi"], hist["temp"], cfg), index=hist.index)
        loc = lambda s: s.groupby(s.index.tz_convert(TZ).date).sum(min_count=1)
        md, yd = loc(mod), loc(prod["data"]["kwh"])
        both = pd.DataFrame({"model": md, "real": yd}).dropna()
        both = both[both["model"] > 0.2]
        tmin = hist["temp"].groupby(hist.index.tz_convert(TZ).date).min()
        both["ratio"] = (both["real"] / both["model"]).round(3)
        thr = float(cfg.get("loss_threshold", 0.7))
        flags = []
        for day, r in both[both["ratio"] < thr].tail(40).iterrows():
            why = "neige probable" if tmin.get(day, 5) <= 1 else "panne, ombre ou saleté ?"
            flags.append({"d": day.isoformat(), "real": r1(r["real"], 1), "model": r1(r["model"], 1), "ratio": r1(r["ratio"], 2), "why": why})
        mon = both.groupby(pd.to_datetime(both.index).to_period("M")).sum()
        out["history"] = {"days": [d_.isoformat() for d_ in both.index[-400:]], "real": [r1(v, 2) for v in both["real"].values[-400:]],
                          "model": [r1(v, 2) for v in both["model"].values[-400:]], "ratio": [r1(v, 3) for v in both["ratio"].values[-400:]],
                          "months": [str(p) for p in mon.index], "m_real": [r1(v, 0) for v in mon["real"]], "m_model": [r1(v, 0) for v in mon["model"]],
                          "flags": flags, "threshold": thr}
        if "cons_kwh" in prod["data"]:
            cm = prod["data"]["cons_kwh"].groupby(prod["data"].index.tz_convert(TZ).tz_localize(None).to_period("M")).sum(min_count=1)
            out["history"]["m_cons"] = {str(k): r1(v, 0) for k, v in cm.items()}

    # now: production expected from the radiation measured at Payerne in the last hours
    try:
        now = brief.get("now") or {}
        st = next((p for p in now.get("points", []) if p.get("a") == cfg.get("weather_station", "PAY")), None)
        if st and st.get("gr") is not None:
            t0 = pd.Timestamp(now["time"]).tz_convert("UTC") - pd.Timedelta(minutes=30)
            kw = predict_hourly(M, [t0], [st["gr"]], [st.get("T")], cfg)[0]
            out["now"] = {"time": now["time"], "ghi": st["gr"], "kw": r1(float(kw), 2)}
    except Exception as e:
        print(f"solar now: {e}")

    # forecast per source
    fc = {}
    for src, (idx, ghi, temp) in forecast_inputs(brief, code).items():
        try:
            p = predict_hourly(M, idx, ghi, temp, cfg)
            cs = predict_hourly(physics_only(cfg) if M["kind"] == "physics" else M, idx, solar.clear_sky(idx + pd.Timedelta(minutes=30), cfg["lat"], cfg["lon"]), temp, cfg)
            s = pd.Series(p, index=idx)
            day = s.groupby(idx.tz_convert(TZ).date).sum(min_count=1)
            fc[src] = {"t": [x.isoformat() for x in idx], "kwh": [None if not np.isfinite(v) else round(float(v), 3) for v in p],
                       "ghi": [None if v is None or not np.isfinite(v) else round(float(v)) for v in pd.to_numeric(pd.Series(ghi), errors="coerce")],
                       "temp": [None if v is None or not np.isfinite(v) else round(float(v), 1) for v in pd.to_numeric(pd.Series(temp), errors="coerce")],
                       "clear": [None if not np.isfinite(v) else round(float(v), 3) for v in cs],
                       "day": {k.isoformat(): r1(float(v), 1) for k, v in day.items() if np.isfinite(v)}}
        except Exception as e:
            print(f"solar forecast {src}: {e}")
    out["forecast"] = fc
    out["weather"] = weather_series(brief, code)
    cons = consf["data"] if consf and "data" in consf else (prod["data"][["cons_kwh"]].rename(columns={"cons_kwh": "kwh"}) if prod and "data" in prod and "cons_kwh" in prod["data"] else None)
    out["household"] = household_profile(cfg, cons)
    if consf and consf.get("infos"):
        out["household"]["files"] = consf["infos"]
    out["measured"] = measured_weather(cfg, hist)
    out["prices"] = prices(cfg)
    archive_forecast(cache, fc)
    out["fc_check"] = check_forecasts(cache, prod["data"]["kwh"] if prod and "data" in prod else None)
    return out


# ---------------------------------------------------------------- measured radiation for the page's own estimates
def measured_weather(cfg: dict, hist: pd.DataFrame | None = None) -> dict:
    """Hourly radiation and temperature measured at the station: the last 8 days (to estimate what any
    installation should have produced) and the last full 12 months (for a yearly yield)."""
    now = pd.Timestamp.now(tz="UTC").floor("h")
    try:
        w = hist if hist is not None and len(hist) and hist.index.max() > now - pd.Timedelta(days=2) else None
        if w is None or w.index.min() > now - pd.Timedelta(days=366):
            w = weather_history(cfg.get("weather_station", "PAY"), now - pd.Timedelta(days=372), now)
        w = w[~w.index.duplicated()].sort_index()
        last = w[w.index > now - pd.Timedelta(days=8)]
        y0 = (now - pd.Timedelta(days=365)).floor("D")
        yr = w[(w.index >= y0) & (w.index < y0 + pd.Timedelta(days=365))].reindex(pd.date_range(y0, periods=365 * 24, freq="1h"))
        ok = float(yr["ghi"].notna().mean()) if "ghi" in yr else 0.0
        yr = yr.interpolate(limit=6)
        return {"station": cfg.get("weather_station", "PAY"),
                "last": {"t": [x.isoformat() for x in last.index], "ghi": [None if pd.isna(v) else round(float(v)) for v in last["ghi"]],
                         "temp": [None if pd.isna(v) else round(float(v), 1) for v in last.get("temp", pd.Series(np.nan, index=last.index))]},
                "year": {"start": y0.isoformat(), "coverage": round(ok, 3),
                         "ghi": [None if pd.isna(v) else int(round(float(v))) for v in yr["ghi"]],
                         "temp": [None if pd.isna(v) else round(float(v)) for v in yr.get("temp", pd.Series(np.nan, index=yr.index))]} if ok > 0.8 else None}
    except Exception as e:
        print(f"solar measured weather: {e}")
        return {"error": f"{type(e).__name__}: {e}"[:200]}


# ---------------------------------------------------------------- electricity prices (Groupe E)
GROUPE_E = "https://api.tariffs.groupe-e.ch/v2/tariffs"
SPOT = "https://api.energy-charts.info/price"


def _hourly(t: list, v: list) -> tuple[list, list]:
    s = pd.Series(v, index=pd.to_datetime(t, utc=True), dtype=float).dropna()
    if s.empty:
        return [], []
    h = s.resample("1h").mean().dropna()
    return [x.isoformat() for x in h.index], [round(float(x), 4) for x in h.values]


def vario_prices(start: pd.Timestamp, end: pd.Timestamp) -> dict:
    """Groupe E's dynamic tariff VARIO (integrated price: grid, energy and charges, CHF/kWh), 15-minute prices
    published around 15:00-18:00 for the next day; returned as hourly means."""
    from ogd import _session

    r = _session.get(GROUPE_E, params={"start_timestamp": start.strftime("%Y-%m-%dT%H:%M:%SZ"), "end_timestamp": end.strftime("%Y-%m-%dT%H:%M:%SZ")}, timeout=60)
    r.raise_for_status()
    js = r.json()
    t, v = [], []
    for e in js.get("prices", []):
        val = next((x.get("value") for x in (e.get("integrated") or []) if isinstance(x, dict) and x.get("unit") == "CHF_kWh"), None)
        if val is None and isinstance(e.get("integrated"), (int, float)):
            val = e["integrated"]
        if val is not None and e.get("start_timestamp"):
            t.append(e["start_timestamp"])
            v.append(float(val))
    if not t:
        raise RuntimeError("no VARIO price in the answer")
    ht, hv = _hourly(t, v)
    return {"t": ht, "v": hv, "published": js.get("publication_timestamp")}


def spot_prices(start: pd.Timestamp, end: pd.Timestamp, eur_chf: float) -> dict:
    """Swiss day-ahead market price (EPEX, bidding zone CH) from Energy-Charts (Fraunhofer ISE), CHF/kWh."""
    from ogd import _session

    js, last = {}, None
    for url in (SPOT, SPOT.replace("/price", "/v2/price")):
        try:
            r = _session.get(url, params={"bzn": "CH", "start": int(start.timestamp()), "end": int(end.timestamp())}, timeout=60)
            r.raise_for_status()
            js = r.json()
            if js.get("unix_seconds"):
                break
        except Exception as e:
            last = e
    if not js and last:
        raise last
    ts, pr = js.get("unix_seconds") or [], js.get("price") or []
    if not ts:
        raise RuntimeError("no spot price in the answer")
    t = [pd.Timestamp(x, unit="s", tz="UTC").isoformat() for x in ts]
    ht, hv = _hourly(t, [None if x is None else x / 1000 * eur_chf for x in pr])
    return {"t": ht, "v": hv}


def prices(cfg: dict) -> dict:
    """What a kWh bought or sold is worth, hour by hour, for the page's battery and money sections."""
    now = pd.Timestamp.now(tz="UTC").floor("h")
    out = {"buy_fixed": cfg.get("price_buy"), "sell_fixed": cfg.get("price_sell"), "tariff": cfg.get("tariff", "vario"),
           "sell_mode": cfg.get("sell_mode", "auto"), "sell_quarter": cfg.get("sell_quarter"), "go_bonus": cfg.get("go_bonus"),
           "sell_min": cfg.get("sell_min", 0.0)}
    try:
        out["vario"] = vario_prices(now - pd.Timedelta(days=7), now + pd.Timedelta(days=2))
    except Exception as e:
        out["vario"] = {"error": f"{type(e).__name__}: {e}"[:200]}
        print(f"solar prices VARIO: {e}")
    try:
        out["spot"] = spot_prices(now - pd.Timedelta(days=7), now + pd.Timedelta(days=2), float(cfg.get("eur_chf", 0.94)))
    except Exception as e:
        out["spot"] = {"error": f"{type(e).__name__}: {e}"[:200]}
        print(f"solar prices spot: {e}")
    return out


# ---------------------------------------------------------------- did past production forecasts work?
def archive_forecast(cache: Path, fc: dict) -> None:
    p = cache / "solar_fc.csv"
    old = pd.read_csv(p) if p.exists() else pd.DataFrame(columns=["run_day", "src", "day", "lead", "kwh"])
    today = pd.Timestamp.now(tz=TZ).date()
    have = set(zip(old["run_day"].astype(str), old["src"].astype(str)))
    rows = []
    for src, q in fc.items():
        if (today.isoformat(), src) in have:
            continue
        for d, v in q["day"].items():
            lead = (pd.Timestamp(d).date() - today).days
            if 0 <= lead <= 9:
                rows.append({"run_day": today.isoformat(), "src": src, "day": d, "lead": lead, "kwh": v})
    if rows:
        old = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    old = old[pd.to_datetime(old["run_day"]) >= pd.Timestamp(today) - pd.Timedelta(days=400)]
    cache.mkdir(parents=True, exist_ok=True)
    old.to_csv(p, index=False)


def check_forecasts(cache: Path, real: pd.Series | None) -> dict:
    p = cache / "solar_fc.csv"
    if real is None or not p.exists():
        return {}
    fc = pd.read_csv(p)
    yd = real.groupby(real.index.tz_convert(TZ).date).sum(min_count=1)
    yd.index = [d.isoformat() for d in yd.index]
    fc["real"] = fc["day"].map(yd)
    fc = fc.dropna(subset=["real"])
    if fc.empty:
        return {}
    out = {}
    for src, g in fc.groupby("src"):
        b = g.groupby("lead").apply(lambda x: pd.Series({"mae": (x["kwh"] - x["real"]).abs().mean(), "bias": (x["kwh"] - x["real"]).mean(), "n": len(x)}))
        out[src] = {"lead": [int(i) for i in b.index], "mae": [r1(v, 2) for v in b["mae"]], "bias": [r1(v, 2) for v in b["bias"]], "n": [int(v) for v in b["n"]]}
    return out
