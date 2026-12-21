"""
Run every step and write dashboard_data/brief.json. A failing step is recorded in meta.status and the
page shows a note for that section instead of failing as a whole.

    python pipeline/run_all.py dashboard_data cache _site
"""
from __future__ import annotations

import os
import sys
import threading
import traceback
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import atmosphere  # noqa: E402
import ecmwf_maps as ecmwf  # noqa: E402
import fog  # noqa: E402
import nowcast  # noqa: E402
import regional_models  # noqa: E402
import icon_eps  # noqa: E402
import local_forecast  # noqa: E402
import observations  # noqa: E402
import radar  # noqa: E402
import isolated  # noqa: E402
import solar_app  # noqa: E402
import verification  # noqa: E402
import seasonal  # noqa: E402,F401
from ogd import save_json  # noqa: E402


NOISE = ("is NOT compatible with ecCodes library", "use ECCODES_DEFINITION_PATH environment variable")


def quiet_eccodes_warnings() -> None:
    """The COSMO definitions (2.47.0) and the ecCodes library (2.47.3) differ by a patch version; ecCodes prints a
    four-line warning for every GRIB message (32 000 lines in one run). The files decode correctly, so drop
    those lines from stderr, including what the C library writes, and keep everything else."""
    try:
        r, w = os.pipe()
        real = os.dup(2)
    except OSError:
        return
    os.dup2(w, 2)
    os.close(w)
    sys.stderr = os.fdopen(os.dup(2), "w", buffering=1)
    out = os.fdopen(real, "w", buffering=1)

    def pump():
        with os.fdopen(r, errors="replace") as f:
            skip = 0
            for line in f:
                if any(n in line for n in NOISE):
                    skip = 2  # the dashed frame line and blank line that follow
                    continue
                if skip and (not line.strip() or set(line.strip()) == {"-"}):
                    skip -= 1
                    continue
                if set(line.strip()) == {"-"} and len(line.strip()) > 40:
                    continue
                skip = 0
                out.write(line)

    global _PUMP
    _PUMP = threading.Thread(target=pump, daemon=True)
    _PUMP.start()


_PUMP = None


def step(status: dict, name: str, fn, *a):
    try:
        out = fn(*a)
        status[name] = "ok"
        return out
    except Exception as e:  # keep going: one missing source must not blank the page
        traceback.print_exc()
        status[name] = f"erreur ({type(e).__name__})"
        return {"error": str(e)[:300]}


def main(data_dir: Path, cache: Path, site_dir: Path) -> None:
    quiet_eccodes_warnings()
    st: dict[str, str] = {}
    obs = step(st, "observations", observations.run, cache)
    brief = {
        "meta": {"built": datetime.now(timezone.utc).isoformat(), "demo": False, "status": st},
        "now": obs.get("now"), "key": obs.get("key", []), "climate": step(st, "climat", observations.climate),
        "radar": step(st, "radar", radar.run), "sounding": step(st, "radiosondage", atmosphere.run),
        "local": step(st, "prévisions locales", local_forecast.run, cache), "icon": step(st, "ICON", icon_eps.run),
        "ecmwf": step(st, "ECMWF", isolated.run, "ecmwf_maps", "run", site_dir), "regional": step(st, "AROME/C-LAEF", regional_models.run),
        "nowcast": step(st, "nowcast", nowcast.run, site_dir), "fog": step(st, "brouillard", fog.run),
        "seasonal": step(st, "saisonnier", isolated.run, "seasonal", "run"),
    }
    for k in ("arome", "claef"):
        if isinstance(brief["regional"].get(k), dict) and "error" in brief["regional"][k]:
            st[k] = "erreur"
            print(f"ERROR {k}: {brief['regional'][k]['error']}")
    for k, v in (brief["ecmwf"].get("models") or {}).items():
        if "error" in v:
            st[f"ECMWF {k}"] = "erreur"
            print(f"ERROR ecmwf {k}: {v['error']}")
    for k in ("soil", "inversion", "profile", "solar"):
        if isinstance(brief["ecmwf"].get(k), dict) and "error" in brief["ecmwf"][k]:
            print(f"ERROR ecmwf {k}: {brief['ecmwf'][k]['error']}")
    try:
        verification.archive(cache, datetime.now(timezone.utc), brief)
        brief["verify"] = verification.verify(cache)
    except Exception as e:
        print(f"ERROR verification: {type(e).__name__}: {e}")
        brief["verify"] = local_forecast.verify(cache, brief["key"]) if brief["key"] else {}
    for k in ("ch2", "ch1"):
        if isinstance(brief["icon"], dict) and isinstance(brief["icon"].get(k), dict) and "error" in brief["icon"][k]:
            st[f"ICON {k}"] = "erreur"
    save_json(brief, data_dir / "brief.json")
    # the solar installation page: learns from the production files in solar/, uses the forecasts above
    sol = step(st, "installation solaire", solar_app.run, brief, Path(__file__).resolve().parent.parent, cache)
    save_json(sol if isinstance(sol, dict) else {"error": "no result"}, data_dir / "solar.json")
    if isinstance(sol, dict) and sol.get("train_error"):
        print(f"ERROR solar training: {sol['train_error']}")
    print(st)
    for name, part in (("radar", brief["radar"]), ("sounding", brief["sounding"]), ("climate", brief["climate"]), ("local", brief["local"]), ("nowcast", brief["nowcast"]), ("fog", brief["fog"]), ("seasonal", brief["seasonal"])):
        if isinstance(part, dict) and part.get("error"):
            print(f"ERROR {name}: {part['error']}")
    for k in ("ch2", "ch1"):
        e = (brief["icon"] or {}).get(k, {}).get("error") if isinstance(brief["icon"], dict) else None
        if e:
            print(f"ERROR icon {k}: {e}")
    for ab, e in (obs.get("errors") or {}).items():
        print(f"ERROR key station {ab}: {e}")
    sys.stdout.flush()
    sys.stderr.flush()
    if _PUMP is not None:
        _PUMP.join(timeout=1.0)  # let the filter write what is still in the pipe


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "dashboard_data"), Path(sys.argv[2] if len(sys.argv) > 2 else "cache"),
         Path(sys.argv[3] if len(sys.argv) > 3 else "_site"))
