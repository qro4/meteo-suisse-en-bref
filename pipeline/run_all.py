"""
Run every step and write dashboard_data/brief.json. A failing step is recorded in meta.status and the
page shows a note for that section instead of failing as a whole.

    python pipeline/run_all.py dashboard_data cache _site
"""
from __future__ import annotations

import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import atmosphere  # noqa: E402
import ecmwf  # noqa: E402
import fog  # noqa: E402
import nowcast  # noqa: E402
import regional_models  # noqa: E402
import icon_eps  # noqa: E402
import local_forecast  # noqa: E402
import observations  # noqa: E402
import radar  # noqa: E402
from ogd import save_json  # noqa: E402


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
    st: dict[str, str] = {}
    obs = step(st, "observations", observations.run, cache)
    brief = {
        "meta": {"built": datetime.now(timezone.utc).isoformat(), "demo": False, "status": st},
        "now": obs.get("now"), "key": obs.get("key", []), "climate": step(st, "climat", observations.climate),
        "radar": step(st, "radar", radar.run), "sounding": step(st, "radiosondage", atmosphere.run),
        "local": step(st, "prévisions locales", local_forecast.run, cache), "icon": step(st, "ICON", icon_eps.run),
        "ecmwf": step(st, "ECMWF", ecmwf.run, site_dir), "regional": step(st, "AROME/C-LAEF", regional_models.run),
        "nowcast": step(st, "nowcast", nowcast.run, site_dir), "fog": step(st, "brouillard", fog.run),
    }
    for k in ("arome", "claef"):
        if isinstance(brief["regional"].get(k), dict) and "error" in brief["regional"][k]:
            st[k] = "erreur"
            print(f"ERROR {k}: {brief['regional'][k]['error']}")
    for k, v in (brief["ecmwf"].get("models") or {}).items():
        if "error" in v:
            st[f"ECMWF {k}"] = "erreur"
            print(f"ERROR ecmwf {k}: {v['error']}")
    for k in ("soil", "inversion"):
        if isinstance(brief["ecmwf"].get(k), dict) and "error" in brief["ecmwf"][k]:
            print(f"ERROR ecmwf {k}: {brief['ecmwf'][k]['error']}")
    brief["verify"] = local_forecast.verify(cache, brief["key"]) if brief["key"] else {}
    for k in ("ch2", "ch1"):
        if isinstance(brief["icon"], dict) and isinstance(brief["icon"].get(k), dict) and "error" in brief["icon"][k]:
            st[f"ICON {k}"] = "erreur"
    save_json(brief, data_dir / "brief.json")
    print(st)
    for name, part in (("radar", brief["radar"]), ("sounding", brief["sounding"]), ("climate", brief["climate"]), ("local", brief["local"]), ("nowcast", brief["nowcast"]), ("fog", brief["fog"])):
        if isinstance(part, dict) and part.get("error"):
            print(f"ERROR {name}: {part['error']}")
    for k in ("ch2", "ch1"):
        e = (brief["icon"] or {}).get(k, {}).get("error") if isinstance(brief["icon"], dict) else None
        if e:
            print(f"ERROR icon {k}: {e}")
    for ab, e in (obs.get("errors") or {}).items():
        print(f"ERROR key station {ab}: {e}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "dashboard_data"), Path(sys.argv[2] if len(sys.argv) > 2 else "cache"),
         Path(sys.argv[3] if len(sys.argv) > 3 else "_site"))
