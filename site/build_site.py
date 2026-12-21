"""Inject the brief (dashboard_data/brief.json) and the map geometry into site/template.html -> _site/index.html."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
from geo import CITIES, GEO, PLACES, REGION_GROUPS, PRECIP_COLORS, PRECIP_LEVELS, PROB_COLORS, PROB_LEVELS, STATIONS, WIN  # noqa: E402


NAIVE = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?$")


def utc_stamps(obj):
    """Times without a zone are UTC (ECMWF, older caches): say so, or browsers read them in their own local time."""
    if isinstance(obj, dict):
        return {k: utc_stamps(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [utc_stamps(v) for v in obj]
    if isinstance(obj, str) and NAIVE.match(obj):
        return obj.replace(" ", "T") + "Z"
    return obj


def safe(obj) -> str:
    """JSON that is safe inside a <script> element."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def build(data_dir: Path, out_dir: Path) -> Path:
    brief = json.loads((data_dir / "brief.json").read_text())
    geo = {"borders": GEO["borders"], "lakes": GEO["lakes"], "stations": [list(s) for s in STATIONS], "places": [list(s[:5]) for s in PLACES], "cities": CITIES, "regions": REGION_GROUPS, "symbols": json.loads((ROOT / "geo" / "symbols_fr.json").read_text()), "win": list(WIN),
           "precip_levels": PRECIP_LEVELS, "precip_colors": PRECIP_COLORS, "prob_levels": PROB_LEVELS, "prob_colors": PROB_COLORS}
    html = (ROOT / "site" / "template.html").read_text()
    i18n_path = ROOT / "site" / "i18n.json"
    i18n = json.loads(i18n_path.read_text()) if i18n_path.exists() else {}
    for tag in ("/*__DATA__*/null", "/*__GEO__*/null", "/*__I18N__*/null"):
        if tag not in html:
            raise SystemExit(f"placeholder {tag} missing")
    html = html.replace("/*__DATA__*/null", safe(utc_stamps(brief))).replace("/*__GEO__*/null", safe(geo)).replace("/*__I18N__*/null", safe(i18n))
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "index.html"
    out.write_text(html)
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB)")
    build_solar(data_dir, out_dir, html)
    return out


def build_solar(data_dir: Path, out_dir: Path, main_html: str) -> Path | None:
    """The installation page (_site/solaire/index.html), with the main page's stylesheet."""
    p = data_dir / "solar.json"
    sol = json.loads(p.read_text()) if p.exists() else {"error": "pas de données"}
    tpl = (ROOT / "site" / "solaire.html").read_text()
    a = main_html.index("<style>") + len("<style>")
    style = main_html[a:main_html.index("</style>", a)]
    html = tpl.replace("/*__STYLE__*/", style).replace("/*__SOLAR__*/null", safe(utc_stamps(sol))).replace("/*__GEO__*/null", safe({"places": [list(s[:5]) for s in PLACES]}))
    d = out_dir / "solaire"
    d.mkdir(parents=True, exist_ok=True)
    (d / "index.html").write_text(html)
    print(f"{d / 'index.html'} ({(d / 'index.html').stat().st_size / 1e6:.1f} MB)")
    return d / "index.html"


if __name__ == "__main__":
    build(Path(sys.argv[1] if len(sys.argv) > 1 else "dashboard_data"), Path(sys.argv[2] if len(sys.argv) > 2 else "_site"))
