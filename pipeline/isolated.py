"""
Run a pipeline function in a fresh Python process with the standard ecCodes definitions.

ICON-CH needs the COSMO definitions, and once ecCodes has decoded ICON files with them it keeps the COSMO
names for the rest of the process: ECMWF's "msl" becomes "PMSL", "2t" becomes "T_2M", and the ECMWF maps,
profile and solar fields were not found. A separate process without ECCODES_DEFINITION_PATH avoids that.
The function's return value must be JSON-serialisable. Path arguments are passed as absolute paths: the child
runs in pipeline/, so a relative "_site" would land in pipeline/_site, outside the published site.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(module: str, func: str, *args, timeout: int = 3600):
    env = {k: v for k, v in os.environ.items() if k != "ECCODES_DEFINITION_PATH"}
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out.json"
        code = (
            "import json, sys\n"
            f"sys.path.insert(0, {str(HERE)!r})\n"
            f"import {module} as m\n"
            f"args = json.loads({json.dumps(json.dumps([str(Path(a).resolve()) if isinstance(a, Path) else a for a in args]))})\n"
            f"res = m.{func}(*args)\n"
            f"open({str(out)!r}, 'w').write(json.dumps(res, default=str))\n"
        )
        p = subprocess.run([sys.executable, "-c", code], env=env, cwd=str(HERE), timeout=timeout)
        if p.returncode != 0 or not out.exists():
            raise RuntimeError(f"{module}.{func} failed in its own process (exit {p.returncode})")
        return json.loads(out.read_text())
