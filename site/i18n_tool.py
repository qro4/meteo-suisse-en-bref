"""
Translation helper for site/template.html (development tool, not used by the pipeline).

  python site/i18n_tool.py wrap      mark French string literals of the page script with L('...') / LT`...`
  python site/i18n_tool.py keys      list every translatable key (static HTML text and script strings) as JSON
  python site/i18n_tool.py check     list keys that site/i18n.json does not translate yet

The French text is the key. In LT`...` templates, each ${...} becomes {} in the key, and translations refer to
the values as {0}, {1}, ... so a language can reorder them.
"""
from __future__ import annotations

import html
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "template.html"
I18N = HERE / "i18n.json"

STOP = {"mm", "km", "kwh", "kwc", "kw", "hpa", "utc", "icon", "ifs", "aifs", "arome", "eps", "ecmwf", "laef", "geosphere", "nbcn",
        "smn", "seas5", "meteoswiss", "payerne", "genève", "zurich", "lugano", "the", "nan", "none"}
FRENCH_HINT = re.compile(r"[àâçéèêëîïôûùüÿœ]|\b(le|la|les|des|du|de|en|et|au|aux|une|un|pour|sur|par|pas|plus|vers|jusqu|dès|selon|sans|avec)\b", re.I)


# ---------------------------------------------------------------- script tokenizer (handles nested templates)
def literals(js: str):
    """Yield (start, end, kind, text) for string and template literals at any nesting depth; comments and regex
    literals are skipped."""
    i, n = 0, len(js)
    stack = []  # brace depth inside each open ${ ... }
    out = []
    prev_sig = ""

    def scan_template(i):
        # js[i] == '`'; returns end index (after closing backtick); nested literals inside ${} are found recursively
        start = i
        i += 1
        while i < n:
            c = js[i]
            if c == "\\":
                i += 2
                continue
            if c == "`":
                out.append((start, i + 1, "tpl", js[start:i + 1]))
                return i + 1
            if c == "$" and i + 1 < n and js[i + 1] == "{":
                i = scan_code(i + 2, until_brace=True)
                continue
            i += 1
        raise ValueError("unterminated template")

    def scan_code(i, until_brace=False):
        depth = 0
        last = ""
        while i < n:
            c = js[i]
            if c in " \t\r\n":
                i += 1
                continue
            if js.startswith("//", i):
                i = js.find("\n", i)
                i = n if i < 0 else i
                continue
            if js.startswith("/*", i):
                i = js.find("*/", i) + 2
                continue
            if c in "'\"":
                j = i + 1
                while j < n and js[j] != c:
                    j += 2 if js[j] == "\\" else 1
                out.append((i, j + 1, "str", js[i:j + 1]))
                i = j + 1
                last = "x"
                continue
            if c == "`":
                i = scan_template(i)
                last = "x"
                continue
            if c == "/" and (last == "" or last in "(,=:[!&|?{};+-*%<>~^"):
                # regex literal
                j = i + 1
                inclass = False
                while j < n:
                    if js[j] == "\\":
                        j += 2
                        continue
                    if js[j] == "[":
                        inclass = True
                    elif js[j] == "]":
                        inclass = False
                    elif js[j] == "/" and not inclass:
                        break
                    j += 1
                j += 1
                while j < n and js[j].isalpha():
                    j += 1
                i = j
                last = "x"
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                if until_brace and depth == 0:
                    return i + 1
                depth -= 1
            last = c if not (c.isalnum() or c in "_$.") else "x"
            i += 1
        return i

    scan_code(0)
    return sorted(out)


def static_text(lit: str, kind: str) -> str:
    body = lit[1:-1]
    if kind == "tpl":
        # drop ${...} (balanced) and tags
        res, i, depth = [], 0, 0
        while i < len(body):
            if body.startswith("${", i) and depth == 0:
                depth, i = 1, i + 2
                continue
            if depth:
                if body[i] == "{":
                    depth += 1
                elif body[i] == "}":
                    depth -= 1
                i += 1
                continue
            res.append(body[i])
            i += 1
        body = "".join(res)
    body = re.sub(r"<[^>]*>", " ", body)
    return html.unescape(body)


def is_french(lit: str, kind: str) -> bool:
    txt = static_text(lit, kind)
    words = [w for w in re.findall(r"[A-Za-zÀ-ÿ']{3,}", txt) if w.lower() not in STOP]
    if not words:
        return False
    if re.search(r"^[\s.#\[\]=\"a-z0-9_-]+$", txt) and " " not in txt.strip():  # css selectors, ids
        return False
    return bool(FRENCH_HINT.search(txt)) or len(words) >= 2 and any(w[0].isupper() for w in words[:1])


def template_key(lit: str) -> str:
    body = lit[1:-1]
    parts, cur, i, depth = [], [], 0, 0
    while i < len(body):
        if body.startswith("${", i) and depth == 0:
            parts.append("".join(cur))
            cur, depth, i = [], 1, i + 2
            continue
        if depth:
            if body[i] == "{":
                depth += 1
            elif body[i] == "}":
                depth -= 1
            i += 1
            continue
        if body[i] == "\\" and i + 1 < len(body):
            cur.append(body[i + 1])
            i += 2
            continue
        cur.append(body[i])
        i += 1
    parts.append("".join(cur))
    return "{}".join(parts)


def script_bounds(src: str):
    a = src.index("<script>\n{")
    return a + len("<script>\n"), src.index("</script>", a)


def wrap() -> None:
    src = TEMPLATE.read_text()
    a, b = script_bounds(src)
    js = src[a:b]
    edits = []
    for s, e, kind, lit in literals(js):
        if not is_french(lit, kind):
            continue
        before = js[:s].rstrip()
        after = js[e:].lstrip()
        if before.endswith(("L(", "LT", "store.get(", "store.set(", "getElementById(", "querySelector(", "querySelectorAll(")):
            continue
        if re.search(r"[A-Za-z0-9_$]$", before):  # tagged template or similar
            continue
        if after.startswith(":") and before.endswith(("{", ",")):  # object key
            continue
        if kind == "tpl":
            edits += [(s, "LT")]
        else:
            edits += [(e, ")"), (s, "L(")]
    # insertions only, from the end, so nested literals keep valid offsets
    for pos, txt in sorted(edits, key=lambda x: x[0], reverse=True):
        js = js[:pos] + txt + js[pos:]
    TEMPLATE.write_text(src[:a] + js + src[b:])
    print(f"wrapped {sum(1 for _, t in edits if t != ')')} literals")


class _Text(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.skip = 0
        self.keys = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip += 1
        for k, v in attrs:
            if k in ("alt", "aria-label", "title", "placeholder") and v and v.strip():
                self.keys.append(v.strip())

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip and data.strip() and re.search(r"[A-Za-zÀ-ÿ]{2,}", data):
            self.keys.append(data.strip())


def keys() -> list[str]:
    src = TEMPLATE.read_text()
    p = _Text()
    p.feed(re.sub(r"<script>.*?</script>", "", src, flags=re.S))
    out = list(dict.fromkeys(p.keys))
    t = re.search(r"<title>(.*?)</title>", src)
    if t:
        out.insert(0, t.group(1))
    a, b = script_bounds(src)
    js = src[a:b]
    for s, e, kind, lit in literals(js):
        before = js[:s]
        if kind == "tpl" and before.endswith("LT"):
            out.append(template_key(lit))
        elif kind == "str" and before.endswith("L("):
            out.append(lit[1:-1].replace("\\'", "'").replace('\\"', '"'))
    return list(dict.fromkeys(k for k in out if k.strip()))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "wrap":
        wrap()
    elif cmd == "keys":
        print(json.dumps(keys(), ensure_ascii=False, indent=1))
    elif cmd == "check":
        tr = json.loads(I18N.read_text()) if I18N.exists() else {}
        miss = [k for k in keys() if any(k not in tr.get(lang, {}) for lang in ("en", "de", "it"))]
        print(json.dumps(miss, ensure_ascii=False, indent=1))
        print(f"{len(miss)} missing of {len(keys())}", file=sys.stderr)
