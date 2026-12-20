import argparse
import hashlib
import os
import re
import shutil
import time
from pathlib import Path


SCRIPT = re.compile(
    r"""(<script\b[^>]*?\bsrc\s*=\s*)(["'])(/dashboard/app\.js(?:\?[^"']*)?)\2""",
    re.IGNORECASE,
)
SKIP = {".git", ".venv", "venv", "env", "node_modules", "__pycache__",
        ".pytest_cache", ".mypy_cache", ".ruff_cache", "site-packages"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    root = parser.parse_args().root.resolve()
    replacement = Path(__file__).resolve().with_name("app.js").read_bytes()
    if b"renderWeightingComparison" not in replacement or b"loadSavedTrainingResult" not in replacement:
        raise SystemExit("The replacement app.js is incomplete.")

    candidates = []
    for directory, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [name for name in dirs if name not in SKIP]
        for name in files:
            if not name.lower().endswith(".html"):
                continue
            html = Path(directory) / name
            js = html.parent / "app.js"
            try:
                html.resolve().relative_to(root)
                js.resolve().relative_to(root)
                content = html.read_bytes().decode("utf-8-sig")
            except (OSError, UnicodeError, ValueError):
                continue
            matches = list(SCRIPT.finditer(content))
            if matches and js.is_file():
                candidates.append((html, js, content, matches))

    if len(candidates) != 1 or len(candidates[0][3]) != 1:
        print("No files changed. Expected one dashboard HTML with adjacent app.js.")
        for html, _, _, _ in candidates:
            print("candidate =", html)
        raise SystemExit(1)

    html, js, content, _ = candidates[0]
    version = hashlib.sha256(replacement).hexdigest()[:12]
    updated = SCRIPT.sub(
        lambda match: match.group(1) + match.group(2)
        + "/dashboard/app.js?v=" + version + match.group(2),
        content,
    )
    stamp = str(time.time_ns())
    html_backup = html.with_name(html.name + ".bak-" + stamp)
    js_backup = js.with_name(js.name + ".bak-" + stamp)
    shutil.copy2(html, html_backup)
    shutil.copy2(js, js_backup)
    js.write_bytes(replacement)
    html.write_bytes(updated.encode("utf-8"))
    print("updated_html =", html)
    print("updated_js =", js)
    print("script_version =", version)
    print("html_backup =", html_backup)
    print("js_backup =", js_backup)


if __name__ == "__main__":
    main()
