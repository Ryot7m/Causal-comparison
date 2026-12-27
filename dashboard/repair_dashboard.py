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

COMPARISON = re.compile(
    r"^function renderWeightingComparison\([^\n]*\)\s*\{.*?"
    r"(?=^(?:async )?function )", re.MULTILINE | re.DOTALL,
)


def comparison_section(source):
    matches = list(COMPARISON.finditer(source))
    if len(matches) != 1 or not source[matches[0].end():].startswith("function renderTraining("):
        raise ValueError("Cannot identify the comparison function followed by renderTraining.")
    return matches[0]


def update_dashboard(original, reference):
    source = original.replace("\r\n", "\n")
    reference = reference.replace("\r\n", "\n")
    old_signature = "function renderConfusionMatrix(confusion, root) {"
    new_signature = 'function renderConfusionMatrix(confusion, root, heading = "混同行列（評価データ）") {'
    old_title = 'title.textContent = "混同行列（評価データ）";'
    if new_signature not in source:
        if source.count(old_signature) != 1 or source.count(old_title) != 1:
            raise ValueError("Cannot identify the confusion matrix function.")
        source = source.replace(old_signature, new_signature, 1)
        source = source.replace(old_title, "title.textContent = heading;", 1)

    current = comparison_section(source)
    replacement = comparison_section(reference).group()
    source = source[:current.start()] + replacement + source[current.end():]

    marker = "const holdout = metrics.weighting_comparison?.holdout;"
    if marker not in source:
        old_calls = (
            "renderConfusionMatrix(metrics.confusion_matrix, root);\n"
            "    renderPerClassRecall(metrics.per_class_recall, root);"
        )
        if source.count(old_calls) != 1:
            raise ValueError("Cannot identify the training result matrix calls.")
        new_calls = (
            "const holdout = metrics.weighting_comparison?.holdout;\n"
            "    if (holdout?.unweighted?.confusion_matrix && holdout?.weighted?.confusion_matrix) {\n"
            '      renderConfusionMatrix(holdout.unweighted.confusion_matrix, root, "混同行列（重みなし・評価データ）");\n'
            '      renderConfusionMatrix(holdout.weighted.confusion_matrix, root, "混同行列（重み付き・評価データ）");\n'
            "    } else {\n"
            "      renderConfusionMatrix(metrics.confusion_matrix, root);\n"
            "      renderPerClassRecall(metrics.per_class_recall, root);\n"
            "    }"
        )
        source = source.replace(old_calls, new_calls, 1)
    return source


def encode_like(original, updated):
    updated = updated.replace("\r\n", "\n")
    if b"\r\n" in original:
        updated = updated.replace("\n", "\r\n")
    encoding = "utf-8-sig" if original.startswith(b"\xef\xbb\xbf") else "utf-8"
    return updated.encode(encoding)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    reference = Path(__file__).resolve().with_name("app.js").read_bytes()
    if any(marker not in reference for marker in (
        b"renderWeightingComparison", b"loadSavedTrainingResult",
        b"holdout.unweighted.confusion_matrix", b"training_cv_mae_then_macro_recall",
    )):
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
    original_js = js.read_bytes()
    try:
        patched_js = update_dashboard(
            original_js.decode("utf-8-sig"), reference.decode("utf-8-sig")
        )
    except (UnicodeError, ValueError) as error:
        raise SystemExit(f"No files changed. {error}") from error
    replacement = encode_like(original_js, patched_js)
    version = hashlib.sha256(replacement).hexdigest()[:12]
    updated = SCRIPT.sub(
        lambda match: match.group(1) + match.group(2)
        + "/dashboard/app.js?v=" + version + match.group(2),
        content,
    )
    if args.dry_run:
        print("would_update_html =", html)
        print("would_update_js =", js)
        print("script_version =", version)
        return
    stamp = str(time.time_ns())
    html_backup = html.with_name(html.name + ".bak-" + stamp)
    js_backup = js.with_name(js.name + ".bak-" + stamp)
    shutil.copy2(html, html_backup)
    shutil.copy2(js, js_backup)
    js.write_bytes(replacement)
    html.write_bytes(encode_like(html.read_bytes(), updated))
    print("updated_html =", html)
    print("updated_js =", js)
    print("script_version =", version)
    print("html_backup =", html_backup)
    print("js_backup =", js_backup)


if __name__ == "__main__":
    main()