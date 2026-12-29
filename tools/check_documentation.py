"""Check local documentation targets and required assets in the Git file set."""

from __future__ import annotations

import argparse
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit


class References(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []

    def handle_starttag(self, tag, attrs):
        self.urls.extend(value for key, value in attrs if key in {"href", "src"} and value)
        if tag == "meta":
            data = dict(attrs)
            if data.get("http-equiv", "").lower() == "refresh":
                match = re.search(r"url=(.+)$", data.get("content", ""), re.I)
                if match:
                    self.urls.append(match[1])


def references(path: Path):
    content = path.read_text(encoding="utf-8")
    if path.suffix == ".md":
        content = re.sub(r"(?ms)^```.*?^```[^\n]*", "", content)
        yield from re.findall(r"\]\(([^\s)]+)(?:\s+\"[^\"]*\")?\)", content)
    parser = References()
    parser.feed(content)
    yield from parser.urls


def check(root: Path):
    names = set(subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=root
    ).decode().split("\0")) - {""}
    # Deleted tracked paths no longer belong to the proposed publication.
    names = {name for name in names if (root / name).is_file()}
    errors, historical = [], []
    checked = 0
    for name in sorted(names):
        path = root / name
        if path.suffix not in {".md", ".html"}:
            continue
        if not (name.startswith(("docs/", "reports/", "examples/", "tools/")) or name.startswith("README")):
            continue
        # Byte-exact original snapshots deliberately preserve obsolete links.
        if "/archive/" in name and path.name.startswith("original_"):
            continue
        for url in references(path):
            parts = urlsplit(url)
            if parts.scheme and parts.scheme != "file" or parts.netloc or not parts.path:
                continue
            checked += 1
            target = Path(os.path.normpath(path.parent / unquote(parts.path)))
            reason = None
            try:
                relative = str(target.relative_to(root))
            except ValueError:
                reason = "outside repository"
            else:
                if not target.exists():
                    reason = "missing target"
                elif target.is_file() and relative not in names:
                    reason = "target excluded from publication"
                elif target.is_dir() and not any(p.startswith(relative + "/") for p in names):
                    reason = "directory has no publishable files"
            if reason:
                item = {"source": name, "url": url, "reason": reason}
                (historical if "/archive/" in name else errors).append(item)
    return {"checked_local_references": checked, "errors": errors, "historical_warnings": historical,
            "scope": "Local file targets and publication membership; excludes external URLs, fragments and byte-exact original snapshots."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="Optional output audit JSON")
    args = parser.parse_args()
    result = check(Path(__file__).resolve().parents[1])
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(bool(result["errors"]))


if __name__ == "__main__":
    main()
