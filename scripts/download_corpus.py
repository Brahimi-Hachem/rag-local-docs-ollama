"""Download the pinned Kubernetes concept pages into data/raw/ (not committed).

Usage: python scripts/download_corpus.py
Writes data/raw/<slug>.md and data/raw/MANIFEST.json (url, bytes, sha256, access date).
"""

import hashlib
import json
import sys
import time
from datetime import date
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag_local_docs.config import RAW_DIR  # noqa: E402
from rag_local_docs.corpus import COMMIT, DOC_PATHS, slug_for, url_for  # noqa: E402


def fetch(url: str, tries: int = 3) -> bytes:
    for i in range(tries):
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))
    raise RuntimeError("unreachable")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {"commit": COMMIT, "accessed": date.today().isoformat(), "files": []}
    for path in DOC_PATHS:
        body = fetch(url_for(path))
        slug = slug_for(path)
        (RAW_DIR / f"{slug}.md").write_bytes(body)
        manifest["files"].append(
            {
                "slug": slug,
                "url": url_for(path),
                "bytes": len(body),
                "sha256": hashlib.sha256(body).hexdigest(),
            }
        )
        print(f"ok {slug} {len(body)} bytes")
    (RAW_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
