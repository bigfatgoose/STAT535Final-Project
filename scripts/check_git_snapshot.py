"""Read-only pre-push checks of the Git INDEX, not just working-tree files.

This packaging check does not fit models or replace research validation.
It cannot prove that all secrets or licensing restrictions have been identified.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def main() -> int:
    errors: list[str] = []
    warnings: list[str] = []
    entries = git("ls-files", "--stage", "-z").split(b"\0")
    sources = json.loads(git("show", ":configs/phase0.json"))
    raw_hashes = {s["sha256"] for s in sources["sources"]}
    raw_hashes.add(sources["proposal"]["sha256"])
    # Use the staged ignore list, so a modified working copy cannot bypass review.
    ignore_text = git("show", ":.gitignore").decode()
    allowed_reports = {
        line[2:] for line in ignore_text.splitlines()
        if line.startswith("!/reports/") and not line.endswith("/")
    }
    secret_patterns = [
        rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----",
        rb"gh[pousr]_[A-Za-z0-9]{30,}",
        rb"github_pat_[A-Za-z0-9_]{40,}",
        rb"AKIA[0-9A-Z]{16}",
        rb"(?:sk-proj-|sk-live-)[A-Za-z0-9_-]{20,}",
        rb"https?://[^\s/:]+:[^\s/@]+@",
    ]
    count = total = notebooks = 0
    largest = (0, "")
    for entry in entries:
        if not entry:
            continue
        metadata, encoded_path = entry.split(b"\t", 1)
        mode, oid, stage = metadata.decode().split()
        name = encoded_path.decode()
        path = Path(name)
        if stage != "0" or mode not in {"100644", "100755"}:
            errors.append(f"Unsupported index entry (symlink/submodule/conflict): {name}")
            continue
        blob = git("cat-file", "blob", oid)
        count += 1
        total += len(blob)
        largest = max(largest, (len(blob), name))
        if len(blob) > 100 * 1024**2:
            errors.append(f"Over GitHub 100 MiB limit: {name}")
        elif len(blob) > 50 * 1024**2:
            warnings.append(f"Over GitHub 50 MiB warning size: {name}")
        if hashlib.sha256(blob).hexdigest() in raw_hashes:
            errors.append(f"Original source content staged: {name}")
        if name.startswith("data/") and name not in {"data/README.md", "data/raw/README.md"}:
            errors.append(f"Data content staged: {name}")
        if name.startswith("docs/source/") and name != "docs/source/README.md":
            errors.append(f"Source document staged: {name}")
        if name.startswith("reports/") and name not in allowed_reports:
            errors.append(f"Report outside reviewed allowlist: {name}")
        forbidden_parts = {".venv", "venv", "__pycache__", ".ipynb_checkpoints", ".aws", ".ssh", "secrets"}
        forbidden_names = {".Rhistory", ".DS_Store", ".git-credentials", ".netrc", ".pypirc"}
        if (set(path.parts) & forbidden_parts or path.name in forbidden_names
                or path.name.startswith((".env", "~$"))
                or path.suffix.lower() in {".pem", ".key", ".p12", ".pfx", ".pyc"}):
            errors.append(f"Local/private file staged: {name}")
        if name.endswith(".executed.ipynb") or path.name in {"interval_log_scores.csv", "extreme_observations.csv"}:
            errors.append(f"Row-level or executed output staged: {name}")
        if path.suffix == ".ipynb":
            notebooks += 1
            try:
                nb = json.loads(blob)
                for cell in nb["cells"]:
                    if cell.get("outputs") or cell.get("execution_count") is not None or cell.get("attachments"):
                        errors.append(f"Notebook has outputs/counts/attachments: {name}")
                        break
            except (ValueError, KeyError):
                errors.append(f"Invalid notebook JSON: {name}")
        payloads = [blob]
        if path.suffix == ".docx":
            with zipfile.ZipFile(io.BytesIO(blob)) as archive:
                if any(x.startswith("word/embeddings/") for x in archive.namelist()):
                    errors.append(f"DOCX contains embedded files: {name}")
                payloads += [archive.read(x) for x in archive.namelist() if x.endswith((".xml", ".rels"))]
        if any(re.search(pattern, payload) for pattern in secret_patterns for payload in payloads):
            # Never print the matched secret or its surrounding content.
            errors.append(f"Potential credential found; inspect locally: {name}")
    if not count:
        errors.append("Empty index; stage the intended files first.")
    print(json.dumps({
        "status": "PASS" if not errors else "FAIL", "checked": "Git index blobs",
        "files": count, "bytes": total, "source_notebooks": notebooks,
        "largest_file": largest[1], "largest_bytes": largest[0],
        "errors": errors, "warnings": warnings,
        "limits": "Does not verify remote privacy, license permission, or all possible secrets.",
    }, ensure_ascii=False, indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
