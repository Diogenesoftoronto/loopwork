"""Competition repository verification and safe sync into the `halo-private` checkout.

Enforces every repository hygiene rule from Halo's `AGENTS.md`:
  * `origin` points to the participant's private GitHub repo, `halo` points to `whitecircle/halo`;
  * `competition/submission.yaml` exists with a 40-char lowercase hex `base_commit`;
  * no symlinks, no `.git` sub-repositories, no secrets, no single file >= 10 MB, total synced < 50 MB.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

MAX_FILE_BYTES = 9_500_000  # strict margin below Halo App's 10 MB file cutoff
MAX_TOTAL_BYTES = 50_000_000  # strict margin below Halo's 100 MB history budget
_HEX40 = re.compile(r'^base_commit:\s*"([0-9a-f]{40})"\s*$', re.MULTILINE)
_SECRET_PATTERNS = (
    re.compile(r"hf_[A-Za-z0-9]{25,}"),
    re.compile(r"sk-[A-Za-z0-9]{25,}"),
    re.compile(r"ghp_[A-Za-z0-9]{25,}"),
)

SYNC_ITEMS: tuple[str, ...] = (
    ".gitattributes",
    "pyproject.toml",
    "LICENSE",
    "uv.lock",
    "README.md",
    "justfile",
    "configs",
    "docs/RUN_SCHEMA.md",
    "notebooks",
    "paper",
    "space",
    "scripts",
    "src",
    "tests",
)

#: Manifest drafts that go to the Halo checkout's own `competition/` directory, not under `subdir`.
MANIFEST_ITEMS: tuple[str, ...] = ("competition/submission.yaml", "competition/SUBMISSION.md")

IGNORE_GLOBS: tuple[str, ...] = (
    "__pycache__",
    "*.pyc",
    ".venv",
    ".ruff_cache",
    ".pytest_cache",
    "__marimo__",
    "*.log",
    ".env*",
)


@dataclass(slots=True, frozen=True)
class RepoCheckReport:
    ok: bool
    base_commit: str | None
    origin_url: str
    halo_url: str
    problems: tuple[str, ...]


def check_halo_checkout(halo_dir: Path) -> RepoCheckReport:
    """Verify `AGENTS.md` §1 invariants on a `halo-private` checkout."""
    problems: list[str] = []
    if not (halo_dir / ".git").exists():
        return RepoCheckReport(False, None, "", "", (f"{halo_dir} is not a git checkout",))

    def _git(*args: str) -> tuple[int, str]:
        res = subprocess.run(["git", "-C", str(halo_dir), *args], capture_output=True, text=True, check=False)
        return res.returncode, res.stdout.strip()

    rc_o, origin = _git("remote", "get-url", "origin")
    if rc_o != 0 or not origin:
        problems.append("missing `origin` git remote")

    rc_h, halo_url = _git("remote", "get-url", "halo")
    if rc_h != 0 or "whitecircle/halo" not in halo_url:
        problems.append(f"`halo` remote must point to whitecircle/halo (got {halo_url!r})")

    manifest = halo_dir / "competition" / "submission.yaml"
    base_commit: str | None = None
    if not manifest.exists():
        problems.append("missing competition/submission.yaml (are you on branch `work` from `competition`?)")
    else:
        m = _HEX40.search(manifest.read_text())
        if not m:
            problems.append("competition/submission.yaml lacks a 40-hex `base_commit`")
        else:
            base_commit = m.group(1)
            rc_anc, _ = _git("merge-base", "--is-ancestor", base_commit, "HEAD")
            if rc_anc != 0:
                problems.append(f"HEAD does not descend from base_commit {base_commit[:10]}")

    return RepoCheckReport(not problems, base_commit, origin, halo_url, tuple(problems))


def _scan_file_safety(path: Path) -> list[str]:
    issues: list[str] = []
    if path.is_symlink():
        issues.append(f"symlink forbidden by competition rules: {path}")
        return issues
    sz = path.stat().st_size
    if sz >= MAX_FILE_BYTES:
        issues.append(f"file exceeds 10 MB competition limit ({sz / 1e6:.1f} MB): {path}")
    if path.suffix in {
        ".py",
        ".typ",
        ".md",
        ".yaml",
        ".yml",
        ".toml",
        ".json",
        ".jsonl",
        ".js",
        ".html",
        ".css",
        ".lock",
        ".txt",
    }:
        txt = path.read_text(errors="ignore")
        issues.extend(
            f"potential secret token matched {pat.pattern} in {path}" for pat in _SECRET_PATTERNS if pat.search(txt)
        )
    return issues


def sync_into_halo_checkout(
    src_root: Path,
    halo_dir: Path,
    *,
    subdir: str = "experiments/loopwork",
    require_valid_checkout: bool = True,
) -> tuple[int, int]:
    """Copy Loopwork code, configs, Typst report and proposal, and HF Space into `<halo_dir>/<subdir>`.

    Returns `(file_count, total_bytes)`. Raises `RuntimeError` if any safety or size gate fails.
    """
    if require_valid_checkout:
        rep = check_halo_checkout(halo_dir)
        if not rep.ok:
            joined = "; ".join(rep.problems)
            raise RuntimeError(f"Halo checkout failed AGENTS.md checks: {joined}")

    dest_root = halo_dir / subdir
    if dest_root.exists():
        shutil.rmtree(dest_root)
    dest_root.mkdir(parents=True, exist_ok=True)

    ignore = shutil.ignore_patterns(*IGNORE_GLOBS)
    for rel in SYNC_ITEMS:
        src = src_root / rel
        if src.is_symlink():
            raise RuntimeError(f"symlink forbidden by competition rules: {src}")
        if not src.exists():
            continue
        dst = dest_root / rel
        if src.is_dir():
            shutil.copytree(src, dst, symlinks=True, ignore=ignore)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    issues: list[str] = []
    total_bytes = 0
    n_files = 0
    for f in sorted(dest_root.rglob("*")):
        if f.is_symlink():
            issues.extend(_scan_file_safety(f))
            continue
        if f.is_dir():
            if f.name == ".git":
                issues.append(f"nested .git directory forbidden: {f}")
            continue
        n_files += 1
        total_bytes += f.stat().st_size
        issues.extend(_scan_file_safety(f))

    if total_bytes >= MAX_TOTAL_BYTES:
        issues.append(f"total synced size {total_bytes / 1e6:.1f} MB exceeds {MAX_TOTAL_BYTES / 1e6:.0f} MB safety cap")
    if issues:
        shutil.rmtree(dest_root, ignore_errors=True)
        raise RuntimeError("Aborted sync due to competition safety checks:\n  - " + "\n  - ".join(issues))

    # From the packaged copy the manifest sits at the fork root.
    manifest_root = src_root.parents[1] if src_root.parts[-2:] == ("experiments", "loopwork") else src_root
    _install_manifest(manifest_root, halo_dir)
    return n_files, total_bytes


def _install_manifest(src_root: Path, halo_dir: Path) -> None:
    """Copy the manifest drafts to `<halo_dir>/competition/`, keeping the base_commit setup.sh wrote there."""
    dest_yaml = halo_dir / "competition" / "submission.yaml"
    existing = _HEX40.search(dest_yaml.read_text()) if dest_yaml.exists() else None
    for rel in MANIFEST_ITEMS:
        src = src_root / rel
        if not src.exists():
            continue
        issues = _scan_file_safety(src)
        if issues:
            raise RuntimeError("Unsafe manifest: " + ", ".join(issues))
        text = src.read_text()
        if rel.endswith(".yaml") and existing:
            text = re.sub(r'^base_commit:\s*".*"\s*$', f'base_commit: "{existing.group(1)}"', text, flags=re.MULTILINE)
        (halo_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        (halo_dir / rel).write_text(text)
