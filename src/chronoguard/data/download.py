"""Automated dataset downloaders for JIT-Defects4J, Cabral ICSE'19, and ApacheJIT."""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Optional

import requests
from tqdm import tqdm

JIT_FINE_REPO_URL = "https://github.com/jacknichao/JIT-Fine.git"
JIT_FINE_LFS_MEDIA_URL = "https://media.githubusercontent.com/media/jacknichao/JIT-Fine/master/data.zip"
JIT_FINE_RAW_URL = "https://github.com/jacknichao/JIT-Fine/raw/master/data.zip"

CABRAL_ZENODO_RECORD_ID = "2592931"
APACHEJIT_ZENODO_RECORD_ID = "5907002"


def _stream_download(url: str, dest: Path, timeout: int = 60) -> Path:
    """Stream-download a URL to disk with a progress bar."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=timeout, allow_redirects=True) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        with dest.open("wb") as fh, tqdm(
            total=total if total > 0 else None,
            unit="B",
            unit_scale=True,
            desc=dest.name,
        ) as pbar:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
                    pbar.update(len(chunk))
    return dest


def _is_git_lfs_pointer(file_path: Path) -> bool:
    """Return True if a file is a small Git LFS text pointer rather than actual binary data."""
    if not file_path.exists() or file_path.stat().st_size > 1024:
        return False
    try:
        header = file_path.read_text(encoding="utf-8", errors="ignore")
        return "version https://git-lfs.github.com/spec/v1" in header
    except OSError:
        return False


def _extract_external_links(readme_path: Path) -> list[str]:
    """Extract Zenodo / Google Drive / Dropbox / HuggingFace links from a README for fallback."""
    if not readme_path.exists():
        return []
    text = readme_path.read_text(encoding="utf-8", errors="ignore")
    pattern = r"https?://[^\s\)\]\>\"']+"
    urls = re.findall(pattern, text)
    keywords = ("zenodo", "drive.google", "dropbox", "huggingface", "box.com", "onedrive", "data.zip")
    return sorted({u for u in urls if any(k in u.lower() for k in keywords)})


def _md5_file(file_path: Path) -> str:
    digest = hashlib.md5()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_jit_defects4j(raw_dir: str | Path, force: bool = False) -> Path:
    """Download and extract the JIT-Defects4J dataset from jacknichao/JIT-Fine.

    Handles both direct GitHub downloads and Git LFS pointers safely.
    Returns the directory containing the extracted dataset files.
    """
    target_dir = Path(raw_dir).expanduser().resolve() / "jit_defects4j"
    repo_dir = target_dir / "JIT-Fine"
    extract_dir = target_dir / "extracted"
    target_dir.mkdir(parents=True, exist_ok=True)

    if extract_dir.exists() and any(extract_dir.rglob("*.pkl")) and not force:
        print(f"[JIT-Defects4J] Already extracted at {extract_dir}")
        return extract_dir

    # Step A: Shallow clone the official replication repo (gets README, scripts, and data.zip if present)
    if force and repo_dir.exists():
        shutil.rmtree(repo_dir)

    if not repo_dir.exists():
        print(f"[JIT-Defects4J] Cloning {JIT_FINE_REPO_URL} ...")
        # Attempt git-lfs install silently in case Colab/local has git-lfs installed
        subprocess.run(["git", "lfs", "install"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(
            ["git", "clone", "--depth", "1", JIT_FINE_REPO_URL, str(repo_dir)],
            check=True,
        )

    zip_candidates = list(repo_dir.rglob("data.zip"))
    zip_path = zip_candidates[0] if zip_candidates else (target_dir / "data.zip")

    # Step B: If data.zip is missing or is an unresolved Git LFS pointer, fetch via GitHub media/raw URL
    if not zip_path.exists() or _is_git_lfs_pointer(zip_path) or not zipfile.is_zipfile(zip_path):
        print("[JIT-Defects4J] Fetching data.zip binary archive...")
        downloaded = False
        for url in (JIT_FINE_LFS_MEDIA_URL, JIT_FINE_RAW_URL):
            try:
                tmp_zip = target_dir / "data.zip"
                _stream_download(url, tmp_zip)
                if zipfile.is_zipfile(tmp_zip):
                    zip_path = tmp_zip
                    downloaded = True
                    break
            except Exception as exc:
                print(f"[JIT-Defects4J] Download attempt failed for {url}: {exc}")

        if not downloaded:
            links = _extract_external_links(repo_dir / "README.md")
            hint = "\n  - ".join(links) if links else "Check https://github.com/jacknichao/JIT-Fine README.md"
            raise RuntimeError(
                "Could not automatically obtain a valid data.zip archive for JIT-Defects4J.\n"
                f"Detected dataset links in README.md:\n  - {hint}\n"
                f"Please download data.zip manually and place it at: {target_dir / 'data.zip'}, "
                "then re-run this step."
            )

    # Step C: Extract archive safely
    extract_dir.mkdir(parents=True, exist_ok=True)
    print(f"[JIT-Defects4J] Extracting {zip_path} -> {extract_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    print(f"[JIT-Defects4J] Extraction complete at {extract_dir}")
    return extract_dir


def download_zenodo_record(
    record_id: str,
    dest_dir: str | Path,
    filename_filter: Optional[str] = None,
    force: bool = False,
) -> list[Path]:
    """Download files from a public Zenodo record via the Zenodo REST API."""
    out_dir = Path(dest_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    api_url = f"https://zenodo.org/api/records/{record_id}"
    resp = requests.get(api_url, timeout=30)
    resp.raise_for_status()
    payload = resp.json()

    files = payload.get("files", [])
    if not files:
        raise RuntimeError(f"No files listed in Zenodo record {record_id}")

    downloaded_paths: list[Path] = []
    for entry in files:
        fname = entry["key"]
        if filename_filter and filename_filter.lower() not in fname.lower():
            continue

        file_url = entry["links"]["self"]
        expected_checksum = entry.get("checksum", "")
        dest_file = out_dir / fname

        if dest_file.exists() and not force:
            print(f"[Zenodo {record_id}] Already exists: {dest_file}")
            downloaded_paths.append(dest_file)
            continue

        print(f"[Zenodo {record_id}] Downloading {fname} ...")
        _stream_download(file_url, dest_file)

        if expected_checksum.startswith("md5:"):
            expected_md5 = expected_checksum.split(":", 1)[1]
            actual_md5 = _md5_file(dest_file)
            if actual_md5 != expected_md5:
                raise RuntimeError(
                    f"MD5 mismatch for {dest_file}: expected {expected_md5}, got {actual_md5}"
                )

        downloaded_paths.append(dest_file)

    return downloaded_paths


def download_cabral_icse19(raw_dir: str | Path, force: bool = False) -> Path:
    """Download Cabral et al. (ICSE '19) verification-latency replication package from Zenodo."""
    dest_dir = Path(raw_dir).expanduser().resolve() / "cabral_icse19"
    files = download_zenodo_record(CABRAL_ZENODO_RECORD_ID, dest_dir, force=force)
    for fpath in files:
        if fpath.suffix.lower() == ".zip" and zipfile.is_zipfile(fpath):
            extract_dir = dest_dir / "extracted"
            if not extract_dir.exists() or force:
                extract_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(fpath, "r") as zf:
                    zf.extractall(extract_dir)
    return dest_dir


def download_apachejit(raw_dir: str | Path, total_only: bool = True, force: bool = False) -> list[Path]:
    """Download ApacheJIT (MSR '22) from Zenodo (record 5907002)."""
    dest_dir = Path(raw_dir).expanduser().resolve() / "apachejit"
    filt = "apachejit_total" if total_only else None
    return download_zenodo_record(APACHEJIT_ZENODO_RECORD_ID, dest_dir, filename_filter=filt, force=force)
