"""Robust downloader for Jun Cheng's Figshare brain tumor MRI dataset.

- Uses official Figshare API metadata, so file IDs are not hard coded.
- Tries three officially documented Figshare routes after 5xx failures.
- Retries with exponential backoff and continues past temporarily failed files.
- Resumes .part downloads if the server accepts byte-range requests.
- Skips already downloaded files with the expected size (and hash, if published).

Usage (from PyCharm project root):
    .\\.venv\\Scripts\\python.exe download_figshare.py --download
    .\\.venv\\Scripts\\python.exe download_figshare.py --download --only brainTumorDataPublic_767-1532.zip
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import requests
from requests.exceptions import RequestException

ARTICLE_ID = 1512427
API_URL = f"https://api.figshare.com/v2/articles/{ARTICLE_ID}"
EXPECTED = [
    "brainTumorDataPublic_1-766.zip",
    "brainTumorDataPublic_767-1532.zip",
    "brainTumorDataPublic_1533-2298.zip",
    "brainTumorDataPublic_2299-3064.zip",
    "cvind.mat",
    "README 2024.txt",
]
CHUNK_SIZE = 1024 * 1024


def checksum_ok(path: Path, info: dict) -> bool:
    if not path.exists() or path.stat().st_size != int(info["size"]):
        return False
    md5 = info.get("computed_md5") or info.get("supplied_md5") or info.get("md5")
    if not md5:
        return True
    digest = hashlib.md5()  # nosec: content integrity against Figshare's published MD5
    with path.open("rb") as file:
        for block in iter(lambda: file.read(CHUNK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest().lower() == str(md5).lower()


def download_routes(info: dict) -> list[str]:
    fid = info["id"]
    candidates = [
        info.get("download_url"),
        f"https://figshare.com/ndownloader/files/{fid}",
        f"https://api.figshare.com/v2/file/download/{fid}",
    ]
    # Keep order, drop duplicate URLs.
    return list(dict.fromkeys(url for url in candidates if url))


def transfer(session: requests.Session, url: str, info: dict, temp: Path) -> None:
    target = int(info["size"])
    current = temp.stat().st_size if temp.exists() else 0
    if current > target:
        temp.unlink()
        current = 0
    headers = {"Accept-Encoding": "identity"}
    if current:
        headers["Range"] = f"bytes={current}-"

    with session.get(url, headers=headers, stream=True, timeout=(25, 180)) as response:
        response.raise_for_status()
        if response.status_code not in (200, 206):
            raise RuntimeError(f"Unexpected HTTP {response.status_code}")
        if response.status_code == 206:
            content_range = response.headers.get("Content-Range", "")
            if not content_range.startswith(f"bytes {current}-"):
                raise RuntimeError("The server returned an unexpected Content-Range")
            mode = "ab"
        else:
            # The server ignored Range; restart THIS file instead of appending
            # the entire response to an existing partial file.
            mode = "wb"
            current = 0
        with temp.open(mode) as file:
            last_report = -1
            for block in response.iter_content(chunk_size=CHUNK_SIZE):
                if block:
                    file.write(block)
                    current += len(block)
                    pct = int(100 * current / target)
                    # Print at most every 10 percentage points.
                    if pct // 10 > last_report and pct <= 100:
                        last_report = pct // 10
                        print(f"    {min(pct, 100)}% ({current/1e6:.1f}/{target/1e6:.1f} MB)", flush=True)

    if temp.stat().st_size != target:
        raise RuntimeError(f"Incomplete transfer ({temp.stat().st_size}/{target} bytes)")
    if not checksum_ok(temp, info):
        temp.unlink(missing_ok=True)
        raise RuntimeError("Downloaded file failed the published MD5 integrity check")


def fetch_file(session: requests.Session, info: dict, dest: Path, rounds: int) -> bool:
    if checksum_ok(dest, info):
        print(f"[SKIP] {dest.name}: already complete", flush=True)
        return True
    if dest.exists():
        print(f"[WARN] Re-downloading invalid file: {dest.name}")
    temp = dest.with_name(dest.name + ".part")
    urls = download_routes(info)
    print(f"[GET] {dest.name} ({int(info['size']) / 1e6:.1f} MB)", flush=True)
    for attempt in range(1, rounds + 1):
        for index, url in enumerate(urls, start=1):
            print(f"  Attempt {attempt}/{rounds}, route {index}/{len(urls)}", flush=True)
            try:
                transfer(session, url, info, temp)
                temp.replace(dest)
                print(f"[OK] {dest.name}", flush=True)
                return True
            except (RequestException, OSError, RuntimeError) as exc:
                print(f"  Failed: {exc}", flush=True)
        if attempt < rounds:
            delay = min(3 * (2 ** (attempt - 1)), 15)
            print(f"  Waiting {delay} s before another round...", flush=True)
            time.sleep(delay)
    print(f"[FAILED] {dest.name}: Figshare download unavailable after retries", flush=True)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Cheng brain tumor dataset from Figshare")
    parser.add_argument("--output", default="data/original_zips")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--only", choices=EXPECTED, help="Download just one required file")
    parser.add_argument("--retries", type=int, default=3, help="Number of rounds through Figshare routes")
    args = parser.parse_args()
    print("Official source: https://figshare.com/articles/dataset/brain_tumor_dataset/1512427")
    if not args.download:
        print("To download all files: python download_figshare.py --download")
        for name in EXPECTED:
            print(" ", name)
        return 0
    if args.retries < 1 or args.retries > 20:
        parser.error("--retries must be between 1 and 20")
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)

    with requests.Session() as session:
        # Retry the small metadata API request independently.
        metadata = None
        for attempt in range(3):
            try:
                response = session.get(API_URL, timeout=(15, 45))
                response.raise_for_status()
                metadata = response.json()
                break
            except (RequestException, ValueError) as exc:
                print(f"Metadata attempt {attempt+1}/3 failed: {exc}", flush=True)
                if attempt < 2:
                    time.sleep(2 ** attempt)
        if metadata is None:
            print("Cannot read Figshare metadata. Check internet access and try again.")
            return 1
        listing = {f["name"]: f for f in metadata["files"]}
        requested = [args.only] if args.only else EXPECTED
        failed = []
        for name in requested:
            info = listing.get(name)
            if info is None:
                print(f"[FAILED] {name}: not present in current article metadata")
                failed.append(name)
            elif not fetch_file(session, info, root / name, args.retries):
                failed.append(name)

    if failed:
        print("\nSome files could not be downloaded:")
        for name in failed:
            print(" -", name)
        print("Use the browser download link on the official Figshare page, save")
        print(f"the files in {root}, then rerun this command to skip finished files.")
        return 1
    print("\nAll requested files are complete in:", root)
    print("Next: extract the four ZIPs into data/extracted and run prepare_data.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
