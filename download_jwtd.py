#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import sys
import tarfile
import time
import urllib.request
from pathlib import Path


DEFAULT_URL = "https://nlp.ist.i.kyoto-u.ac.jp/DLcounter/lime.cgi?down=https://nlp.ist.i.kyoto-u.ac.jp/nl-resource/JWTD/jwtd_v2.0.tar.gz&name=JWTDv2.0.tar.gz"


def human_bytes(n: int) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    f = float(n)
    for u in units:
        if f < 1024.0 or u == units[-1]:
            return f"{f:.2f} {u}" if u != "B" else f"{int(f)} {u}"
        f /= 1024.0
    return f"{n} B"


def safe_extract_tar(tar_path: Path, dest_dir: Path) -> None:
    """
    Safely extract tarfile into dest_dir.
    Prevents path traversal (e.g., members with ../../etc/passwd).
    """
    dest_dir = dest_dir.resolve()
    with tarfile.open(tar_path, mode="r:gz") as tf:
        members = tf.getmembers()
        for m in members:
            member_path = (dest_dir / m.name).resolve()
            if not str(member_path).startswith(str(dest_dir) + os.sep) and member_path != dest_dir:
                raise RuntimeError(f"Unsafe path detected in tar member: {m.name}")
        tf.extractall(path=dest_dir)


def download_with_progress(url: str, out_path: Path, force: bool = False, timeout: int = 60) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists() and not force:
        print(f"[skip] already exists: {out_path}")
        return

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) PythonDownloader/1.0",
        },
        method="GET",
    )

    print(f"[download] {url}")
    print(f"          -> {out_path}")

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        total = resp.headers.get("Content-Length")
        total_bytes = int(total) if total and total.isdigit() else None

        tmp_path = out_path.with_suffix(out_path.suffix + ".part")
        if tmp_path.exists():
            tmp_path.unlink()

        chunk_size = 1024 * 1024  # 1 MiB
        downloaded = 0
        t0 = time.time()
        last_print = 0.0

        with open(tmp_path, "wb") as f:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)

                now = time.time()
                if now - last_print >= 0.2:
                    last_print = now
                    elapsed = max(now - t0, 1e-6)
                    speed = downloaded / elapsed

                    if total_bytes:
                        pct = downloaded * 100.0 / total_bytes
                        bar_len = 28
                        filled = int(bar_len * min(downloaded / total_bytes, 1.0))
                        bar = "#" * filled + "-" * (bar_len - filled)
                        sys.stdout.write(
                            f"\r  [{bar}] {pct:6.2f}%  {human_bytes(downloaded)}/{human_bytes(total_bytes)}  "
                            f"{human_bytes(int(speed))}/s"
                        )
                    else:
                        sys.stdout.write(
                            f"\r  {human_bytes(downloaded)}  {human_bytes(int(speed))}/s"
                        )
                    sys.stdout.flush()

        sys.stdout.write("\n")
        sys.stdout.flush()

    tmp_path.replace(out_path)
    print(f"[done] downloaded: {out_path} ({human_bytes(out_path.stat().st_size)})")


def main():
    ap = argparse.ArgumentParser(
        description="Download and extract JWTD v2.0 tar.gz (WSL/Linux)."
    )
    ap.add_argument("--url", default=DEFAULT_URL, help="Download URL")
    ap.add_argument("--out-dir", default=".", help="Output directory (download + extract)")
    ap.add_argument("--filename", default="JWTDv2.0.tar.gz", help="Saved archive filename")
    ap.add_argument("--force", action="store_true", help="Re-download even if file exists")
    ap.add_argument("--no-extract", action="store_true", help="Only download, do not extract")
    ap.add_argument("--timeout", type=int, default=60, help="HTTP timeout seconds")

    args = ap.parse_args()

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    archive_path = out_dir / args.filename

    download_with_progress(args.url, archive_path, force=args.force, timeout=args.timeout)

    if args.no_extract:
        return

    extract_dir = out_dir  # 展開先は out-dir 直下
    print(f"[extract] {archive_path} -> {extract_dir}")
    safe_extract_tar(archive_path, extract_dir)
    print("[done] extracted")


if __name__ == "__main__":
    main()
