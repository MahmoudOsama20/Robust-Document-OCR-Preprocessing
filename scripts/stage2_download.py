"""Stage 2a: download a frame subsample of MIDV-500 (or MIDV-2019) without the full zips.

The dataset ships as one zip per document type (~1 GB each, ~45 GB in total) on the
Smart Engines FTP server. A zip keeps its table of contents at the end, and FTP can start
a transfer at any byte offset (REST), so this script reads that table of contents and then
fetches only the members we keep:

    * frames 05, 15 and 25 of every clip (3 of 30, ~3 MB each) and their corner JSONs
    * every type-level ground-truth JSON (field annotations)
    * the document-type template image(s) outside the per-clip folders

That is ~90 MB per type and ~4.5 GB for all 50 types, downloaded and stored.
If the server refuses ranged transfers, use --full-download: each zip is then downloaded,
the same members are extracted, and the zip is deleted before the next type.

Safe to stop and re-run: finished types are skipped, unfinished files are re-fetched.
The run stops cleanly when free disk space drops below --min-free-gb.

Run (repo root):   uv run python scripts/stage2_download.py
Try 1 type first:  uv run python scripts/stage2_download.py --types 01_alb_id
Standard library only, so plain `python scripts/stage2_download.py` works too.
"""
from __future__ import annotations

import argparse
import csv
import ftplib
import io
import json
import re
import shutil
import sys
import time
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
FTP_HOST = "smartengines.com"
FTP_DIRS = {"midv500": "/midv-500/dataset", "midv2019": "/midv-500/extra/midv-2019/dataset"}
DOCTYPES: tuple[str, ...] = (
    "01_alb_id", "02_aut_drvlic_new", "03_aut_id_old", "04_aut_id", "05_aze_passport",
    "06_bra_passport", "07_chl_id", "08_chn_homereturn", "09_chn_id", "10_cze_id",
    "11_cze_passport", "12_deu_drvlic_new", "13_deu_drvlic_old", "14_deu_id_new",
    "15_deu_id_old", "16_deu_passport_new", "17_deu_passport_old", "18_dza_passport",
    "19_esp_drvlic", "20_esp_id_new", "21_esp_id_old", "22_est_id", "23_fin_drvlic",
    "24_fin_id", "25_grc_passport", "26_hrv_drvlic", "27_hrv_passport", "28_hun_passport",
    "29_irn_drvlic", "30_ita_drvlic", "31_jpn_drvlic", "32_lva_passport", "33_mac_id",
    "34_mda_passport", "35_nor_drvlic", "36_pol_drvlic", "37_prt_id", "38_rou_drvlic",
    "39_rus_internalpassport", "40_srb_id", "41_srb_passport", "42_svk_id", "43_tur_id",
    "44_ukr_id", "45_ukr_passport", "46_ury_passport", "47_usa_bordercrossing",
    "48_usa_passportcard", "49_usa_ssn82", "50_xpo_id",
)
DEFAULT_FRAMES: tuple[int, ...] = (5, 15, 25)
FRAME_RE = re.compile(r"/images/[A-Z]{2}/[A-Z]{2}\d+_(\d+)\.(?:tif|tiff|jpg|png)$", re.I)
FRAME_GT_RE = re.compile(r"/ground_truth/[A-Z]{2}/[A-Z]{2}\d+_(\d+)\.json$", re.I)
CLIP_DIR_RE = re.compile(r"/images/[A-Z]{2}/", re.I)
MAX_OTHER_BYTES = 20 * 2**20          # template images etc. larger than this are skipped
DONE_MARKER = ".stage2_complete.json"


# --------------------------------------------------------------------------- selection

def keep_member(name: str, size: int, frames: set[int]) -> bool:
    """Decide from a zip member's path whether the subsample keeps it."""
    if name.endswith("/"):
        return False
    lower = name.lower()
    if m := FRAME_GT_RE.search("/" + name):
        return int(m.group(1)) in frames              # corner quads of kept frames
    if lower.endswith(".json"):
        return True                                   # type-level ground truth (fields)
    m = FRAME_RE.search("/" + name)
    if m:
        return int(m.group(1)) in frames              # 3 of 30 frames per clip
    if CLIP_DIR_RE.search("/" + name):
        return False                                  # other files inside clip folders
    return "/images/" in "/" + lower and size <= MAX_OTHER_BYTES   # template image(s)


# --------------------------------------------------------------------------- ranged I/O

Fetch = Callable[[int, int], bytes]


class RangeFile(io.RawIOBase):
    """Read-only, seekable file over any `fetch(offset, length)` source, with prefetch.

    zipfile issues many small reads; `prefetch` lets the caller pull a whole member in one
    transfer so those reads are served from memory.
    """

    def __init__(self, size: int, fetch: Fetch, min_fetch: int = 64 * 1024) -> None:
        self._size, self._fetch, self._min = size, fetch, min_fetch
        self._pos = 0
        self._buf_start, self._buf = 0, b""
        self.bytes_fetched = 0
        self.requests = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._size}[whence]
        self._pos = max(0, min(self._size, base + offset))
        return self._pos

    def prefetch(self, offset: int, length: int) -> None:
        offset = max(0, offset)
        length = min(length, self._size - offset)
        if self._buf_start <= offset and offset + length <= self._buf_start + len(self._buf):
            return
        self._buf_start, self._buf = offset, self._fetch(offset, length)
        self.bytes_fetched += len(self._buf)
        self.requests += 1

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self._size - self._pos
        n = min(n, self._size - self._pos)
        if n <= 0:
            return b""
        end = self._buf_start + len(self._buf)
        if not (self._buf_start <= self._pos and self._pos + n <= end):
            self.prefetch(self._pos, max(n, self._min))
        start = self._pos - self._buf_start
        out = self._buf[start:start + n]
        self._pos += len(out)
        return out

    def readinto(self, b: bytearray) -> int:  # type: ignore[override]
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


class FtpSource:
    """Ranged reads of one remote file over FTP (REST + RETR), reconnecting on errors."""

    def __init__(self, host: str, path: str, timeout: float = 60.0) -> None:
        self.host, self.path, self.timeout = host, path, timeout
        self._ftp: ftplib.FTP | None = None

    def _conn(self) -> ftplib.FTP:
        if self._ftp is None:
            ftp = ftplib.FTP(self.host, timeout=self.timeout)
            ftp.login()                               # anonymous
            ftp.voidcmd("TYPE I")
            self._ftp = ftp
        return self._ftp

    def close(self) -> None:
        if self._ftp is not None:
            try:
                self._ftp.quit()
            except (OSError, EOFError, ftplib.Error):
                pass
            self._ftp = None

    def size(self) -> int:
        return self._retry(lambda ftp: int(ftp.size(self.path) or 0))

    def fetch(self, offset: int, length: int) -> bytes:
        def once(ftp: ftplib.FTP) -> bytes:
            chunks: list[bytes] = []
            got = 0
            with ftp.transfercmd(f"RETR {self.path}", rest=offset) as sock:
                while got < length:
                    chunk = sock.recv(min(1 << 20, length - got))
                    if not chunk:
                        break
                    chunks.append(chunk)
                    got += len(chunk)
            complete_file = got < length              # server reached end of file
            # We hung up early on purpose; the server answers 426/451 (aborted) or 226.
            try:
                ftp.voidresp()
            except (ftplib.error_temp, ftplib.error_reply):
                pass
            except (OSError, EOFError, ftplib.Error):
                self._ftp = None                      # reconnect before the next request
            data = b"".join(chunks)
            if len(data) != length and not complete_file:
                raise OSError(f"short read at {offset}: {len(data)}/{length}")
            return data

        return self._retry(once)

    def _retry(self, fn: Callable[[ftplib.FTP], object], tries: int = 5) -> object:
        last: Exception | None = None
        for attempt in range(tries):
            try:
                return fn(self._conn())  # type: ignore[return-value]
            except ftplib.error_perm:
                raise                                 # e.g. 550 not found, 502 no REST
            except (OSError, EOFError, ftplib.Error) as e:
                last = e
                self.close()
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"FTP failed after {tries} tries: {last}")

    def download_all(self, dst: Path) -> None:
        """Whole-file download with resume (fallback mode)."""
        def once(ftp: ftplib.FTP) -> None:
            have = dst.stat().st_size if dst.exists() else 0
            with dst.open("ab") as f:
                ftp.retrbinary(f"RETR {self.path}", f.write, blocksize=1 << 20,
                               rest=have or None)
        self._retry(once)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- extraction

@dataclass
class TypeReport:
    doctype: str
    mode: str
    zip_bytes: int = 0
    kept_files: int = 0
    kept_bytes: int = 0
    fetched_bytes: int = 0
    requests: int = 0
    seconds: float = 0.0
    skipped_dirs: dict[str, int] = field(default_factory=dict)


def _member_span(info: zipfile.ZipInfo) -> tuple[int, int]:
    """Byte range [start, end) of a member's local header + data (1 KB slack for extras)."""
    start = info.header_offset
    return start, start + 30 + len(info.orig_filename.encode()) + 1024 + info.compress_size


def plan_groups(infos: list[zipfile.ZipInfo], max_gap: int = 256 * 1024,
                max_group: int = 64 * 2**20) -> list[list[zipfile.ZipInfo]]:
    """Merge members that sit close together in the archive into one transfer each.

    MIDV zips hold ~300 tiny JSON files per type; fetching them one by one would cost one
    FTP round trip each. Reading a small gap of unwanted bytes is cheaper than a round trip.
    """
    groups: list[list[zipfile.ZipInfo]] = []
    g_start = g_end = -1
    for info in sorted(infos, key=lambda i: i.header_offset):
        start, end = _member_span(info)
        if groups and start - g_end <= max_gap and end - g_start <= max_group:
            groups[-1].append(info)
            g_end = max(g_end, end)
        else:
            groups.append([info])
            g_start, g_end = start, end
    return groups


def extract_selected(zf: zipfile.ZipFile, dest_root: Path, frames: set[int],
                     rf: RangeFile | None, report: TypeReport, manifest: Any) -> None:
    todo: list[zipfile.ZipInfo] = []
    for info in zf.infolist():
        if not keep_member(info.filename, info.file_size, frames):
            if not info.is_dir():
                top = "/".join(info.filename.split("/")[:3])
                report.skipped_dirs[top] = report.skipped_dirs.get(top, 0) + 1
            continue
        out = dest_root / Path(*info.filename.split("/"))
        if out.exists() and out.stat().st_size == info.file_size:
            continue                                  # kept from an earlier run
        todo.append(info)

    for group in plan_groups(todo):
        if rf is not None:                            # whole group in one transfer
            start = _member_span(group[0])[0]
            end = max(_member_span(i)[1] for i in group)
            rf.prefetch(start, end - start)
        for info in group:
            out = dest_root / Path(*info.filename.split("/"))
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.name + ".part")
            with zf.open(info) as src, tmp.open("wb") as dst:   # zipfile checks the CRC
                shutil.copyfileobj(src, dst, 1 << 20)
            tmp.replace(out)
            report.kept_files += 1
            report.kept_bytes += info.file_size
            manifest.writerow([report.doctype, info.filename, info.file_size,
                               f"{info.CRC:08x}"])


def free_gb(path: Path) -> float:
    probe = path
    while not probe.exists():
        probe = probe.parent
    return shutil.disk_usage(probe).free / 2**30


def process_type(dataset: str, doctype: str, dest: Path, frames: set[int],
                 full_download: bool, manifest: Any) -> TypeReport:
    src = FtpSource(FTP_HOST, f"{FTP_DIRS[dataset]}/{doctype}.zip")
    report = TypeReport(doctype, "full" if full_download else "ranged")
    t0 = time.perf_counter()
    try:
        size = src.size()
        report.zip_bytes = size
        if not full_download:
            rf = RangeFile(size, src.fetch)
            rf.prefetch(max(0, size - 512 * 1024), 512 * 1024)   # table of contents
            with zipfile.ZipFile(rf) as zf:  # type: ignore[arg-type]
                extract_selected(zf, dest, frames, rf, report, manifest)
            report.fetched_bytes, report.requests = rf.bytes_fetched, rf.requests
        else:
            tmp_dir = dest / "_downloads"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            zpath = tmp_dir / f"{doctype}.zip"
            src.download_all(zpath)
            report.fetched_bytes = zpath.stat().st_size
            with zipfile.ZipFile(zpath) as zf:
                extract_selected(zf, dest, frames, None, report, manifest)
            zpath.unlink()
    finally:
        src.close()
    report.seconds = time.perf_counter() - t0
    return report


# --------------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", choices=sorted(FTP_DIRS), default="midv500")
    ap.add_argument("--types", nargs="*", default=None,
                    help="doc types to fetch (default: all 50), e.g. 01_alb_id 43_tur_id")
    ap.add_argument("--frames", nargs="*", type=int, default=list(DEFAULT_FRAMES))
    ap.add_argument("--dest", type=Path, default=None,
                    help="default: data/raw/<dataset>")
    ap.add_argument("--min-free-gb", type=float, default=3.0)
    ap.add_argument("--full-download", action="store_true",
                    help="download whole zips (~1 GB each) if ranged reads are refused")
    args = ap.parse_args(argv)

    dest: Path = args.dest or (REPO_ROOT / "data" / "raw" / args.dataset)
    dest.mkdir(parents=True, exist_ok=True)
    types = args.types or list(DOCTYPES)
    unknown = [t for t in types if t not in DOCTYPES]
    if unknown:
        ap.error(f"unknown doc types: {unknown}")
    frames = set(args.frames)
    min_free = args.min_free_gb + (1.5 if args.full_download else 0.0)

    manifest_path = dest / "manifest.csv"
    new_manifest = not manifest_path.exists()
    reports: list[TypeReport] = []
    stopped = ""
    t_all = time.perf_counter()
    with manifest_path.open("a", newline="", encoding="utf-8") as mf:
        manifest = csv.writer(mf)
        if new_manifest:
            manifest.writerow(["doctype", "member", "bytes", "crc32"])
        for i, doctype in enumerate(types, 1):
            marker = dest / doctype / DONE_MARKER
            if marker.exists():
                print(f"[{i}/{len(types)}] {doctype}: already complete, skipped")
                continue
            if (gb := free_gb(dest)) < min_free:
                stopped = f"free disk {gb:.1f} GB < {min_free:.1f} GB before {doctype}"
                print("STOP:", stopped)
                break
            print(f"[{i}/{len(types)}] {doctype} ...", flush=True)
            try:
                rep = process_type(args.dataset, doctype, dest, frames,
                                   args.full_download, manifest)
            except ftplib.error_perm as e:
                stopped = f"{doctype}: server refused ({e}). If ranged reads are " \
                          "refused, re-run with --full-download."
                print("STOP:", stopped)
                break
            mf.flush()
            reports.append(rep)
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps(rep.__dict__, indent=2), encoding="utf-8")
            print(f"    kept {rep.kept_files} files, {rep.kept_bytes / 2**20:.0f} MB; "
                  f"downloaded {rep.fetched_bytes / 2**20:.0f} MB of a "
                  f"{rep.zip_bytes / 2**20:.0f} MB zip in {rep.seconds:.0f} s")

    done = sorted(p.parent.name for p in dest.glob(f"*/{DONE_MARKER}"))
    summary = {
        "dataset": args.dataset,
        "frames_kept_per_clip": sorted(frames),
        "types_complete": done,
        "n_types_complete": len(done),
        "this_run": [r.__dict__ for r in reports],
        "this_run_seconds": time.perf_counter() - t_all,
        "stopped": stopped,
        "python": sys.version.split()[0],
    }
    out = REPO_ROOT / "results" / f"stage2_download_{args.dataset}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"{len(done)} / {len(DOCTYPES)} types complete; summary -> {out.relative_to(REPO_ROOT)}")
    return 1 if stopped else 0


if __name__ == "__main__":
    raise SystemExit(main())
