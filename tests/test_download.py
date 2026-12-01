from __future__ import annotations

import csv
import importlib.util
import io
import os
import sys
import zipfile
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "stage2_download", Path(__file__).resolve().parents[1] / "scripts" / "stage2_download.py")
assert _spec and _spec.loader
dl = importlib.util.module_from_spec(_spec)
sys.modules["stage2_download"] = dl
_spec.loader.exec_module(dl)

FRAMES = {5, 15, 25}


def _fake_midv_zip(path: Path, frame_bytes: int = 200_000) -> None:
    """Same layout as a MIDV-500 type zip: template, 2 clips x 30 frames + ground truth."""
    rng = os.urandom
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("99_xx_id/", b"")
        zf.writestr("99_xx_id/images/99_xx_id.tif", rng(50_000))
        zf.writestr("99_xx_id/ground_truth/99_xx_id.json", b'{"fields": {}}')
        for cond in ("CA", "TS"):
            for f in range(1, 31):
                name = f"{cond}99_{f:02d}"
                zf.writestr(f"99_xx_id/images/{cond}/{name}.tif", rng(frame_bytes))
                zf.writestr(f"99_xx_id/ground_truth/{cond}/{name}.json", b'{"quad": []}')
        zf.writestr("99_xx_id/videos/CA99.mp4", rng(300_000))


def test_keep_member_rules() -> None:
    k = dl.keep_member
    assert k("01_alb_id/images/CA/CA01_05.tif", 3_000_000, FRAMES)
    assert not k("01_alb_id/images/CA/CA01_06.tif", 3_000_000, FRAMES)
    assert k("01_alb_id/ground_truth/CA/CA01_05.json", 60, FRAMES)
    assert not k("01_alb_id/ground_truth/CA/CA01_06.json", 60, FRAMES)
    assert k("01_alb_id/ground_truth/01_alb_id.json", 9000, FRAMES)
    assert k("01_alb_id/images/01_alb_id.tif", 2_000_000, FRAMES)     # template
    assert not k("01_alb_id/videos/CA01.mp4", 9_000_000, FRAMES)
    assert not k("01_alb_id/images/", 0, FRAMES)


def test_ranged_extract_reads_only_selected(tmp_path: Path) -> None:
    zpath = tmp_path / "99_xx_id.zip"
    _fake_midv_zip(zpath, frame_bytes=400_000)
    blob = zpath.read_bytes()
    rf = dl.RangeFile(len(blob), lambda off, n: blob[off:off + n])
    rf.prefetch(max(0, len(blob) - 512 * 1024), 512 * 1024)
    report = dl.TypeReport("99_xx_id", "ranged")
    out = tmp_path / "out"
    with zipfile.ZipFile(rf) as zf:  # type: ignore[arg-type]
        dl.extract_selected(zf, out, FRAMES, rf, report, csv.writer(io.StringIO()))

    frames = sorted(p.name for p in out.rglob("*.tif") if p.parent.name in ("CA", "TS"))
    assert frames == sorted(f"{c}99_{f:02d}.tif" for c in ("CA", "TS") for f in FRAMES)
    assert (out / "99_xx_id/images/99_xx_id.tif").exists()
    assert len(list(out.rglob("*.json"))) == 7
    assert not list(out.rglob("*.mp4"))
    # 6 of 60 frames kept -> far less than the whole zip is read, few round trips
    assert rf.bytes_fetched < 0.25 * len(blob)
    assert rf.requests <= 10
    with zipfile.ZipFile(zpath) as zf:                 # bytes identical to the archive
        assert (out / "99_xx_id/images/CA/CA99_15.tif").read_bytes() == \
            zf.read("99_xx_id/images/CA/CA99_15.tif")


def test_rerun_skips_existing_files(tmp_path: Path) -> None:
    zpath = tmp_path / "99_xx_id.zip"
    _fake_midv_zip(zpath, frame_bytes=1000)
    out = tmp_path / "out"
    for expected_new in (14, 0):
        report = dl.TypeReport("99_xx_id", "full")
        with zipfile.ZipFile(zpath) as zf:
            dl.extract_selected(zf, out, FRAMES, None, report, csv.writer(io.StringIO()))
        assert report.kept_files == expected_new


# ---------------------------------------------------------------- minimal FTP server stub

import socket
import socketserver
import threading


def _ftp_server(files: dict[str, bytes]) -> tuple[socketserver.ThreadingTCPServer, int]:
    """Anonymous FTP with SIZE, PASV, REST and RETR: enough to exercise FtpSource."""

    class Handler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            send = lambda s: self.wfile.write((s + "\r\n").encode())  # noqa: E731
            send("220 stub")
            rest, pasv = 0, None
            while line := self.rfile.readline().decode().strip():
                cmd, _, arg = line.partition(" ")
                cmd = cmd.upper()
                if cmd in ("USER", "PASS", "TYPE"):
                    send("230 ok" if cmd != "TYPE" else "200 ok")
                elif cmd == "SIZE":
                    send(f"213 {len(files[arg])}" if arg in files else "550 no")
                elif cmd == "PASV":
                    pasv = socket.socket()
                    pasv.bind(("127.0.0.1", 0))
                    pasv.listen(1)
                    p = pasv.getsockname()[1]
                    send(f"227 Entering Passive Mode (127,0,0,1,{p >> 8},{p & 255})")
                elif cmd == "REST":
                    rest = int(arg)
                    send("350 ok")
                elif cmd == "RETR" and pasv is not None:
                    data = files[arg][rest:]
                    send("150 opening")
                    conn, _ = pasv.accept()
                    try:
                        conn.sendall(data)
                        conn.close()
                        send("226 done")
                    except OSError:
                        send("426 aborted")
                    pasv.close()
                    rest, pasv = 0, None
                elif cmd == "QUIT":
                    send("221 bye")
                    return
                else:
                    send("502 no")

    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def test_ftp_ranged_extract(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    zpath = tmp_path / "99_xx_id.zip"
    _fake_midv_zip(zpath, frame_bytes=400_000)
    blob = zpath.read_bytes()
    srv, port = _ftp_server({"/d/99_xx_id.zip": blob})
    real_ftp = dl.ftplib.FTP
    monkeypatch.setattr(dl.ftplib, "FTP",
                        lambda host, timeout=60: _connect(real_ftp, port, timeout))
    monkeypatch.setitem(dl.FTP_DIRS, "midv500", "/d")
    try:
        rep = dl.process_type("midv500", "99_xx_id", tmp_path / "out", FRAMES, False,
                              csv.writer(io.StringIO()))
    finally:
        srv.shutdown()
    assert rep.kept_files == 14
    assert rep.zip_bytes == len(blob)
    assert rep.fetched_bytes < 0.25 * len(blob)
    with zipfile.ZipFile(zpath) as zf:
        assert (tmp_path / "out/99_xx_id/images/TS/TS99_25.tif").read_bytes() == \
            zf.read("99_xx_id/images/TS/TS99_25.tif")


def _connect(cls, port: int, timeout: float):  # type: ignore[no-untyped-def]
    ftp = cls()
    ftp.connect("127.0.0.1", port, timeout=timeout)
    return ftp
