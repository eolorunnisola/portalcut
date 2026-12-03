import io
import json
import subprocess
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

from portalcut import cloud


def test_chunk_spans():
    assert cloud.chunk_spans(650, 300) == [(0.0, 300.0), (300.0, 300.0), (600.0, 50.0)]
    assert cloud.chunk_spans(600.2, 300) == [(0.0, 300.0), (300.0, 300.0)]  # a sliver under 0.5 s is dropped


def _chunk(tmp: Path, index: int, start: float, tids: list[int]) -> dict:
    d = tmp / f"src{index}"
    (d / "crops").mkdir(parents=True)
    (d / "frames").mkdir()
    n = len(tids)
    np.savez_compressed(d / "tracks.npz", frame=np.array([0, 1] * n + [1], np.int32)[: 2 * n + 1],
                        t=np.zeros(2 * n + 1, np.float32), track_id=np.array(sorted(tids * 2) + [-1], np.int32),
                        cls=np.array([0] * 2 * n + [1], np.int8), xyxy=np.zeros((2 * n + 1, 4), np.float32),
                        conf=np.ones(2 * n + 1, np.float32))
    np.savez_compressed(d / "features.npz", track_id=np.array(tids, np.int32), first=np.zeros(n, np.int32),
                        last=np.ones(n, np.int32), n=np.full(n, 2, np.int32), emb=np.zeros((n, 384), np.float32),
                        hist=np.zeros((n, 48), np.float32), team_feat=np.zeros((n, 12), np.float32),
                        crop_owner=np.array(tids, np.int32), crop_team=np.zeros((n, 12), np.float32),
                        crop_flips=np.zeros(n, np.int16), select_frames=np.array([1], np.int32))
    for t in tids:
        Image.new("RGB", (4, 4)).save(d / "crops" / f"{t}.jpg")
        Image.new("RGB", (4, 4)).save(d / "crops" / f"{t}_torso.jpg")
    Image.new("RGB", (4, 4)).save(d / "frames" / "1.jpg")
    (d / "numbers.json").write_text(json.dumps({str(tids[0]): {"number": "13", "votes": 2}}))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=64x36:r=10:d=1",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(d / "proxy.mp4")], check=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name in ("proxy.mp4", "tracks.npz", "features.npz", "numbers.json", "crops", "frames"):
            tar.add(d / name, arcname=name)
    return {"index": index, "start": start, "tar": buf.getvalue()}


def test_merge_offsets_frames_and_ids(tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    chunks = [_chunk(tmp_path, 1, 300.0, [1, 4]), _chunk(tmp_path, 0, 0.0, [1, 2, 5])]  # out of order on purpose
    m = cloud.merge(job, chunks, fps=10, select_frames=8)
    t = dict(np.load(job / "tracks.npz"))
    person = t["track_id"] >= 0
    assert sorted(set(t["track_id"][person].tolist())) == [1, 2, 5, 7, 10]   # chunk 1's IDs start after chunk 0's max
    assert (t["track_id"][~person] == -1).all()                              # the ball keeps -1
    assert t["frame"].max() == 3001 and np.isclose(t["t"].max(), 300.0)      # 300 s * 10 fps offset
    f = dict(np.load(job / "features.npz"))
    assert f["track_id"].tolist() == [1, 2, 5, 7, 10] and f["crop_owner"].tolist() == [1, 2, 5, 7, 10]
    assert f["first"].tolist() == [0, 0, 0, 3000, 3000] and f["select_frames"].tolist() == [1, 3001]
    assert {p.name for p in (job / "crops").iterdir()} >= {"10.jpg", "10_torso.jpg", "7_torso.jpg"}
    assert {p.name for p in (job / "frames").iterdir()} == {"1.jpg", "3001.jpg"}
    assert m == {"tracks": 5, "crops": 5}
    dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                          str(job / "proxy.mp4")], capture_output=True, text=True).stdout
    assert abs(float(dur) - 2.0) < 0.2                                        # chunk proxies joined in order
    assert not list(job.glob(".chunk*")) and not list(job.glob(".proxy*"))
    assert json.loads((job / "numbers.json").read_text()) == {"1": {"number": "13", "votes": 2},
                                                              "7": {"number": "13", "votes": 2}}


def test_ensure_proxy_without_cloud(tmp_path):
    assert cloud.ensure_proxy(tmp_path) is False          # local job, never ingested
    (tmp_path / "proxy.mp4").write_bytes(b"x")
    assert cloud.ensure_proxy(tmp_path) is True           # already here: no download


def test_cloud_tracking_keeps_chunk_numbers(tmp_path, monkeypatch):
    """The chunks' numbers.json must survive the tracking stage's clean-up and reach the identities stage."""
    from portalcut import db, identity, pipeline
    monkeypatch.setattr(db, "DATA_DIR", tmp_path)
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "portalcut.db")
    db.init()
    job = tmp_path / "j1"
    job.mkdir()
    (job / "source.mp4").write_bytes(b"")
    (job / "numbers.json").write_text("{}")  # stale, from an earlier run
    db.create("j1", "g.mp4")
    db.update("j1", meta={"config": {"cloud": True}})

    def fake_run(src, job_dir, config, on_progress):
        (job_dir / "numbers.json").write_text(json.dumps({"3": {"number": "13"}}))
        return {"proxy": {"width": 64, "height": 36, "duration_sec": 1.0}, "numbers": {"read": 1},
                "tracking": {}, "features": {}, "cloud": {}}

    seen = {}
    monkeypatch.setattr(cloud, "run", fake_run)
    monkeypatch.setattr(cloud, "ensure_proxy", lambda d: True)
    monkeypatch.setattr(identity, "build", lambda d: seen.setdefault("numbers", json.loads((d / "numbers.json").read_text())))
    monkeypatch.setattr(pipeline, "STAGES", ("tracking", "features", "numbers", "identities"))
    pipeline.run("j1", job)
    assert seen["numbers"] == {"3": {"number": "13"}}
    assert db.get("j1")["meta"]["numbers"] == {"read": 1}


def test_uploads_default_to_cloud_when_available(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from portalcut import app as app_mod
    from portalcut import db, ingest
    monkeypatch.setattr(db, "DATA_DIR", tmp_path)
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "portalcut.db")
    monkeypatch.setattr(ingest, "run", lambda *a: None)  # settings only; no processing
    db.init()
    client = TestClient(app_mod.app)
    up = lambda q="": client.post(f"/api/jobs?filename=g.mp4{q}", content=b"x").json()["meta"]["config"]["cloud"]
    assert up() is False                                     # Modal not set up
    monkeypatch.setattr(cloud, "available", lambda: True)
    assert up() is True and up("&cloud=false") is False      # set up: on by default, still switchable


def test_fill_seeds_runner_keeps_seeds_in_their_chunk(tmp_path, monkeypatch):
    assert cloud.fill_seeds_runner(tmp_path, 64, 36, 10) is None  # local job: seeds run here
    (tmp_path / "cloud.json").write_text(json.dumps({"proxies": ["a.mp4", "b.mp4"], "chunk_frames": 3000}))
    calls = []

    class Fn:
        def starmap(self, args):
            calls.extend(args)
            return [[[1, 2, 3, 4]] for _ in args]

    monkeypatch.setattr(cloud.modal.Function, "from_name", lambda app, name: Fn())
    run = cloud.fill_seeds_runner(tmp_path, 64, 36, 10)
    box = np.float32([0, 0, 5, 5])
    out = run([{"frame": 2995, "direction": "forward", "limit": 20, "box": box},     # 4 frames left in chunk 0
               {"frame": 3002, "direction": "backward", "limit": 20, "box": box}])   # 2 frames back in chunk 1
    assert [(c[0], c[1], c[5]["frame"], c[5]["limit"]) for c in calls] == [("a.mp4", 0, 2995, 4),
                                                                           ("b.mp4", 3000, 3002, 2)]
    assert out[0][0].tolist() == [1, 2, 3, 4]
