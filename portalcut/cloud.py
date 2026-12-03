"""Run the heavy stages on Modal GPUs, one container per chunk of the game, all at once.

Each chunk container decodes its stretch of the source video to a small proxy, detects and tracks people, and
cuts crops and re-ID features: the same code as a local run, on a chunk. The Mac then merges the chunks (frame
numbers and track IDs offset into one numbering) and runs the cheap global stages: jersey numbers, identities.
A track is split where two chunks meet; identity linking joins the pieces like any other gap.

    uv run modal deploy portalcut/cloud.py     # once, and after changing this file or its dependencies

Needs `uv run modal setup` once on the machine. The source video is uploaded to the Modal volume
"portalcut-videos" (skipped when the same name and size is already there).
"""

import io
import json
import os
import shutil
import subprocess
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal
import numpy as np

APP_NAME = "portalcut"
CHUNK_SECONDS = 300      # 2-hour game -> 24 containers; shorter chunks finish sooner but split more tracks
GPU = "L4"
# Modal's starter plan runs at most 10 GPUs at once per workspace; past that, calls queue. These caps keep both
# functions inside it together (raise them on a bigger plan): a 2-hour game's 24 chunks run in 3 waves of 8.
MAX_CHUNK_GPUS = 8
MAX_SAM2_GPUS = 2       # each container loads SAM 2 once and works through ~10 gap fills
DETECT_BATCH = 32        # frames per detector call on the GPU (8 locally)

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("portalcut-videos", create_if_missing=True)


def _download_models() -> None:
    """Bake model weights into the image, so containers don't download them on every start."""
    from rfdetr import RFDETRMedium

    from portalcut import reid
    RFDETRMedium()
    reid._load_embedder()
    from transformers import Sam2VideoModel, Sam2VideoProcessor

    from portalcut import gapfill
    Sam2VideoProcessor.from_pretrained(gapfill.CKPT)
    Sam2VideoModel.from_pretrained(gapfill.CKPT)


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
    .uv_sync()
    .add_local_python_source("portalcut", copy=True)
    .run_function(_download_models)
)


def _probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height:format=duration", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    d = json.loads(out)
    s = d["streams"][0]
    return {"width": int(s["width"]), "height": int(s["height"]), "duration_sec": float(d["format"]["duration"])}


def make_chunk_proxy(src: Path, dst: Path, start: float, seconds: float, fps: float, height: int) -> None:
    """Decode one stretch of the source once, straight to `fps` frames at `height` (the only frames used later)."""
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{seconds:.3f}", "-i", str(src),
                    "-vf", f"fps={fps},scale=-2:'min({height},ih)'", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "23", "-g", str(int(2 * fps)), "-pix_fmt", "yuv420p", "-an", str(dst)], check=True)


@app.function(image=image, gpu=GPU, cpu=8.0, memory=16384, volumes={"/vol": volume}, timeout=1800,
              max_containers=MAX_CHUNK_GPUS,
              secrets=[modal.Secret.from_name("portalcut-anthropic")])
def process_chunk(video: str, index: int, start: float, seconds: float, config: dict, job_key: str = "",
                  budget: float = 0.0) -> dict:
    """One chunk: proxy (kept on the volume, not returned), tracking, features, and jersey numbers within `budget`."""
    from portalcut import events, jersey, reid, track
    from portalcut.config import Config, parse_params
    from portalcut.detect import RFDETRDetector

    cfg = Config.from_dict(config)
    t0 = time.time()
    work = Path(f"/tmp/chunk{index}")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    proxy = work / "proxy.mp4"
    make_chunk_proxy(Path("/vol") / video, proxy, start, seconds, cfg.detect_fps, cfg.proxy_height)
    p = _probe(proxy)
    t_proxy = time.time() - t0

    track.BATCH = DETECT_BATCH
    res = track.track(proxy, p["width"], p["height"], p["duration_sec"], cfg.detect_fps,
                      detector=RFDETRDetector(cfg.person_conf, cfg.ball_conf), tracker=cfg.tracker,
                      lost_seconds=cfg.lost_seconds, tracker_params=parse_params(cfg.tracker_params))
    track.save(res["rows"], work / "tracks.npz")
    t_track = time.time() - t0 - t_proxy
    feats = reid.build_features(work, p["width"], p["height"], cfg.detect_fps)
    t_feat = time.time() - t0 - t_proxy - t_track

    numbers = None
    if cfg.jersey_numbers and budget > 0 and events.api_key_present() and (work / "features.npz").exists():
        sel = reid.Selection(work)
        tids = [int(t) for t, n in zip(sel.tids, sel.n) if n >= reid.MIN_TRACK_LEN]
        numbers = jersey.read_numbers(work, tids, budget=budget)
    t_num = time.time() - t0 - t_proxy - t_track - t_feat

    if job_key:  # the proxy stays in the cloud; the Mac fetches it after the job is ready
        dst = Path("/vol") / proxy_path(job_key, index)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(proxy, dst)
        volume.commit()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:  # what the merge needs: small files only
        for name in ("tracks.npz", "features.npz", "numbers.json", "crops", "frames"):
            if (work / name).exists():
                tar.add(work / name, arcname=name)
    return {"index": index, "start": start, "proxy": p, "tracking": res["stats"], "features": feats,
            "numbers": numbers,
            "seconds": {"proxy": round(t_proxy, 1), "tracking": round(t_track, 1), "features": round(t_feat, 1),
                        "numbers": round(t_num, 1)},
            "tar": buf.getvalue()}


@app.function(image=image, gpu=GPU, volumes={"/vol": volume}, timeout=600, max_containers=MAX_SAM2_GPUS)
def sam2_seed(proxy: str, start_frame: int, w: int, h: int, fps: float, seed: dict) -> list[list[float]]:
    """One SAM 2 gap fill (gapfill.run_seed) on one chunk's proxy; `seed` frame numbers are the whole game's."""
    from portalcut import gapfill
    s = seed | {"frame": seed["frame"] - start_frame, "box": np.array(seed["box"], np.float32)}
    return [b.tolist() for b in gapfill.run_seed(Path("/vol") / proxy, w, h, s, fps)]


def fill_seeds_runner(job_dir: Path, w: int, h: int, fps: float):
    """For gapfill.fill: run every seed at once on Modal, reading the chunk proxies on the volume.
    None for a job processed locally (no cloud.json): those seeds run on this machine."""
    info = Path(job_dir) / "cloud.json"
    if not info.exists():
        return None
    d = json.loads(info.read_text())
    proxies, cf = d["proxies"], int(d.get("chunk_frames", CHUNK_SECONDS * fps))

    def run(seeds: list[dict]) -> list[list[np.ndarray]]:
        args = []
        for s in seeds:
            i = min(s["frame"] // cf, len(proxies) - 1)
            lo, hi = i * cf, (i + 1) * cf - 1  # a seed stays inside its chunk: tracks are split there anyway
            room = hi - s["frame"] if s["direction"] == "forward" else s["frame"] - lo
            args.append((proxies[i], lo, w, h, fps, {"frame": int(s["frame"]), "direction": s["direction"],
                                                     "limit": int(max(0, min(s["limit"], room))),
                                                     "box": [float(v) for v in s["box"]]}))
        fn = modal.Function.from_name(APP_NAME, "sam2_seed")
        return [[np.array(b, np.float32) for b in r] for r in fn.starmap(args)]  # results in seed order

    return run


def proxy_path(job_key: str, index: int) -> str:
    return f"proxies/{job_key}/{index:03d}.mp4"


# ---------- local side ----------

def chunk_spans(duration: float, chunk: float = CHUNK_SECONDS) -> list[tuple[float, float]]:
    """(start, seconds) per chunk. Starts are whole seconds, so frame numbers line up at any sample rate."""
    out, s = [], 0
    while s < duration - 0.5:
        out.append((float(s), float(min(chunk, duration - s))))
        s += int(chunk)
    return out


def available() -> bool:
    """True when this machine can call Modal (`modal setup` was run, or a token is in the environment)."""
    return (Path.home() / ".modal.toml").exists() or bool(os.environ.get("MODAL_TOKEN_ID"))


def upload(src: Path) -> str:
    """Put the source video on the volume once; returns its name there."""
    src = Path(src).resolve()  # batch links source.mp4 to the real file: name it after the original
    name = f"{src.stem}_{src.stat().st_size}{src.suffix.lower()}"
    try:
        if any(e.path == name for e in volume.listdir("/")):
            return name
    except Exception:
        pass
    with volume.batch_upload() as batch:
        batch.put_file(str(src), name)
    return name


def merge(job_dir: Path, chunks: list[dict], fps: float, select_frames: int) -> dict:
    """Unpack chunk results into one job folder: frames and track IDs offset so they are unique and in order."""
    job_dir = Path(job_dir)
    (job_dir / "crops").mkdir(exist_ok=True)
    (job_dir / "frames").mkdir(exist_ok=True)
    tracks, feats, numbers = [], [], {}
    tid_off = 0
    for c in sorted(chunks, key=lambda c: c["index"]):
        part = job_dir / f".chunk{c['index']}"
        shutil.rmtree(part, ignore_errors=True)
        with tarfile.open(fileobj=io.BytesIO(c["tar"])) as tar:
            tar.extractall(part, filter="data")
        f_off = int(round(c["start"] * fps))
        t = dict(np.load(part / "tracks.npz"))
        t["frame"] = t["frame"] + f_off
        t["t"] = t["t"] + np.float32(c["start"])
        person = t["track_id"] >= 0
        t["track_id"] = np.where(person, t["track_id"] + tid_off, t["track_id"])
        tracks.append(t)
        if (part / "features.npz").exists():
            f = dict(np.load(part / "features.npz"))
            for k in ("track_id", "crop_owner"):
                f[k] = f[k] + tid_off
            for k in ("first", "last", "select_frames"):
                f[k] = f[k] + f_off
            feats.append(f)
        for img in (part / "crops").glob("*.jpg") if (part / "crops").exists() else []:
            tid, _, rest = img.stem.partition("_")
            img.rename(job_dir / "crops" / f"{int(tid) + tid_off}{'_' + rest if rest else ''}.jpg")
        for img in (part / "frames").glob("*.jpg") if (part / "frames").exists() else []:
            img.rename(job_dir / "frames" / f"{int(img.stem) + f_off}.jpg")
        if (part / "numbers.json").exists():
            for k, v in json.loads((part / "numbers.json").read_text()).items():
                numbers[str(int(k) + tid_off)] = v
        if (part / "proxy.mp4").exists():  # older chunk results carried the proxy along
            (part / "proxy.mp4").rename(job_dir / f".proxy{c['index']:03d}.mp4")
        ids = t["track_id"][person]
        tid_off = int(ids.max()) + 1 if len(ids) else tid_off

    merged = {k: np.concatenate([t[k] for t in tracks]) for k in tracks[0]}
    np.savez_compressed(job_dir / "tracks.npz", **merged)
    if feats:
        f = {k: np.concatenate([x[k] for x in feats]) for k in feats[0]}
        sel = f["select_frames"]
        f["select_frames"] = sel[np.linspace(0, len(sel) - 1, min(select_frames, len(sel))).round().astype(int)] \
            if len(sel) else sel
        np.savez_compressed(job_dir / "features.npz", **f)
    if numbers:
        (job_dir / "numbers.json").write_text(json.dumps(numbers, indent=1))
    parts = sorted(job_dir.glob(".proxy*.mp4"))
    if parts:
        _concat(parts, job_dir / "proxy.mp4")
        for x in parts:
            x.unlink()
    for c in chunks:
        shutil.rmtree(job_dir / f".chunk{c['index']}", ignore_errors=True)
    return {"tracks": int(len(np.unique(merged["track_id"][merged["track_id"] >= 0]))),
            "crops": int(sum(len(x["crop_owner"]) for x in feats))}


def _concat(parts: list[Path], dst: Path) -> None:
    lst = dst.with_suffix(".txt")
    lst.write_text("".join(f"file '{p.resolve()}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                    str(dst)], check=True)
    lst.unlink()


_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def ensure_proxy(job_dir: Path) -> bool:
    """Make sure job_dir/proxy.mp4 exists, downloading a cloud job's chunk proxies if needed (once, thread-safe).
    Returns False if the job has no proxy and none in the cloud."""
    job_dir = Path(job_dir)
    with _locks_guard:
        lock = _locks.setdefault(str(job_dir.resolve()), threading.Lock())
    with lock:
        if (job_dir / "proxy.mp4").exists():
            return True
        info = job_dir / "cloud.json"
        if not info.exists():
            return False
        paths = json.loads(info.read_text())["proxies"]
        tmp = job_dir / ".proxy_dl"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()

        def get(i_path):
            i, path = i_path
            out = tmp / f"{i:03d}.mp4"
            with open(out, "wb") as f:
                for blob in volume.read_file(path):
                    f.write(blob)
            return out

        with ThreadPoolExecutor(8) as pool:
            parts = list(pool.map(get, enumerate(paths)))
        _concat(parts, tmp / "proxy.mp4")
        os.replace(tmp / "proxy.mp4", job_dir / "proxy.mp4")
        shutil.rmtree(tmp, ignore_errors=True)
        return True


def run(src: Path, job_dir: Path, config: dict, on_progress=lambda p: None) -> dict:
    """Upload, process every chunk on Modal in parallel, merge into job_dir. Returns timing and stage stats."""
    from portalcut import reid
    from portalcut.config import Config

    cfg = Config.from_dict(config)
    t0 = time.time()
    duration = _probe(src)["duration_sec"]
    name = upload(Path(src))
    t_upload = time.time() - t0
    fn = modal.Function.from_name(APP_NAME, "process_chunk")
    spans = chunk_spans(duration)
    job_key = f"{Path(job_dir).name}_{int(time.time())}"
    budget = 1.0 / len(spans)  # the $1 jersey-reading cap, shared by the chunks
    results = []
    with ThreadPoolExecutor(len(spans)) as pool:
        futs = [pool.submit(fn.remote, name, i, s, n, cfg.to_dict(), job_key, budget)
                for i, (s, n) in enumerate(spans)]
        for fut in futs:
            results.append(fut.result())
            on_progress(len(results) / len(spans))
    t_gpu = time.time() - t0 - t_upload
    m = merge(job_dir, results, cfg.detect_fps, reid.SELECT_FRAMES)
    (Path(job_dir) / "cloud.json").write_text(json.dumps(
        {"proxies": [proxy_path(job_key, r["index"]) for r in sorted(results, key=lambda r: r["index"])],
         "chunk_frames": int(CHUNK_SECONDS * cfg.detect_fps)}))
    stats = [r["tracking"] for r in results]
    nums = [r["numbers"] for r in results if r.get("numbers")]
    return {
        "proxy": results[0]["proxy"] | {"duration_sec": round(sum(r["proxy"]["duration_sec"] for r in results), 3),
                                        "fps": cfg.detect_fps},
        "numbers": {k: round(sum(n[k] for n in nums), 4) for k in ("read", "skipped_over_budget", "cost_usd",
                                                                   "api_calls", "cached_calls")} if nums else None,
        "tracking": stats[0] | {"frames": sum(s["frames"] for s in stats), "tracks": m["tracks"],
                                "chunks": len(results), "gpu": GPU,
                                "seconds": round(t_gpu, 1), "x_realtime": round(t_gpu / max(duration, 1e-6), 3)},
        "features": {"tracks": m["tracks"], "crops": m["crops"]},
        "cloud": {"upload_seconds": round(t_upload, 1), "chunks_seconds": round(t_gpu, 1),
                  "merge_seconds": round(time.time() - t0 - t_upload - t_gpu, 1),
                  "per_chunk": [r["seconds"] for r in results]},
    }
