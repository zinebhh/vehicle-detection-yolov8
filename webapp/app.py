"""
Site web : importer des vidéos (et des poids .pt), lancer la détection YOLOv8 et exporter
la vidéo annotée + les documents (CSV, JSON, rapport HTML/PDF, ZIP).

Lancement :  python webapp/app.py      puis ouvrir  http://localhost:5000
"""
import io
import json
import queue as _q
import shutil
import threading
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from flask import Flask, Response, abort, jsonify, render_template, request, send_file
from werkzeug.utils import secure_filename

import detector

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
JOBS_DIR, MODELS_DIR, RUNS_DIR = BASE / "jobs", BASE / "models", ROOT / "runs"
for d in (JOBS_DIR, MODELS_DIR, RUNS_DIR):
    d.mkdir(exist_ok=True)

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BUILTIN_MODELS = ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"]
EXPORT_FILES = ["video_annote.mp4", "image_annote.jpg", "comptage.csv", "vehicules.csv",
                "rapport.json", "rapport.html", "rapport.pdf", "heatmap.png",
                "trajectoires.png"]
TRAIN_EXT = {".png", ".jpg", ".csv", ".json", ".yaml", ".pt"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024**3
pool = ThreadPoolExecutor(max_workers=1)
JOBS, LOCK = {}, threading.Lock()
STREAMS = {}


# ------------------------------------------------------------------ persistance
def save(job):
    (JOBS_DIR / job["id"] / "job.json").write_text(
        json.dumps(job, ensure_ascii=False, indent=1, default=detector.json_default),
        encoding="utf-8")


def load_jobs():
    for f in JOBS_DIR.glob("*/job.json"):
        try:
            j = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if j["status"] in ("queued", "running"):
            j["status"] = "error"
            j["error"] = "Interrompu par redémarrage du serveur"
            JOBS[j["id"]] = j
            save(j)
            continue
        j.pop("cancel", None)
        JOBS[j["id"]] = j


def public(job):
    return {k: v for k, v in job.items() if k != "cancel"}


def available_models():
    out = []
    for p in sorted(RUNS_DIR.glob("*/weights/*.pt")):
        out.append({"id": p.relative_to(ROOT).as_posix(),
                    "label": f"Fine-tuné · {p.parent.parent.name}/{p.name}"})
    for p in sorted(MODELS_DIR.glob("*.pt")):
        out.append({"id": p.relative_to(ROOT).as_posix(), "label": f"Importé · {p.name}"})
    out += [{"id": m, "label": f"COCO pré-entraîné · {m}"} for m in BUILTIN_MODELS]
    return out


# ------------------------------------------------------------------ SSE helpers
def _push(job_id, data):
    for q in list(STREAMS.get(job_id, [])):
        try:
            q.put_nowait(data)
        except _q.Full:
            pass


# ------------------------------------------------------------------ traitement
def process(job_id):
    job = JOBS[job_id]
    jdir = JOBS_DIR / job_id

    def _push_status():
        _push(job_id, public(job))

    if job["cancel"]:
        job.update(status="cancelled")
        save(job)
        _push_status()
        return

    job.update(status="running", started=time.time(), phase="initialisation")
    save(job)
    _push_status()

    def progress(done, total, counts):
        job.update(frame=done, total_frames=total, counts=counts,
                   progress=round(done / total, 4) if total else 0,
                   phase="traitement" if done > 0 else "initialisation")
        _push_status()
        if done % 50 == 0:
            save(job)

    try:
        p = job["params"]
        weights = ROOT / job["weights"] if "/" in job["weights"] else job["weights"]
        src = jdir / job["source_file"]
        suffix = Path(job["source_file"]).suffix.lower()

        if suffix in IMAGE_EXT:
            report = detector.run_image(
                src, jdir, weights, conf=p["conf"], iou=p["iou"],
                imgsz=p["imgsz"], device=p["device"] or None,
            )
        else:
            report = detector.run(
                src, jdir, weights,
                conf=p["conf"], iou=p["iou"], imgsz=p["imgsz"],
                line=p["line"], tracker=p["tracker"],
                device=p["device"] or None,
                progress=progress, should_stop=lambda: job["cancel"],
                direction=p.get("direction", "both"),
                roi=p.get("roi"), overlay=p.get("overlay", "full"),
            )

        job.update(
            status="done", progress=1.0, report=report, phase="done",
            counts=report["comptage"]["par_classe"],
            files=[f for f in EXPORT_FILES if (jdir / f).exists()],
            finished=time.time(),
        )
    except detector.Cancelled:
        job.update(status="cancelled", phase="cancelled")
    except Exception as e:  # noqa: BLE001
        job.update(status="error", error=f"{type(e).__name__}: {e}", phase="error")
    finally:
        (jdir / "_raw.mp4").unlink(missing_ok=True)
        (jdir / "_tracker.yaml").unlink(missing_ok=True)
        save(job)
        _push_status()


# ------------------------------------------------------------------ pages
@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/models")
def api_models():
    return jsonify(available_models())


@app.post("/api/models")
def api_upload_model():
    f = request.files.get("weights")
    if not f or not f.filename.lower().endswith(".pt"):
        return jsonify(error="Fichier .pt requis."), 400
    f.save(MODELS_DIR / secure_filename(f.filename))
    return jsonify(available_models())


@app.post("/api/jobs")
def api_create_job():
    v = request.files.get("video")
    if not v:
        return jsonify(error="Fichier requis."), 400
    suffix = Path(v.filename).suffix.lower()
    if suffix not in VIDEO_EXT | IMAGE_EXT:
        return jsonify(error="Vidéo ou image requise (" +
                       ", ".join(sorted(VIDEO_EXT | IMAGE_EXT)) + ")."), 400

    weights = request.form.get("weights", "yolov8s.pt")
    if weights not in {m["id"] for m in available_models()}:
        return jsonify(error="Modèle inconnu."), 400

    roi = None
    roi_raw = request.form.get("roi")
    if roi_raw:
        try:
            pts = json.loads(roi_raw)
            if (isinstance(pts, list) and len(pts) >= 3 and
                    all(isinstance(p, list) and len(p) == 2 and
                        0 <= p[0] <= 1 and 0 <= p[1] <= 1 for p in pts)):
                roi = [[float(p[0]), float(p[1])] for p in pts]
            else:
                return jsonify(error="ROI invalide (min. 3 points dans [0,1])."), 400
        except (json.JSONDecodeError, TypeError):
            return jsonify(error="ROI invalide."), 400

    try:
        params = {
            "conf": min(max(float(request.form.get("conf", 0.35)), 0.01), 0.95),
            "iou": min(max(float(request.form.get("iou", 0.5)), 0.1), 0.95),
            "imgsz": int(request.form.get("imgsz", 640)),
            "line": min(max(float(request.form.get("line", 0.55)), 0.05), 0.95),
            "tracker": request.form.get("tracker", "bytetrack.yaml"),
            "device": request.form.get("device", "").strip(),
            "direction": request.form.get("direction", "both"),
            "overlay": request.form.get("overlay", "full"),
            "roi": roi,
        }
    except ValueError:
        return jsonify(error="Paramètres invalides."), 400

    if params["direction"] not in ("both", "descendant", "montant"):
        return jsonify(error="Sens invalide."), 400
    if params["overlay"] not in ("full", "light", "none"):
        return jsonify(error="Overlay invalide."), 400
    if params["tracker"] not in ("bytetrack.yaml", "botsort.yaml"):
        return jsonify(error="Tracker invalide."), 400
    if params["imgsz"] not in (320, 480, 640, 960, 1280):
        return jsonify(error="Taille d'image invalide."), 400
    if (params["device"] and params["device"] not in ("cpu", "mps")
            and not params["device"].replace(",", "").isdigit()):
        return jsonify(error="Device invalide (cpu, 0, 0,1…)."), 400

    jid = uuid.uuid4().hex[:12]
    jdir = JOBS_DIR / jid
    jdir.mkdir()
    src = "source" + suffix
    v.save(jdir / src)

    job = {
        "id": jid,
        "video_name": secure_filename(v.filename) or src,
        "source_file": src,
        "kind": "image" if suffix in IMAGE_EXT else "video",
        "weights": weights,
        "params": params,
        "status": "queued",
        "progress": 0,
        "frame": 0,
        "total_frames": 0,
        "counts": {},
        "created": time.time(),
        "cancel": False,
        "files": [],
    }
    with LOCK:
        JOBS[jid] = job
    save(job)
    pool.submit(process, jid)
    return jsonify(public(job)), 201


@app.get("/api/jobs")
def api_jobs():
    jobs = sorted(JOBS.values(), key=lambda j: -j["created"])
    queued = [j["id"] for j in jobs if j["status"] == "queued"]
    out = []
    for j in jobs:
        d = public(j)
        if j["status"] == "queued":
            d["queue_pos"] = queued.index(j["id"]) + 1
            d["queue_total"] = len(queued)
        out.append(d)
    return jsonify(out)


def get_job(jid):
    job = JOBS.get(jid)
    if not job:
        abort(404)
    return job


@app.get("/api/jobs/<jid>/stream")
def api_stream(jid):
    job = get_job(jid)
    q = _q.Queue(maxsize=64)
    STREAMS.setdefault(jid, []).append(q)

    def gen():
        try:
            yield f"data: {json.dumps(public(job), default=detector.json_default)}\n\n"
            if job["status"] in ("done", "error", "cancelled"):
                return
            while True:
                try:
                    data = q.get(timeout=15)
                    yield f"data: {json.dumps(data, default=detector.json_default)}\n\n"
                    if data.get("status") in ("done", "error", "cancelled"):
                        break
                except _q.Empty:
                    yield ": keepalive\n\n"
        finally:
            if jid in STREAMS and q in STREAMS[jid]:
                STREAMS[jid].remove(q)
                if not STREAMS[jid]:
                    STREAMS.pop(jid, None)

    return Response(gen(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/jobs/<jid>/cancel")
def api_cancel(jid):
    get_job(jid)["cancel"] = True
    return jsonify(ok=True)


@app.post("/api/jobs/<jid>/truth")
def api_truth(jid):
    job = get_job(jid)
    data = request.get_json(silent=True) or {}
    if "reel" not in data:
        return jsonify(error="Champ 'reel' requis."), 400
    try:
        job["verite"] = max(0, int(data["reel"]))
    except (TypeError, ValueError):
        return jsonify(error="Nombre entier requis."), 400
    save(job)
    return jsonify(ok=True)


@app.delete("/api/jobs/<jid>")
def api_delete(jid):
    job = get_job(jid)
    if job["status"] in ("queued", "running"):
        return jsonify(error="Annulez d'abord la tâche."), 409
    shutil.rmtree(JOBS_DIR / jid, ignore_errors=True)
    JOBS.pop(jid, None)
    return jsonify(ok=True)


@app.get("/api/jobs/<jid>/files/<name>")
def api_file(jid, name):
    get_job(jid)
    if name not in EXPORT_FILES and not name.startswith("source."):
        abort(404)
    path = JOBS_DIR / jid / name
    if not path.exists():
        abort(404)
    return send_file(path, as_attachment=request.args.get("download") == "1",
                     download_name=f"{Path(JOBS[jid]['video_name']).stem}_{name}",
                     conditional=True, max_age=3600)


@app.get("/api/jobs/<jid>/bundle.zip")
def api_bundle(jid):
    job = get_job(jid)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for n in EXPORT_FILES:
            if (JOBS_DIR / jid / n).exists():
                z.write(JOBS_DIR / jid / n, n)
    buf.seek(0)
    return send_file(buf, mimetype="application/zip", as_attachment=True,
                     download_name=f"{Path(job['video_name']).stem}_resultats.zip")


@app.get("/api/training")
def api_training():
    files = []
    for p in sorted(RUNS_DIR.rglob("*")):
        if (p.is_file() and p.suffix.lower() in TRAIN_EXT
                and len(p.relative_to(RUNS_DIR).parts) <= 3):
            files.append({
                "path": p.relative_to(RUNS_DIR).as_posix(),
                "size": p.stat().st_size,
                "kind": "image" if p.suffix.lower() in (".png", ".jpg")
                        else p.suffix.lower()[1:],
            })
    ev = RUNS_DIR / "evaluation.json"
    evaluation = json.loads(ev.read_text(encoding="utf-8")) if ev.exists() else None
    return jsonify(files=files, evaluation=evaluation)


@app.get("/api/training/<path:rel>")
def api_training_file(rel):
    p = (RUNS_DIR / rel).resolve()
    if (not p.is_relative_to(RUNS_DIR.resolve()) or not p.is_file()
            or p.suffix.lower() not in TRAIN_EXT):
        abort(404)
    return send_file(p, as_attachment=request.args.get("download") == "1", conditional=True)


load_jobs()

if __name__ == "__main__":
    import os
    app.run(host=os.environ.get("HOST", "127.0.0.1"),
            port=int(os.environ.get("PORT", 5000)), threaded=True)