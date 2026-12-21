"""
Moteur de détection pour le site web : YOLOv8 + ByteTrack + comptage par ligne virtuelle
ou zone ROI polygonale.

Améliorations :
  - ROI polygone : comptage UNIQUEMENT à l'entrée dans la zone (1 véhicule = 1 comptage)
  - Estimation de la vitesse (km/h) par véhicule
  - Vote majoritaire de la classe par véhicule
  - Heatmap améliorée + flowmap des trajectoires
  - Métriques de qualité tracking (id_switches, fragmentation)
  - Rapport HTML autonome (SVG inline + heatmap en base64)
  - Rapport PDF automatique via reportlab (100% Python, aucune dépendance native)
  - Support images uniques (run_image)
  - Ré-encodage H.264 pour lecture navigateur
  - Sérialisation JSON sûre pour les types NumPy (float32, int64...)
"""
import base64
import csv
import html
import json
import math
import os
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

VEHICLES = {"car", "motorcycle", "bus", "truck"}
COLORS = {"car": (255, 200, 40), "motorcycle": (60, 180, 255),
          "bus": (200, 90, 255), "truck": (90, 90, 255)}

ROAD_WIDTH_M = float(os.environ.get("ROAD_WIDTH_M", "7.0"))


class Cancelled(Exception):
    pass


def json_default(o):
    """Sérialise les types NumPy (float32, int64, ndarray...) en types Python natifs."""
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def vehicle_class_ids(names):
    return [int(i) for i, n in names.items() if n in VEHICLES]


def _ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def to_h264(src: Path, dst: Path) -> bool:
    exe = _ffmpeg_exe()
    if exe:
        r = subprocess.run(
            [exe, "-y", "-i", str(src), "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-preset", "veryfast", "-crf", "23", "-movflags", "+faststart",
             "-an", str(dst)],
            capture_output=True,
        )
        if r.returncode == 0:
            src.unlink(missing_ok=True)
            return True
    shutil.move(str(src), str(dst))
    return False


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) +
                       (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-6)


def make_tracker_cfg(name, out_dir, conf, fps):
    import re
    from ultralytics.utils import ROOT
    txt = (ROOT / "cfg" / "trackers" / name).read_text(encoding="utf-8")
    vals = dict(track_high_thresh=conf, track_low_thresh=min(0.1, conf),
                new_track_thresh=max(conf, 0.25),
                track_buffer=int(min(max(fps * 2, 30), 120)), match_thresh=0.9)
    for k, v in vals.items():
        if re.search(rf"^{k}\s*:", txt, flags=re.M):
            txt = re.sub(rf"^{k}\s*:.*$", f"{k}: {v}", txt, flags=re.M)
        else:
            txt += f"\n{k}: {v}\n"
    p = Path(out_dir) / "_tracker.yaml"
    p.write_text(txt, encoding="utf-8")
    return p


def save_heatmap(heat, bg, path):
    h = cv2.GaussianBlur(heat, (0, 0), 5)
    h = (255 * h / max(float(h.max()), 1e-6)).astype(np.uint8)
    H4, W4 = h.shape
    up = cv2.resize(h, (bg.shape[1], bg.shape[0]))
    col = cv2.applyColorMap(up, cv2.COLORMAP_TURBO)
    mask = (up > 15)[..., None]
    out = np.where(mask, cv2.addWeighted(bg, 0.45, col, 0.55, 0),
                   (bg * 0.55).astype(np.uint8))

    hot, tmp = [], h.copy()
    rad = max(H4, W4) // 8
    for _ in range(3):
        idx = int(np.argmax(tmp))
        y, x = divmod(idx, W4)
        if int(tmp[y, x]) < 40:
            break
        hot.append((int(x * 4), int(y * 4), int(tmp[y, x])))
        cv2.circle(tmp, (x, y), rad, 0, -1)
    for i, (x, y, v) in enumerate(hot, 1):
        cv2.circle(out, (x, y), 28, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.circle(out, (x, y), 28, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(out, f"#{i}", (x - 14, y + 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)

    bar_w, bar_h = 220, 18
    x0, y0 = out.shape[1] - bar_w - 20, out.shape[0] - bar_h - 42
    cv2.rectangle(out, (x0 - 10, y0 - 26), (x0 + bar_w + 10, y0 + bar_h + 10),
                  (0, 0, 0), -1)
    cv2.putText(out, "Densité de passages", (x0, y0 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    grad = cv2.applyColorMap(
        np.linspace(0, 255, bar_w).astype(np.uint8).reshape(1, -1),
        cv2.COLORMAP_TURBO)
    out[y0:y0 + bar_h, x0:x0 + bar_w] = grad[0]
    cv2.putText(out, "faible", (x0, y0 + bar_h + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(out, "élevée", (x0 + bar_w - 50, y0 + bar_h + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)

    ok, buf = cv2.imencode(".png", out)
    if ok:
        Path(path).write_bytes(buf.tobytes())
    return hot


def save_trajectories(trails, bg, track_dir, path):
    if bg is None:
        return
    out = (bg * 0.35).astype(np.uint8)
    for tid, pts in trails.items():
        if len(pts) < 3:
            continue
        sens = track_dir.get(tid, "")
        color = (0, 230, 255) if sens == "montant" else (255, 100, 255)
        for i in range(1, len(pts)):
            alpha = max(0.2, i / len(pts))
            col = tuple(int(c * alpha) for c in color)
            cv2.line(out, pts[i - 1], pts[i], col, 2, cv2.LINE_AA)
        cv2.circle(out, pts[0], 4, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.putText(out, "Cyan: montant   Magenta: descendant",
                (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    ok, buf = cv2.imencode(".png", out)
    if ok:
        Path(path).write_bytes(buf.tobytes())


def _draw_box(frame, xyxy, label, color):
    x1, y1, x2, y2 = map(int, xyxy)
    L = max(8, min(x2 - x1, y2 - y1) // 4)
    for px, py, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1),
                           (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(frame, (px, py), (px + dx * L, py), color, 3, cv2.LINE_AA)
        cv2.line(frame, (px, py), (px, py + dy * L), color, 3, cv2.LINE_AA)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    ty = max(y1 - 6, th + 8)
    cv2.rectangle(frame, (x1, ty - th - 6), (x1 + tw + 10, ty + 4), color, -1)
    cv2.putText(frame, label, (x1 + 5, ty - 2), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (20, 20, 20), 1, cv2.LINE_AA)


def _draw_panel(frame, counts, fps):
    rows = [(n, counts.get(n, 0)) for n in sorted(VEHICLES)]
    h = 64 + 24 * len(rows)
    ov = frame.copy()
    cv2.rectangle(ov, (10, 10), (250, 10 + h), (25, 15, 10), -1)
    cv2.addWeighted(ov, 0.7, frame, 0.3, 0, frame)
    cv2.rectangle(frame, (10, 10), (14, 10 + h), (255, 200, 40), -1)
    cv2.putText(frame, "TOTAL", (26, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, str(sum(counts.values())), (26, 68),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"{fps:.0f} fps", (180, 34), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (160, 160, 160), 1, cv2.LINE_AA)
    for i, (n, v) in enumerate(rows):
        y = 94 + 24 * i
        cv2.circle(frame, (30, y - 5), 5, COLORS.get(n, (255, 255, 255)), -1, cv2.LINE_AA)
        cv2.putText(frame, f"{n}: {v}", (44, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (240, 240, 240), 1, cv2.LINE_AA)


# --------------------------------------------------------------------------
def run(source, out_dir, weights, conf=0.35, iou=0.5, imgsz=640, line=0.55,
        tracker="bytetrack.yaml", device=None, progress=None, should_stop=None,
        direction="both", roi=None, overlay="full"):
    from ultralytics import YOLO

    source, out_dir = Path(source), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if progress:
        progress(0, 0, {})  # signale "initialisation"

    model = YOLO(str(weights))
    names = model.names
    class_ids = vehicle_class_ids(names)

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError("Impossible d'ouvrir la vidéo (format non pris en charge ou fichier corrompu).")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap.release()

    raw = out_dir / "_raw.mp4"
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"),
                             src_fps, (W, H))
    line_y = int(H * line)

    roi_px = roi_inside_mask = roi_dilated = None
    if roi:
        roi_px = np.array([[int(x * W), int(y * H)] for x, y in roi], dtype=np.int32)
        b = max(6, int(min(W, H) * 0.015))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (b * 2, b * 2))
        roi_inside_mask = cv2.fillPoly(np.zeros((H, W), np.uint8), [roi_px], 255)
        roi_dilated = cv2.dilate(roi_inside_mask, k)

    import random
    random.seed(0)
    np.random.seed(0)
    try:
        import torch
        torch.manual_seed(0)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass
    tracker_cfg = make_tracker_cfg(tracker, out_dir, conf, src_fps)

    band = max(6, int(H * 0.015))
    min_hits = 3
    min_area = 0.0004 * W * H
    dedup_frames = max(3, int(src_fps * 0.5))

    side, pending = {}, {}
    trails = defaultdict(list)
    counted, recent = set(), []
    dups = 0
    votes = defaultdict(Counter)
    conf_sum, seen = defaultdict(float), defaultdict(int)
    first_f, last_f = {}, {}
    counts, directions = Counter(), Counter()
    events, track_dir = [], {}
    vitesses = []
    flash = 0
    heat = np.zeros((max(H // 4, 1), max(W // 4, 1)), np.float32)
    bg = None

    prev_boxes, last_seen = {}, {}
    id_switches = 0
    fragmented = set()

    t0, fps, t_prev, idx = time.time(), 0.0, time.time(), -1

    stream = model.track(
        source=str(source), stream=True, persist=True,
        tracker=str(tracker_cfg), conf=min(0.1, conf), iou=iou,
        imgsz=imgsz, device=device or None, classes=class_ids or None,
        half=False, verbose=False,
    )

    def _in_mask(cx, cy, mask):
        if cx < 0 or cy < 0 or cx >= W or cy >= H:
            return False
        return mask[int(cy), int(cx)] > 0

    try:
        for r in stream:
            idx += 1
            if should_stop and should_stop():
                raise Cancelled()
            frame = r.orig_img.copy()
            if bg is None:
                bg = frame.copy()

            if overlay != "none":
                ov = frame.copy()
                if roi_px is not None:
                    cv2.fillPoly(ov, [roi_px], (255, 255, 0))
                    cv2.addWeighted(ov, 0.15 if flash <= 0 else 0.45,
                                    frame, 0.85 if flash <= 0 else 0.55, 0, frame)
                    cv2.polylines(frame, [roi_px], True, (255, 255, 0), 2, cv2.LINE_AA)
                else:
                    cv2.line(ov, (0, line_y), (W, line_y), (255, 255, 0), 10)
                    cv2.addWeighted(ov, 0.25 if flash <= 0 else 0.6,
                                    frame, 0.75 if flash <= 0 else 0.4, 0, frame)
                    cv2.line(frame, (0, line_y), (W, line_y), (255, 255, 0),
                             2, cv2.LINE_AA)
                flash -= 1

            if r.boxes is not None and r.boxes.id is not None:
                boxes = r.boxes.xyxy.cpu().numpy()
                ids = r.boxes.id.int().cpu().tolist()
                clss = r.boxes.cls.int().cpu().tolist()
                confs = r.boxes.conf.cpu().tolist()

                current_tids = set(ids)
                for tid, bx in prev_boxes.items():
                    if tid in current_tids or idx - last_seen.get(tid, idx) > 10:
                        continue
                    for ntid, nbox in zip(ids, boxes):
                        if ntid == tid:
                            continue
                        if _iou(bx, nbox) > 0.6:
                            id_switches += 1
                            fragmented.add(tid)
                            break

                for box, tid, c, cf in zip(boxes, ids, clss, confs):
                    if (box[2] - box[0]) * (box[3] - box[1]) < min_area:
                        continue
                    name = names[c]
                    heat[min(int(box[3] / 4), heat.shape[0] - 1),
                         min(int((box[0] + box[2]) / 8), heat.shape[1] - 1)] += 1
                    votes[tid][name] += 1
                    conf_sum[tid] += float(cf)
                    seen[tid] += 1
                    first_f.setdefault(tid, idx)
                    last_f[tid] = idx
                    cx = float((box[0] + box[2]) / 2)
                    cy = float((box[1] + box[3]) / 2)
                    trails[tid] = (trails[tid] + [(int(cx), int(cy))])[-25:]

                    if roi_inside_mask is not None:
                        in_strict = _in_mask(cx, cy, roi_inside_mask)
                        in_loose = _in_mask(cx, cy, roi_dilated)
                        s_now = 1 if in_strict else (0 if in_loose else -1)
                    else:
                        s_now = 1 if cy > line_y + band else (
                            -1 if cy < line_y - band else 0)

                    if s_now:
                        ps = side.get(tid)
                        if ps and ps != s_now and tid not in counted and tid not in pending:
                            if roi_inside_mask is not None:
                                if s_now == 1 and ps == -1:
                                    pending[tid] = ("descendant", idx, box.copy())
                            else:
                                sens = "descendant" if s_now > 0 else "montant"
                                pending[tid] = (sens, idx, box.copy())
                        side[tid] = s_now

                    if tid in pending and seen[tid] >= min_hits:
                        sens, fi, bx = pending.pop(tid)
                        counted.add(tid)
                        if direction != "both" and sens != direction:
                            continue
                        if any(rs == sens and fi - ri <= dedup_frames
                               and _iou(rb, bx) > 0.5 for ri, rs, rb in recent):
                            dups += 1
                        else:
                            cls_name = votes[tid].most_common(1)[0][0]
                            counts[cls_name] += 1
                            directions[sens] += 1
                            track_dir[tid] = sens
                            recent.append((fi, sens, bx))
                            events.append({
                                "image": int(fi),
                                "temps_s": round(float(fi) / src_fps, 2),
                                "id": int(tid),
                                "classe": cls_name,
                                "sens": sens,
                            })
                            # --- vitesse ---
                            pts_track = trails[tid]
                            if len(pts_track) >= 2:
                                h_start = float(max(bx[3] - bx[1], 1))
                                scale_start = float(1.5 / h_start)
                                dx = float(pts_track[-1][0] - pts_track[0][0])
                                dy = float(pts_track[-1][1] - pts_track[0][1])
                                dist_px = float(math.hypot(dx, dy))
                                dist_m = float(dist_px * scale_start)
                                dt_s = float(max(seen[tid] / src_fps, 0.1))
                                v_kmh = float((dist_m / dt_s) * 3.6)
                                if 5.0 <= v_kmh <= 200.0:
                                    vitesses.append(round(float(v_kmh), 1))
                            flash = 6

                    if overlay != "none":
                        color = COLORS.get(name, (255, 255, 255))
                        pts = trails[tid]
                        for k in range(1, len(pts)):
                            cv2.line(frame, pts[k - 1], pts[k], color,
                                     max(1, k // 8), cv2.LINE_AA)
                        _draw_box(frame, box,
                                  f"#{tid} {votes[tid].most_common(1)[0][0]} {float(cf):.2f}",
                                  color)

                prev_boxes = dict(zip(ids, boxes))
                for tid in ids:
                    last_seen[tid] = idx

            now = time.time()
            inst = 1.0 / max(now - t_prev, 1e-6)
            fps = 0.9 * fps + 0.1 * inst if fps else inst
            t_prev = now
            if overlay == "full":
                _draw_panel(frame, counts, fps)
            writer.write(frame)
            if progress and idx % 5 == 0:
                progress(idx + 1, total, dict(counts))
    finally:
        writer.release()
        try:
            stream.close()
        except Exception:
            pass

    to_h264(raw, out_dir / "video_annote.mp4")
    hot = save_heatmap(heat, bg, out_dir / "heatmap.png") if bg is not None else []
    save_trajectories(trails, bg, track_dir, out_dir / "trajectoires.png")
    elapsed = time.time() - t0
    n_frames = idx + 1

    with open(out_dir / "comptage.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["image", "temps_s", "id", "classe", "sens"],
                           delimiter=";")
        w.writeheader()
        w.writerows(events)

    tracks = []
    for tid in sorted(seen):
        tracks.append({
            "id": int(tid),
            "classe": votes[tid].most_common(1)[0][0],
            "premiere_image": int(first_f[tid]),
            "derniere_image": int(last_f[tid]),
            "images_vues": int(seen[tid]),
            "confiance_moyenne": round(float(conf_sum[tid] / seen[tid]), 3),
            "compte": "oui" if tid in counted else "non",
            "sens": track_dir.get(tid, ""),
        })
    with open(out_dir / "vehicules.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(tracks[0].keys()) if tracks else ["id"],
                           delimiter=";")
        w.writeheader()
        w.writerows(tracks)

    dur = int(n_frames / src_fps) + 1
    serie = {"pas_s": 1, "montant": [0] * (dur + 1), "descendant": [0] * (dur + 1)}
    for e in events:
        serie[e["sens"]][min(int(e["temps_s"]), dur)] += 1
    for k in ("montant", "descendant"):
        for i in range(1, len(serie[k])):
            serie[k][i] += serie[k][i - 1]

    report = {
        "genere_le": datetime.now().isoformat(timespec="seconds"),
        "source": source.name,
        "poids": str(weights),
        "parametres": {
            "conf": float(conf), "iou": float(iou), "imgsz": int(imgsz),
            "ligne": float(line), "tracker": tracker, "sens": direction,
            "overlay": overlay, "roi": roi,
        },
        "video": {
            "largeur": int(W), "hauteur": int(H), "fps": round(float(src_fps), 2),
            "images": int(n_frames), "duree_s": round(float(n_frames) / src_fps, 1),
        },
        "comptage": {
            "par_classe": {str(k): int(v) for k, v in counts.items()},
            "total": int(sum(counts.values())),
            "par_sens": {str(k): int(v) for k, v in directions.items()},
        },
        "vehicules_suivis": int(len(seen)),
        "serie": serie,
        "stabilite": {
            "doublons_evites": int(dups),
            "pistes_trop_courtes": int(sum(1 for t in seen if seen[t] < min_hits)),
            "zone_tampon_px": int(band), "images_min": int(min_hits),
            "deterministe": True,
            "id_switches": int(id_switches),
            "pistes_fragmenteuses": int(len(fragmented)),
        },
        "points_chauds": [
            {"x": int(x), "y": int(y), "intensite": int(v)}
            for x, y, v in hot
        ],
        "vitesses": {
            "liste_kmh": [float(v) for v in vitesses[:300]],
            "moyenne": round(float(sum(vitesses) / len(vitesses)), 1) if vitesses else 0.0,
            "max": round(float(max(vitesses)), 1) if vitesses else 0.0,
            "min": round(float(min(vitesses)), 1) if vitesses else 0.0,
        },
        "traitement": {
            "secondes": round(float(elapsed), 1),
            "fps_moyen": round(float(n_frames) / max(elapsed, 1e-6), 1),
        },
    }

    (out_dir / "rapport.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=json_default),
        encoding="utf-8")

    html_content = _html_report(report, out_dir)
    (out_dir / "rapport.html").write_text(html_content, encoding="utf-8")
    _save_pdf(report, out_dir / "rapport.pdf", out_dir=out_dir)
    return report


# --------------------------------------------------------------------------
def run_image(source, out_dir, weights, conf=0.35, iou=0.5, imgsz=640, device=None):
    from ultralytics import YOLO
    source, out_dir = Path(source), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights))
    names = model.names
    t0 = time.time()
    img = cv2.imread(str(source))
    if img is None:
        raise ValueError("Image illisible.")
    r = model.predict(img, conf=conf, iou=iou, imgsz=imgsz,
                      device=device or None, verbose=False)[0]
    counts = Counter()
    if r.boxes is not None:
        for b in r.boxes:
            c = names[int(b.cls)]
            if c in VEHICLES:
                counts[c] += 1
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            _draw_box(img, (x1, y1, x2, y2), f"{c} {float(b.conf):.2f}",
                      COLORS.get(c, (255, 255, 255)))
    cv2.imwrite(str(out_dir / "image_annote.jpg"), img)
    report = {
        "genere_le": datetime.now().isoformat(timespec="seconds"),
        "source": source.name,
        "poids": str(weights),
        "parametres": {"conf": float(conf), "iou": float(iou), "imgsz": int(imgsz)},
        "comptage": {
            "par_classe": {str(k): int(v) for k, v in counts.items()},
            "total": int(sum(counts.values())),
        },
        "traitement": {"secondes": round(float(time.time() - t0), 2)},
    }
    (out_dir / "rapport.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=json_default),
        encoding="utf-8")
    html_content = _html_report(report, out_dir)
    (out_dir / "rapport.html").write_text(html_content, encoding="utf-8")
    _save_pdf(report, out_dir / "rapport.pdf", out_dir=out_dir)
    return report


# --------------------------------------------------------------------------
def _b64(path):
    p = Path(path)
    return base64.b64encode(p.read_bytes()).decode("ascii") if p.exists() else ""


def _svg_curves(serie):
    if not serie or len(serie.get("montant", [])) < 2:
        return ""
    n = len(serie["montant"])
    W, H, P = 800, 260, 40
    mx = max(1, max(serie["montant"]), max(serie["descendant"]))

    def poly(vals, color):
        pts = []
        for i, v in enumerate(vals):
            x = P + (W - 2 * P) * i / max(1, n - 1)
            y = H - P - (H - 2 * P) * v / mx
            pts.append(f"{x:.1f},{y:.1f}")
        return (f'<polyline points="{" ".join(pts)}" fill="none" '
                f'stroke="{color}" stroke-width="3" stroke-linejoin="round"/>')

    grid = "".join(
        f'<line x1="{P}" y1="{H - P - (H - 2 * P) * i / 4:.0f}" '
        f'x2="{W - P}" y2="{H - P - (H - 2 * P) * i / 4:.0f}" stroke="#e5e7eb"/>'
        f'<text x="6" y="{H - P - (H - 2 * P) * i / 4 + 4:.0f}" '
        f'font-size="10" fill="#6b7280">{round(mx * i / 4)}</text>'
        for i in range(5)
    )
    return f'''<svg viewBox="0 0 {W} {H}" style="width:100%;height:auto;background:#fff;border-radius:12px;border:1px solid #e5e7eb">
      {grid}
      {poly(serie["montant"], "#0891b2")}
      {poly(serie["descendant"], "#db2777")}
      <text x="{P}" y="22" font-size="13" fill="#0891b2" font-weight="700">● Montant</text>
      <text x="{P + 110}" y="22" font-size="13" fill="#db2777" font-weight="700">● Descendant</text>
    </svg>'''


def _svg_speed_hist(v):
    if not v or not v.get("liste_kmh"):
        return ""
    buckets = {}
    for x in v["liste_kmh"]:
        b = int(x // 10) * 10
        buckets[b] = buckets.get(b, 0) + 1
    keys = sorted(buckets)
    if not keys:
        return ""
    mx = max(buckets.values())
    W, H, P = 800, 200, 40
    bw = (W - 2 * P) / max(len(keys), 1)
    bars = []
    for i, k in enumerate(keys):
        h = (H - 2 * P) * buckets[k] / mx
        x = P + i * bw
        y = H - P - h
        bars.append(
            f'<rect x="{x + 2:.1f}" y="{y:.1f}" width="{bw - 4:.1f}" '
            f'height="{h:.1f}" fill="#22d3ee" rx="3"/>'
            f'<text x="{x + bw / 2:.1f}" y="{H - P + 14}" font-size="10" '
            f'fill="#6b7280" text-anchor="middle">{k}</text>')
    return f'''<svg viewBox="0 0 {W} {H}" style="width:100%;height:auto;background:#fff;border-radius:12px;border:1px solid #e5e7eb">
      {''.join(bars)}
      <text x="{P}" y="22" font-size="13" fill="#0891b2" font-weight="700">Vitesse (km/h) — moyenne {v.get('moyenne', 0)} · max {v.get('max', 0)}</text>
    </svg>'''


def _html_report(r, out_dir=None):
    e = html.escape
    rows = "".join(
        f"<tr><td>{e(k)}</td><td>{v}</td></tr>"
        for k, v in r.get("comptage", {}).get("par_classe", {}).items())

    sens_html = ""
    if "par_sens" in r.get("comptage", {}):
        ps = r["comptage"]["par_sens"]
        sens_html = (
            f'<div class="kpi">'
            f'<div><small>⬆ Montant</small><b>{ps.get("montant", 0)}</b></div>'
            f'<div><small>⬇ Descendant</small><b>{ps.get("descendant", 0)}</b></div>'
            f'<div><small>🔒 Doublons évités</small>'
            f'<b>{r.get("stabilite", {}).get("doublons_evites", 0)}</b></div>'
            f'</div>')

    vit = r.get("vitesses", {})
    vit_html = ""
    if vit.get("liste_kmh"):
        vit_html = (
            f'<h2>🏎 Vitesses estimées</h2>'
            f'<div class="kpi">'
            f'<div><small>Moyenne</small><b>{vit.get("moyenne", 0)} km/h</b></div>'
            f'<div><small>Max</small><b>{vit.get("max", 0)} km/h</b></div>'
            f'<div><small>Min</small><b>{vit.get("min", 0)} km/h</b></div>'
            f'</div>'
            f'{_svg_speed_hist(vit)}')

    heat = _b64(Path(out_dir) / "heatmap.png") if out_dir else ""
    heat_html = ""
    if heat:
        heat_html = (
            '<h2>🔥 Carte de chaleur</h2>'
            f'<img src="data:image/png;base64,{heat}" '
            'style="width:100%;border-radius:12px;border:1px solid #e5e7eb">')

    traj = _b64(Path(out_dir) / "trajectoires.png") if out_dir else ""
    traj_html = ""
    if traj:
        traj_html = (
            '<h2>🗺️ Trajectoires</h2>'
            f'<img src="data:image/png;base64,{traj}" '
            'style="width:100%;border-radius:12px;border:1px solid #e5e7eb">')

    svg = _svg_curves(r.get("serie", {}))
    curves_html = f"<h2>📈 Évolution du comptage</h2>{svg}" if svg else ""

    video_html = ""
    if "video" in r:
        v = r["video"]
        video_html = (
            '<h2>🎬 Vidéo</h2><table>'
            f'<tr><td>Résolution</td><td>{v["largeur"]}×{v["hauteur"]}</td></tr>'
            f'<tr><td>Durée</td><td>{v["duree_s"]} s ({v["images"]} images à {v["fps"]} i/s)</td></tr>'
            f'<tr><td>Véhicules suivis</td><td>{r.get("vehicules_suivis", 0)} IDs distincts</td></tr>'
            f'<tr><td>Débit moyen</td>'
            f'<td>{r["comptage"]["total"] / max(v["duree_s"], 1) * 60:.0f} véh/min</td></tr>'
            '</table>')

    p = r.get("parametres", {})
    geom = (f"{len(p['roi'])} points (polygone)" if p.get("roi")
            else f"{int(p.get('ligne', 0.55) * 100)} % de la hauteur")
    st = r.get("stabilite", {})
    quality = ""
    if st:
        quality = (
            '<h2>🎯 Qualité du tracking</h2><table>'
            f'<tr><td>Sauts d\'ID détectés</td><td>{st.get("id_switches", 0)}</td></tr>'
            f'<tr><td>Pistes fragmentées</td><td>{st.get("pistes_fragmenteuses", 0)}</td></tr>'
            f'<tr><td>Doublons évités</td><td>{st.get("doublons_evites", 0)}</td></tr>'
            f'<tr><td>Pistes trop courtes</td><td>{st.get("pistes_trop_courtes", 0)}</td></tr>'
            '</table>')

    return f"""<!doctype html><html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rapport – {e(r.get('source', ''))}</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;max-width:900px;margin:40px auto;color:#1f2937;padding:0 16px;line-height:1.5}}
h1{{color:#1d4ed8;margin-bottom:4px}}
h2{{border-bottom:2px solid #e5e7eb;padding-bottom:6px;margin-top:32px;color:#111827}}
table{{border-collapse:collapse;width:100%}}
td,th{{border:1px solid #d1d5db;padding:8px 12px;text-align:left}}
th{{background:#eff6ff}}
.big{{font-size:56px;font-weight:800;color:#1d4ed8;line-height:1}}
.kpi{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:16px 0}}
.kpi div{{background:#f9fafb;border:1px solid #e5e7eb;border-radius:12px;padding:14px}}
.kpi small{{color:#6b7280;display:block;font-size:12px}}
.kpi b{{font-size:22px}}
footer{{margin-top:40px;color:#9ca3af;font-size:12px;text-align:center}}
</style></head><body>
<h1>🚦 Rapport de détection de véhicules</h1>
<p><b>{e(r.get('source', ''))}</b> · généré le {e(r.get('genere_le', ''))}</p>

<h2>Résultat</h2>
<div class="big">{r.get('comptage', {}).get('total', 0)} véhicules comptés</div>
{sens_html}
<table><tr><th>Classe</th><th>Nombre</th></tr>
{rows or '<tr><td colspan=2>Aucun</td></tr>'}</table>

{vit_html}
{curves_html}
{heat_html}
{traj_html}
{video_html}

<h2>Paramètres</h2>
<table>
<tr><td>Poids</td><td>{e(r.get('poids', ''))}</td></tr>
<tr><td>Confiance / IoU</td><td>{p.get('conf', '')} / {p.get('iou', '')}</td></tr>
<tr><td>Taille d'image</td><td>{p.get('imgsz', '')}</td></tr>
<tr><td>{'Zone ROI' if p.get('roi') else 'Ligne de comptage'}</td><td>{geom}</td></tr>
<tr><td>Tracker</td><td>{e(p.get('tracker', ''))}</td></tr>
</table>

{quality}

<h2>Performance</h2>
<p>Traitement en <b>{r.get('traitement', {}).get('secondes', 0)} s</b>
· {r.get('traitement', {}).get('fps_moyen', 0)} images/s.</p>

<footer>Généré par Détection &amp; comptage de véhicules · YOLOv8 + ByteTrack</footer>
</body></html>"""


# --------------------------------------------------------------------------
_PDF_OK = None


def _pdf_available():
    global _PDF_OK
    if _PDF_OK is not None:
        return _PDF_OK
    try:
        import reportlab  # noqa: F401
        _PDF_OK = True
    except Exception:
        _PDF_OK = False
    return _PDF_OK


def _save_pdf(report, path, out_dir=None):
    """Génère un PDF avec reportlab (100% Python, aucune dépendance native)."""
    if not _pdf_available():
        return False
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.units import cm
        from reportlab.lib import colors
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                        Table, TableStyle, Image as RLImage,
                                        PageBreak)
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.enums import TA_CENTER
    except Exception:
        return False

    r = report or {}
    e = html.escape

    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=styles["Heading1"],
                        textColor=colors.HexColor("#1d4ed8"), fontSize=20)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"],
                        textColor=colors.HexColor("#111827"), fontSize=13,
                        spaceBefore=14, spaceAfter=6)
    body = ParagraphStyle("body", parent=styles["Normal"], fontSize=10, leading=14)
    small = ParagraphStyle("small", parent=styles["Normal"], fontSize=8,
                           textColor=colors.HexColor("#6b7280"))
    big = ParagraphStyle("big", parent=styles["Normal"], fontSize=44,
                         textColor=colors.HexColor("#1d4ed8"),
                         alignment=TA_CENTER, leading=50)

    doc = SimpleDocTemplate(str(path), pagesize=A4,
                            leftMargin=1.8*cm, rightMargin=1.8*cm,
                            topMargin=1.5*cm, bottomMargin=1.5*cm)
    story = []

    story.append(Paragraph("Rapport de detection de vehicules", h1))
    story.append(Paragraph(
        f"<b>{e(str(r.get('source', '')))}</b> &middot; genere le {e(str(r.get('genere_le', '')))}",
        small))
    story.append(Spacer(1, 12))

    story.append(Paragraph("Resultat", h2))
    total = r.get("comptage", {}).get("total", 0)
    story.append(Paragraph(f"{total}", big))
    story.append(Paragraph("vehicules comptes", small))
    story.append(Spacer(1, 8))

    ps = r.get("comptage", {}).get("par_sens", {})
    st = r.get("stabilite", {})
    kpi_data = [
        ["Montant", "Descendant", "Doublons evites"],
        [str(ps.get("montant", 0)), str(ps.get("descendant", 0)),
         str(st.get("doublons_evites", 0))],
    ]
    kpi = Table(kpi_data, colWidths=[5.5*cm, 5.5*cm, 5.5*cm])
    kpi.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eff6ff")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#1e40af")),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("FONTSIZE", (0, 1), (-1, 1), 16),
        ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d1d5db")),
    ]))
    story.append(kpi)
    story.append(Spacer(1, 12))

    story.append(Paragraph("Detail par classe", h2))
    par_classe = r.get("comptage", {}).get("par_classe", {})
    if par_classe:
        data = [["Classe", "Nombre"]]
        for k, v in par_classe.items():
            data.append([str(k), str(v)])
        t = Table(data, colWidths=[9*cm, 6*cm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eff6ff")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d1d5db")),
            ("ALIGN", (1, 0), (1, -1), "RIGHT"),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(t)
    else:
        story.append(Paragraph("Aucune detection.", body))
    story.append(Spacer(1, 12))

    vit = r.get("vitesses", {})
    if vit.get("liste_kmh"):
        story.append(Paragraph("Vitesses estimees", h2))
        vit_data = [
            ["Moyenne", "Max", "Min", "Mesures"],
            [f"{vit.get('moyenne', 0)} km/h",
             f"{vit.get('max', 0)} km/h",
             f"{vit.get('min', 0)} km/h",
             str(len(vit['liste_kmh']))],
        ]
        vt = Table(vit_data, colWidths=[3.7*cm]*4)
        vt.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eff6ff")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("FONTSIZE", (0, 1), (-1, 1), 12),
            ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d1d5db")),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(vt)
        story.append(Spacer(1, 12))

    if out_dir:
        out_dir = Path(out_dir)
        hm = out_dir / "heatmap.png"
        if hm.exists():
            story.append(PageBreak())
            story.append(Paragraph("Carte de chaleur", h2))
            try:
                story.append(RLImage(str(hm), width=16*cm, height=9*cm,
                                     kind="proportional"))
                story.append(Spacer(1, 6))
            except Exception:
                story.append(Paragraph("(image non disponible)", small))
        tj = out_dir / "trajectoires.png"
        if tj.exists():
            story.append(PageBreak())
            story.append(Paragraph("Trajectoires", h2))
            try:
                story.append(RLImage(str(tj), width=16*cm, height=9*cm,
                                     kind="proportional"))
                story.append(Spacer(1, 6))
            except Exception:
                story.append(Paragraph("(image non disponible)", small))

    if "video" in r:
        story.append(PageBreak())
        story.append(Paragraph("Video", h2))
        v = r["video"]
        vdata = [
            ["Resolution", f"{v['largeur']}x{v['hauteur']}"],
            ["Duree", f"{v['duree_s']} s ({v['images']} images a {v['fps']} i/s)"],
            ["Vehicules suivis", f"{r.get('vehicules_suivis', 0)} IDs distincts"],
            ["Debit moyen",
             f"{r['comptage']['total'] / max(v['duree_s'], 1) * 60:.0f} veh/min"],
        ]
        t = Table(vdata, colWidths=[5*cm, 10*cm])
        t.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d1d5db")),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(t)
        story.append(Spacer(1, 12))

    p = r.get("parametres", {})
    story.append(Paragraph("Parametres", h2))
    geom = (f"{len(p['roi'])} points (polygone)" if p.get("roi")
            else f"{int(p.get('ligne', 0.55) * 100)} % de la hauteur")
    pdata = [
        ["Poids", str(r.get("poids", ""))],
        ["Confiance / IoU", f"{p.get('conf', '')} / {p.get('iou', '')}"],
        ["Taille d'image", str(p.get("imgsz", ""))],
        ["Zone" if p.get("roi") else "Ligne", geom],
        ["Tracker", str(p.get("tracker", ""))],
    ]
    t = Table(pdata, colWidths=[5*cm, 10*cm])
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d1d5db")),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(t)
    story.append(Spacer(1, 12))

    if st:
        story.append(Paragraph("Qualite du tracking", h2))
        qdata = [
            ["Sauts d'ID detectes", str(st.get("id_switches", 0))],
            ["Pistes fragmente", str(st.get("pistes_fragmenteuses", 0))],
            ["Doublons evites", str(st.get("doublons_evites", 0))],
            ["Pistes trop courtes", str(st.get("pistes_trop_courtes", 0))],
        ]
        t = Table(qdata, colWidths=[8*cm, 7*cm])
        t.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d1d5db")),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(t)
        story.append(Spacer(1, 12))

    story.append(Paragraph("Performance", h2))
    tr = r.get("traitement", {})
    story.append(Paragraph(
        f"Traitement en <b>{tr.get('secondes', 0)} s</b> &middot; "
        f"{tr.get('fps_moyen', 0)} images/s.", body))

    story.append(Spacer(1, 20))
    story.append(Paragraph(
        "Genere par Detection &amp; comptage de vehicules - YOLOv8 + ByteTrack", small))

    try:
        doc.build(story)
        return True
    except Exception as ex:
        print(f"[pdf] echec build: {type(ex).__name__}: {ex}")
        return False