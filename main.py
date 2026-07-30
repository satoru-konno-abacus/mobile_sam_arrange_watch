# -*- coding: utf-8 -*-
"""
ChangeDetectionAI
==================
固定カメラの映像から液漏れ・食品詰まりなどの「変化」を検知するツール。

- AI学習不要（背景差分ベース）
- 背景差分(OpenCV MOG2)で変化領域を検出
- MobileSAMが利用可能な場合は変化領域をセグメンテーション（無い場合は輪郭検出にフォールバック）
- 保存形式は JSON のみ（history.json）。DBは使用しない
- 本ファイル(main.py)のみで完結

実行方法:
    python main.py

MobileSAM を使う場合:
    1) pip install git+https://github.com/ChaoningZhang/MobileSAM.git
    2) models/ フォルダに チェックポイント(mobile_sam.pt) を配置
       (公式リポジトリの weights/mobile_sam.pt をコピー)
    ※ 用意できない場合は自動的に輪郭検出(findContours)にフォールバックし、
      MobileSAM無しでも問題なく動作します。
"""

import os
import cv2
import json
import math
import time
import threading
import datetime
import numpy as np
import tkinter as tk
from collections import deque
from PIL import Image, ImageTk


# ============================================================
# 定数・共通ユーティリティ
# ============================================================

CONFIG_PATH = "config.json"
ROI_PATH = "roi.json"
HISTORY_PATH = "history.json"

DEFAULT_CONFIG = {
    "camera": 0,
    "threshold": 600,          # 異常とみなす面積(px)のしきい値
    "alarm_time": 5,           # 詰まりとみなす停止継続時間(秒)
    "save_image": True,        # 予約: 画像保存を行うか（将来のCSV/PDF拡張用）
    "show_mask": True,         # 検出映像にマスクを重畳表示するか
    "mog2_history": 500,
    "mog2_var_threshold": 16,
    "learning_frames": 60,     # 背景学習に使うフレーム数
    "max_track_distance": 60,  # フレーム間で同一領域とみなす最大移動距離(px)
    "max_track_missed": 15,    # トラック消失までの未検出許容秒数
}


def now_str():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def load_config(path=CONFIG_PATH):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        except Exception:
            cfg = {}
        merged = DEFAULT_CONFIG.copy()
        merged.update(cfg)
        return merged
    else:
        save_config(DEFAULT_CONFIG, path)
        return DEFAULT_CONFIG.copy()


def save_config(cfg, path=CONFIG_PATH):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


# ============================================================
# ROI(監視領域)管理
# ============================================================

class ROIManager:
    """roi.json に多角形の頂点(画像座標)を保存・読込する。"""

    def __init__(self, path=ROI_PATH):
        self.path = path
        self.points = []
        self.load()

    def load(self):
        if os.path.exists(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.points = data.get("points", [])
            except Exception:
                self.points = []
        else:
            self.points = []
            self.save()

    def save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"points": self.points}, f, ensure_ascii=False, indent=2)

    def set_points(self, points):
        self.points = points
        self.save()

    def get_mask(self, shape):
        h, w = shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        if len(self.points) >= 3:
            pts = np.array(self.points, dtype=np.int32)
            cv2.fillPoly(mask, [pts], 255)
        else:
            mask[:] = 255  # ROI未設定時は画面全体を対象とする
        return mask

    def contains(self, cx, cy):
        if len(self.points) < 3:
            return True
        pts = np.array(self.points, dtype=np.int32)
        return cv2.pointPolygonTest(pts, (float(cx), float(cy)), False) >= 0


# ============================================================
# カメラ(別スレッドで常時取得)
# ============================================================

class Camera:
    def __init__(self, source=0):
        self.source = source
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"カメラ({source})を開けませんでした。config.json の camera を確認してください。")
        self.lock = threading.Lock()
        self.frame = None
        self.running = False
        self.thread = None

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
        return self

    def _update(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = frame
            else:
                time.sleep(0.05)

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        self.cap.release()


# ============================================================
# 背景差分による変化検出
# ============================================================

class BackgroundDetector:
    """MOG2背景差分 + ノイズ除去"""

    def __init__(self, history=500, var_threshold=16, learning_frames=60):
        self.subtractor = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=True
        )
        self.learning_frames = learning_frames
        self.frame_count = 0
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    @property
    def is_learning(self):
        return self.frame_count < self.learning_frames

    def apply(self, frame):
        # 学習中は高い学習率、学習後はゆっくり適応させる
        lr = -1 if self.is_learning else 0.001
        fg = self.subtractor.apply(frame, learningRate=lr)
        self.frame_count += 1

        # MOG2の影(127)を除去して前景のみ残す
        _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.kernel, iterations=1)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.kernel, iterations=2)
        fg = cv2.dilate(fg, self.kernel, iterations=1)
        return fg


# ============================================================
# MobileSAMによるセグメンテーション（無ければ輪郭検出にフォールバック）
# ============================================================

class MobileSamTracker:
    """
    変化領域(背景差分)の候補点をプロンプトにMobileSAMでセグメンテーションする。
    MobileSAMが読み込めない場合は cv2.findContours による輪郭抽出で代替する。

    MobileSAMはSAM2と異なりconfig(.yaml)が不要で、チェックポイント(.pt)1つと
    model_type("vit_t")の指定だけで動作する軽量モデル。
    """

    def __init__(self, checkpoint=None, model_type="vit_t", device=None):
        self.enabled = False
        self.predictor = None
        self.device = device or ("cuda" if self._has_cuda() else "cpu")

        if checkpoint and os.path.exists(checkpoint):
            try:
                from mobile_sam import sam_model_registry, SamPredictor

                sam = sam_model_registry[model_type](checkpoint=checkpoint)
                sam.to(device=self.device)
                sam.eval()
                self.predictor = SamPredictor(sam)
                self.enabled = True
                print("[MobileSamTracker] MobileSAMモデルを読み込みました。")
            except Exception as e:
                print(f"[MobileSamTracker] MobileSAMの読み込みに失敗したため、輪郭検出で動作します: {e}")
                self.enabled = False
        else:
            print("[MobileSamTracker] MobileSAMチェックポイントが見つからないため、輪郭検出で動作します。"
                  " (models/ に mobile_sam.pt を置くと有効になります)")

    @staticmethod
    def _has_cuda():
        try:
            import torch
            return torch.cuda.is_available()
        except Exception:
            return False

    def segment(self, frame, fg_mask):
        """変化領域の候補(輪郭)を求め、可能ならMobileSAMで精緻化する。"""
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < 10:
                continue
            M = cv2.moments(c)
            if M["m00"] == 0:
                continue
            cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
            x, y, w, h = cv2.boundingRect(c)
            candidates.append({"contour": c, "area": area, "center": (cx, cy), "bbox": (x, y, w, h)})

        if not candidates:
            return []

        if self.enabled:
            refined = self._refine_with_mobile_sam(frame, candidates)
            if refined:
                return refined

        return self._to_contour_results(fg_mask, candidates)

    def _to_contour_results(self, fg_mask, candidates):
        results = []
        for cand in candidates:
            mask = np.zeros_like(fg_mask)
            cv2.drawContours(mask, [cand["contour"]], -1, 255, thickness=cv2.FILLED)
            results.append({
                "mask": mask, "area": int(cand["area"]),
                "center": cand["center"], "bbox": cand["bbox"],
            })
        return results

    def _refine_with_mobile_sam(self, frame, candidates):
        results = []
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.predictor.set_image(rgb)
            for cand in candidates:
                point_coords = np.array([cand["center"]])
                point_labels = np.array([1])
                masks, scores, _ = self.predictor.predict(
                    point_coords=point_coords, point_labels=point_labels, multimask_output=False
                )
                mask = (masks[0] > 0).astype(np.uint8) * 255
                area = int(np.count_nonzero(mask))
                if area < 10:
                    continue
                ys, xs = np.where(mask > 0)
                cx, cy = int(xs.mean()), int(ys.mean())
                x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
                results.append({
                    "mask": mask, "area": area, "center": (cx, cy),
                    "bbox": (x0, y0, x1 - x0, y1 - y0),
                })
        except Exception as e:
            print(f"[MobileSamTracker] MobileSAM推論エラー、輪郭検出結果を使用します: {e}")
            return []
        return results


# ============================================================
# フレーム間トラッキング(重心の近さでマッチング)
# ============================================================

class RegionTrack:
    _next_id = 1

    def __init__(self, center, area, t):
        self.id = RegionTrack._next_id
        RegionTrack._next_id += 1
        self.first_time = t
        self.last_seen = t
        self.history = deque(maxlen=300)
        self.history.append((t, area, center))
        self.last_det = None

    def update(self, center, area, t):
        self.history.append((t, area, center))
        self.last_seen = t

    @property
    def area(self):
        return self.history[-1][1]

    @property
    def center(self):
        return self.history[-1][2]

    @property
    def duration(self):
        return self.last_seen - self.first_time

    def growth_rate(self):
        """面積の増加率 (px/秒)"""
        if len(self.history) < 2:
            return 0.0
        t0, a0, _ = self.history[0]
        t1, a1, _ = self.history[-1]
        dt = t1 - t0
        return (a1 - a0) / dt if dt > 0.001 else 0.0

    def movement(self):
        """開始位置から現在位置までの移動距離(px)"""
        if len(self.history) < 2:
            return 0.0
        _, _, c0 = self.history[0]
        _, _, c1 = self.history[-1]
        return math.hypot(c1[0] - c0[0], c1[1] - c0[1])

    def direction(self):
        """広がる方向(8方位)"""
        if len(self.history) < 2:
            return "-"
        _, _, c0 = self.history[0]
        _, _, c1 = self.history[-1]
        dx, dy = c1[0] - c0[0], c1[1] - c0[1]
        if math.hypot(dx, dy) < 3:
            return "静止"
        angle = math.degrees(math.atan2(-dy, dx))
        dirs = ["東", "北東", "北", "北西", "西", "南西", "南", "南東"]
        idx = int(((angle + 22.5) % 360) / 45)
        return dirs[idx]


class RegionTracker:
    def __init__(self, max_distance=60, max_missed=15):
        self.tracks = {}
        self.max_distance = max_distance
        self.max_missed = max_missed

    def update(self, detections, t):
        unmatched = list(range(len(detections)))
        used_tracks = set()

        for idx in list(unmatched):
            det = detections[idx]
            best_id, best_dist = None, self.max_distance
            for tid, track in self.tracks.items():
                if tid in used_tracks:
                    continue
                d = math.hypot(track.center[0] - det["center"][0], track.center[1] - det["center"][1])
                if d < best_dist:
                    best_dist = d
                    best_id = tid
            if best_id is not None:
                self.tracks[best_id].update(det["center"], det["area"], t)
                self.tracks[best_id].last_det = det
                used_tracks.add(best_id)
                unmatched.remove(idx)

        for idx in unmatched:
            det = detections[idx]
            track = RegionTrack(det["center"], det["area"], t)
            track.last_det = det
            self.tracks[track.id] = track

        stale = [tid for tid, tr in self.tracks.items() if (t - tr.last_seen) > self.max_missed]
        for tid in stale:
            del self.tracks[tid]

        return list(self.tracks.values())


# ============================================================
# JSONロガー(history.json への追記のみ。DBは使用しない)
# ============================================================

class JsonLogger:
    def __init__(self, path=HISTORY_PATH):
        self.path = path
        self.lock = threading.Lock()
        self._ensure_file()

    def _ensure_file(self):
        if not os.path.exists(self.path):
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump([], f, ensure_ascii=False, indent=2)

    def load_all(self):
        with self.lock:
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return []

    def append(self, entry):
        with self.lock:
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                data = []
            data.append(entry)
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            return len(data)

    def count(self):
        return len(self.load_all())


# ============================================================
# 液漏れ検知: 面積 / 重心 / 増加率 / 広がる方向
# ============================================================

class LeakDetector:
    def __init__(self, config, roi, logger):
        self.config = config
        self.roi = roi
        self.logger = logger
        self.logged_tracks = set()

    def process(self, tracks):
        threshold = self.config["threshold"]
        results = []
        for track in tracks:
            cx, cy = track.center
            if not self.roi.contains(cx, cy):
                continue
            if track.area < threshold:
                continue
            growth = track.growth_rate()
            if growth <= 0:
                continue  # 拡大していない領域は液漏れ候補から除外(詰まり側で判定)

            direction = track.direction()
            info = {
                "track_id": track.id,
                "area": track.area,
                "center": [cx, cy],
                "growth_rate": round(growth, 2),
                "direction": direction,
                "duration": round(track.duration, 1),
            }
            results.append(info)

            if track.id not in self.logged_tracks and track.duration >= 1.0:
                self.logger.append({
                    "time": now_str(),
                    "type": "Leak",
                    "area": track.area,
                    "center": [cx, cy],
                    "duration": round(track.duration, 1),
                    "growth_rate": round(growth, 2),
                    "direction": direction,
                })
                self.logged_tracks.add(track.id)

        active_ids = {t.id for t in tracks}
        self.logged_tracks &= active_ids
        return results


# ============================================================
# 詰まり検知: 停止時間 / 滞留面積 / 最大滞留数 / 詰まり位置
# ============================================================

class BlockageDetector:
    def __init__(self, config, roi, logger):
        self.config = config
        self.roi = roi
        self.logger = logger
        self.logged_tracks = set()
        self.max_stagnant = 0

    def process(self, tracks):
        threshold = self.config["threshold"]
        alarm_time = self.config["alarm_time"]
        stagnant_now = []

        for track in tracks:
            cx, cy = track.center
            if not self.roi.contains(cx, cy):
                continue
            if track.area < threshold:
                continue
            if track.movement() > 15:
                continue  # 動いていれば詰まりではない
            if track.duration < alarm_time:
                continue

            stagnant_now.append(track)
            if track.id not in self.logged_tracks:
                self.logger.append({
                    "time": now_str(),
                    "type": "Blockage",
                    "area": track.area,
                    "center": [cx, cy],
                    "duration": round(track.duration, 1),
                })
                self.logged_tracks.add(track.id)

        self.max_stagnant = max(self.max_stagnant, len(stagnant_now))
        active_ids = {t.id for t in tracks}
        self.logged_tracks &= active_ids
        return stagnant_now, self.max_stagnant


# ============================================================
# GUI (Tkinter): 左=ライブ映像 / 右=検出映像 / 下=状態表示
# ============================================================

class GUI:
    CANVAS_W = 480
    CANVAS_H = 360

    def __init__(self, root, config, roi_manager, logger):
        self.root = root
        self.config = config
        self.roi = roi_manager
        self.logger = logger
        self.root.title("ChangeDetectionAI")

        self.camera = Camera(config["camera"]).start()
        first_frame = self._wait_first_frame()

        self.bg_detector = BackgroundDetector(
            history=config.get("mog2_history", 500),
            var_threshold=config.get("mog2_var_threshold", 16),
            learning_frames=config.get("learning_frames", 60),
        )
        self.sam_tracker = MobileSamTracker(
            checkpoint=self._find_checkpoint(),
        )
        self.tracker = RegionTracker(
            max_distance=config.get("max_track_distance", 60),
            max_missed=config.get("max_track_missed", 15),
        )
        self.leak_detector = LeakDetector(config, self.roi, self.logger)
        self.blockage_detector = BlockageDetector(config, self.roi, self.logger)

        self.state_lock = threading.Lock()
        self.display_live = first_frame.copy()
        self.display_det = first_frame.copy()
        self.status_text = "背景学習中..."
        self.leak_area = 0
        self.blockage_duration = 0.0
        self.max_stagnant = 0

        self.roi_edit_mode = False
        self.roi_click_points_display = []
        self.display_scale = 1.0

        self._build_widgets()

        self.running = True
        self.proc_thread = threading.Thread(target=self._process_loop, daemon=True)
        self.proc_thread.start()
        self.root.after(30, self._update_display)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def _wait_first_frame(self):
        t0 = time.time()
        while True:
            frame = self.camera.read()
            if frame is not None:
                return frame
            if time.time() - t0 > 5:
                raise RuntimeError("カメラからの映像取得に失敗しました。config.json の camera を確認してください。")
            time.sleep(0.05)

    @staticmethod
    def _find_checkpoint():
        """models/ 内から MobileSAM のチェックポイントを探す。
        'mobile_sam' を含むファイル名を優先し、無ければ任意の .pt/.pth を使う。"""
        models_dir = "models"
        if not os.path.isdir(models_dir):
            return None
        files = os.listdir(models_dir)
        preferred = sorted(f for f in files if "mobile_sam" in f.lower())
        if preferred:
            return os.path.join(models_dir, preferred[0])
        candidates = sorted(f for f in files if f.endswith((".pt", ".pth")))
        if candidates:
            return os.path.join(models_dir, candidates[0])
        return None

    # ---------------- ウィジェット構築 ----------------

    def _build_widgets(self):
        top = tk.Frame(self.root)
        top.pack(fill=tk.BOTH, expand=True)

        self.canvas_live = tk.Canvas(top, width=self.CANVAS_W, height=self.CANVAS_H, bg="black")
        self.canvas_live.grid(row=0, column=0, padx=4, pady=4)
        self.canvas_det = tk.Canvas(top, width=self.CANVAS_W, height=self.CANVAS_H, bg="black")
        self.canvas_det.grid(row=0, column=1, padx=4, pady=4)

        self.canvas_live.bind("<Button-1>", self._on_canvas_click)

        btn_frame = tk.Frame(self.root)
        btn_frame.pack(fill=tk.X)
        self.roi_btn = tk.Button(btn_frame, text="ROI編集開始", command=self._toggle_roi_edit)
        self.roi_btn.pack(side=tk.LEFT, padx=4, pady=4)
        self.roi_clear_btn = tk.Button(btn_frame, text="ROIクリア", command=self._clear_roi)
        self.roi_clear_btn.pack(side=tk.LEFT, padx=4, pady=4)
        self.quit_btn = tk.Button(btn_frame, text="終了", command=self.on_close)
        self.quit_btn.pack(side=tk.RIGHT, padx=4, pady=4)

        info_frame = tk.Frame(self.root)
        info_frame.pack(fill=tk.X, padx=4, pady=4)
        self.status_label = tk.Label(info_frame, text="状態: 起動中", font=("Meiryo", 12, "bold"))
        self.status_label.grid(row=0, column=0, sticky="w", padx=8)
        self.leak_label = tk.Label(info_frame, text="液漏れ面積: -", font=("Meiryo", 11))
        self.leak_label.grid(row=1, column=0, sticky="w", padx=8)
        self.blockage_label = tk.Label(info_frame, text="詰まり時間: -", font=("Meiryo", 11))
        self.blockage_label.grid(row=2, column=0, sticky="w", padx=8)
        self.history_label = tk.Label(info_frame, text="履歴件数: 0", font=("Meiryo", 11))
        self.history_label.grid(row=3, column=0, sticky="w", padx=8)

    # ---------------- ROI編集 ----------------

    def _toggle_roi_edit(self):
        self.roi_edit_mode = not self.roi_edit_mode
        if self.roi_edit_mode:
            self.roi_click_points_display = []
            self.roi_btn.config(text="ROI確定")
        else:
            if len(self.roi_click_points_display) >= 3 and self.display_scale > 0:
                orig_points = [
                    [int(x / self.display_scale), int(y / self.display_scale)]
                    for x, y in self.roi_click_points_display
                ]
                self.roi.set_points(orig_points)
            self.roi_btn.config(text="ROI編集開始")

    def _clear_roi(self):
        self.roi.set_points([])
        self.roi_click_points_display = []

    def _on_canvas_click(self, event):
        if self.roi_edit_mode:
            self.roi_click_points_display.append((event.x, event.y))

    # ---------------- 処理ループ(別スレッド) ----------------

    def _process_loop(self):
        while self.running:
            frame = self.camera.read()
            if frame is None:
                time.sleep(0.02)
                continue

            t = time.time()
            fg_mask = self.bg_detector.apply(frame)
            roi_mask = self.roi.get_mask(frame.shape)
            fg_masked = cv2.bitwise_and(fg_mask, roi_mask)

            detections = self.sam_tracker.segment(frame, fg_masked)
            tracks = self.tracker.update(detections, t)

            leaks = self.leak_detector.process(tracks)
            stagnant, max_stagnant = self.blockage_detector.process(tracks)

            det_frame = self._draw_detection_frame(frame, fg_masked, tracks)

            if self.bg_detector.is_learning:
                status = "背景学習中..."
            elif leaks:
                status = f"液漏れ検知中 ({len(leaks)}件)"
            elif stagnant:
                status = f"詰まり検知中 ({len(stagnant)}件)"
            else:
                status = "監視中(異常なし)"

            leak_area = max((l["area"] for l in leaks), default=0)
            blockage_duration = max((tr.duration for tr in stagnant), default=0.0)

            with self.state_lock:
                self.display_live = frame
                self.display_det = det_frame
                self.status_text = status
                self.leak_area = leak_area
                self.blockage_duration = blockage_duration
                self.max_stagnant = max_stagnant

            time.sleep(0.01)

    def _draw_detection_frame(self, frame, fg_masked, tracks):
        det_frame = frame.copy()

        if self.config.get("show_mask", True):
            overlay = np.zeros_like(frame)
            overlay[fg_masked > 0] = (0, 255, 255)
            det_frame = cv2.addWeighted(det_frame, 1.0, overlay, 0.4, 0)

        if len(self.roi.points) >= 3:
            pts = np.array(self.roi.points, dtype=np.int32)
            cv2.polylines(det_frame, [pts], True, (255, 200, 0), 2)

        threshold = self.config["threshold"]
        for track in tracks:
            bbox = (track.last_det or {}).get("bbox", (0, 0, 0, 0))
            x, y, w, h = bbox
            color = (0, 0, 255) if track.area >= threshold else (0, 200, 0)
            if w > 0 and h > 0:
                cv2.rectangle(det_frame, (x, y), (x + w, y + h), color, 2)
            cv2.circle(det_frame, track.center, 4, color, -1)
            cv2.putText(
                det_frame, f"#{track.id} {int(track.area)}px",
                (track.center[0] + 6, track.center[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1,
            )
        return det_frame

    # ---------------- 表示更新(メインスレッド) ----------------

    def _cv2_to_tk(self, frame, target_w, target_h):
        h, w = frame.shape[:2]
        scale = min(target_w / w, target_h / h)
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(frame, (new_w, new_h))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        return ImageTk.PhotoImage(img), scale

    def _update_display(self):
        if not self.running:
            return

        with self.state_lock:
            live = self.display_live.copy()
            det = self.display_det.copy()
            status = self.status_text
            leak_area = self.leak_area
            blockage_duration = self.blockage_duration
            max_stagnant = self.max_stagnant

        tk_live, scale = self._cv2_to_tk(live, self.CANVAS_W, self.CANVAS_H)
        self.display_scale = scale
        tk_det, _ = self._cv2_to_tk(det, self.CANVAS_W, self.CANVAS_H)

        self.canvas_live.delete("all")
        self.canvas_live.create_image(0, 0, anchor=tk.NW, image=tk_live)
        self.canvas_live.image = tk_live

        if self.roi_edit_mode and self.roi_click_points_display:
            pts = self.roi_click_points_display
            for i, (x, y) in enumerate(pts):
                self.canvas_live.create_oval(x - 3, y - 3, x + 3, y + 3, fill="yellow")
                if i > 0:
                    self.canvas_live.create_line(pts[i - 1][0], pts[i - 1][1], x, y, fill="yellow", width=2)

        self.canvas_det.delete("all")
        self.canvas_det.create_image(0, 0, anchor=tk.NW, image=tk_det)
        self.canvas_det.image = tk_det

        self.status_label.config(text=f"状態: {status}")
        self.leak_label.config(text=f"液漏れ面積: {leak_area} px")
        self.blockage_label.config(text=f"詰まり時間: {blockage_duration:.1f} 秒 (最大滞留数: {max_stagnant})")
        self.history_label.config(text=f"履歴件数: {self.logger.count()}")

        self.root.after(30, self._update_display)

    def on_close(self):
        self.running = False
        self.camera.stop()
        self.root.destroy()


# ============================================================
# エントリポイント
# ============================================================

def main():
    config = load_config()
    roi = ROIManager()
    logger = JsonLogger()

    root = tk.Tk()
    try:
        GUI(root, config, roi, logger)
    except Exception as e:
        print(f"起動エラー: {e}")
        return
    root.mainloop()


if __name__ == "__main__":
    main()