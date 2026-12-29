"""Run both models on an image, a folder, a video or a webcam, and mark the SETs.

    python train/demo.py --source 0                      # released weights from weights/
    python train/demo.py --det runs/pose/cards/weights/best.pt --cls runs/classify/cards/weights/best.pt --source 0
    python train/demo.py --det ... --cls ... --source photo.jpg --save out.jpg

--source: webcam index (0, 1, ...), image file, folder of images, or video file.
In the window: click a SET in the left panel (or press 1-9) to show it on the picture,
click it again (or press 0) to hide it. space = pause, q = quit, n / Enter = next image.
--all-sets draws every SET at once (handy with --no-show --save).

Pipeline per frame:
  1. detector -> each card's 4 corners
  2. warp each card to a 224x224 square (same as the training crops)
  3. classifier -> card id -> number, colour, shape, fill
  4. every 3 cards where each attribute is all-same or all-different = a SET
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from card_icons import card_icon, paste

NUMBERS = ["1", "2", "3"]
COLORS = ["red", "green", "purple"]
SHAPES = ["diamond", "oval", "squiggle"]
FILLS = ["solid", "striped", "empty"]
SET_COLORS = [(0, 220, 255), (255, 80, 255), (80, 255, 80), (255, 160, 0), (0, 120, 255), (255, 255, 0)]


def attrs(cid: int) -> tuple[int, int, int, int]:
    return cid // 27, (cid // 9) % 3, (cid // 3) % 3, cid % 3


def find_sets(ids: list[int]) -> list[tuple[int, int, int]]:
    """Indices of all SETs: per attribute the three values sum to 0 mod 3
    (all same: 3x, all different: 0+1+2)."""
    a = [attrs(i) for i in ids]
    return [t for t in itertools.combinations(range(len(ids)), 3)
            if all((a[t[0]][k] + a[t[1]][k] + a[t[2]][k]) % 3 == 0 for k in range(4))]


def short_edge_first(q: np.ndarray) -> np.ndarray:
    """Make edge 0->1 a short side of the card, so the warp never turns it 90 degrees."""
    d = lambda i, j: np.linalg.norm(q[i] - q[j])  # noqa: E731
    return np.roll(q, -1, 0) if d(0, 1) + d(2, 3) > d(1, 2) + d(3, 0) else q


class Solver:
    def __init__(self, det_path, cls_path, imgsz=640, conf=0.4, crop=224, device=None):
        self.det, self.cls = YOLO(det_path), YOLO(cls_path)
        self.imgsz, self.conf, self.crop, self.device = imgsz, conf, crop, device
        self.dst = np.float32([[0, 0], [crop, 0], [crop, crop], [0, crop]])

    def __call__(self, frame):
        r = self.det.predict(frame, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        if r.keypoints is None or len(r.keypoints) == 0:
            return []
        quads = [short_edge_first(q) for q in r.keypoints.xy.cpu().numpy().astype(np.float32)]
        crops = [cv2.warpPerspective(frame, cv2.getPerspectiveTransform(q, self.dst), (self.crop, self.crop),
                                     flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE) for q in quads]
        preds = self.cls.predict(crops, imgsz=self.crop, device=self.device, verbose=False)
        cards = []
        for q, p, dc in zip(quads, preds, r.boxes.conf.cpu().numpy()):
            cid = int(p.probs.top1)
            cards.append({"quad": q, "id": cid, "cls_conf": float(p.probs.top1conf), "det_conf": float(dc)})
        return cards


def screen_size() -> tuple[int, int]:
    """Usable screen area for the window (90% of the screen; 1600 x 900 if unknown)."""
    try:
        import ctypes                                   # Windows
        u = ctypes.windll.user32
        u.SetProcessDPIAware()
        return int(u.GetSystemMetrics(0) * 0.9), int(u.GetSystemMetrics(1) * 0.85)
    except Exception:
        pass
    try:
        import tkinter                                   # macOS / Linux
        r = tkinter.Tk(); r.withdraw()
        w, h = r.winfo_screenwidth(), r.winfo_screenheight(); r.destroy()
        return int(w * 0.9), int(h * 0.85)
    except Exception:
        return 1600, 900


def set_key(cards, t) -> tuple:
    """A SET identified by its three card ids, so the selection survives from frame to frame."""
    return tuple(sorted(cards[i]["id"] for i in t))


def draw(frame, cards, highlight):
    """Card outlines + icons; thick coloured strokes around the cards of the SETs in
    `highlight` = [(set, colour), ...]."""
    out = frame.copy()
    H, W = out.shape[:2]
    for k, (t, col) in enumerate(highlight):
        for i in t:
            q = cards[i]["quad"]
            c = q.mean(0)
            grown = (c + (q - c) * (1.07 + 0.05 * (k % 4))).astype(np.int32)
            cv2.polylines(out, [grown], True, col, max(3, H // 180), cv2.LINE_AA)
    for c in cards:
        q = c["quad"]
        cv2.polylines(out, [q.astype(np.int32)], True, (255, 255, 255), 1, cv2.LINE_AA)
        short = min(np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4))
        ih = int(np.clip(short * 0.55, 28, 0.13 * min(H, W)))
        icon = card_icon(c["id"], ih)
        corner = q[np.argmin(q.sum(1))]            # the card's corner nearest the image's top-left
        paste(out, icon, int(corner[0] - icon.shape[1] * 0.5), int(corner[1] - ih * 0.5))
    return out


def set_panel(height, width, sets, cards, selected):
    """Left-hand panel, one row per SET. Returns the panel and the rows' (y0, y1, key)."""
    panel = np.full((height, width, 3), 32, np.uint8)
    fs = max(0.5, height / 1400)
    title = f"{len(sets)} SET" + ("" if len(sets) == 1 else "s") + f"  ({len(cards)} cards)"
    cv2.putText(panel, title, (12, int(34 * fs + 8)), 0, fs, (255, 255, 255), max(1, int(2 * fs)), cv2.LINE_AA)
    hint = "click a SET to show it" if sets else "no SET in view"
    cv2.putText(panel, hint, (12, int(58 * fs + 14)), 0, fs * 0.65, (160, 160, 160), 1, cv2.LINE_AA)
    top = int(58 * fs + 30)
    rows = []
    if not sets:
        return panel, rows
    pad, bar = 10, 6
    ih = int((width - 2 * pad - bar - 4 * 8) / 3 / 0.68)          # icon height from the panel width
    if len(sets) * (ih + 14) > height - top:                        # shrink icons to fit more rows
        ih = max(26, (height - top) // len(sets) - 14)
    rows_fit = max(1, (height - top) // (ih + 14))
    shown = sets if len(sets) <= rows_fit else sets[: rows_fit - 1]
    y = top
    for k, t in enumerate(shown):
        key = set_key(cards, t)
        col = SET_COLORS[k % len(SET_COLORS)]
        if key == selected:                                          # selected row: lighter background
            cv2.rectangle(panel, (2, y - 6), (width - 3, y + ih + 6), (78, 78, 78), -1)
            cv2.rectangle(panel, (2, y - 6), (width - 3, y + ih + 6), col, 2)
        cv2.rectangle(panel, (pad, y), (pad + bar, y + ih), col, -1)
        cv2.putText(panel, str(k + 1), (pad - 2, y + ih + 4), 0, fs * 0.45, (190, 190, 190), 1, cv2.LINE_AA)
        x = pad + bar + 8
        for i in t:
            ic = card_icon(cards[i]["id"], ih)
            paste(panel, ic, x, y, shadow=False)
            x += ic.shape[1] + 8
        rows.append((y - 6, y + ih + 7, key))
        y += ih + 14
    if len(shown) < len(sets):
        cv2.putText(panel, f"+{len(sets) - len(shown)} more", (pad, y + int(22 * fs)), 0, fs * 0.8,
                    (200, 200, 200), 1, cv2.LINE_AA)
    return panel, rows


class View:
    """Draws frame + panel and keeps the user's SET selection (clicks / number keys)."""

    def __init__(self, all_sets=False):
        self.selected = None          # key (card ids) of the selected SET
        self.rows = []
        self.panel_w = 0
        self.all_sets = all_sets
        self.dirty = False
        self.scale = 1.0              # display scale (window = picture * scale)
        self.max_w, self.max_h = screen_size()

    def show(self, img):
        """Show the picture scaled to fit the screen, keeping its proportions
        (saved files stay full size)."""
        h, w = img.shape[:2]
        self.scale = min(1.0, self.max_w / w, self.max_h / h)
        if self.scale < 1.0:
            img = cv2.resize(img, (round(w * self.scale), round(h * self.scale)), interpolation=cv2.INTER_AREA)
        cv2.imshow("SET", img)

    def render(self, frame, cards, sets):
        sets = sorted(sets, key=lambda t: set_key(cards, t))       # stable order between frames
        H, W = frame.shape[:2]
        self.panel_w = max(200, int(0.24 * min(H, W) * 1.6))
        panel, self.rows = set_panel(H, self.panel_w, sets, cards, self.selected)
        if self.all_sets:
            hl = [(t, SET_COLORS[k % len(SET_COLORS)]) for k, t in enumerate(sets)]
        else:
            hl = [(t, SET_COLORS[k % len(SET_COLORS)]) for k, t in enumerate(sets)
                  if set_key(cards, t) == self.selected]
        self.dirty = False
        return np.hstack([panel, draw(frame, cards, hl)])

    def toggle(self, key):
        self.selected = None if key == self.selected else key
        self.dirty = True

    def on_mouse(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        x, y = x / self.scale, y / self.scale        # window -> full-size picture coordinates
        if x >= self.panel_w:
            return
        for y0, y1, key in self.rows:
            if y0 <= y < y1:
                self.toggle(key)
                return

    def on_key(self, k):
        if k == ord("0"):
            self.selected, self.dirty = None, True
        elif ord("1") <= k <= ord("9") and k - ord("1") < len(self.rows):
            self.toggle(self.rows[k - ord("1")][2])


def analyse(solver, frame):
    cards = solver(frame)
    return cards, find_sets([c["id"] for c in cards])


def main():
    ap = argparse.ArgumentParser()
    weights = Path(__file__).resolve().parents[1] / "weights"
    ap.add_argument("--det", default=str(weights / "set_detector_pose.pt"))
    ap.add_argument("--cls", default=str(weights / "set_classifier.pt"))
    ap.add_argument("--source", default="0")
    ap.add_argument("--save", default=None, help="output image / folder / video path")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--all-sets", action="store_true", help="draw every SET on the picture")
    args = ap.parse_args()
    solver = Solver(args.det, args.cls, args.imgsz, args.conf)
    view = View(all_sets=args.all_sets)
    src = Path(args.source)
    if not args.no_show:
        cv2.namedWindow("SET", cv2.WINDOW_AUTOSIZE)    # window = picture size: never stretched
        cv2.setMouseCallback("SET", view.on_mouse)

    if src.is_dir() or src.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
        files = sorted(p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")) if src.is_dir() else [src]
        save = Path(args.save).resolve() if args.save else None
        # --save is a folder when the source is a folder or the path has no image extension
        save_is_dir = save is not None and (src.is_dir() or save.suffix.lower() not in (".jpg", ".jpeg", ".png"))
        if save is not None:
            (save if save_is_dir else save.parent).mkdir(parents=True, exist_ok=True)
        for p in files:
            frame = cv2.imread(str(p))
            if frame is None:
                print(f"{p}: could not read the image")
                continue
            cards, sets = analyse(solver, frame)
            print(f"{p.name}: {len(cards)} cards, {len(sets)} SETs")
            out = view.render(frame, cards, sets)
            quit_all = False
            if not args.no_show:
                view.show(out)
                while True:                              # stay on this image until n / Enter / space / q
                    k = cv2.waitKey(30) & 0xFF
                    view.on_key(k)
                    if view.dirty:
                        out = view.render(frame, cards, sets)
                        view.show(out)
                    if k in (ord("n"), 13, ord(" ")):
                        break
                    if k == ord("q") or cv2.getWindowProperty("SET", cv2.WND_PROP_VISIBLE) < 1:
                        quit_all = True
                        break
            if save is not None:                         # saved as last shown (with the selected SET)
                dst = save / p.name if save_is_dir else save
                if not cv2.imwrite(str(dst), out):
                    raise SystemExit(f"could not write {dst}")
                print(f"  saved {dst}")
            if quit_all:
                break
        cv2.destroyAllWindows()
        return

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        raise SystemExit(f"could not open {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not args.source.isdigit() else 0
    save = None
    if args.save:
        save = Path(args.save).resolve()
        if save.suffix.lower() not in (".mp4", ".avi", ".mov"):    # a folder was given
            name = "webcam" if args.source.isdigit() else Path(args.source).stem
            save = save / f"{name}_sets.mp4"
        save.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    paused = False
    n = 0
    frame = cards = sets = None
    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            cards, sets = analyse(solver, frame)
            out = view.render(frame, cards, sets)
            n += 1
            if total and n % 30 == 0:
                print(f"\r  frame {n}/{total}", end="", flush=True)
            if save is not None:
                if writer is None:
                    h, w = out.shape[:2]
                    writer = cv2.VideoWriter(str(save), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                writer.write(out)
            if not args.no_show:
                view.show(out)
        elif view.dirty and frame is not None:           # paused: redraw when the selection changes
            view.show(view.render(frame, cards, sets))
        if args.no_show:
            continue
        k = cv2.waitKey(1 if not paused else 30) & 0xFF
        view.on_key(k)
        if k == ord("q") or cv2.getWindowProperty("SET", cv2.WND_PROP_VISIBLE) < 1:
            break
        if k == ord(" "):
            paused = not paused
    cap.release()
    if writer:
        writer.release()
        print(f"\nsaved {save}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
