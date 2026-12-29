"""Export the trained models to ONNX for the web app (web/models/det.onnx, web/models/cls.onnx).

    python train/export_web.py
    python train/export_web.py --det runs/pose/cards/weights/best.pt --cls runs/classify/cards/weights/best.pt

Detector: NMS-free YOLO26 output [1, N, 18] (box, score, class, 4 corners x/y/visibility).
Classifier: variable batch, so all card crops of a frame run in one call. Output = 81 probabilities.
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", default=str(ROOT / "weights/set_detector_pose.pt"))
    ap.add_argument("--cls", default=str(ROOT / "weights/set_classifier.pt"))
    ap.add_argument("--out", default=str(ROOT / "web/models"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    d = YOLO(args.det).export(format="onnx", imgsz=640, opset=17, simplify=True, nms=False)
    shutil.copy(d, out / "det.onnx")
    c = YOLO(args.cls).export(format="onnx", imgsz=224, opset=17, simplify=True, dynamic=True)
    shutil.copy(c, out / "cls.onnx")
    print(f"\nweb models written to {out}")


if __name__ == "__main__":
    main()
