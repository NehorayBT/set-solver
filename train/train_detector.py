"""Stage 1: train the card detector (one class "card" + its 4 corners, YOLO pose).

    python train/train_detector.py --data synth/data/v1/export/pose_card/dataset.yaml

Results go to runs/pose/<name>/ (best weights: weights/best.pt).
Run from the set_solver folder. Needs: pip install ultralytics (and a CUDA build of PyTorch).
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset.yaml from labels/export_yolo.py --task pose")
    ap.add_argument("--model", default="yolo26n-pose.pt", help="yolo26n/s-pose.pt or yolo11n/s-pose.pt")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32, help="-1 = pick automatically from GPU memory")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--name", default="cards")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted run (same --name)")
    args = ap.parse_args()

    if args.resume:
        YOLO(str(Path(f"runs/pose/{args.name}/weights/last.pt").resolve())).train(resume=True)
        return
    YOLO(args.model).train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        workers=args.workers, project=str(Path("runs/pose").resolve()), name=args.name, exist_ok=False,
        patience=25,
        # The 4 corners are labelled in a fixed order (start at the upper of the two
        # possible start corners, then around the card). Mirroring or rotating images
        # would break that rule, so those augmentations stay off.
        fliplr=0.0, flipud=0.0, degrees=0.0,
        # everything else: standard YOLO augmentation (mosaic, scale, translate, colour)
        mosaic=1.0, close_mosaic=10, scale=0.5, translate=0.1,
        hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
    )


if __name__ == "__main__":   # required on Windows (data loader workers)
    main()
