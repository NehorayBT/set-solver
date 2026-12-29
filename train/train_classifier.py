"""Stage 2: train the card classifier on flattened card crops (81 classes).

    python train/train_classifier.py --data synth/data/v1/export/crops

The class folders are named "NN_..." with NN = card id, so the predicted class index IS the
card id: number = id // 27 + 1, colour = (id // 9) % 3, shape = (id // 3) % 3, fill = id % 3.
Results go to runs/classify/<name>/ (best weights: weights/best.pt).
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="crops folder from labels/export_crops.py")
    ap.add_argument("--model", default="yolo26n-cls.pt", help="yolo26n/s-cls.pt or yolo11n/s-cls.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=128, help="validation uses 2x this")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default="cards")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted run (same --name)")
    args = ap.parse_args()

    if args.resume:
        YOLO(str(Path(f"runs/classify/{args.name}/weights/last.pt").resolve())).train(resume=True)
        return
    YOLO(args.model).train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        workers=args.workers, project=str(Path("runs/classify").resolve()), name=args.name, patience=10,
        # A card keeps its class when mirrored or turned upside down -> flips are safe.
        fliplr=0.5, flipud=0.5,
        # Crops must keep all shapes: crop at most 10% of the area away (default 50%),
        # no random erasing (it could hide a shape and change the count),
        # no RandAugment (solarize/posterize distort the ink colours).
        scale=0.1, erasing=0.0, auto_augment=None,
        # gentle colour jitter: never enough to turn red into purple
        hsv_h=0.01, hsv_s=0.3, hsv_v=0.3,
    )


if __name__ == "__main__":
    main()
