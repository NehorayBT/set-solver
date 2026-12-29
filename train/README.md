# Training and running the SET solver (two stages)

```
camera frame ──► [1] detector (YOLO26 pose) ──► each card's 4 corners
                                     │
           warp each card flat (224x224) ◄┘
                                     │
                 [2] classifier (YOLO26 cls, 81 classes) ──► card id ──► number / colour / shape / fill
                                     │
                         every 3 cards that are all-same or all-different per attribute = SET
```

Run everything from the repository root. For the exact history of the released weights in `weights/`,
see "How the released weights were made" in the main README.

## 0. PyTorch (once)

RTX 50-series GPUs need a PyTorch build for CUDA 12.8 or newer:

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 1. Generate and export the data

See `synth/README.md` for rendering. Then:

```
python synth/labels/export_yolo.py --data synth/data/v1 --task pose --classes card    # detector
python synth/labels/export_crops.py --data synth/data/v1                                # classifier crops
```

## 2. Train the detector

```
python train/train_detector.py --data synth/data/v1/export/pose_card/dataset.yaml
```

Output: `runs/pose/cards/weights/best.pt`. To continue after a stop: `--resume`.
Watch `pose mAP50-95` in the log. `runs/pose/cards/val_batch0_pred.jpg` shows predictions.

## 3. Train the classifier

```
python train/train_classifier.py --data synth/data/v1/export/crops
```

Output: `runs/classify/cards/weights/best.pt`. `top1_acc` on the synthetic val set ends around 0.97:
that set includes blurred, dark and partly hidden cards. Also run the real-card check below.

Optional fine-tune on a second, independently rendered dataset (the released classifier
was made in a similar way; `--prefix` lets several datasets share one crops folder):

```
python synth/run_pipeline.py --out synth/data/v2 --count 6000 --previews 30
python synth/labels/export_crops.py --data synth/data/v2 --out synth/data/cls_mix --prefix v2_
python synth/labels/export_crops.py --data synth/data/v1 --out synth/data/cls_mix --prefix v1_
python train/train_classifier.py --data synth/data/cls_mix --model runs/classify/cards/weights/best.pt --epochs 15 --name cards_ft
```

## 4. Real-world check

Put flattened 224x224 crops of real cards in `synth/data/real_test/<NN_name>/*.jpg`, where `NN` is the
true two-digit card id (for example `33_2-red-squiggle-solid/`). No real crops ship with this repository.

```
python train/eval_real.py --cls runs/classify/cards/weights/best.pt
```

## 5. Try it

```
python train/demo.py --source 0                                   # webcam, released weights
python train/demo.py --det runs/pose/cards/weights/best.pt --cls runs/classify/cards/weights/best.pt --source photo.jpg
```

`--source` is a webcam index, an image, a folder or a video. Add `--save results` to save the result
(annotated images, or `<video>_sets.mp4`). Each card gets a small icon on its corner, and the panel on
the left lists every SET. Click a SET in the panel (or press 1-9) to outline its cards on the picture;
click it again (or press 0) to hide it. `space` pauses, `q` quits, `n`/Enter goes to the next image.
`--all-sets` outlines every SET at once (useful with `--no-show --save`).

## 6. Phone browser

```
python train/export_web.py --det runs/pose/cards/weights/best.pt --cls runs/classify/cards/weights/best.pt
python web/serve.py             # then open the printed https address on your phone
```

Without arguments `export_web.py` exports the released weights. See `web/README.md`.

## Why these settings

* **Detector:** no flips or rotations, because the 4 corners are labelled in a fixed order.
* **Classifier:** flips are fine (a mirrored card is the same card). It uses no random erasing (could hide a shape),
  no RandAugment (distorts ink colours), and crops at most 10% away (all shapes stay in view).
* **Models:** `yolo26n-*`. YOLO26 needs no separate NMS step, so the ONNX export runs as-is in a browser.
  `yolo26s-*` is a bigger, more accurate option if the phone can afford it.
* **Classifier batch 128:** validation uses twice the batch; larger batches ran out of GPU memory on Windows.
