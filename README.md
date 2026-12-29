<div align="center">

# SET Solver

**Point a phone at a game of SET® and see every SET on the table, live.**

Two small YOLO26 models trained **only on synthetic Blender renders**, running on a PC
or entirely inside a phone browser.

[![Live demo](https://img.shields.io/badge/live%20demo-set--finder.netlify.app-2ea44f?logo=netlify&logoColor=white)](https://set-finder.netlify.app/)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue)](LICENSE)
![Models](https://img.shields.io/badge/models-YOLO26n%20pose%20%2B%20cls-purple)
![Runtime](https://img.shields.io/badge/runs%20on-PyTorch%20%7C%20ONNX%20%7C%20WebGPU%2FWASM-orange)

<img src="docs/images/demo.gif" width="340" alt="SETs being selected and outlined in a phone video of a real game">

*A phone video of real cards, which the models never trained on. Every recognised card gets an icon, the panel on the left lists all SETs,
and tapping a SET outlines its three cards.*

</div>

---

## Contents

- [Try it](#try-it)
- [Results](#results)
- [How it works](#how-it-works)
- [The synthetic dataset](#the-synthetic-dataset)
- [Training](#training)
- [Inference](#inference)
- [Using the weights in your own project](#using-the-weights-in-your-own-project)
- [Reproduce everything from scratch](#reproduce-everything-from-scratch)
- [Repository layout](#repository-layout)
- [How we got here](#how-we-got-here)
- [Limitations](#limitations)
- [License and credits](#license-and-credits)

## Try it

**On your phone:** open **[set-finder.netlify.app](https://set-finder.netlify.app/)**, tap *Start camera* and point
it at the cards. Both models run on the phone itself (WebGPU when available, otherwise WebAssembly):
the picture is never uploaded. The first visit downloads about 30 MB.

**On your PC** (webcam, photo, folder or video):

```bash
git clone https://github.com/NehorayBT/set-solver.git
cd set-solver
pip install -r requirements.txt
python train/demo.py --source 0                    # webcam
python train/demo.py --source game.jpg             # a photo
python train/demo.py --source game.mp4 --save out  # a video, saved with the SETs drawn in
```

## Results

<table>
<tr>
<td width="45%"><img src="docs/images/result_low_angle.jpg" alt="Cards seen from a low angle, two SETs outlined"></td>
<td><img src="docs/images/result_top_down.jpg" alt="Twelve cards from above, one SET outlined"></td>
</tr>
<tr>
<td>Low angle, 9 cards, 2 SETs.</td>
<td>From above, 12 cards, 1 SET.</td>
</tr>
</table>

*These two are held-out synthetic renders, picked as clear examples where every card was read correctly; harder scenes do produce mistakes.*

<p align="center"><img src="docs/images/web_app.jpg" width="340" alt="The web app at phone size on a real video frame, one SET selected"></p>

*The web app at phone size, on a frame of the same video: tap a SET on the left to outline it on the picture.*

| Metric | Value |
|---|---|
| Detector, synthetic val (box mAP50-95 / pose mAP50-95) | **0.983 / 0.990** |
| Classifier, 24 hand-labelled crops of **real** cards | **24 / 24 (100%)** |
| Classifier, synthetic val top-1 / top-5 | 0.966 / 0.998 (includes blurred, dark and partly hidden cards) |
| Model size (ONNX) | detector 10.3 MB, classifier 6.6 MB |

Neither model was trained on real photos. Two caveats: the squiggle *shape* used by the card generator was fitted to
squiggles traced from real photos, and the 24 real test crops come from just one photo and one video, so treat 24/24 as
a sanity check, not a benchmark. Those pictures were found online and belong to other people, so they are not
included in this repository.

## How it works

```mermaid
flowchart LR
    A[Camera frame] --> B["<b>Stage 1</b><br/>YOLO26n-pose<br/>1 class: card<br/>+ 4 corner keypoints"]
    B --> C["Perspective warp<br/>each card → 224×224"]
    C --> D["<b>Stage 2</b><br/>YOLO26n-cls<br/>81 classes = card id"]
    D --> E["number · colour<br/>shape · fill"]
    E --> F["Every 3 cards that are<br/>all-same or all-different<br/>per attribute = SET"]
```

**Why two stages instead of one 81-class detector?**

* The detector only has to answer "where is a card?". Its four corners give the exact card outline even
  at steep angles, so the card can be warped flat before it is classified.
* The classifier always sees an upright, flat 224×224 card, whatever the camera angle. Fill (solid, striped,
  empty) depends on thin stripes, which survive much better in a flattened crop than in a small detection box.
* Each model can be retrained alone. When the squiggle shape needed fixing, only the classifier was retrained.

**Card id** (also the classifier's class index):

```
id = 27·(number−1) + 9·colour + 3·shape + fill
colour: 0 red, 1 green, 2 purple   shape: 0 diamond, 1 oval, 2 squiggle   fill: 0 solid, 1 striped, 2 empty
```

Three cards form a SET exactly when, for every attribute, the three values sum to 0 mod 3
(all the same: 3·v; all different: 0+1+2).

**Corner order.** A card is 180° symmetric, so "top-left" is ambiguous. The four keypoints use a canonical order:
start at whichever of the two candidate corners is higher in the image, and go so that the first edge is a short
side. The detector is therefore trained with no flips and no rotations (`fliplr=0`, `degrees=0`).

**Stabilising video.** The web app tracks cards between frames and shows the most frequent id of the
last 7 frames, so a single blurry frame doesn't make a card's label flicker.

## The synthetic dataset

Every training image is rendered, for two reasons:

* **Labels come for free, and they are exact.** Each card needs its four corners, its identity (number, colour,
  shape, fill) and how much of it is visible. Marking that by hand on thousands of photos would be slow and
  error-prone. In a rendered scene all of it is already known, because the pipeline placed the cards itself.
* **There was no physical deck to photograph** when the project started.

It also carried over to real life: trained only on renders, the models recognise real cards in real phone video,
as the animation at the top shows.

The `synth/` pipeline draws the cards, builds random scenes in Blender, and writes pixel-exact labels.

<img src="docs/images/synthetic_scenes.jpg" alt="Nine random synthetic scenes">

*Random scenes: different tables, lighting, camera heights, grids, card designs and objects on the table.*

### 1. Procedural cards

`synth/cards/generate_cards.py` draws all 81 cards with pycairo as vector shapes, in 24 "deck styles".
Each style randomises card size, corner radius, paper tint, ink colours, stroke width, stripe pitch, print
offset and blur. The squiggle is a parametric shape **fitted to 9 traced real squiggles** (IoU 0.94 with
the real outline), with each style varying it around the fit.

<p align="center"><img src="docs/images/deck_style.jpg" width="420" alt="All 81 cards of one generated deck style"></p>

### 2. Scene sampling (`synth/sampler/scene_sampler.py`)

Every random range lives in [`synth/config.yaml`](synth/config.yaml). Highlights:

| Aspect | Randomisation |
|---|---|
| Layout | grids 3×3, 4×3 (most common), 5×3, 6×3, 7×3, 4×4, 2×3, missing slots; or scattered cards. Per-card rotation and position jitter, occasional overlaps |
| Camera | elevation mixture: 78–90° top-down (30%), 45–78° seated (45%), 18–45° low (25%); any direction around the table; full roll for top-down shots; phone main (22–30 mm) and 2× tele (40–55 mm) lenses; 5 aspect ratios; depth of field |
| Surfaces | 60 CC0 Poly Haven textures (wood, stone, fabric, concrete...) or plain colours |
| Lighting | 40 CC0 HDRIs plus 0–3 area, point or spot lamps at 2700–6500 K |
| Material | paper roughness and specular (glare), grain |
| Distractors | draw pile, phones/books/boxes, mugs, coins, pencils, sheets under the cards |
| Exposure | auto-exposure metered **on the cards** using tiny preview renders, plus three view transforms (Standard / AgX / Khronos PBR Neutral) |

### 3. Rendering and exact labels (`synth/blender/render_scene.py`)

Blender 5.3 (Cycles, OptiX) renders each scene twice from the same camera:

* a **colour image**;
* a flat 16-bit **ID image**: R = card slot, G = region (paper / shape 1–3), B = class (card, distractor, table).

From the ID image, `synth/labels/build_annotations.py` computes, for every card and every shape, the full outline,
the visible polygons, visible fraction, truncation and per-corner visibility. Occlusion by other cards, coins or
the image border is therefore exact, not estimated. The camera model is computed outside Blender and matches
Blender's projection to 0.000 px.

<img src="docs/images/label_preview.jpg" alt="Label preview: corners and outlines over the render, and the ID render">

*Left: labels drawn over the render (outline, canonical corner order 0–3, card id). Right: the ID render they come from.*

### 4. Exports

`synth/labels/export_yolo.py` writes YOLO **detect / OBB / segment / pose** or COCO, with classes
`card`, `card81` or `shape27`. `synth/labels/export_crops.py` writes flattened 224×224 crops for the classifier.
Both add phone-camera effects at export time (exposure, white balance, noise, blur, motion blur, JPEG).
Cards that are mostly hidden are painted out, so the model never sees an unlabelled card.

## Training

Both models start from the official Ultralytics YOLO26-nano checkpoints. Training ran on one RTX 5070.

**Stage 1: detector** (`train/train_detector.py`): `yolo26n-pose`, 1 class + 4 keypoints, 20,000 scenes,
640 px, 80 epochs, batch 32, **no flips or rotations** (they would scramble the corner order).

<img src="docs/images/train_detector.png" alt="Detector training curves">

**Stage 2: classifier** (`train/train_classifier.py`): `yolo26n-cls`, 81 classes, 224 px, batch 128.
Augmentations are chosen so they cannot change a card's identity:

| Augmentation | Setting | Why |
|---|---|---|
| Horizontal / vertical flips | 0.5 | a mirrored card is the same card |
| Hue shift | 0.01 (small) | larger shifts turn red into purple |
| Random erasing | off | could erase a whole shape and change the number |
| RandAugment | off | distorts ink colours |
| Scale | 0.1 | all three shapes must stay in view |

<img src="docs/images/train_classifier.png" alt="Classifier fine-tuning curves">

The synthetic val set (~97%) is hard: it includes steep angles, blur, dark scenes and cards up to 40% hidden. `train/eval_real.py`
scores a classifier on your own real card crops (see [`train/README.md`](train/README.md)).

### How the released weights were made

| File | Recipe |
|---|---|
| `weights/set_detector_pose.pt` | `yolo26n-pose`, 80 epochs on 20,000 scenes (dataset v1) |
| `weights/set_classifier.pt` | `yolo26n-cls`, 30 epochs on dataset v1 crops, then fine-tuned 15 epochs on a mix of 6,000 new scenes (dataset v2, fitted squiggles, squiggle cards dealt 1.8× as often) and the v1 crops without squiggles |

The code in this repository is the final version (v2 cards). Generating one dataset with it and training
both stages on it, as in [Reproduce everything from scratch](#reproduce-everything-from-scratch), is the
simpler route and doesn't need the old card design.

## Inference

### Python (PyTorch)

`train/demo.py` runs the full pipeline on a webcam, image, folder or video, with a clickable SET panel:

```bash
python train/demo.py --source 0                                  # released weights from weights/
python train/demo.py --source photos/ --save results             # annotate a folder
python train/demo.py --source game.mp4 --save out --no-show --all-sets
```

In the window, click a SET in the panel (or press 1–9) to outline it, and click again (or press 0) to hide it.
`space` pauses, `n` goes to the next image, `q` quits.

### Browser (ONNX Runtime Web)

`web/` is a static site with no server-side code: `onnxruntime-web` runs both models with WebGPU or WebAssembly.
`core.js` reimplements letterboxing, detector decoding, perspective warping, SET finding and smoothing in plain
JavaScript, with no OpenCV needed.

```bash
python train/export_web.py      # .pt -> web/models/det.onnx + cls.onnx (defaults: weights/)
python web/serve.py             # HTTPS on your LAN so a phone can use its camera
```

To host it publicly, upload `index.html`, the three `.js` files and `models/` to any static HTTPS host
(the live demo uses Netlify). See [`web/README.md`](web/README.md).

## Using the weights in your own project

Everything you need is in this repo: `weights/*.pt` for PyTorch/Ultralytics and `web/models/*.onnx` for
everything else.

### With Ultralytics

```python
import sys, cv2
sys.path.insert(0, "train")                 # from the repository root
from demo import Solver, find_sets, attrs

solver = Solver("weights/set_detector_pose.pt", "weights/set_classifier.pt")
frame = cv2.imread("game.jpg")
cards = solver(frame)        # [{"quad": 4x2 corners, "id": 0..80, "cls_conf": ..., "det_conf": ...}, ...]

ids = [c["id"] for c in cards]
for a, b, c in find_sets(ids):
    print("SET:", ids[a], ids[b], ids[c])
print(attrs(ids[0]))         # (number-1, colour, shape, fill)
```

Or use the stages separately:

```python
from ultralytics import YOLO
det = YOLO("weights/set_detector_pose.pt")
r = det("game.jpg")[0]
corners = r.keypoints.xy        # (n_cards, 4, 2) in image pixels, canonical order

cls = YOLO("weights/set_classifier.pt")
p = cls(flat_card_224x224_bgr)[0]
card_id = p.probs.top1          # 0..80, see the formula above
```

### With ONNX (any language)

| Model | Input | Output |
|---|---|---|
| `det.onnx` | `images` float32 `[1, 3, 640, 640]`, RGB / 255, letterboxed (centred, padding 114/255) | `[1, 1000, 18]`: `x1 y1 x2 y2 score class` then 4 × `(x, y, visibility)`, in letterbox pixels. Already NMS-free: just keep rows with score > 0.4 |
| `cls.onnx` | `images` float32 `[N, 3, 224, 224]`, RGB / 255, dynamic batch | `[N, 81]` softmax probabilities; argmax = card id |

To make the classifier's input: order the four corners so the first edge is a **short** side, then warp them to
`(0,0) (224,0) (224,224) (0,224)` (see `short_edge_first` in `train/demo.py` or `warpCard` in `web/core.js`).

## Reproduce everything from scratch

Needs Python 3.10+, [Blender 5.3](https://www.blender.org/download/), and an NVIDIA GPU (renders also work on CPU, slowly).

```bash
pip install -r requirements.txt                       # plus torch for your CUDA version, see train/README.md
cd synth
python assets/download_assets.py                      # ~1 GB of CC0 HDRIs and textures from Poly Haven
python run_pipeline.py --out data/test --count 5      # quick check: look at data/test/previews/
python run_pipeline.py --out data/v1 --count 20000    # full dataset; resumable, re-run after a stop
cd ..
python synth/labels/export_yolo.py --data synth/data/v1 --task pose --classes card
python synth/labels/export_crops.py --data synth/data/v1
python train/train_detector.py   --data synth/data/v1/export/pose_card/dataset.yaml
python train/train_classifier.py --data synth/data/v1/export/crops
python train/demo.py --det runs/pose/cards/weights/best.pt --cls runs/classify/cards/weights/best.pt --source 0
```

Rendering 20,000 scenes took about 14 hours on an RTX 5070. Detailed guides:
[`synth/README.md`](synth/README.md) (data), [`train/README.md`](train/README.md) (training),
[`web/README.md`](web/README.md) (phone app).

## Repository layout

```
synth/                        synthetic data pipeline
  config.yaml                   every random range (cards, layout, camera, lights, render)
  cards/generate_cards.py       81 cards × N deck styles, with exact shape outlines
  sampler/scene_sampler.py      seed → scene JSON (cards, layout, camera, lights, surface, objects)
  blender/render_scene.py       Blender: colour image + ID image, card-metered auto-exposure
  labels/                       annotations, YOLO/COCO exports, classifier crops, previews
  assets/download_assets.py     CC0 HDRIs and textures from Poly Haven
  tools/check_exposure.py       finds washed-out renders and marks them for re-rendering
  run_pipeline.py               runs it all, chunked and resumable
train/                        training, evaluation, export, desktop demo
weights/                      released PyTorch weights (detector + classifier)
web/                          phone web app (static) + ONNX models
docs/images/                  README pictures
```

## How we got here

The first classifier was trained on cards with an approximate squiggle outline. On real photos it was
correct on most cards but kept reading **solid squiggles as ovals**: at a distance, a filled blob of the wrong
outline looks more like an oval than like a real squiggle.

The fix was data, not model size:

1. **Measure the real shape.** Nine squiggles from real photos were traced and a 7-parameter model was fitted to
   them (centre-line bend and tilt, thickness, waist pinch, end lobes, end roundness, lean). The old shape had an
   IoU of 0.64 with the real outline; the fitted one 0.94.
2. **New deck styles.** 24 styles with squiggles randomised around the fit (80% in the real orientation, 20% mirrored).
3. **Targeted data.** 6,000 new scenes with squiggle cards dealt 1.8× as often.
4. **Fine-tune only the classifier**, keeping the detector, on the new crops plus the old non-squiggle crops.

Result on the real test crops: 22/24 → **24/24**. Earlier fixes along the way: card-metered auto-exposure (the
first renders exposed for the whole frame and ~23% of scenes had washed-out white cards), objects that no
longer cut into the cards, and corner-visibility checks that work for cards filling the frame.

## Limitations

* Trained on the standard SET design (diamond, oval, squiggle in red, green, purple). Unusual decks or editions
  with other shapes or colours will need new card styles in `generate_cards.py`.
* Very small cards (far away, or many cards in a wide shot) and strong motion blur still cause misreads; the video
  smoothing hides most single-frame errors.
* The real test set is small (24 crops from two sources). Real card photos you own and can share are the most useful contribution.
* Speed depends on the phone: browsers without WebGPU fall back to WebAssembly, which is noticeably slower.

## License and credits

* Code and weights: **[AGPL-3.0](LICENSE)**. The models are trained with
  [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is AGPL-3.0, so the weights are released
  under the same terms. Closed-source use requires an Ultralytics enterprise license.
* HDRIs and textures: [Poly Haven](https://polyhaven.com) (CC0), downloaded by the script, not redistributed here.
* In-browser inference: [ONNX Runtime Web](https://onnxruntime.ai/).
* Rendering: [Blender](https://www.blender.org/).

SET® is a registered trademark of its owner. This is an independent hobby project, not affiliated with or
endorsed by the makers of the game.
