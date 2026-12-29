# SET synthetic dataset generator

Renders random tables with SET cards in Blender and writes exact labels for every card and
every shape. Every random range is in `config.yaml`.

```
cards/generate_cards.py      81 cards x N deck styles (textures, region maps, exact shape outlines)
sampler/scene_sampler.py     seed -> scene JSON (cards, layout, camera, lights, surface, distractors)
blender/render_scene.py      Blender 5.3: colour image + flat ID image of the same view
labels/build_annotations.py  scene + ID image -> master annotation JSON per image
labels/visualize.py          label overlays, to check by eye
labels/export_yolo.py        YOLO detect / obb / seg / pose, or COCO; classes card / card81 / shape27
labels/export_crops.py       flattened card crops + attribute CSV (stage-2 classifier)
assets/download_assets.py    free CC0 HDRIs + table textures from Poly Haven
tools/check_exposure.py      finds washed-out renders (--redo marks them for re-rendering)
run_pipeline.py              runs everything in order
```

## 1. Setup (once)

```
cd set_solver/synth
pip install -r requirements.txt
python assets/download_assets.py          # ~1 GB: 40 HDRIs + 60 textures (2k). Smaller: --hdris 15 --textures 20 --res 1k
```

Without downloaded assets everything still works, but surfaces are plain colours and lighting is basic.
Photos of your own tables or floors can go in `assets/textures_custom/` (jpg/png, assumed about 1 x 1 m).

## 2. Quick test (5 scenes)

```
python run_pipeline.py --out data/test --count 5
```

Blender is found automatically in `C:\Program Files\Blender Foundation\`. If it isn't, add
`--blender "C:\path\to\blender.exe"`. Then look at `data/test/previews/`:

* green outline = card is labelled, red = too hidden (ignored)
* cyan = visible part of the card (from the ID render)
* dots 0-3 = corner order used for pose/OBB (green visible, orange hidden)
* right half = the ID render

## 3. Full dataset

```
python run_pipeline.py --out data/v1 --count 20000 --previews 50
```

It renders in chunks of 200 scenes per Blender process and prints an ETA. It's **resumable**:
run the same command again after a stop or crash and it continues where it left off.
To add more images later, use `--start 20000 --count 10000`.

## 4. Export for training

```
python labels/export_yolo.py --data data/v1 --task pose --classes card     # detector: card + 4 corners
python labels/export_crops.py --data data/v1                                 # classifier crops
```

Other options: `--task detect|obb|seg|pose|coco` and `--classes card|card81|shape27`.
Each export goes to `data/v1/export/<task>_<classes>/` with a `dataset.yaml` for Ultralytics:

```
yolo pose train data=data/v1/export/pose_card/dataset.yaml model=yolo26n-pose.pt imgsz=640 fliplr=0
```

`fliplr=0` matters for pose: mirroring an image changes the corner order.

The exporters also add camera effects: phone-like auto exposure, white balance, noise, blur, motion blur
and JPEG quality. Every image gets the same effects each time you export. `--no-postfx` turns this off.
Cards below `--min-visible` (default 30% of the card) are painted out so the model never sees an unlabelled card.

## Data layout

```
data/v1/scenes/000123.json        what to render (also the ground truth geometry)
data/v1/images/000123.jpg         colour render
data/v1/idmaps/000123.png         16-bit ID render: R = card slot+1, G = region (1 paper, 2-4 shape 0-2),
                                  B = class (0 background, 1 card, 2 distractor, 3 table)
data/v1/meta/000123.json          Blender camera + timing (its presence marks the scene as done)
data/v1/annotations/000123.json   master labels (see below)
data/v1/previews/000123.jpg       label overlays
```

Per card, the annotation file has:
* `card_id`, `number`, `color`, `shape`, `fill`
* `corners` (card order TL, TR, BR, BL) and `corners_canonical`
* `outline`, `visible_polygons`, `bbox_visible`, `bbox_full_clipped`
* `visible_frac`, `unoccluded_frac`, `truncated`, `corner_visibility`
* `shapes` (each with its own outline, visible polygons, boxes and visibility)

Coordinates are continuous pixels: pixel (i, j) covers [i, i+1).

**Card id** = `((number*3 + color)*3 + shape)*3 + fill`, where each attribute index is 0..2:
number 1/2/3 · color red/green/purple · shape diamond/oval/squiggle · fill solid/striped/empty.

## Cards

`python cards/generate_cards.py --preview` regenerates the textures (24 styles by default, in `cards/out_v2/`; see `cards:` in `config.yaml`).
Card frame: portrait card, origin at the top-left corner, x right, y down, in millimetres.
