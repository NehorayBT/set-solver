"""One command for the whole pipeline: cards -> scenes -> Blender renders -> labels -> previews.

Quick test (5 scenes, label previews in data/test/previews):
    python run_pipeline.py --out data/test --count 5

Full dataset (resumable: run the same command again after a stop or crash):
    python run_pipeline.py --out data/v1 --count 30000 --previews 50

Then export what you want to train on, e.g.
    python labels/export_yolo.py --data data/v1 --task pose --classes card
    python labels/export_crops.py --data data/v1

Blender is found automatically on Windows (C:/Program Files/Blender Foundation/...) or on
PATH; otherwise pass --blender "C:/path/to/blender.exe".
"""
from __future__ import annotations

import argparse
import glob
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable


def find_blender(given: str | None) -> list[str]:
    if given == "python":                       # use the bpy pip module in this Python
        return [PY]
    if given:
        return [given, "-b", "--factory-startup", "-P"]
    cands = sorted(glob.glob("C:/Program Files/Blender Foundation/Blender */blender.exe"),
                   key=lambda p: [int(x) if x.isdigit() else 0 for x in Path(p).parent.name.split()[-1].split(".")])
    exe = cands[-1] if cands else shutil.which("blender")
    if not exe:
        sys.exit("Blender not found. Pass --blender \"C:/Program Files/Blender Foundation/Blender 5.3/blender.exe\"")
    return [exe, "-b", "--factory-startup", "-P"]


def run(cmd: list[str]) -> int:
    print("  $", " ".join(f'"{c}"' if " " in c else c for c in cmd), flush=True)
    return subprocess.call(cmd)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="dataset folder, e.g. data/test or data/v1")
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--blender", default=None, help="path to blender.exe (or 'python' to use the bpy module)")
    ap.add_argument("--device", default="AUTO", help="AUTO, OPTIX, CUDA or CPU")
    ap.add_argument("--chunk", type=int, default=200, help="scenes per Blender process")
    ap.add_argument("--previews", type=int, default=20, help="label previews to draw (0 = none)")
    ap.add_argument("--steps", default="cards,sample,render,labels,previews")
    args = ap.parse_args()
    steps = set(args.steps.split(","))
    out = Path(args.out).resolve()

    import yaml
    cards_dir = ROOT / yaml.safe_load(open(args.config))["cards"]["out_dir"]
    if "cards" in steps and not (cards_dir / "index.json").exists():
        print("[1/5] generating card textures")
        if run([PY, str(ROOT / "cards" / "generate_cards.py"), "--config", args.config, "--preview"]):
            sys.exit("card generation failed")

    if "sample" in steps:
        print("[2/5] sampling scenes")
        if run([PY, str(ROOT / "sampler" / "scene_sampler.py"), "--config", args.config,
                "--out", str(out), "--count", str(args.count), "--start", str(args.start)]):
            sys.exit("scene sampling failed")

    if "render" in steps:
        print("[3/5] rendering with Blender")
        base = find_blender(args.blender)
        script = str(ROOT / "blender" / "render_scene.py")
        t0 = time.time()
        end = args.start + args.count
        for s in range(args.start, end, args.chunk):
            n = min(args.chunk, end - s)
            cmd = base + [script, "--", "--root", str(ROOT), "--data", str(out),
                          "--start", str(s), "--count", str(n), "--device", args.device]
            for attempt in range(2):                 # one retry if Blender crashes
                if run(cmd) == 0:
                    break
                print(f"  ! Blender exited with an error on scenes {s}..{s + n - 1}, retrying", flush=True)
            done = len(list((out / "meta").glob("*.json")))
            el = time.time() - t0
            rate = (s + n - args.start) / el if el > 0 else 0
            eta = (end - s - n) / rate / 3600 if rate > 0 else 0
            print(f"  rendered {done} total | {el / 60:.1f} min elapsed | ~{eta:.1f} h left", flush=True)

    if "labels" in steps:
        print("[4/5] building annotations")
        if run([PY, str(ROOT / "labels" / "build_annotations.py"), "--data", str(out)]):
            sys.exit("annotation failed")

    if "previews" in steps and args.previews > 0:
        print("[5/5] drawing label previews")
        run([PY, str(ROOT / "labels" / "visualize.py"), "--data", str(out), "--count", str(args.previews)])
        print(f"\nDone. Look at {out / 'previews'}")


if __name__ == "__main__":
    main()
