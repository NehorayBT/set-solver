"""Accuracy of a classifier on real card crops (synth/data/real_test/<NN_name>/*.jpg).

    python train/eval_real.py --cls weights/set_classifier.pt

Folder names start with the true card id. Add your own real crops the same way to grow the test.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ATTR = [("number", lambda i: i // 27), ("color", lambda i: (i // 9) % 3),
        ("shape", lambda i: (i // 3) % 3), ("fill", lambda i: i % 3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", required=True)
    ap.add_argument("--data", default=str(Path(__file__).resolve().parents[1] / "synth/data/real_test"))
    args = ap.parse_args()
    m = YOLO(args.cls)
    files = sorted(Path(args.data).glob("*/*.jpg"))
    if not files:
        raise SystemExit(f"no crops in {args.data}: add your own as <NN_name>/*.jpg (NN = card id)")
    ok, wrong, per = 0, [], {a: 0 for a, _ in ATTR}
    for f, r in zip(files, m.predict([str(f) for f in files], imgsz=224, verbose=False)):
        t, p = int(f.parent.name[:2]), int(r.probs.top1)
        ok += t == p
        for a, fn in ATTR:
            per[a] += fn(t) == fn(p)
        if t != p:
            wrong.append(f"  {f.name}: true {f.parent.name[3:]}, predicted {m.names[p][3:]} ({float(r.probs.top1conf):.2f})")
    n = len(files)
    print(f"real cards: {ok}/{n} correct ({ok / n:.0%})   " + "  ".join(f"{a} {v / n:.0%}" for a, v in per.items()))
    print("\n".join(wrong) if wrong else "  no mistakes")


if __name__ == "__main__":
    main()
