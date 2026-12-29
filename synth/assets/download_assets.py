"""Download free (CC0) HDRIs and surface textures from Poly Haven and write assets/manifest.json.

Standard library only. Safe to re-run: files already present are skipped.

    python assets/download_assets.py                    # 40 HDRIs + 60 textures at 2k (~1 GB)
    python assets/download_assets.py --hdris 15 --textures 20 --res 1k   # small starter set

Poly Haven assets are CC0 (public domain): https://polyhaven.com/license
You can also drop photos of your own tables/floors into assets/textures_custom/ —
the sampler picks them up automatically (assumed to cover about 1 x 1 m).
"""
from __future__ import annotations

import argparse
import json
import random
import time
import urllib.request
from pathlib import Path

API = "https://api.polyhaven.com"
UA = {"User-Agent": "set-solver-synth/0.1 (synthetic dataset generator)"}
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# surfaces people play cards on get a high weight; odd ones a small one
TEXTURE_WEIGHTS = {"wood": 4, "fabric": 4, "floor": 3, "carpet": 4, "indoor": 2, "plaster": 1.5,
                   "concrete": 1.5, "tiles": 1.5, "marble": 2, "stone": 1, "leather": 2,
                   "metal": 0.7, "plastic": 1.5, "paper": 2, "outdoor": 0.3, "terrain": 0.3,
                   "ground": 0.3, "rock": 0.3, "sand": 0.2, "brick": 0.2, "roofing": 0.05}
HDRI_WEIGHTS = {"indoor": 5, "studio": 2, "urban": 1, "outdoor": 0.8, "skies": 0.5, "nature": 0.5}


def get_json(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def download(url, dst: Path):
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers=UA)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.replace(dst)
            return
        except Exception as e:  # noqa: BLE001
            print(f"    retry {attempt + 1}: {e}")
            time.sleep(2 + attempt * 3)
    raise RuntimeError(f"failed: {url}")


def weighted_pick(assets: dict, weights: dict, n: int, rng: random.Random):
    scored = []
    for aid, info in assets.items():
        cats = [c.lower() for c in info.get("categories", [])]
        w = max([weights.get(c, 0.1) for c in cats] or [0.1])
        scored.append((rng.random() ** (1.0 / w), aid))       # weighted sampling without replacement
    return [aid for _, aid in sorted(scored, reverse=True)[:n]]


def pick_file(files: dict, keys, res, fmts):
    for k in keys:
        if k in files and res in files[k]:
            for f in fmts:
                if f in files[k][res]:
                    return files[k][res][f]["url"]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hdris", type=int, default=40)
    ap.add_argument("--textures", type=int, default=60)
    ap.add_argument("--res", default="2k", choices=["1k", "2k", "4k"])
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    man_path = HERE / "manifest.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {"hdris": [], "textures": []}
    have_h = {h["id"] for h in manifest["hdris"]}
    have_t = {t["id"] for t in manifest["textures"]}

    print("listing HDRIs ...")
    hdris = get_json(f"{API}/assets?t=hdris")
    for i, aid in enumerate(weighted_pick(hdris, HDRI_WEIGHTS, args.hdris, rng)):
        if aid in have_h:
            continue
        try:
            files = get_json(f"{API}/files/{aid}")
            url = pick_file(files, ["hdri"], args.res, ["hdr", "exr"])
            if not url:
                continue
            dst = HERE / "hdris" / f"{aid}_{args.res}{Path(url).suffix}"
            print(f"  [{i + 1}/{args.hdris}] HDRI {aid}")
            download(url, dst)
            manifest["hdris"].append({"id": aid, "file": dst.relative_to(ROOT).as_posix(),
                                      "categories": hdris[aid].get("categories", [])})
            man_path.write_text(json.dumps(manifest, indent=1))
        except Exception as e:  # noqa: BLE001
            print(f"  skip {aid}: {e}")

    print("listing textures ...")
    tex = get_json(f"{API}/assets?t=textures")
    for i, aid in enumerate(weighted_pick(tex, TEXTURE_WEIGHTS, args.textures, rng)):
        if aid in have_t:
            continue
        try:
            files = get_json(f"{API}/files/{aid}")
            entry = {"id": aid, "name": aid, "categories": tex[aid].get("categories", []),
                     "size_mm": tex[aid].get("dimensions") or [2000, 2000]}
            for key, cands in {"diffuse": ["Diffuse", "diff"], "normal": ["nor_gl", "Normal"],
                               "rough": ["Rough", "rough"]}.items():
                url = pick_file(files, cands, args.res, ["jpg", "png"])
                if url:
                    dst = HERE / "textures" / aid / f"{key}_{args.res}{Path(url).suffix}"
                    download(url, dst)
                    entry[key] = dst.relative_to(ROOT).as_posix()
            if "diffuse" not in entry:
                continue
            print(f"  [{i + 1}/{args.textures}] texture {aid}  {entry['size_mm']} mm")
            manifest["textures"].append(entry)
            man_path.write_text(json.dumps(manifest, indent=1))
        except Exception as e:  # noqa: BLE001
            print(f"  skip {aid}: {e}")

    print(f"done: {len(manifest['hdris'])} HDRIs, {len(manifest['textures'])} textures -> {man_path}")
    print("Note: scenes sampled BEFORE downloading use plain surfaces; re-sample (new --out folder) to use them.")


if __name__ == "__main__":
    main()
