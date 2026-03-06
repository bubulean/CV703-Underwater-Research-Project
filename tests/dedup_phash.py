#!/usr/bin/env python3
"""
pHash duplicate / near-duplicate checker between two image sets.

Example:
  python dedup_phash.py --a data/duo/images --b data/ruod/images --threshold 4 --out reports/duo_ruod_phash

Outputs:
  - <out>_summary.txt
  - <out>_matches_exact.csv
  - <out>_matches_near.csv
  - <out>_examples.json
"""

from __future__ import annotations
import os, argparse, csv, json
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
from PIL import Image
import cv2

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def iter_images(root: str) -> List[str]:
    root_p = Path(root)
    files = []
    for p in root_p.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            files.append(str(p))
    files.sort()
    return files

def phash(path: str, hash_size: int = 8, highfreq_factor: int = 4) -> int:
    img = Image.open(path).convert("L")
    size = hash_size * highfreq_factor
    img = img.resize((size, size), Image.BICUBIC)
    x = np.array(img, dtype=np.float32)

    dct = cv2.dct(x)
    dct_low = dct[:hash_size, :hash_size].copy()

    flat = dct_low.flatten()
    med = np.median(flat[1:])  # exclude DC
    bits = (dct_low > med).astype(np.uint8).flatten()

    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return int(h)

def hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()

def build_index(paths: List[str], hash_size: int, highfreq_factor: int) -> Dict[int, List[str]]:
    idx: Dict[int, List[str]] = {}
    for p in paths:
        try:
            h = phash(p, hash_size=hash_size, highfreq_factor=highfreq_factor)
        except Exception:
            continue
        idx.setdefault(h, []).append(p)
    return idx

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="root folder for dataset A images")
    ap.add_argument("--b", required=True, help="root folder for dataset B images")
    ap.add_argument("--threshold", type=int, default=4, help="Hamming distance <= threshold => near-duplicate")
    ap.add_argument("--hash_size", type=int, default=8)
    ap.add_argument("--highfreq_factor", type=int, default=4)
    ap.add_argument("--max_a", type=int, default=0, help="limit #images from A (0=all)")
    ap.add_argument("--max_b", type=int, default=0, help="limit #images from B (0=all)")
    ap.add_argument("--out", required=True, help="output prefix (folder/name without extension)")
    ap.add_argument("--examples", type=int, default=20, help="#example pairs to save")
    args = ap.parse_args()

    a_paths = iter_images(args.a)
    b_paths = iter_images(args.b)
    if args.max_a and len(a_paths) > args.max_a:
        a_paths = a_paths[:args.max_a]
    if args.max_b and len(b_paths) > args.max_b:
        b_paths = b_paths[:args.max_b]

    print(f"A images: {len(a_paths)} | B images: {len(b_paths)}")

    idx_b = build_index(b_paths, args.hash_size, args.highfreq_factor)
    b_hashes = list(idx_b.keys())

    exact_pairs: List[Tuple[str,str,int]] = []
    near_pairs: List[Tuple[str,str,int]] = []

    for apath in a_paths:
        try:
            ha = phash(apath, args.hash_size, args.highfreq_factor)
        except Exception:
            continue

        if ha in idx_b:
            for bpath in idx_b[ha]:
                exact_pairs.append((apath, bpath, 0))
            continue

        if args.threshold <= 0:
            continue

        for hb in b_hashes:
            d = hamming64(ha, hb)
            if d <= args.threshold:
                for bpath in idx_b[hb]:
                    near_pairs.append((apath, bpath, d))

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    exact_csv = args.out + "_matches_exact.csv"
    near_csv  = args.out + "_matches_near.csv"
    summary   = args.out + "_summary.txt"
    examples_json = args.out + "_examples.json"

    with open(exact_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["a_path","b_path","hamming"])
        w.writerows(exact_pairs)

    with open(near_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["a_path","b_path","hamming"])
        w.writerows(near_pairs)

    ex = {"exact": [], "near": []}
    for row in exact_pairs[:args.examples]:
        ex["exact"].append({"a": row[0], "b": row[1], "hamming": row[2]})
    for row in near_pairs[:args.examples]:
        ex["near"].append({"a": row[0], "b": row[1], "hamming": row[2]})

    with open(examples_json, "w", encoding="utf-8") as f:
        json.dump(ex, f, indent=2)

    with open(summary, "w", encoding="utf-8") as f:
        f.write("pHash overlap report\n")
        f.write(f"A root: {args.a}\nB root: {args.b}\n")
        f.write(f"A images scanned: {len(a_paths)}\nB images scanned: {len(b_paths)}\n")
        f.write(f"hash_size={args.hash_size} highfreq_factor={args.highfreq_factor}\n")
        f.write(f"near-duplicate threshold (Hamming): {args.threshold}\n\n")
        f.write(f"Exact duplicate pairs: {len(exact_pairs)}\n")
        f.write(f"Near-duplicate pairs (<= {args.threshold}): {len(near_pairs)}\n\n")
        f.write("Files:\n")
        f.write(f"- {exact_csv}\n- {near_csv}\n- {examples_json}\n")

    print(f"Wrote:\n  {summary}\n  {exact_csv}\n  {near_csv}\n  {examples_json}")
    print(f"Exact pairs: {len(exact_pairs)} | Near pairs: {len(near_pairs)} (thr={args.threshold})")

if __name__ == "__main__":
    main()
