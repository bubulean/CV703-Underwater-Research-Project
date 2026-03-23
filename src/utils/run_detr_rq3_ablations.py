# scripts/run_detr_rq3_ablations.py
import os
import json
import argparse
import subprocess
from pathlib import Path
from datetime import datetime


ABLATIONS = [
    ("baseline", False, False),
    ("cons_only", True, False),
    ("weight_only", False, True),
    ("full", True, True),
]


def run(cmd, cwd=None):
    print(" ".join(cmd))
    p = subprocess.run(cmd, text=True, capture_output=True, cwd=cwd)
    print(p.stdout)
    if p.stderr:
        print("STDERR:\n", p.stderr)
    return p.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_py", default="src/models/DETR/train_detr.py")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--local_files_only", action="store_true")

    # DUO
    ap.add_argument("--duo_img", required=True)
    ap.add_argument("--duo_ann", required=True)
    ap.add_argument("--duo_num_classes", type=int, required=True)

    # RUOD
    ap.add_argument("--ruod_img", required=True)
    ap.add_argument("--ruod_ann", required=True)
    ap.add_argument("--ruod_num_classes", type=int, required=True)

    ap.add_argument("--out_root", default="experiments/results")
    args = ap.parse_args()

    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    exp_dir = Path(args.out_root) / f"exp_{run_id}"
    ckpt_dir = exp_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    def run_one(train_name, img_root, ann_train, num_classes):
        manifest = {}
        for name, use_cons, use_w in ABLATIONS:
            out_pt = ckpt_dir / f"detr_{train_name}_{name}.pt"

            cmd = [
                "python", args.train_py,
                "--img_root", str(img_root),
                "--ann_train", str(ann_train),
                "--num_classes", str(num_classes),
                "--epochs", str(args.epochs),
                "--batch", str(args.batch),
                "--lr", str(args.lr),
                "--device", str(args.device),
                "--num_workers", str(args.num_workers),
                "--out", str(out_pt),
            ]
            if use_cons:
                cmd.append("--use_cons")
            if use_w:
                cmd.append("--use_weighting")
            if args.local_files_only:
                cmd.append("--local_files_only")

            code = run(cmd)
            if code != 0:
                print(f"[WARN] Run failed: {train_name}/{name} (exit={code})")
            manifest[name] = str(out_pt)

        return manifest

    ckpts_duo = run_one("duo", args.duo_img, args.duo_ann, args.duo_num_classes)
    ckpts_ruod = run_one("ruod", args.ruod_img, args.ruod_ann, args.ruod_num_classes)

    (exp_dir / "manifest_method_duo.json").write_text(json.dumps(ckpts_duo, indent=2), encoding="utf-8")
    (exp_dir / "manifest_method_ruod.json").write_text(json.dumps(ckpts_ruod, indent=2), encoding="utf-8")
    print("Saved manifests to:", exp_dir)


if __name__ == "__main__":
    main()