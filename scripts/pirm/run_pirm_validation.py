#!/usr/bin/env python3
from pathlib import Path
import argparse
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.pirm.pirm_dataset import DEFAULT_PIRM_DATASET_URL, ensure_pirm_dataset, image_paths, split_dirs


def run_command(cmd, dry_run=False, capture_path=None):
    printable = " ".join(str(x) for x in cmd)
    if dry_run:
        print(f"[DRY-RUN] {printable}")
        if capture_path:
            print(f"          -> ecrirait {capture_path}")
        return ""

    print(f"[RUN] {printable}")
    if capture_path:
        result = subprocess.run(cmd, cwd=PROJECT_ROOT, text=True, capture_output=True, check=True)
        capture_path.parent.mkdir(parents=True, exist_ok=True)
        capture_path.write_text(result.stdout + result.stderr, encoding="utf-8")
        print(result.stdout, end="")
        if result.stderr:
            print(result.stderr, end="", file=sys.stderr)
        print(f"[OK] Log sauvegarde: {capture_path}")
        return result.stdout

    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)
    return ""


def has_images(path, expected_count=None):
    count = len(image_paths(path))
    if expected_count is None:
        return count > 0
    return count >= expected_count


def maybe_run_inference(lr_dir, ckpt, out_dir, expected_count, overwrite, dry_run):
    if has_images(out_dir, expected_count=expected_count) and not overwrite:
        print(f"[SKIP] Resultats deja presents: {out_dir}")
        return
    cmd = [
        sys.executable,
        "scripts/inference/inference_esrgan.py",
        "--lr_dir", str(lr_dir),
        "--ckpt", str(ckpt),
        "--out_dir", str(out_dir),
    ]
    run_command(cmd, dry_run=dry_run)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run the local PIRM validation pipeline: download/check dataset, "
            "inference, interpolation, back-projection and PSNR/SSIM logs."
        )
    )
    parser.add_argument("--pirm_root", type=Path, default=Path("data/datasets/PIRM"))
    parser.add_argument("--archive", type=Path, default=Path("data/datasets/archives/PIRM_dataset.zip"))
    parser.add_argument("--dataset_url", default=DEFAULT_PIRM_DATASET_URL)
    parser.add_argument("--no_download", action="store_true", help="Do not download the dataset if missing.")
    parser.add_argument("--force_download", action="store_true")
    parser.add_argument("--split", default="Validation", choices=("Validation", "Test"))
    parser.add_argument("--expected_count", type=int, default=100)
    parser.add_argument("--psnr_ckpt", type=Path, default=Path("checkpoints/psnr/psnr_iter_350000.pth"))
    parser.add_argument("--esrgan_ckpt", type=Path, default=Path("checkpoints/esrgan/esrgan_iter_250000.pth"))
    parser.add_argument("--alpha", type=float, default=0.8)
    parser.add_argument("--results_root", type=Path, default=Path("results/pirm"))
    parser.add_argument("--interp_ckpt", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip_back_projection", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    ensure_pirm_dataset(
        args.pirm_root,
        archive_path=args.archive,
        url=args.dataset_url,
        download=not args.no_download,
        force_download=args.force_download,
        split=args.split,
        expected_count=args.expected_count,
        dry_run=args.dry_run,
    )
    hr_dir, lr_dir = split_dirs(args.pirm_root, split=args.split)

    split_name = args.split.lower()
    alpha_tag = str(args.alpha).replace(".", "_")
    interp_ckpt = args.interp_ckpt or Path("checkpoints/interp") / f"interp_alpha_{args.alpha}.pth"

    psnr_out = args.results_root / f"{split_name}_psnr_iter_350000"
    esrgan_out = args.results_root / f"{split_name}_esrgan_iter_250000"
    interp_out = args.results_root / f"{split_name}_interp_alpha_{args.alpha}"
    bp_out = args.results_root / f"{split_name}_interp_alpha_{args.alpha}_bp"
    metrics_dir = args.results_root / "metrics"

    if not args.psnr_ckpt.exists():
        raise FileNotFoundError(f"Checkpoint PSNR introuvable: {args.psnr_ckpt}")
    if not args.esrgan_ckpt.exists():
        raise FileNotFoundError(f"Checkpoint ESRGAN introuvable: {args.esrgan_ckpt}")

    maybe_run_inference(lr_dir, args.psnr_ckpt, psnr_out, args.expected_count, args.overwrite, args.dry_run)
    maybe_run_inference(lr_dir, args.esrgan_ckpt, esrgan_out, args.expected_count, args.overwrite, args.dry_run)

    if interp_ckpt.exists() and not args.overwrite:
        print(f"[SKIP] Checkpoint interpole deja present: {interp_ckpt}")
    else:
        run_command([
            sys.executable,
            "scripts/pirm/interpolate_networks.py",
            "--psnr_ckpt", str(args.psnr_ckpt),
            "--esrgan_ckpt", str(args.esrgan_ckpt),
            "--alpha", str(args.alpha),
            "--save_path", str(interp_ckpt),
        ], dry_run=args.dry_run)

    maybe_run_inference(lr_dir, interp_ckpt, interp_out, args.expected_count, args.overwrite, args.dry_run)

    if not args.skip_back_projection:
        if has_images(bp_out, expected_count=args.expected_count) and not args.overwrite:
            print(f"[SKIP] Back-projection deja presente: {bp_out}")
        else:
            run_command([
                sys.executable,
                "scripts/pirm/pirm_back_projection.py",
                "--sr_dir", str(interp_out),
                "--lr_dir", str(lr_dir),
                "--out_dir", str(bp_out),
                "--iterations", "10",
                "--step", "1.0",
            ], dry_run=args.dry_run)

    eval_targets = {
        "psnr": psnr_out,
        "esrgan": esrgan_out,
        f"interp_alpha_{alpha_tag}": interp_out,
    }
    if not args.skip_back_projection:
        eval_targets[f"interp_alpha_{alpha_tag}_bp"] = bp_out

    for name, sr_dir in eval_targets.items():
        run_command([
            sys.executable,
            "scripts/pirm/evaluate_pirm.py",
            "--sr_dir", str(sr_dir),
            "--hr_dir", str(hr_dir),
        ], dry_run=args.dry_run, capture_path=metrics_dir / f"{split_name}_{name}.txt")

    print("[DONE] Pipeline PIRM local termine." if not args.dry_run else "[DRY-RUN DONE]")


if __name__ == "__main__":
    main()
