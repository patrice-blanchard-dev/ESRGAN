#!/usr/bin/env python3
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train.train_esrgan import train_esrgan


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Run a shorter ESRGAN training stage with the article-aligned training loop."
    )
    parser.add_argument("--hr_dir", required=True)
    parser.add_argument("--psnr_ckpt", required=True)
    parser.add_argument("--save_dir", default="./checkpoints_esrgan_finetune")
    parser.add_argument("--num_iters", type=int, default=50_000)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--patch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--accum_steps", type=int, default=2)
    parser.add_argument("--no_amp", action="store_true")
    args = parser.parse_args()

    train_esrgan(
        hr_dir=args.hr_dir,
        psnr_ckpt=args.psnr_ckpt,
        save_dir=args.save_dir,
        num_iters=args.num_iters,
        batch_size=args.batch_size,
        patch_size=args.patch_size,
        num_workers=args.num_workers,
        accum_steps=args.accum_steps,
        amp=not args.no_amp,
    )


if __name__ == "__main__":
    main()
