#!/usr/bin/env python3
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def image_paths(root):
    return sorted(
        p for p in Path(root).iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


AGGREGATE_NAMES = {"__mean__", "__avg__", "mean", "average", "avg", "aggregate", "global"}
MISSING_VALUES = {"", "todo", "na", "n/a", "none", "null", "nan"}


def read_metric_csv(path):
    if path is None:
        return {}, None
    values = {}
    aggregate = None
    empty_rows = 0
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for line_number, row in enumerate(reader, start=2):
            name = (row.get("filename") or row.get("file") or row.get("name") or "").strip()
            value = None
            for column in ("score", "value", "ma", "niqe"):
                raw = row.get(column)
                if raw is not None:
                    value = raw.strip()
                    if value:
                        break

            if value is None or value.strip().lower() in MISSING_VALUES:
                empty_rows += 1
                continue
            if not name:
                raise ValueError(f"{path}:{line_number}: colonne filename manquante")

            try:
                numeric_value = float(value)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: score non numerique: {value!r}") from exc

            scope = (row.get("scope") or "").strip().lower()
            if name.lower() in AGGREGATE_NAMES or scope in AGGREGATE_NAMES:
                aggregate = numeric_value
            else:
                values[name] = numeric_value

    if empty_rows:
        print(f"[WARN] {path}: {empty_rows} ligne(s) sans score ignoree(s).", file=sys.stderr)
    return values, aggregate


def hr_name_from_sr(name):
    stem = Path(name).stem
    suffix = Path(name).suffix
    if stem.endswith("x4"):
        stem = stem[:-2]
    return stem + suffix


def rgb_to_y(img):
    img = img.astype(np.float64)
    return 16.0 + (65.481 * img[..., 0] + 128.553 * img[..., 1] + 24.966 * img[..., 2]) / 255.0


def crop_border(img, border):
    if border <= 0:
        return img
    return img[border:-border, border:-border]


def psnr(sr, hr):
    mse = np.mean((sr - hr) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * math.log10(255.0 / math.sqrt(mse))


def load_eval_image(path, y_channel=True, crop=4):
    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)
    if y_channel:
        img = rgb_to_y(img)
    return crop_border(img, crop)


def load_pyiqa_metric(metric_name, device):
    try:
        import pyiqa
    except ImportError as exc:
        raise RuntimeError(
            "pyiqa n'est pas installe. Installe-le ou fournis un CSV de scores."
        ) from exc
    return pyiqa.create_metric(metric_name, device=device)


def compute_pyiqa_scores(metric_name, img_paths, device):
    metric = load_pyiqa_metric(metric_name, device)
    scores = {}
    for path in img_paths:
        value = metric(str(path)).item()
        scores[path.name] = float(value)
    return scores


def main():
    parser = argparse.ArgumentParser(
        description="PIRM-style evaluation: PSNR/SSIM plus Perceptual Index from Ma and NIQE."
    )
    parser.add_argument("--sr_dir", required=True)
    parser.add_argument("--hr_dir", default=None)
    parser.add_argument("--crop", type=int, default=4)
    parser.add_argument("--rgb", action="store_true")
    parser.add_argument("--ma_csv", default=None, help="CSV columns: filename,score")
    parser.add_argument("--niqe_csv", default=None, help="CSV columns: filename,score")
    parser.add_argument("--compute_niqe", action="store_true", help="Compute NIQE with pyiqa.")
    parser.add_argument("--compute_ma", action="store_true", help="Try to compute Ma with pyiqa metric name 'ma'.")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    sr_paths = image_paths(args.sr_dir)
    y_channel = not args.rgb

    psnrs, ssims = [], []
    if args.hr_dir:
        hr_dir = Path(args.hr_dir)
        for sr_path in sr_paths:
            hr_path = hr_dir / hr_name_from_sr(sr_path.name)
            if not hr_path.exists():
                hr_path = hr_dir / sr_path.name
            if not hr_path.exists():
                continue

            sr = load_eval_image(sr_path, y_channel=y_channel, crop=args.crop)
            hr = load_eval_image(hr_path, y_channel=y_channel, crop=args.crop)
            h = min(sr.shape[0], hr.shape[0])
            w = min(sr.shape[1], hr.shape[1])
            sr = sr[:h, :w]
            hr = hr[:h, :w]
            psnrs.append(psnr(sr, hr))
            ssims.append(
                structural_similarity(
                    hr,
                    sr,
                    channel_axis=None if y_channel else 2,
                    data_range=255.0,
                )
            )

    ma_scores, ma_aggregate = read_metric_csv(args.ma_csv)
    niqe_scores, niqe_aggregate = read_metric_csv(args.niqe_csv)

    if args.compute_niqe:
        niqe_scores.update(compute_pyiqa_scores("niqe", sr_paths, args.device))
    if args.compute_ma:
        ma_scores.update(compute_pyiqa_scores("ma", sr_paths, args.device))

    common_names = [path.name for path in sr_paths if path.name in ma_scores and path.name in niqe_scores]
    pi_values = [0.5 * ((10.0 - ma_scores[name]) + niqe_scores[name]) for name in common_names]

    print(f"images={len(sr_paths)}")
    if psnrs:
        print(f"PSNR={np.mean(psnrs):.4f}")
        print(f"SSIM={np.mean(ssims):.6f}")
    if pi_values:
        print(f"Ma={np.mean([ma_scores[name] for name in common_names]):.4f}")
        print(f"NIQE={np.mean([niqe_scores[name] for name in common_names]):.4f}")
        print(f"PI={np.mean(pi_values):.4f}")
        print(f"PI_source=per_image_csv images={len(common_names)}")
    elif ma_aggregate is not None and niqe_aggregate is not None:
        pi = 0.5 * ((10.0 - ma_aggregate) + niqe_aggregate)
        print(f"Ma={ma_aggregate:.4f}")
        print(f"NIQE={niqe_aggregate:.4f}")
        print(f"PI={pi:.4f}")
        print("PI_source=aggregate_csv")
    else:
        print("PI non calcule: fournir Ma et NIQE via CSV, ou --compute_niqe/--compute_ma si disponibles.")
        if args.ma_csv or args.niqe_csv:
            print(
                "CSV charges: "
                f"Ma_par_image={len(ma_scores)}, Ma_moyenne={'oui' if ma_aggregate is not None else 'non'}, "
                f"NIQE_par_image={len(niqe_scores)}, NIQE_moyenne={'oui' if niqe_aggregate is not None else 'non'}"
            )


if __name__ == "__main__":
    main()
