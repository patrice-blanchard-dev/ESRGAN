#!/usr/bin/env python3
from pathlib import Path
import argparse
import shutil
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.pirm.pirm_dataset import DEFAULT_PIRM_DATASET_URL, ensure_pirm_dataset, image_paths, split_dirs


def link_or_copy(src, dst, mode, dry_run=False):
    if dst.exists() or dst.is_symlink():
        return "skip"
    if dry_run:
        return "would_add"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        dst.symlink_to(src.resolve())
    elif mode == "hardlink":
        dst.hardlink_to(src.resolve())
    elif mode == "copy":
        shutil.copy2(src, dst)
    else:
        raise ValueError(f"Mode inconnu: {mode}")
    return "added"


def check_matching_names(hr_dir, sr_dir):
    hr_names = {p.name for p in image_paths(hr_dir)}
    sr_names = {p.name for p in image_paths(sr_dir)}
    return sorted(hr_names - sr_names), sorted(sr_names - hr_names)


def transfer_folder(src_dir, dst_dir, mode, dry_run=False):
    src_paths = image_paths(src_dir)
    added = skipped = would_add = 0
    for src in src_paths:
        result = link_or_copy(src, Path(dst_dir) / src.name, mode=mode, dry_run=dry_run)
        if result == "added":
            added += 1
        elif result == "would_add":
            would_add += 1
        else:
            skipped += 1
    return {"source_count": len(src_paths), "added": added, "would_add": would_add, "skipped": skipped}


def main():
    parser = argparse.ArgumentParser(
        description="Prepare external/PIRM2018 folders for the official MATLAB PIRM evaluation. Dry-run by default."
    )
    parser.add_argument("--pirm_root", type=Path, default=Path("data/datasets/PIRM"))
    parser.add_argument("--archive", type=Path, default=Path("data/datasets/archives/PIRM_dataset.zip"))
    parser.add_argument("--dataset_url", default=DEFAULT_PIRM_DATASET_URL)
    parser.add_argument("--no_download", action="store_true")
    parser.add_argument("--force_download", action="store_true")
    parser.add_argument("--split", default="Validation", choices=("Validation", "Test"))
    parser.add_argument("--expected_count", type=int, default=100)
    parser.add_argument("--sr_dir", type=Path, default=Path("results/pirm/validation_interp_alpha_0.8_bp"))
    parser.add_argument("--external_dir", type=Path, default=Path("external/PIRM2018"))
    parser.add_argument("--mode", choices=("symlink", "hardlink", "copy"), default="symlink")
    parser.add_argument("--apply", action="store_true", help="Actually create links/copies. Default is dry-run.")
    args = parser.parse_args()

    dry_run = not args.apply
    ensure_pirm_dataset(
        args.pirm_root,
        archive_path=args.archive,
        url=args.dataset_url,
        download=not args.no_download,
        force_download=args.force_download,
        split=args.split,
        expected_count=args.expected_count,
        dry_run=dry_run,
    )
    hr_dir, _ = split_dirs(args.pirm_root, split=args.split)

    if not args.sr_dir.exists():
        raise FileNotFoundError(
            f"Dossier SR introuvable: {args.sr_dir}. Lance d'abord scripts/pirm/run_pirm_validation.py."
        )

    missing_sr, extra_sr = check_matching_names(hr_dir, args.sr_dir)
    if missing_sr or extra_sr:
        raise RuntimeError(
            "Les noms HR/SR ne correspondent pas. "
            f"HR sans SR: {missing_sr[:5]} ; SR sans HR: {extra_sr[:5]}"
        )

    hr_count = len(image_paths(hr_dir))
    sr_count = len(image_paths(args.sr_dir))
    if args.expected_count is not None and (hr_count != args.expected_count or sr_count != args.expected_count):
        raise RuntimeError(f"Compte inattendu: HR={hr_count}, SR={sr_count}, attendu={args.expected_count}")

    official_hr = args.external_dir / "self_validation_HR"
    official_sr = args.external_dir / "your_results"

    print("[INFO] Preparation evaluation officielle PIRM")
    print(f"  HR source : {hr_dir}")
    print(f"  SR source : {args.sr_dir}")
    print(f"  HR cible  : {official_hr}")
    print(f"  SR cible  : {official_sr}")
    print(f"  mode      : {args.mode}")
    print("  action    : APPLY" if args.apply else "  action    : DRY-RUN")

    hr_stats = transfer_folder(hr_dir, official_hr, mode=args.mode, dry_run=dry_run)
    sr_stats = transfer_folder(args.sr_dir, official_sr, mode=args.mode, dry_run=dry_run)
    print(f"[HR] {hr_stats}")
    print(f"[SR] {sr_stats}")

    print("\nCommande MATLAB a lancer ensuite depuis le terminal:")
    print(f"cd {args.external_dir}")
    print('matlab -batch "evaluate_results"')
    print("\nAlternative depuis l'interface MATLAB:")
    print(f"cd('{(PROJECT_ROOT / args.external_dir).resolve()}')")
    print("evaluate_results")


if __name__ == "__main__":
    main()
