#!/usr/bin/env python3
from pathlib import Path
import argparse
import re
import shutil
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

DEFAULT_SOURCE_DIRS = {
    "DIV2K": (
        "DIV2K_train_HR",
        "DIV2K_train_HR/DIV2K_train_HR",
        "DIV2K/DIV2K_train_HR",
        "DIV2K",
    ),
    "Flickr2K": (
        "Flickr2K",
        "Flickr2K/Flickr2K_HR",
        "Flickr2K_HR",
        "Flickr2K_train_HR",
        "Flickr2K/Flickr2K_train_HR",
    ),
    "OST": (
        "OutdoorSceneTrain_v2",
        "OST",
        "OST/OutdoorSceneTrain_v2",
    ),
}

EXPECTED_COUNTS = {
    "DIV2K": 800,
    "Flickr2K": 2650,
    "OST": None,
}


def image_files(root):
    root = Path(root)
    if not root.exists():
        return []
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def safe_stem(stem):
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem.strip())
    return stem.strip("._-") or "image"


def trailing_number(stem):
    match = re.search(r"(\d+)$", stem)
    if not match:
        return None
    return int(match.group(1))


def normalized_name(dataset, src, index):
    suffix = src.suffix.lower()
    stem = src.stem
    if stem.startswith(f"{dataset}_"):
        return src.name

    number = trailing_number(stem)

    if dataset == "DIV2K" and number is not None:
        return f"DIV2K_{number:04d}{suffix}"
    if dataset == "Flickr2K" and number is not None:
        return f"Flickr2K_{number:04d}{suffix}"
    if dataset == "OST":
        return f"OST_{index:06d}_{safe_stem(stem)}{suffix}"
    return f"{dataset}_{index:06d}_{safe_stem(stem)}{suffix}"


def resolve_source(root, explicit_dir, dataset):
    if explicit_dir is not None:
        return Path(explicit_dir).resolve()

    for rel in DEFAULT_SOURCE_DIRS[dataset]:
        candidate = (root / rel).resolve()
        if candidate.exists():
            return candidate
    return None


def count_existing(fused_dir):
    return {
        "DIV2K": len(list(fused_dir.glob("DIV2K_*"))),
        "Flickr2K": len(list(fused_dir.glob("Flickr2K_*"))),
        "OST": len(list(fused_dir.glob("OST_*"))),
    }


def link_or_copy(src, dst, mode):
    if dst.exists() or dst.is_symlink():
        return "skip_existing"

    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        dst.symlink_to(src.resolve())
    elif mode == "hardlink":
        dst.hardlink_to(src.resolve())
    elif mode == "copy":
        shutil.copy2(src, dst)
    else:
        raise ValueError(f"Unsupported mode: {mode}")
    return "added"


def build_plan(dataset, source_dir, fused_dir, limit=None):
    images = image_files(source_dir)
    prefixed = [p for p in images if p.name.startswith(f"{dataset}_")]
    if prefixed:
        images = prefixed
    if limit is not None:
        images = images[:limit]

    planned = []
    used_names = set()
    for index, src in enumerate(images, start=1):
        name = normalized_name(dataset, src, index)
        if name in used_names:
            suffix = src.suffix.lower()
            stem = Path(name).stem
            name = f"{stem}_{index:06d}{suffix}"
        used_names.add(name)
        planned.append((src, fused_dir / name))
    return planned


def summarize_plan(dataset, source_dir, planned):
    existing = sum(1 for _, dst in planned if dst.exists() or dst.is_symlink())
    to_add = len(planned) - existing
    expected = EXPECTED_COUNTS[dataset]
    print(f"[{dataset}]")
    print(f"  source: {source_dir}")
    print(f"  images source: {len(planned)}")
    if expected is not None:
        status = "OK" if len(planned) == expected else "WARN"
        print(f"  expected article count: {expected} ({status})")
    print(f"  already in fused: {existing}")
    print(f"  to add: {to_add}")
    if planned:
        print(f"  example: {planned[0][0].name} -> {planned[0][1].name}")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Build a fused ESRGAN HR dataset from DIV2K, Flickr2K and OST "
            "without deleting or overwriting existing files. Dry-run by default."
        )
    )
    parser.add_argument("--root", type=Path, default=Path("data/datasets"))
    parser.add_argument("--fused_dir", type=Path, default=Path("data/datasets/ESRGAN_fused/HR"))
    parser.add_argument("--div2k_dir", type=Path, default=None)
    parser.add_argument("--flickr2k_dir", type=Path, default=None)
    parser.add_argument("--ost_dir", type=Path, default=None)
    parser.add_argument("--mode", choices=("symlink", "hardlink", "copy"), default="symlink")
    parser.add_argument("--apply", action="store_true", help="Actually create links/copies. Default is dry-run.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if DIV2K/Flickr2K counts differ from the ESRGAN paper.",
    )
    parser.add_argument(
        "--limit_per_source",
        type=int,
        default=None,
        help="Debug option: only plan the first N images per source.",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    fused_dir = args.fused_dir.resolve()

    print(f"root: {root}")
    print(f"fused_dir: {fused_dir}")
    print(f"mode: {args.mode}")
    print("action: APPLY" if args.apply else "action: DRY-RUN (no file will be created)")
    print()

    if fused_dir.exists():
        before = count_existing(fused_dir)
    else:
        before = {"DIV2K": 0, "Flickr2K": 0, "OST": 0}
    print("[existing fused dataset]")
    for name, count in before.items():
        print(f"  {name}: {count}")
    print(f"  Total: {sum(before.values())}")
    print()

    sources = {
        "DIV2K": resolve_source(root, args.div2k_dir, "DIV2K"),
        "Flickr2K": resolve_source(root, args.flickr2k_dir, "Flickr2K"),
        "OST": resolve_source(root, args.ost_dir, "OST"),
    }

    plans = {}
    strict_errors = []
    for dataset, source_dir in sources.items():
        if source_dir is None or not source_dir.exists():
            print(f"[{dataset}]")
            print("  source: missing, skipped")
            print()
            if args.strict and EXPECTED_COUNTS[dataset] is not None:
                strict_errors.append(f"{dataset}: missing source")
            continue

        planned = build_plan(dataset, source_dir, fused_dir, limit=args.limit_per_source)
        plans[dataset] = planned
        summarize_plan(dataset, source_dir, planned)
        print()

        expected = EXPECTED_COUNTS[dataset]
        if args.strict and expected is not None and len(planned) != expected:
            strict_errors.append(f"{dataset}: expected {expected}, found {len(planned)}")

    if strict_errors:
        print("[STRICT] Dataset count check failed:", file=sys.stderr)
        for err in strict_errors:
            print(f"  - {err}", file=sys.stderr)
        return 2

    if not args.apply:
        print("[DRY-RUN] No file was created. Add --apply to create links/copies.")
        return 0

    created = skipped = 0
    for dataset, planned in plans.items():
        for src, dst in planned:
            result = link_or_copy(src, dst, args.mode)
            if result == "added":
                created += 1
            else:
                skipped += 1

    after = count_existing(fused_dir)
    print("[APPLY DONE]")
    print(f"  created: {created}")
    print(f"  skipped existing: {skipped}")
    print("[final fused dataset]")
    for name, count in after.items():
        print(f"  {name}: {count}")
    print(f"  Total: {sum(after.values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
