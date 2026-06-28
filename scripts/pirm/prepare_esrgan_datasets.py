#!/usr/bin/env python3
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import shutil
import sys
import zipfile
from pathlib import Path
from urllib.request import urlretrieve


OST_PROJECT_URL = "https://mmlab.ie.cuhk.edu.hk/projects/SFTGAN/"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def image_files(root):
    if not root.exists():
        return []
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def download(url, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        print(f"[SKIP] Archive deja presente: {dst}")
        return dst
    print(f"[DOWNLOAD] {url}")
    print(f"           -> {dst}")
    urlretrieve(url, dst)
    return dst


def extract_zip(archive, out_dir):
    marker = out_dir / ".extracted"
    if marker.exists():
        print(f"[SKIP] Archive deja extraite: {out_dir}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[EXTRACT] {archive} -> {out_dir}")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(out_dir)
    marker.write_text(str(archive) + "\n", encoding="utf-8")


def find_existing_training_sources(root):
    fused = root / "ESRGAN_fused" / "HR"
    return {
        "DIV2K": len(list(fused.glob("DIV2K_*"))),
        "Flickr2K": len(list(fused.glob("Flickr2K_*"))),
        "OST": len(list(fused.glob("OST_*"))),
    }


def link_or_copy(src, dst, mode):
    if dst.exists() or dst.is_symlink():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        dst.symlink_to(src.resolve())
    elif mode == "hardlink":
        dst.hardlink_to(src.resolve())
    elif mode == "copy":
        shutil.copy2(src, dst)
    else:
        raise ValueError(f"Mode non supporte: {mode}")
    return True


def add_images_to_fused(images, fused_dir, prefix, mode):
    added = 0
    for idx, src in enumerate(images, start=1):
        stem = src.stem
        suffix = src.suffix.lower()
        dst = fused_dir / f"{prefix}_{idx:06d}_{stem}{suffix}"
        if link_or_copy(src, dst, mode):
            added += 1
    return added


def prepare_ost(root, fused_dir, ost_dir, archive_path, download_ost, ost_url, mode):
    archives_dir = root / "archives"
    raw_dir = Path(ost_dir).resolve() if ost_dir else root / "OST"

    if archive_path is None:
        archive_path = archives_dir / "OST_dataset.zip"
    else:
        archive_path = Path(archive_path)

    if download_ost:
        if not ost_url:
            raise ValueError(
                "Aucune URL directe OST n'est configuree. Le site officiel "
                f"fournit OST via Google Drive/Baidu: {OST_PROJECT_URL}. "
                "Telecharge l'archive puis utilise --ost_archive, ou donne une "
                "URL directe avec --ost_url."
            )
        download(ost_url, archive_path)

    if not archive_path.exists() and not raw_dir.exists():
        raise FileNotFoundError(
            "OST est manquant. Telecharge l'archive depuis le projet officiel "
            f"{OST_PROJECT_URL}, puis relance avec --ost_archive "
            "/chemin/OST_dataset.zip. Si tu as une URL directe, utilise "
            "--download_ost --ost_url URL."
        )

    if archive_path.exists() and not ost_dir:
        extract_zip(archive_path, raw_dir)

    ost_images = image_files(raw_dir)
    if not ost_images:
        raise RuntimeError(f"Aucune image OST trouvee dans {raw_dir}.")

    added = add_images_to_fused(ost_images, fused_dir, "OST", mode)
    print(f"[OK] OST images trouvees: {len(ost_images)}")
    print(f"[OK] OST images ajoutees dans {fused_dir}: {added}")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare DIV2K + Flickr2K + OST for ESRGAN training."
    )
    parser.add_argument("--root", type=Path, default=Path("data/datasets"))
    parser.add_argument("--fused_dir", type=Path, default=Path("data/datasets/ESRGAN_fused/HR"))
    parser.add_argument("--download_ost", action="store_true")
    parser.add_argument("--ost_url", type=str, default=None)
    parser.add_argument("--ost_dir", type=Path, default=None)
    parser.add_argument("--ost_archive", type=Path, default=None)
    parser.add_argument(
        "--mode",
        choices=("symlink", "hardlink", "copy"),
        default="symlink",
        help="Comment ajouter les images au dossier fusionne.",
    )
    args = parser.parse_args()

    args.root = args.root.resolve()
    args.fused_dir = args.fused_dir.resolve()
    args.fused_dir.mkdir(parents=True, exist_ok=True)

    before = find_existing_training_sources(args.root)
    print("[INFO] Images deja presentes dans le dataset fusionne:")
    for name, count in before.items():
        print(f"       {name}: {count}")

    prepare_ost(
        root=args.root,
        fused_dir=args.fused_dir,
        ost_dir=args.ost_dir,
        archive_path=args.ost_archive,
        download_ost=args.download_ost,
        ost_url=args.ost_url,
        mode=args.mode,
    )

    after = find_existing_training_sources(args.root)
    print("[INFO] Dataset fusionne final:")
    for name, count in after.items():
        print(f"       {name}: {count}")
    print(f"       Total: {sum(after.values())}")

    if after["DIV2K"] != 800 or after["Flickr2K"] != 2650:
        print(
            "[WARN] L'article utilise 800 images DIV2K et 2650 images Flickr2K. "
            "Verifie ton dossier fusionne.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
