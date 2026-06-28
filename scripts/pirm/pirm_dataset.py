#!/usr/bin/env python3
from pathlib import Path
import zipfile
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from urllib.request import urlretrieve


DEFAULT_PIRM_DATASET_URL = (
    "https://www.dropbox.com/scl/fi/cmcho8ohzv3wdral1f3a4/"
    "PIRM_dataset.zip?rlkey=8efg8qdkufaq1btdzdf77n2jx&e=1&dl=1"
)
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def image_paths(root):
    root = Path(root)
    if not root.exists():
        return []
    return sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def normalize_download_url(url):
    """Force direct download for common Dropbox shared links."""
    parts = urlsplit(url)
    query = dict(parse_qsl(parts.query, keep_blank_values=True))
    if "dropbox.com" in parts.netloc:
        query["dl"] = "1"
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))


def _progress_hook(block_num, block_size, total_size):
    if total_size <= 0:
        return
    downloaded = min(block_num * block_size, total_size)
    percent = int(downloaded * 100 / total_size)
    if percent % 10 == 0:
        print(f"[DOWNLOAD] {percent:3d}%", end="\r")


def download_file(url, dst, force=False):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not force:
        print(f"[SKIP] Archive deja presente: {dst}")
        return dst

    url = normalize_download_url(url)
    print(f"[DOWNLOAD] {url}")
    print(f"           -> {dst}")
    urlretrieve(url, dst, reporthook=_progress_hook)
    print("[DOWNLOAD] termine")
    return dst


def extract_zip(archive_path, out_dir):
    archive_path = Path(archive_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[EXTRACT] {archive_path} -> {out_dir}")
    with zipfile.ZipFile(archive_path) as zf:
        zf.extractall(out_dir)


def split_dirs(pirm_root, split="Validation"):
    root = resolve_pirm_root(pirm_root)
    split_root = root / split
    return split_root / "Original", split_root / "4x_downsampled"


def is_pirm_root(root):
    root = Path(root)
    return (
        (root / "Validation" / "Original").is_dir()
        and (root / "Validation" / "4x_downsampled").is_dir()
    )


def resolve_pirm_root(pirm_root):
    root = Path(pirm_root)
    if is_pirm_root(root):
        return root
    if root.exists():
        for child in root.iterdir():
            if child.is_dir() and is_pirm_root(child):
                return child
    return root


def validate_pirm_split(pirm_root, split="Validation", expected_count=100):
    hr_dir, lr_dir = split_dirs(pirm_root, split=split)
    hr_paths = image_paths(hr_dir)
    lr_paths = image_paths(lr_dir)
    hr_names = {p.name for p in hr_paths}
    lr_names = {p.name for p in lr_paths}
    missing_lr = sorted(hr_names - lr_names)
    missing_hr = sorted(lr_names - hr_names)

    ok = hr_dir.is_dir() and lr_dir.is_dir() and not missing_lr and not missing_hr
    if expected_count is not None:
        ok = ok and len(hr_paths) == expected_count and len(lr_paths) == expected_count

    return {
        "ok": ok,
        "hr_dir": hr_dir,
        "lr_dir": lr_dir,
        "hr_count": len(hr_paths),
        "lr_count": len(lr_paths),
        "missing_lr": missing_lr,
        "missing_hr": missing_hr,
    }


def ensure_pirm_dataset(
    pirm_root,
    archive_path,
    url=DEFAULT_PIRM_DATASET_URL,
    download=True,
    force_download=False,
    split="Validation",
    expected_count=100,
    dry_run=False,
):
    status = validate_pirm_split(pirm_root, split=split, expected_count=expected_count)
    if status["ok"]:
        print(f"[OK] Dataset PIRM deja pret: {resolve_pirm_root(pirm_root)}")
        print(f"     {split}/Original: {status['hr_count']} images")
        print(f"     {split}/4x_downsampled: {status['lr_count']} images")
        return status

    archive_path = Path(archive_path)
    if not archive_path.exists():
        if not download:
            raise FileNotFoundError(
                f"Dataset PIRM introuvable dans {pirm_root} et archive absente: {archive_path}. "
                "Relance sans --no_download ou telecharge l'archive manuellement."
            )
        if dry_run:
            print(f"[DRY-RUN] Telechargerait PIRM vers {archive_path}")
            return status
        download_file(url, archive_path, force=force_download)
    elif force_download:
        if dry_run:
            print(f"[DRY-RUN] Re-telechargerait PIRM vers {archive_path}")
            return status
        download_file(url, archive_path, force=True)

    if dry_run:
        print(f"[DRY-RUN] Extraierait {archive_path} vers {pirm_root}")
        return status

    extract_zip(archive_path, pirm_root)
    status = validate_pirm_split(pirm_root, split=split, expected_count=expected_count)
    if not status["ok"]:
        raise RuntimeError(
            "Le dataset PIRM a ete extrait, mais la structure attendue n'a pas ete trouvee. "
            f"Attendu: {split}/Original et {split}/4x_downsampled dans {pirm_root}."
        )
    return status
