#!/usr/bin/env python3
"""Download DeepAllo benchmark assets (dataset + checkpoints).

This script fetches the published pickled features from Zenodo and the
fine-tuned ProtBERT multitask weights from Hugging Face, placing them in the
locations expected by the vendor/deepallo-main workflow.

Requires: requests, tqdm, huggingface_hub (installed by DeepAllo requirements).
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path
from typing import Iterable, Optional

import requests
from tqdm import tqdm

try:
    from huggingface_hub import snapshot_download
except ImportError as exc:  # pragma: no cover - optional dependency check
    snapshot_download = None  # type: ignore[arg-type]


class DownloadSpec:
    def __init__(self, url: str, target: Path, checksum: Optional[str] = None):
        self.url = url
        self.target = target
        self.checksum = checksum

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"DownloadSpec(url={self.url!r}, target={str(self.target)!r})"


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def download_file(spec: DownloadSpec, force: bool = False) -> None:
    ensure_parent(spec.target)
    if spec.target.exists() and not force:
        if spec.checksum:
            expected = spec.checksum.split(":", 1)[-1]
            actual = md5sum(spec.target)
            if actual.lower() == expected.lower():
                print(f"[skip] {spec.target} (checksum OK)")
                return
            print(f"[warn] {spec.target} checksum mismatch (expected {expected}, got {actual}); re-downloading")
        else:
            print(f"[skip] {spec.target} (already exists)" )
            return

    response = requests.get(spec.url, stream=True, timeout=60)
    response.raise_for_status()
    total = int(response.headers.get("Content-Length", 0))
    tmp_path = spec.target.with_suffix(spec.target.suffix + ".tmp")
    with tmp_path.open("wb") as fh, tqdm(total=total, unit="B", unit_scale=True, desc=spec.target.name) as pbar:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                fh.write(chunk)
                pbar.update(len(chunk))
    tmp_path.replace(spec.target)
    print(f"[ok] downloaded {spec.target}")

    if spec.checksum:
        expected = spec.checksum.split(":", 1)[-1]
        actual = md5sum(spec.target)
        if actual.lower() != expected.lower():
            raise RuntimeError(f"Checksum mismatch for {spec.target}: expected {expected}, got {actual}")


def ensure_vendor_layout(project_root: Path) -> None:
    deepallo_dir = project_root / "vendor" / "deepallo-main"
    data_root = deepallo_dir.parent / "data"
    for subdir in ("pdbs", "pockets", "classification", "clean_data", "source_data"):
        (data_root / subdir).mkdir(parents=True, exist_ok=True)
    # Vendor scripts also expect plots/ in the project root (relative ../plots).
    (deepallo_dir.parent / "plots").mkdir(parents=True, exist_ok=True)

    # Stage the ASD residue list so vendor scripts find it under data/source_data/.
    src_asd = deepallo_dir / "source_data" / "ASD_Release_202309_AS.txt"
    dst_asd = data_root / "source_data" / "ASD_Release_202309_AS.txt"
    if src_asd.exists():
        if not dst_asd.exists() or src_asd.stat().st_mtime > dst_asd.stat().st_mtime:
            shutil.copy2(src_asd, dst_asd)
            print(f"[ok] staged ASD residue list at {dst_asd}")
    else:
        print("[warn] vendor ASD reference missing; expected at", src_asd)


def download_dataset(force: bool, project_root: Path) -> None:
    deepallo_dir = project_root / "vendor" / "deepallo-main"
    data_dir = deepallo_dir.parent / "data" / "classification" / "LM_residue_partitioned"
    specs: Iterable[DownloadSpec] = [
        DownloadSpec(
            url="https://zenodo.org/api/records/15255437/files/MTL_LM_train.pkl/content",
            target=data_dir / "MTL_LM_train.pkl",
            checksum="md5:db19163acb48b42d67d8c36d18dc7e29",
        ),
        DownloadSpec(
            url="https://zenodo.org/api/records/15255437/files/MTL_LM_test.pkl/content",
            target=data_dir / "MTL_LM_test.pkl",
            checksum="md5:e8198ef994acb252d1a9eb156ec2aeaa",
        ),
    ]
    for spec in specs:
        download_file(spec, force=force)


def download_mtl_weights(force: bool, project_root: Path) -> None:
    if snapshot_download is None:
        raise RuntimeError("huggingface_hub is required but not installed in this environment.")

    deepallo_dir = project_root / "vendor" / "deepallo-main"
    target_dir = deepallo_dir / "prot_bert_mtl"
    ensure_parent(target_dir / "dummy")
    final_path = target_dir / "prot_bert_mtl.bin"
    if final_path.exists() and not force:
        print(f"[skip] {final_path} (already exists)")
        return

    snapshot_dir = snapshot_download(
        repo_id="cosbi-ku/deepallo-mtl",
        repo_type="model",
        allow_patterns=["prot-bert-deepallo-mtl.bin"],
        local_dir=target_dir,
        local_dir_use_symlinks=False,
        resume_download=not force,
    )
    downloaded = Path(snapshot_dir) / "prot-bert-deepallo-mtl.bin"
    if downloaded != final_path:
        downloaded.replace(final_path)
    print(f"[ok] prepared ProtBERT MTL weights at {final_path}")


def download_automl_snapshot(force: bool, project_root: Path) -> None:
    """Download the vendor AutoML predictor snapshot for local/offline use.

    Primary: danielqvu/deepallo-automl (may contain updated checkpoints)
    Fallback: cosbi-ku/deepallo-automl (original vendor snapshot)
    """
    if snapshot_download is None:
        raise RuntimeError("huggingface_hub is required but not installed in this environment.")

    target_root = project_root / "models" / "autogluon"
    ensure_parent(target_root / "dummy")

    # Skip if any predictor.pkl exists already unless forcing
    if not force:
        existing = list(target_root.glob("**/predictor.pkl"))
        if existing:
            print(f"[skip] AutoML snapshot (predictor.pkl present under {target_root})")
            return

    repos = ["danielqvu/deepallo-automl", "cosbi-ku/deepallo-automl"]
    last_exc: Optional[Exception] = None
    for repo_id in repos:
        try:
            snapshot_download(
                repo_id=repo_id,
                local_dir=target_root,
                local_dir_use_symlinks=False,
                resume_download=not force,
            )
            print(f"[ok] prepared AutoML snapshot at {target_root / repo_id}")
            return
        except Exception as exc:
            last_exc = exc
            print(f"[warn] failed to fetch {repo_id}: {exc}")
            continue
    raise RuntimeError("Unable to download any AutoML snapshot (both primary and fallback failed)") from last_exc


def download_base_model(force: bool, project_root: Path) -> None:
    if snapshot_download is None:
        raise RuntimeError("huggingface_hub is required but not installed in this environment.")

    deepallo_dir = project_root / "vendor" / "deepallo-main"
    target_dir = deepallo_dir / "prot_bert_base"
    allow_patterns = [
        "config.json",
        "pytorch_model.bin",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
        "special_tokens_map.json",
    ]

    # If base model files already exist, skip unless forcing
    if not force and any((target_dir / name).exists() for name in allow_patterns):
        print(f"[skip] {target_dir} (base ProtBERT present)")
        return

    snapshot_download(
        repo_id="Rostlab/prot_bert_bfd",
        repo_type="model",
        allow_patterns=allow_patterns,
        local_dir=target_dir,
        local_dir_use_symlinks=False,
        resume_download=not force,
    )
    print(f"[ok] prepared base ProtBERT weights at {target_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fetch DeepAllo benchmark assets")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Path to the AlloFlow project root (default: scripts/../..)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist",
    )
    parser.add_argument(
        "--skip-base",
        action="store_true",
        help="Skip downloading the ProtBERT base checkpoint",
    )
    parser.add_argument(
        "--skip-mtl",
        action="store_true",
        help="Skip downloading the multitask finetuned checkpoint",
    )
    parser.add_argument(
        "--skip-dataset",
        action="store_true",
        help="Skip downloading the Zenodo dataset pickles",
    )
    parser.add_argument(
        "--skip-automl",
        action="store_true",
        help="Skip downloading the vendor AutoML predictor snapshot",
    )
    return parser


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    project_root: Path = args.project_root.resolve()

    if not project_root.exists():
        parser.error(f"Project root does not exist: {project_root}")

    ensure_vendor_layout(project_root)

    if not args.skip_dataset:
        download_dataset(force=args.force, project_root=project_root)
    if not args.skip_mtl:
        download_mtl_weights(force=args.force, project_root=project_root)
    if not args.skip_base:
        download_base_model(force=args.force, project_root=project_root)
    if not args.skip_automl:
        download_automl_snapshot(force=args.force, project_root=project_root)

    print("[done] Assets ready. You can now run scripts/run_deepallo_baseline.sh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
