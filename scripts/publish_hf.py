#!/usr/bin/env python3
"""HirdavatTR-500 (HF Dataset) ve HirdavatBilge (HF Space) yayınlama betiği (M09)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HirdavatTR-500 & HirdavatBilge Hugging Face yayın aracı")
    p.add_argument("--hf-user", required=True, help="Hugging Face kullanıcı veya organizasyon adınız")
    p.add_argument("--dataset-dir", default="hf_dataset_HirdavatTR-500", help="HirdavatTR-500 veri seti klasörü")
    p.add_argument("--space-dir", default=".", help="HirdavatBilge uygulama klasörü")
    p.add_argument("--dataset-name", default="HirdavatTR-500")
    p.add_argument("--space-name", default="HirdavatBilge")
    p.add_argument("--push-dataset", action="store_true", help="HirdavatTR-500 veri setini Hugging Face Hub'a yükle")
    p.add_argument("--push-space", action="store_true", help="HirdavatBilge uygulamasını HF Space olarak yükle")
    p.add_argument("--private", action="store_true", help="Depoları gizli (private) olarak oluştur")
    p.add_argument("--dry-run", action="store_true", help="Yükleme yapmadan yalnızca dosya ve hedef kontrolü yap")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    dataset_repo = f"{args.hf_user}/{args.dataset_name}"
    space_repo = f"{args.hf_user}/{args.space_name}"

    if args.dry_run or (not args.push_dataset and not args.push_space):
        print("[DRY-RUN] Yayın planı:")
        print(f"  - Dataset hedefi : https://huggingface.co/datasets/{dataset_repo} (kaynak: {Path(args.dataset_dir).resolve()})")
        print(f"  - Space hedefi   : https://huggingface.co/spaces/{space_repo} (kaynak: {Path(args.space_dir).resolve()})")
        print("Gerçek yükleme için --push-dataset ve/veya --push-space bayraklarını ekleyin.")
        return

    from huggingface_hub import HfApi, get_token

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or get_token()
    if not token:
        raise SystemExit("Hata: HF_TOKEN ortam değişkeni veya önbellek oturumu bulunamadı. `export HF_TOKEN=hf_...` çalıştırın.")

    api = HfApi(token=token)

    if args.push_dataset:
        ds_path = Path(args.dataset_dir)
        if not ds_path.exists():
            raise SystemExit(f"Hata: Veri seti klasörü bulunamadı: {ds_path}")
        api.create_repo(repo_id=dataset_repo, repo_type="dataset", private=args.private, exist_ok=True)
        api.upload_folder(
            folder_path=str(ds_path),
            repo_id=dataset_repo,
            repo_type="dataset",
            commit_message="Upload HirdavatTR-500 v1.0 dataset (500 parts, 5000 Turkish descriptions)",
        )
        print(f"[OK] Dataset yayınlandı: https://huggingface.co/datasets/{dataset_repo}")

    if args.push_space:
        sp_path = Path(args.space_dir)
        api.create_repo(
            repo_id=space_repo,
            repo_type="space",
            space_sdk="gradio",
            private=args.private,
            exist_ok=True,
        )
        api.upload_folder(
            folder_path=str(sp_path),
            repo_id=space_repo,
            repo_type="space",
            ignore_patterns=["__pycache__/*", "*.pyc", ".git/*", ".venv/*", "hf_dataset_HirdavatTR-500/*"],
            commit_message="Upload HirdavatBilge v1.0 Gradio app",
        )
        print(f"[OK] Space yayınlandı: https://huggingface.co/spaces/{space_repo}")


if __name__ == "__main__":
    main()
