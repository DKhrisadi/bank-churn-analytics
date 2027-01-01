"""Multilingual E5-Small dense embeddings + interpretable banking-friction semantic prototypes."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from rich.console import Console
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import TruncatedSVD

from churnguard.config import PATHS

console = Console()

EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"

# Six domain-grounded banking friction prototypes for interpretable semantic features + SHAP
FRICTION_PROTOTYPES: dict[str, str] = {
    "sem_outage_login": "passage: aplikasi mobile banking error tidak bisa login gangguan server crash force close loading terus",
    "sem_fee_admin": "passage: biaya admin bulanan mahal potongan saldo biaya transfer tinggi denda bunga kartu",
    "sem_payment_qris_transfer": "passage: transfer gagal saldo terpotong qris tidak bisa scan bi-fast pending transaksi gagal",
    "sem_cs_support_failure": "passage: customer service lambat tidak membantu call center susah dihubungi komplain tidak diselesaikan",
    "sem_kyc_account_block": "passage: rekening terblokir verifikasi ktp wajah gagal kartu tertelan aktivasi akun dipersulit",
    "sem_exit_switching": "passage: mau tutup rekening hapus akun uninstall aplikasi pindah ke bank lain kecewa berat tidak rekomendasi",
}


def get_torch_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def encode_reviews_e5(
    review_ids: list[str],
    texts: list[str],
    batch_size: int = 128,
    cache_dir: Path = PATHS.embeddings_dir,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Encode customer reviews with `intfloat/multilingual-e5-small` (384-dim, normalized)
    on Apple Silicon MPS/CUDA/CPU, with content-hash caching for fast reproducible reruns.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    sig = hashlib.sha256("|".join(review_ids[:50] + [str(len(review_ids))]).encode()).hexdigest()[:12]
    emb_path = cache_dir / f"e5_small_{sig}.npy"
    proto_path = cache_dir / f"e5_proto_{sig}.npz"

    if emb_path.exists() and proto_path.exists():
        emb = np.load(emb_path)
        if emb.shape[0] == len(texts):
            console.print(f"[dim]Loaded cached E5-small embeddings: {emb.shape}[/dim]")
            proto_npz = np.load(proto_path)
            return emb, {k: proto_npz[k] for k in proto_npz.files}

    device = get_torch_device()
    console.print(f"[bold]Encoding {len(texts):,} reviews with {EMBEDDING_MODEL_NAME} on {device}...[/bold]")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME, device=device)

    prefixed = [f"query: {t[:512]}" for t in texts]
    embeddings = model.encode(
        prefixed,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    proto_keys = list(FRICTION_PROTOTYPES.keys())
    proto_texts = [FRICTION_PROTOTYPES[k] for k in proto_keys]
    proto_vecs = model.encode(
        proto_texts,
        batch_size=16,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    proto_sims = {
        k: (embeddings @ proto_vecs[i]).astype(np.float32)
        for i, k in enumerate(proto_keys)
    }

    np.save(emb_path, embeddings)
    np.savez(proto_path, **proto_sims)
    return embeddings, proto_sims


def fit_transform_svd_train_only(
    embeddings: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    n_components: int = 32,
    seed: int = 42,
) -> tuple[TruncatedSVD, np.ndarray, np.ndarray, np.ndarray]:
    """Fit TruncatedSVD STRICTLY on train split only (zero transductive leakage)."""
    svd = TruncatedSVD(n_components=n_components, random_state=seed)
    tr = svd.fit_transform(embeddings[train_idx]).astype(np.float32)
    va = svd.transform(embeddings[val_idx]).astype(np.float32)
    te = svd.transform(embeddings[test_idx]).astype(np.float32)
    return svd, tr, va, te
