"""Hybrid RAG engine: LanceDB (E5-Small dense) + BM25 lexical + RRF + Cross-Encoder Reranker."""

from __future__ import annotations

import json
import re
from typing import Literal

import lancedb
import numpy as np
import polars as pl
from rank_bm25 import BM25Okapi
from rich.console import Console
from sentence_transformers import CrossEncoder, SentenceTransformer

from churnguard.ai.schemas import RetrievedChunk
from churnguard.config import PATHS
from churnguard.modeling.embeddings import EMBEDDING_MODEL_NAME, get_torch_device

console = Console()

RERANKER_MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
LANCE_TABLE_NAME = "bank_policy_chunks"


def _tokenize_id(text: str) -> list[str]:
    return re.findall(r"[a-z0-9@._-]+", text.lower())


def _chunk_text(text: str, max_chars: int = 680, overlap: int = 110) -> list[str]:
    cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(cleaned) <= max_chars:
        return [cleaned] if len(cleaned) >= 60 else []

    paragraphs = [p.strip() for p in re.split(r"\n\n+", cleaned) if p.strip()]
    chunks: list[str] = []
    buf = ""
    for para in paragraphs:
        if len(buf) + len(para) + 2 <= max_chars:
            buf = f"{buf}\n\n{para}".strip() if buf else para
        else:
            if len(buf) >= 60:
                chunks.append(buf)
            if len(para) > max_chars:
                start = 0
                while start < len(para):
                    piece = para[start : start + max_chars].strip()
                    if len(piece) >= 60:
                        chunks.append(piece)
                    start += max_chars - overlap
                buf = ""
            else:
                tail = buf[-overlap:] if buf and overlap > 0 else ""
                buf = f"{tail}\n{para}".strip()
    if len(buf) >= 60:
        chunks.append(buf)
    return chunks


class HybridPolicyRetriever:
    """Embedded LanceDB + BM25 + RRF + Multilingual Cross-Encoder Reranker over scraped bank policies."""

    def __init__(self, load_reranker: bool = True) -> None:
        self.device = get_torch_device()
        self.embedder = SentenceTransformer(EMBEDDING_MODEL_NAME, device=self.device)
        self.reranker = (
            CrossEncoder(RERANKER_MODEL_NAME, device=self.device) if load_reranker else None
        )
        self.db = lancedb.connect(str(PATHS.lancedb_dir))
        self.chunks_meta_path = PATHS.lancedb_dir / "chunks_corpus.json"
        self.chunks: list[dict] = []
        self.bm25: BM25Okapi | None = None
        if self.chunks_meta_path.exists():
            self._load_corpus()

    def _load_corpus(self) -> None:
        self.chunks = json.loads(self.chunks_meta_path.read_text(encoding="utf-8"))
        tokenized = [_tokenize_id(f"{c['bank_name']} {c['title']} {c['text']}") for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized)

    def build_index(self) -> dict:
        """Chunk live-scraped Silver policy docs, embed with E5-small, and persist LanceDB + BM25."""
        PATHS.ensure_dirs()
        policy_df = pl.read_parquet(PATHS.silver / "silver_policy_docs.parquet")
        records: list[dict] = []
        for row in policy_df.iter_rows(named=True):
            pieces = _chunk_text(row["content"])
            for idx, piece in enumerate(pieces):
                chunk_id = f"{row['bank_id']}__{row['source_type']}__{idx:03d}"
                records.append(
                    {
                        "chunk_id": chunk_id,
                        "doc_id": row["doc_id"],
                        "bank_id": row["bank_id"],
                        "bank_name": row["bank_name"],
                        "source_type": row["source_type"],
                        "source_url": row["source_url"],
                        "title": row["title"],
                        "text": piece,
                    }
                )

        console.print(f"[bold]Indexing {len(records)} policy chunks into LanceDB + BM25...[/bold]")
        passages = [f"passage: {r['bank_name']} — {r['title']}. {r['text']}" for r in records]
        vectors = self.embedder.encode(
            passages,
            batch_size=64,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

        lance_rows = [{**r, "vector": vectors[i].tolist()} for i, r in enumerate(records)]
        if LANCE_TABLE_NAME in self.db.table_names():
            self.db.drop_table(LANCE_TABLE_NAME)
        self.db.create_table(LANCE_TABLE_NAME, data=lance_rows)

        self.chunks_meta_path.write_text(
            json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        self._load_corpus()
        return {
            "total_source_docs": policy_df.height,
            "total_chunks_indexed": len(records),
            "embedding_model": EMBEDDING_MODEL_NAME,
            "reranker_model": RERANKER_MODEL_NAME,
            "banks_indexed": sorted({r["bank_id"] for r in records}),
        }

    def search(
        self,
        query: str,
        bank_id: str | None = None,
        top_k: int = 5,
        mode: Literal["bm25_only", "dense_only", "hybrid_rrf", "hybrid_rrf_rerank"] = "hybrid_rrf_rerank",
        candidate_pool: int = 18,
    ) -> list[RetrievedChunk]:
        if not self.chunks or self.bm25 is None:
            self._load_corpus()

        table = self.db.open_table(LANCE_TABLE_NAME)
        chunk_by_id = {c["chunk_id"]: c for c in self.chunks}

        # 1. Dense LanceDB search
        dense_ranks: dict[str, int] = {}
        dense_scores: dict[str, float] = {}
        if mode in ("dense_only", "hybrid_rrf", "hybrid_rrf_rerank"):
            qvec = self.embedder.encode(
                [f"query: {query}"], normalize_embeddings=True, convert_to_numpy=True
            )[0].astype(np.float32)
            q = table.search(qvec.tolist())
            if bank_id:
                q = q.where(f"bank_id = '{bank_id}'", prefilter=True)
            rows = q.limit(candidate_pool).to_list()
            for rank, row in enumerate(rows, start=1):
                cid = row["chunk_id"]
                dense_ranks[cid] = rank
                # Convert L2/cosine distance to bounded similarity score
                dist = float(row.get("_distance", 1.0))
                dense_scores[cid] = round(max(0.0, 1.0 - dist / 2.0), 5)

        # 2. Lexical BM25 search
        bm25_ranks: dict[str, int] = {}
        bm25_scores: dict[str, float] = {}
        if mode in ("bm25_only", "hybrid_rrf", "hybrid_rrf_rerank"):
            q_toks = _tokenize_id(query)
            scores = self.bm25.get_scores(q_toks)
            indices = [
                i for i, c in enumerate(self.chunks)
                if (bank_id is None or c["bank_id"] == bank_id)
            ]
            indices.sort(key=lambda i: float(scores[i]), reverse=True)
            for rank, idx in enumerate(indices[:candidate_pool], start=1):
                cid = self.chunks[idx]["chunk_id"]
                bm25_ranks[cid] = rank
                bm25_scores[cid] = round(float(scores[idx]), 5)

        # 3. Combine candidates via Reciprocal Rank Fusion (k=60)
        rrf_k = 60.0
        cand_ids = list(dict.fromkeys(list(dense_ranks.keys()) + list(bm25_ranks.keys())))
        scored_cands: list[tuple[str, float]] = []
        for cid in cand_ids:
            if mode == "bm25_only":
                s = bm25_scores.get(cid, 0.0)
            elif mode == "dense_only":
                s = dense_scores.get(cid, 0.0)
            else:
                r_d = 1.0 / (rrf_k + dense_ranks[cid]) if cid in dense_ranks else 0.0
                r_b = 1.0 / (rrf_k + bm25_ranks[cid]) if cid in bm25_ranks else 0.0
                s = r_d + r_b
            scored_cands.append((cid, s))

        scored_cands.sort(key=lambda x: x[1], reverse=True)
        top_cands = scored_cands[: max(top_k, 12 if mode == "hybrid_rrf_rerank" else top_k)]

        # 4. Multilingual Cross-Encoder Rerank
        rerank_scores: dict[str, float] = {}
        if mode == "hybrid_rrf_rerank" and self.reranker is not None and top_cands:
            pairs = [(query, f"{chunk_by_id[cid]['title']}. {chunk_by_id[cid]['text']}") for cid, _ in top_cands]
            r_scores = self.reranker.predict(pairs, show_progress_bar=False)
            for (cid, _), rs in zip(top_cands, r_scores):
                rerank_scores[cid] = round(float(rs), 5)
            top_cands.sort(key=lambda x: rerank_scores.get(x[0], -1e9), reverse=True)

        results: list[RetrievedChunk] = []
        for cid, rrf_s in top_cands[:top_k]:
            c = chunk_by_id[cid]
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    doc_id=c["doc_id"],
                    bank_id=c["bank_id"],
                    bank_name=c["bank_name"],
                    source_type=c["source_type"],
                    source_url=c["source_url"],
                    title=c["title"],
                    text=c["text"],
                    dense_score=dense_scores.get(cid, 0.0),
                    bm25_score=bm25_scores.get(cid, 0.0),
                    rrf_score=round(float(rrf_s), 5),
                    rerank_score=rerank_scores.get(cid, 0.0),
                )
            )
        return results
