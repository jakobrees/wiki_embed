#!/usr/bin/env python3
"""
WikiMap Search API

Exposes three functions to the rest of the team:

    search(query_text, top_k=20) -> list[SearchResult]
        Multi-resolution cosine similarity search over the embedding corpus.

    get_embedding(page_id) -> np.ndarray | None
        Returns the full 1024-dim float32 embedding for a page_id.

    get_article(page_id) -> ArticleResult | None
        Returns title, url, and first 500 chars of content from .wikibin.

Usage:
    from search_api import WikiMapAPI

    api = WikiMapAPI(
        embeddings_prefix="test_embeddings",   # produces test_embeddings_256.wikiembd etc.
        wikibin_path="test_corpus.wikibin",     # or wikipedia_content.wikibin for full corpus
        model_name="Qwen/Qwen3-Embedding-0.6B",
        device="mps",                           # or "cuda" / "cpu"
    )

    results = api.search("quantum entanglement", top_k=10)
    for r in results:
        print(r.page_id, r.title, r.score)
"""

import struct
import numpy as np
import torch
import torch.nn.functional as F
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Return types
# ---------------------------------------------------------------------------

@dataclass
class SearchResult:
    page_id:   int
    title:     str
    url:       str
    score:     float
    snippet:   str          # first 300 chars of article content


@dataclass
class ArticleResult:
    page_id:   int
    title:     str
    url:       str
    content:   str          # full text content


# ---------------------------------------------------------------------------
# Binary format constants (must match embed_wikipedia_v2.py exactly)
# ---------------------------------------------------------------------------

EMBD_MAGIC    = 0x5157454D   # "QWEM"
EMBD_HEADER   = 32           # bytes

# Entry sizes in bytes (page_id uint32 + chunk_idx uint32 + dims × float16)
ENTRY_256     = 4 + 4 + 256 * 2   # 520
ENTRY_256_512 = 4 + 4 + 256 * 2   # 520
ENTRY_512_1024 = 4 + 4 + 512 * 2  # 1032

# Metadata fixed record size (before variable section titles)
# page_id(4) chunk_idx(4) is_chunked(1) total_chunks(4) start_char(4) end_char(4)
# section_count(1) padding(2)
META_FIXED = 24

WIKIBIN_MAGIC      = 0x57494B49   # "WIKI"
WIKIBIN_HEADER     = 32
WIKIBIN_INDEX_ENTRY = 12          # page_id(4) + data_offset(8)


# ---------------------------------------------------------------------------
# Embedding file reader
# ---------------------------------------------------------------------------

class EmbeddingReader:
    """
    Loads .wikiembd files produced by embed_wikipedia_v2.py into memory.

    Stores vectors as float32 numpy arrays for computation.
    Keeps a page_id array aligned to the same row indices.

    Memory note: for the full 6.7M corpus the _256 array is ~6.7GB float32.
    For the test corpus this is negligible.
    """

    def __init__(self, prefix: str):
        prefix = str(prefix)
        self._load_stage(f"{prefix}_256.wikiembd",      256,  0)
        self._load_stage(f"{prefix}_256_512.wikiembd",  256, 256)
        self._load_stage(f"{prefix}_512_1024.wikiembd", 512, 512)
        self._load_metadata(f"{prefix}_metadata.wikiembd")

        n = len(self.page_ids)
        print(f"✓ Loaded {n:,} embeddings from {prefix}*")

    def _read_header(self, f) -> dict:
        data = f.read(EMBD_HEADER)
        magic, version, total_records = struct.unpack_from('<IIQ', data, 0)
        if magic != EMBD_MAGIC:
            raise ValueError(f"Bad magic in {f.name}: 0x{magic:08X}")
        dim_start  = struct.unpack_from('<I', data, 16)[0]
        dim_count  = struct.unpack_from('<I', data, 20)[0]
        data_offset = struct.unpack_from('<Q', data, 24)[0]
        return {
            'total_records': total_records,
            'dim_start':     dim_start,
            'dim_count':     dim_count,
            'data_offset':   data_offset,
        }

    def _load_stage(self, path: str, dim_count: int, dim_start: int):
        with open(path, 'rb') as f:
            h = self._read_header(f)
            n = h['total_records']
            f.seek(h['data_offset'])

            page_ids = np.empty(n, dtype=np.uint32)
            chunk_idxs = np.empty(n, dtype=np.uint32)
            vectors = np.empty((n, dim_count), dtype=np.float32)

            for i in range(n):
                page_ids[i], chunk_idxs[i] = struct.unpack('<II', f.read(8))
                raw = np.frombuffer(f.read(dim_count * 2), dtype=np.float16)
                vectors[i] = raw.astype(np.float32)

        if dim_start == 0:
            # First stage: initialise shared arrays
            self.page_ids   = page_ids
            self.chunk_idxs = chunk_idxs
            self._vecs_0_256 = vectors
        elif dim_start == 256:
            self._vecs_256_512 = vectors
        else:
            self._vecs_512_1024 = vectors

    def _load_metadata(self, path: str):
        """
        Load metadata records. Stores a dict mapping page_id → metadata dict.
        Only the fixed fields are kept (sections stored as list of strings).
        """
        self._meta = {}
        with open(path, 'rb') as f:
            # Header: magic(4) version(4) total_records(8) reserved(16) = 32
            f.seek(EMBD_HEADER)
            n = struct.unpack_from('<Q', f.read(0) or b'', 0) if False else None
            f.seek(0)
            data = f.read(EMBD_HEADER)
            total_records = struct.unpack_from('<Q', data, 8)[0]
            f.seek(EMBD_HEADER)

            for _ in range(total_records):
                page_id, chunk_idx = struct.unpack('<II', f.read(8))
                is_chunked         = struct.unpack('<B', f.read(1))[0]
                total_chunks       = struct.unpack('<I', f.read(4))[0]
                start_char, end_char = struct.unpack('<II', f.read(8))
                section_count      = struct.unpack('<B', f.read(1))[0]
                f.read(2)  # padding

                sections = []
                for _ in range(section_count):
                    slen = struct.unpack('<H', f.read(2))[0]
                    sections.append(f.read(slen).decode('utf-8'))

                self._meta[page_id] = {
                    'chunk_idx':    chunk_idx,
                    'is_chunked':   bool(is_chunked),
                    'total_chunks': total_chunks,
                    'start_char':   start_char,
                    'end_char':     end_char,
                    'sections':     sections,
                }

    # ------------------------------------------------------------------
    # Public interface used by WikiMapAPI
    # ------------------------------------------------------------------

    def search(self, query_vec: np.ndarray, top_k: int = 20) -> list:
        """
        Multi-resolution search:
          Pass 1 : 256-dim over full corpus   → top 1000
          Pass 2 : 512-dim over 1000 candidates → top 100
          Pass 3 : 1024-dim over 100 candidates → top_k

        Returns list of (row_index, score) sorted descending.
        """
        n = len(self.page_ids)

        # --- Pass 1: 256-dim ---
        q1 = query_vec[:256]
        q1 = q1 / (np.linalg.norm(q1) + 1e-9)
        scores1 = self._vecs_0_256 @ q1
        k1 = min(1000, n)
        idx1 = np.argpartition(scores1, -k1)[-k1:]
        idx1 = idx1[np.argsort(scores1[idx1])[::-1]]

        if n <= k1:
            # Small corpus: skip refinement stages
            return [(int(i), float(scores1[i])) for i in idx1[:top_k]]

        # --- Pass 2: 512-dim ---
        v512 = np.hstack([self._vecs_0_256[idx1], self._vecs_256_512[idx1]])
        q2 = query_vec[:512]
        q2 = q2 / (np.linalg.norm(q2) + 1e-9)
        scores2 = v512 @ q2
        k2 = min(100, len(idx1))
        local2 = np.argpartition(scores2, -k2)[-k2:]
        local2 = local2[np.argsort(scores2[local2])[::-1]]
        idx2 = idx1[local2]

        # --- Pass 3: 1024-dim ---
        v1024 = np.hstack([
            self._vecs_0_256[idx2],
            self._vecs_256_512[idx2],
            self._vecs_512_1024[idx2],
        ])
        q3 = query_vec / (np.linalg.norm(query_vec) + 1e-9)
        scores3 = v1024 @ q3
        k3 = min(top_k, len(idx2))
        local3 = np.argsort(scores3)[::-1][:k3]
        idx3 = idx2[local3]

        return [(int(i), float(scores3[local3[j]])) for j, i in enumerate(idx3)]

    def get_full_embedding(self, page_id: int) -> Optional[np.ndarray]:
        """Return the full 1024-dim embedding for a page_id, or None."""
        matches = np.where(self.page_ids == page_id)[0]
        if len(matches) == 0:
            return None
        i = matches[0]
        return np.concatenate([
            self._vecs_0_256[i],
            self._vecs_256_512[i],
            self._vecs_512_1024[i],
        ])


# ---------------------------------------------------------------------------
# .wikibin reader
# ---------------------------------------------------------------------------

class WikiBinReader:
    """
    O(log n) lookup of Wikipedia article content from a .wikibin file.
    Loads the index into memory; data records are read on demand.
    """

    def __init__(self, path: str):
        self._path = path
        self._f = open(path, 'rb')
        h = self._read_header()
        self._record_count = h['record_count']
        self._index_offset = h['index_offset']
        self._index = self._load_index()
        print(f"✓ Loaded wikibin index: {self._record_count:,} articles from {path}")

    def _read_header(self) -> dict:
        self._f.seek(0)
        data = self._f.read(WIKIBIN_HEADER)
        magic, version = struct.unpack_from('<II', data, 0)
        if magic != WIKIBIN_MAGIC:
            raise ValueError(f"Bad magic in wikibin: 0x{magic:08X}")
        record_count = struct.unpack_from('<Q', data, 8)[0]
        index_offset = struct.unpack_from('<Q', data, 16)[0]
        data_offset  = struct.unpack_from('<Q', data, 24)[0]
        return {
            'record_count': record_count,
            'index_offset': index_offset,
            'data_offset':  data_offset,
        }

    def _load_index(self) -> np.ndarray:
        """
        Load the full index into a structured numpy array for fast binary search.
        Shape: (n, 2) where col 0 = page_id (uint32), col 1 = data_offset (uint64).
        Stored as object array to handle mixed dtypes; use parallel arrays instead.
        """
        n = self._record_count
        self._f.seek(self._index_offset)
        raw = self._f.read(n * WIKIBIN_INDEX_ENTRY)

        page_ids    = np.empty(n, dtype=np.uint32)
        data_offsets = np.empty(n, dtype=np.uint64)

        for i in range(n):
            base = i * WIKIBIN_INDEX_ENTRY
            page_ids[i]     = struct.unpack_from('<I', raw, base)[0]
            data_offsets[i] = struct.unpack_from('<Q', raw, base + 4)[0]

        self._index_page_ids     = page_ids
        self._index_data_offsets = data_offsets

    def _binary_search(self, target_page_id: int) -> Optional[int]:
        """Returns data_offset for target_page_id or None."""
        left, right = 0, self._record_count - 1
        while left <= right:
            mid = (left + right) // 2
            pid = int(self._index_page_ids[mid])
            if pid == target_page_id:
                return int(self._index_data_offsets[mid])
            elif pid < target_page_id:
                left = mid + 1
            else:
                right = mid - 1
        return None

    def _read_lp(self) -> str:
        """Read a uint32-length-prefixed UTF-8 string."""
        length = struct.unpack('<I', self._f.read(4))[0]
        return self._f.read(length).decode('utf-8')

    def get(self, page_id: int) -> Optional[ArticleResult]:
        """Fetch a full article record. Returns None if page_id not found."""
        offset = self._binary_search(page_id)
        if offset is None:
            return None

        self._f.seek(offset)
        stored_page_id = struct.unpack('<I', self._f.read(4))[0]
        title     = self._read_lp()
        content   = self._read_lp()
        url       = self._read_lp()
        _timestamp = self._read_lp()  # not exposed in API

        return ArticleResult(
            page_id=stored_page_id,
            title=title,
            url=url,
            content=content,
        )

    def close(self):
        self._f.close()


# ---------------------------------------------------------------------------
# Model encoder
# ---------------------------------------------------------------------------

class QueryEncoder:
    """Encodes query strings to 1024-dim float32 vectors using Qwen3-Embedding."""

    def __init__(self, model_name: str = "Qwen/Qwen3-Embedding-0.6B", device: str = "cpu"):
        from transformers import AutoTokenizer, AutoModel
        print(f"Loading encoder: {model_name} on {device}")
        self._device    = device
        self._tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self._model     = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        self._model     = self._model.to(device)
        self._model.eval()
        print("✓ Encoder loaded")

    def encode(self, text: str) -> np.ndarray:
        """Returns a normalised 1024-dim float32 numpy vector."""
        inputs = self._tokenizer(
            text,
            return_tensors='pt',
            truncation=True,
            max_length=512,
            padding=True,
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model(**inputs)

        # Mean pooling over non-padding tokens
        hidden = outputs.last_hidden_state  # (1, seq, 1024)
        mask   = inputs['attention_mask'].unsqueeze(-1).float()
        summed = (hidden * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        vec    = (summed / counts).squeeze(0)

        vec = F.normalize(vec, p=2, dim=0)
        return vec.cpu().float().numpy()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class WikiMapAPI:
    """
    Top-level API. Instantiate once at app startup, then call:

        api.search(query_text, top_k)  →  list[SearchResult]
        api.get_embedding(page_id)     →  np.ndarray | None
        api.get_article(page_id)       →  ArticleResult | None
    """

    def __init__(
        self,
        embeddings_prefix: str,
        wikibin_path: str,
        model_name: str  = "Qwen/Qwen3-Embedding-0.6B",
        device: str      = "cpu",
    ):
        self._embd    = EmbeddingReader(embeddings_prefix)
        self._wiki    = WikiBinReader(wikibin_path)
        self._encoder = QueryEncoder(model_name, device)

    def search(self, query_text: str, top_k: int = 20) -> list[SearchResult]:
        """
        Embed query_text then run multi-resolution search.
        Returns up to top_k SearchResult objects sorted by descending score.
        """
        query_vec = self._encoder.encode(query_text)
        hits = self._embd.search(query_vec, top_k=top_k)

        results = []
        for row_idx, score in hits:
            page_id = int(self._embd.page_ids[row_idx])
            article = self._wiki.get(page_id)
            if article is None:
                continue
            results.append(SearchResult(
                page_id = page_id,
                title   = article.title,
                url     = article.url,
                score   = score,
                snippet = article.content[:1000],
            ))

        return results

    def get_embedding(self, page_id: int) -> Optional[np.ndarray]:
        """Return the full 1024-dim embedding for page_id, or None."""
        return self._embd.get_full_embedding(page_id)

    def get_article(self, page_id: int) -> Optional[ArticleResult]:
        """Return full article content for page_id, or None."""
        return self._wiki.get(page_id)

    def close(self):
        self._wiki.close()


# ---------------------------------------------------------------------------
# Quick smoke test
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import sys

    embeddings_prefix = sys.argv[1] if len(sys.argv) > 1 else "test_embeddings"
    wikibin_path      = sys.argv[2] if len(sys.argv) > 2 else "test_corpus.wikibin"
    device            = sys.argv[3] if len(sys.argv) > 3 else "cpu"

    api = WikiMapAPI(
        embeddings_prefix=embeddings_prefix,
        wikibin_path=wikibin_path,
        device=device,
    )

    query = "Mathematics"
    print(f"\nQuery: '{query}'\n")

    results = api.search(query, top_k=5)
    for i, r in enumerate(results):
        print(f"  {i+1}. [{r.score:.4f}] {r.title}")
        print(f"       {r.url}")
        print(f"       {r.snippet[:300]}")
        print()

    api.close()