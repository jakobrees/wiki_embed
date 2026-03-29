# wiki_embed

Pipeline for embedding all of English Wikipedia using [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) with Matryoshka Representation Learning (MRL). Produces a searchable embedding corpus with a clean API for semantic similarity search.

The output is the backbone of **WikiMap** — a semantic cartography app that lets users navigate Wikipedia by meaning rather than by editorial category.

---

## Repository Layout

```
wiki_embed/
│
├── BINARY_FORMAT_WIKI.md           # Spec for .wikibin (raw article content)
├── BINARY_FORMAT_TOKENIZED.md      # Spec for .wikitok (tokenized articles)
├── BINARY_FORMAT_EMBD.md           # Spec for .wikiembd (embedding files)
│
├── wikipedia_content.wikibin       # Full Wikipedia text (~27 GB, not in git)
├── wikipedia_tokens.wikitok        # Full tokenized corpus (~27 GB, not in git)
│
├── data_downloading/               # Step 0: download + parse Wikipedia dumps
│   ├── process_wiki.py             # Parses raw .xml.bz2 dumps → .wikibin
│   ├── convert_jsonl_to_binary.py  # Converts intermediate JSONL → .wikibin
│   └── urls.txt                    # Wikimedia dump URLs (Nov 2025 snapshot)
│
├── tokenization/                   # Step 1: tokenize .wikibin → .wikitok
│   ├── tokenize_wikipedia.py       # Main tokenization script
│   ├── tokenize.sh                 # Shell wrapper with recommended settings
│   ├── semantic_chunker.py         # Splits long articles at section boundaries
│   ├── semantic_chunker_v2.py      # Revised chunker (use this one)
│   ├── section_detector.py         # Detects Wikipedia section boundaries
│   ├── wikitok_utils.py            # Shared utilities for .wikitok I/O
│   └── analyze_wikitok.py          # Inspect token length distribution
│
├── embedding/                      # Step 2: embed .wikitok → .wikiembd
│   ├── embed_wikipedia_v2.py       # Main embedding script (use this one)
│   ├── embed_wikipedia.py          # Earlier version (4B model, 2560-dim)
│   ├── embed.sh                    # Shell wrapper
│   ├── phase0_validation.py        # Validates pipeline before full run
│   └── phase1_profile.py           # Profiles optimal batch sizes per GPU
│
├── test_corpus/                    # Small slice for development and testing
│   ├── slice_wikitok.py            # Extract N records from .wikitok
│   ├── slice_wikibin.py            # Extract matching records from .wikibin
│   ├── slice.sh                    # Runs both slicers in sequence
│   ├── search_api.py               # Search API (see usage below)
│   ├── test_corpus.wikitok         # 1000-article random sample
│   ├── test_corpus.wikibin         # Matching article content
│   ├── test_embeddings_256.wikiembd
│   ├── test_embeddings_256_512.wikiembd
│   ├── test_embeddings_512_1024.wikiembd
│   └── test_embeddings_metadata.wikiembd
│
└── tokenization_scheme_tests/      # Exploratory tests for tokenization
```

---

## Binary Formats

Three custom binary formats are used at each pipeline stage. Full specs are in the markdown files at the root.

| Format | Extension | Contains |
|--------|-----------|----------|
| Wikipedia content | `.wikibin` | Article text, title, URL, categories. Sorted by `page_id` with a binary-searchable index. |
| Tokenized articles | `.wikitok` | Token IDs ready for GPU batch loading. Section metadata preserved. |
| Embeddings | `.wikiembd` | Float16 MRL embeddings split across files by dimension range. Sorted by `page_id`. |

The embedding corpus is split into three files per prefix to support multi-resolution search:

```
*_256.wikiembd        dims 0–256    (coarse pass, scanned over full corpus)
*_256_512.wikiembd    dims 256–512  (refinement)
*_512_1024.wikiembd   dims 512–1024 (final ranking)
*_metadata.wikiembd   section/chunk metadata for each vector
```

---

## Pipeline

### Step 0 — Download Wikipedia

```bash
# URLs are in data_downloading/urls.txt
# process_wiki.py downloads, parses, and writes wikipedia_content.wikibin
python data_downloading/process_wiki.py
```

### Step 1 — Tokenize

```bash
cd tokenization
bash tokenize.sh
# Reads:  ../wikipedia_content.wikibin
# Writes: ../wikipedia_tokens.wikitok
```

Recommended settings (already in `tokenize.sh`): `--min-tokens 4000 --max-tokens 8000 --target-tokens 8000 --workers 8`

### Step 2 — Profile batch sizes (optional but recommended on new hardware)

```bash
python embedding/phase1_profile.py --model Qwen/Qwen3-Embedding-0.6B --device cuda
# Writes: profiling_results.json
```

### Step 3 — Embed

```bash
python embedding/embed_wikipedia_v2.py wikipedia_tokens.wikitok \
    -o wikipedia_embeddings \
    --device cuda \
    --config profiling_results.json
# Writes: wikipedia_embeddings_256.wikiembd (and _256_512, _512_1024, _metadata)
```

Add `--resume` to continue an interrupted run. Add `--max-tokens 4096` to truncate sequences (useful for testing on limited hardware).

**Full corpus runtime:** ~5 days on a single A100. Cost: ~$100–150.

---

## Creating a Test Corpus

To work locally without the full 25 GB files, slice a random sample:

```bash
cd test_corpus

# Sample 1000 random articles from the full corpus
python slice_wikitok.py ../wikipedia_tokens.wikitok \
    -n 1000 -o test_corpus.wikitok --random --seed 42

# Extract matching article content
python slice_wikibin.py ../wikipedia_content.wikibin test_corpus.wikitok \
    -o test_corpus.wikibin

# Embed the test corpus (fast — a few minutes on MPS/CUDA)
python ../embedding/embed_wikipedia_v2.py test_corpus.wikitok \
    -o test_embeddings --device mps --max-tokens 4096
```

A pre-built 1000-article test corpus is included in `test_corpus/` so you can skip these steps and go straight to using the API.

---

## Search API

The `search_api.py` file exposes three functions. All three files — the embeddings, the wikibin, and the model — must be accessible at the paths you pass in.

### Setup

```python
from search_api import WikiMapAPI

api = WikiMapAPI(
    embeddings_prefix="test_corpus/test_embeddings",  # expands to *_256.wikiembd etc.
    wikibin_path="test_corpus/test_corpus.wikibin",
    model_name="Qwen/Qwen3-Embedding-0.6B",
    device="cpu",  # or "cuda" / "mps"
)
```

### `api.search(query_text, top_k=20) → list[SearchResult]`

Embeds the query and runs a three-pass multi-resolution search over the corpus.

```python
results = api.search("quantum entanglement", top_k=10)

for r in results:
    print(r.page_id)   # int
    print(r.title)     # str
    print(r.url)       # str  — direct Wikipedia URL
    print(r.score)     # float — cosine similarity
    print(r.snippet)   # str  — first 300 chars of article text
```

### `api.get_embedding(page_id) → np.ndarray | None`

Returns the full 1024-dim float32 embedding for a given page_id. Used for graph expansion — embed a node, then call `search()` with the result.

```python
vec = api.get_embedding(12345)   # shape (1024,), or None if not in corpus
results = api.search_by_vector(vec, top_k=5)  # see below
```

### `api.get_article(page_id) → ArticleResult | None`

Returns full article content for a page_id.

```python
article = api.get_article(12345)
print(article.title)    # str
print(article.url)      # str
print(article.content)  # str — full text
```

### Graph expansion pattern

To expand outward from an existing node (for the graph construction module):

```python
vec = api.get_embedding(page_id)
if vec is not None:
    neighbors = api.search("", top_k=10)  # placeholder
    # better: use internal search directly
```

The cleaner way to expand from an existing node is to pass its embedding directly. The `EmbeddingReader.search()` method accepts a raw numpy vector — you can call it via `api._embd.search(vec, top_k=10)` for now. A `search_by_vector()` wrapper will be added shortly.

### Cleanup

```python
api.close()
```

### Quick smoke test

```bash
python test_corpus/search_api.py test_corpus/test_embeddings test_corpus/test_corpus.wikibin cpu
```

---

## Dependencies

```
torch
transformers
numpy
tqdm
```

Install:
```bash
pip install torch transformers numpy tqdm
```

For CUDA:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

All scripts are Windows-compatible. Use `--device cuda` or `--device cpu` on Windows (MPS is Apple Silicon only). The `.sh` wrapper scripts are bash — on Windows run the Python commands directly.

---

## Notes

- Embeddings are stored as **float16** and converted to float32 at search time. The test corpus fits easily in RAM. The full corpus `_256.wikiembd` alone is ~6 GB float32 — plan accordingly.
- The multi-resolution search runs three passes (256-dim → 512-dim → 1024-dim), narrowing from the full corpus to 1000 → 100 → `top_k`. On the test corpus all three passes collapse to a single scan since the corpus is small.
- Article content is retrieved from `.wikibin` via O(log n) binary search on the sorted page_id index — no full file scan needed.
- Each embedding vector corresponds to one Wikipedia article (first 2k tokens, or up to 8k if tokenized with the full settings). `page_id` is the stable Wikipedia article identifier and is consistent across all three file formats.