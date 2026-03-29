# Wikipedia Embedding Binary Format Specification

## Overview

This format stores Wikipedia embeddings using Matryoshka Representation Learning for efficient multi-stage retrieval. Embeddings are stored in separate files for each dimension range, enabling fast progressive refinement without loading full vectors.

## Design Philosophy

**Multi-Stage Retrieval Pipeline:**
```
Stage 1: All vectors at 320 dims  → top 1,000
Stage 2: 1k vectors at 640 dims   → top 100  
Stage 3: 100 vectors at 1280 dims → top 10
Stage 4: 10 vectors at 2560 dims  → top 1-2
```

**Key Features:**
- Separate files per dimension range (contiguous disk I/O)
- Sorted by page_id then chunk_idx (binary search)
- float16 precision (2 bytes per value)
- Metadata stored separately for fast filtering

## File Structure

### Files

```
wikipedia_embeddings_320.wikiembd        # First 320 dims (all ~10M vectors)
wikipedia_embeddings_320_640.wikiembd    # Next 320 dims (320-640)
wikipedia_embeddings_640_1280.wikiembd   # Next 640 dims (640-1280)
wikipedia_embeddings_1280_2560.wikiembd  # Last 1280 dims (1280-2560)
wikipedia_embeddings_metadata.wikiembd   # Metadata for all vectors
```

### Dimension Breakdown

| File | Dimensions | Size per vector | Total (10M vectors) |
|------|------------|-----------------|---------------------|
| 320 | 320 | 640 bytes | ~6.1 GB |
| 320_640 | 320 | 640 bytes | ~6.1 GB |
| 640_1280 | 640 | 1,280 bytes | ~12.2 GB |
| 1280_2560 | 1,280 | 2,560 bytes | ~24.4 GB |
| metadata | - | ~64 bytes | ~610 MB |
| **Total** | **2560** | **5,120 bytes** | **~49 GB** |

## Binary Format: Embedding Files

### File Header (32 bytes)

| Field | Size | Type | Description |
|-------|------|------|-------------|
| Magic Number | 4 | uint32 | `0x5157454D` ("QWEM") |
| Version | 4 | uint32 | Format version (currently 1) |
| Vector Count | 8 | uint64 | Number of vectors in file |
| Dimension Start | 4 | uint32 | Starting dimension (0, 320, 640, 1280) |
| Dimension Count | 4 | uint32 | Number of dimensions (320, 320, 640, 1280) |
| Data Offset | 8 | uint64 | Byte offset to vector data |

### Vector Data Section

Vectors stored sequentially, sorted by (page_id, chunk_idx):

| Field | Size | Type | Description |
|-------|------|------|-------------|
| Page ID | 4 | uint32 | Wikipedia page ID |
| Chunk Index | 4 | uint32 | Chunk index (0 = full article) |
| Vector Data | dim_count × 2 | float16[] | Embedding vector |

**Entry size:**
- 320-dim file: 8 + (320 × 2) = 648 bytes per entry
- 640-dim file: 8 + (640 × 2) = 1,288 bytes per entry

**Layout:**
```
[HEADER: 32 bytes]
[Vector 1: page_id, chunk_idx, vector_data]
[Vector 2: page_id, chunk_idx, vector_data]
...
[Vector N: page_id, chunk_idx, vector_data]
```

## Binary Format: Metadata File

### File Header (32 bytes)

| Field | Size | Type | Description |
|-------|------|------|-------------|
| Magic Number | 4 | uint32 | `0x5157454D` ("QWEM") |
| Version | 4 | uint32 | Format version (currently 1) |
| Record Count | 8 | uint64 | Number of metadata records |
| Reserved | 16 | - | Reserved for future use |

### Metadata Records

Each record corresponds to one embedding vector, sorted by (page_id, chunk_idx):

| Field | Size | Type | Description |
|-------|------|------|-------------|
| Page ID | 4 | uint32 | Wikipedia page ID |
| Chunk Index | 4 | uint32 | Chunk index (0 = full article) |
| Is Chunked | 1 | uint8 | 0 = full article, 1 = chunked |
| Total Chunks | 4 | uint32 | Total chunks for this article |
| Start Char | 4 | uint32 | Character offset in original text |
| End Char | 4 | uint32 | End character offset (-1 for full) |
| Section Count | 1 | uint8 | Number of section titles |
| Reserved | 2 | - | Padding for alignment |
| Section Titles | Variable | string[] | Length-prefixed UTF-8 strings |

**Fixed size per record:** 24 bytes + section title data

**Section title format:**
```
[Length: 2 bytes (uint16)][UTF-8 string]
```

## Multi-Stage Retrieval Algorithm

### Stage 1: Initial Broad Search (320 dims)

```python
# Memory map the 320-dim file
mmap_320 = np.memmap('wikipedia_embeddings_320.wikiembd', 
                     dtype=np.float16, mode='r', 
                     offset=32, shape=(10_000_000, 322))  # page_id, chunk_idx, 320 dims

# Extract vectors (skip page_id, chunk_idx)
vectors_320 = mmap_320[:, 2:].astype(np.float32)  # Convert to float32 for computation

# Compute cosine similarity
query_emb_320 = query_embedding[:320]
scores = vectors_320 @ query_emb_320
top_1000_indices = np.argpartition(scores, -1000)[-1000:]
top_1000_indices = top_1000_indices[np.argsort(scores[top_1000_indices])][::-1]
```

### Stage 2: Refinement (640 dims)

```python
# Load only the 1000 vectors we need from both files
indices = top_1000_indices
vectors_320_refined = vectors_320[indices]
vectors_320_640 = load_vectors_at_indices('wikipedia_embeddings_320_640.wikiembd', indices)

# Concatenate to get 640-dim vectors
vectors_640 = np.hstack([vectors_320_refined, vectors_320_640])

# Rerank with 640 dims
query_emb_640 = query_embedding[:640]
scores = vectors_640 @ query_emb_640
top_100_local = np.argsort(scores)[-100:][::-1]
top_100_indices = indices[top_100_local]
```

### Stage 3: Further Refinement (1280 dims)

Similar to stage 2, but:
- Load 100 vectors from 640_1280 file
- Concatenate with previous stages
- Rerank to get top 10

### Stage 4: Final Ranking (2560 dims)

- Load 10 vectors from 1280_2560 file
- Reconstruct full 2560-dim vectors
- Final cosine similarity for top 1-2 results

## Retrieval After Search

Once you have the top results as (page_id, chunk_idx) pairs:

```python
# Load metadata for the results
metadata = load_metadata_for_vectors(result_page_ids, result_chunk_indices)

# For each result, retrieve content from .wikibin
for meta in metadata:
    doc = wikibin_reader.get_document(meta['page_id'])
    
    if meta['end_char'] == 0xFFFFFFFF:  # Full article (stored as max uint32)
        content = doc['text_content']
    else:  # Specific chunk
        content = doc['text_content'][meta['start_char']:meta['end_char']]
```

## Implementation Notes

### Sorting

All files must maintain consistent sort order:
1. Primary: page_id (ascending)
2. Secondary: chunk_idx (ascending)

This allows:
- Binary search for specific vectors
- Efficient range queries for all chunks of an article
- Cache-friendly sequential access during full scans

### Memory Mapping

Use memory mapping for large files to avoid loading everything into RAM:

```python
import numpy as np

# Memory map avoids loading 6GB into RAM
vectors = np.memmap('wikipedia_embeddings_320.wikiembd',
                   dtype=np.float16,
                   mode='r',
                   offset=32,
                   shape=(10_000_000, 322))
```

### Float16 Precision

- Sufficient for cosine similarity (normalized vectors)
- Halves storage vs float32
- Most modern GPUs handle float16 natively
- Convert to float32 only during computation

### Indexed Access

For stage 2+ where you need specific vectors:

```python
def load_vectors_at_indices(filepath, indices):
    """Load only specific vectors by their indices"""
    with open(filepath, 'rb') as f:
        f.seek(32)  # Skip header
        
        # Calculate entry size
        entry_size = 8 + (dim_count * 2)
        
        vectors = []
        for idx in indices:
            f.seek(32 + idx * entry_size)
            page_id, chunk_idx = struct.unpack('<II', f.read(8))
            vector = np.frombuffer(f.read(dim_count * 2), dtype=np.float16)
            vectors.append(vector)
        
        return np.array(vectors)
```

## Performance Characteristics

### Storage Efficiency

- **float16**: 2 bytes per dimension
- **Total per vector**: 5,120 bytes (vs 10,240 for float32)
- **10M vectors**: ~49 GB (vs ~98 GB for float32)

### Retrieval Speed Estimates

Assuming M3 Max with MPS:

| Stage | Vectors | Dims | Operation | Est. Time |
|-------|---------|------|-----------|-----------|
| 1 | 10M | 320 | Matrix multiply | ~100ms |
| 2 | 1k | 640 | Load + multiply | ~10ms |
| 3 | 100 | 1280 | Load + multiply | ~1ms |
| 4 | 10 | 2560 | Load + multiply | ~0.1ms |
| **Total** | | | | **~111ms** |

### Benefits

1. **Progressive refinement**: Only load what you need
2. **Early termination**: Can stop at any stage if confident
3. **Cache efficiency**: Contiguous reads for each stage
4. **Parallelizable**: Different queries can be at different stages
5. **Flexible**: Can adjust thresholds (top-1k, top-100, etc.)

## File Size Calculation

For 10 million embeddings:

```
320-dim file:    10M × 648 bytes  = ~6.18 GB
320_640 file:    10M × 648 bytes  = ~6.18 GB
640_1280 file:   10M × 1,288 bytes = ~12.29 GB
1280_2560 file:  10M × 2,568 bytes = ~24.49 GB
Metadata file:   10M × ~64 bytes   = ~610 MB
────────────────────────────────────────────
Total:                               ~49.7 GB
```

## Example File Creation

```python
import struct
import numpy as np

def create_embedding_file(filepath, dim_start, dim_count, vectors):
    """
    Create an embedding file
    
    Args:
        filepath: Output path
        dim_start: Starting dimension (0, 320, 640, 1280)
        dim_count: Number of dimensions (320, 320, 640, 1280)
        vectors: List of (page_id, chunk_idx, vector_data) tuples
    """
    with open(filepath, 'wb') as f:
        # Write header
        magic = 0x5157454D  # "QWEM"
        version = 1
        vector_count = len(vectors)
        data_offset = 32
        
        f.write(struct.pack('<IIQQII', 
                          magic, version, vector_count, 
                          dim_start, dim_count, data_offset))
        
        # Write vectors
        for page_id, chunk_idx, vector in vectors:
            f.write(struct.pack('<II', page_id, chunk_idx))
            f.write(vector.astype(np.float16).tobytes())
```

## Future Extensions

- Compression (per-file or per-vector)
- Quantization (int8 for even smaller files)
- Sharding (split by page_id ranges for distributed systems)
- Index structures (B-trees for faster lookups)
- Delta encoding (store differences between stages)