# Wikipedia Tokenized Binary Format Specification

## Overview

This binary format stores tokenized Wikipedia content for efficient loading during embedding generation. It's designed for:
- Minimal storage overhead (100GB vs 200GB for JSONL)
- Fast sequential reading (no parsing overhead)
- Memory-mapped access for GPU batch loading
- Direct integration with PyTorch DataLoader

## File Extension
- `.wikitok` (Wikipedia tokenized)
- Example: `wikipedia_tokenized.wikitok`

## Design Principles

1. **Sequential access optimized**: Records stored in sort order for cache-friendly reading
2. **No padding**: Variable-length token sequences with length prefixes
3. **GPU-ready**: Can memory-map and slice directly into GPU tensors
4. **Metadata included**: Each record contains all info needed for embedding

## File Format

```
[FILE_HEADER][RECORDS_SECTION]
```

## File Header (64 bytes)

| Field | Size | Type | Description |
|-------|------|------|-------------|
| Magic Number | 4 | uint32 | `0x544F4B45` ("TOKE") |
| Version | 4 | uint32 | Format version (currently 1) |
| Record Count | 8 | uint64 | Number of records (articles or chunks) |
| Total Tokens | 8 | uint64 | Sum of all token sequences |
| Tokenizer | 16 | char[16] | Tokenizer name (e.g., "Qwen2.5-7B") |
| Max Seq Length | 4 | uint32 | Maximum sequence length in file |
| Reserved | 20 | - | Reserved for future use |

## Record Format

Each record represents one embedding unit (full article or chunk):

### Record Header (28 bytes fixed)

| Field | Size | Type | Description |
|-------|------|------|-------------|
| Page ID | 4 | uint32 | Wikipedia page ID |
| Chunk Index | 4 | uint32 | Chunk index (0 = full article) |
| Token Count | 4 | uint32 | Number of tokens in sequence |
| Is Chunked | 1 | uint8 | 0 = full article, 1 = chunked |
| Total Chunks | 4 | uint32 | Total chunks for this article |
| Start Char | 4 | uint32 | Character offset in original text |
| End Char | 4 | uint32 | End character offset (0xFFFFFFFF = full) |
| Section Count | 2 | uint16 | Number of section titles (supports up to 65,535) |
| Reserved | 1 | - | Padding for alignment |

### Variable-Length Data

| Field | Size | Type | Description |
|-------|------|------|-------------|
| Token IDs | token_count × 4 | uint32[] | Sequence of token IDs |
| Section Titles | Variable | string[] | Length-prefixed UTF-8 strings |

**Section title format:**
```
[Length: 2 bytes (uint16)][UTF-8 string]
```

## Record Layout Example

```
[Page ID: 4 bytes][Chunk Index: 4 bytes][Token Count: 4 bytes]
[Is Chunked: 1 byte][Total Chunks: 4 bytes]
[Start Char: 4 bytes][End Char: 4 bytes]
[Section Count: 2 bytes][Reserved: 1 byte]
[Token ID 1: 4 bytes][Token ID 2: 4 bytes]...[Token ID N: 4 bytes]
[Section 1 Length: 2 bytes][Section 1 UTF-8]
[Section 2 Length: 2 bytes][Section 2 UTF-8]
...
```

## Sort Order

Records sorted by:
1. Primary: page_id (ascending)
2. Secondary: chunk_idx (ascending)

This enables:
- Binary search for specific articles
- Efficient range queries for all chunks of an article
- Cache-friendly sequential batch loading

## Storage Efficiency

For 7M articles with 10M total records (some chunked):

```
Header:                          64 bytes
Records (fixed):    10M × 28 =   280 MB
Token IDs:          25B × 4  =   ~100 GB
Section titles:                  ~100 MB (est.)
────────────────────────────────────────
Total:                           ~100.4 GB
```

vs JSONL equivalent:
```
JSON structure overhead:         ~50 GB
Token IDs as strings:            ~150 GB
Metadata as strings:             ~10 GB
────────────────────────────────────────
Total:                           ~210 GB
```

**Savings: ~110 GB (52% reduction)**

## PyTorch DataLoader Integration

### Memory-Mapped Dataset

```python
import numpy as np
import torch
from torch.utils.data import Dataset

class WikiTokenDataset(Dataset):
    def __init__(self, filepath):
        self.file = open(filepath, 'rb')
        self.header = self._read_header()
        
        # Memory map the entire file for fast access
        self.mmap = np.memmap(
            filepath, 
            dtype=np.uint8, 
            mode='r'
        )
        
        # Build index of record offsets
        self.record_offsets = self._build_index()
    
    def _read_header(self):
        self.file.seek(0)
        magic, version, record_count, total_tokens = struct.unpack(
            '<IIqq', self.file.read(24)
        )
        tokenizer = self.file.read(16).decode('utf-8').rstrip('\x00')
        max_seq_len = struct.unpack('<I', self.file.read(4))[0]
        self.file.read(20)  # Skip reserved
        
        return {
            'magic': magic,
            'version': version,
            'record_count': record_count,
            'total_tokens': total_tokens,
            'tokenizer': tokenizer,
            'max_seq_len': max_seq_len
        }
    
    def _build_index(self):
        """Build index of record offsets for O(1) access"""
        offsets = []
        self.file.seek(64)  # Skip header
        
        for _ in range(self.header['record_count']):
            offset = self.file.tell()
            offsets.append(offset)
            
            # Skip record header
            self.file.seek(offset + 28)
            
            # Read token count to calculate record size
            self.file.seek(offset + 8)
            token_count = struct.unpack('<I', self.file.read(4))[0]
            self.file.seek(offset + 17)
            section_count = struct.unpack('<B', self.file.read(1))[0]
            
            # Skip tokens (4 bytes per token for uint32)
            self.file.seek(offset + 28 + token_count * 4)
            
            # Skip section titles
            for _ in range(section_count):
                title_len = struct.unpack('<H', self.file.read(2))[0]
                self.file.read(title_len)
        
        return offsets
    
    def __len__(self):
        return self.header['record_count']
    
    def __getitem__(self, idx):
        offset = self.record_offsets[idx]
        self.file.seek(offset)
        
        # Read record header
        page_id, chunk_idx, token_count = struct.unpack('<III', self.file.read(12))
        is_chunked, total_chunks = struct.unpack('<BI', self.file.read(5))
        start_char, end_char = struct.unpack('<II', self.file.read(8))
        section_count = struct.unpack('<H', self.file.read(2))[0]  # uint16 for section count
        self.file.read(1)  # Skip 1 byte reserved padding
        
        # Read token IDs (uint32, 4 bytes per token)
        token_data = self.file.read(token_count * 4)
        token_ids = np.frombuffer(token_data, dtype=np.uint32)
        
        # Read section titles (if needed)
        sections = []
        for _ in range(section_count):
            title_len = struct.unpack('<H', self.file.read(2))[0]
            title = self.file.read(title_len).decode('utf-8')
            sections.append(title)
        
        return {
            'input_ids': torch.from_numpy(token_ids.copy()).long(),
            'page_id': page_id,
            'chunk_idx': chunk_idx,
            'is_chunked': bool(is_chunked),
            'total_chunks': total_chunks,
            'start_char': start_char,
            'end_char': end_char,
            'sections': sections
        }

# Usage with DataLoader
dataset = WikiTokenDataset('wikipedia_tokenized.wikitok')
dataloader = torch.utils.data.DataLoader(
    dataset,
    batch_size=32,
    num_workers=4,
    pin_memory=True  # For faster GPU transfer
)

for batch in dataloader:
    # batch['input_ids'] is ready for model.encode(batch['input_ids'])
    # Other metadata available for tracking
    pass
```

### Batching with Dynamic Padding

```python
def collate_fn(batch):
    """Custom collate function for variable-length sequences"""
    # Find max length in batch
    max_len = max(item['input_ids'].size(0) for item in batch)
    
    # Pad sequences
    padded_ids = torch.zeros(len(batch), max_len, dtype=torch.long)
    attention_masks = torch.zeros(len(batch), max_len, dtype=torch.long)
    
    for i, item in enumerate(batch):
        seq_len = item['input_ids'].size(0)
        padded_ids[i, :seq_len] = item['input_ids']
        attention_masks[i, :seq_len] = 1
    
    return {
        'input_ids': padded_ids,
        'attention_mask': attention_masks,
        'page_ids': [item['page_id'] for item in batch],
        'chunk_indices': [item['chunk_idx'] for item in batch],
        # ... other metadata
    }

dataloader = DataLoader(dataset, batch_size=32, collate_fn=collate_fn)
```

## Sequential Writing (for creation)

```python
def create_wikitok_file(filepath, records, tokenizer_name="Qwen2.5-7B"):
    """
    Create a .wikitok file from tokenized records
    
    Args:
        filepath: Output path
        records: List of dicts with keys:
                 - page_id, chunk_idx, token_ids (np.uint32[])
                 - is_chunked, total_chunks, start_char, end_char
                 - sections (list of strings)
    """
    # Sort records by (page_id, chunk_idx)
    records.sort(key=lambda r: (r['page_id'], r['chunk_idx']))
    
    with open(filepath, 'wb') as f:
        # Write header
        magic = 0x544F4B45  # "TOKE"
        version = 1
        record_count = len(records)
        total_tokens = sum(len(r['token_ids']) for r in records)
        max_seq_len = max(len(r['token_ids']) for r in records)
        
        f.write(struct.pack('<IIqq', magic, version, record_count, total_tokens))
        
        # Tokenizer name (padded to 16 bytes)
        tokenizer_bytes = tokenizer_name.encode('utf-8')[:16]
        tokenizer_bytes = tokenizer_bytes.ljust(16, b'\x00')
        f.write(tokenizer_bytes)
        
        f.write(struct.pack('<I', max_seq_len))
        f.write(b'\x00' * 20)  # Reserved
        
        # Write records
        for record in records:
            # Record header
            f.write(struct.pack('<III', 
                              record['page_id'],
                              record['chunk_idx'],
                              len(record['token_ids'])))
            
            f.write(struct.pack('<B', int(record['is_chunked'])))
            f.write(struct.pack('<I', record['total_chunks']))
            f.write(struct.pack('<II', record['start_char'], record['end_char']))
            f.write(struct.pack('<H', len(record['sections'])))  # uint16 for section count
            f.write(b'\x00' * 1)  # 1 byte reserved padding
            
            # Token IDs (uint32)
            f.write(record['token_ids'].astype(np.uint32).tobytes())
            
            # Section titles
            for section in record['sections']:
                section_bytes = section.encode('utf-8')
                f.write(struct.pack('<H', len(section_bytes)))
                f.write(section_bytes)
```

## Benefits for GPU Processing

1. **Fast loading**: Memory-mapped access → no parsing overhead
2. **Dynamic batching**: Can batch records by similar length for efficiency
3. **Minimal transfers**: Only transfer needed data to GPU
4. **Parallel loading**: DataLoader workers can read independently
5. **No preprocessing**: Token IDs ready to use directly

## Migration from .wikibin

The pipeline:
```
.wikibin (original text)
    ↓ [tokenization + chunking]
.wikitok (tokenized)
    ↓ [embedding generation on GPU]
.wikiembd (embeddings)
```

Each stage is optimized for its use case:
- `.wikibin`: Storage of original content
- `.wikitok`: Batch loading for GPU embedding
- `.wikiembd`: Fast multi-stage retrieval

## Performance Characteristics

**File creation:**
- 7M articles → ~1-2 hours (tokenization is the bottleneck)
- Can parallelize with multiple writers

**Loading speed:**
- Sequential: ~2GB/s (limited by disk)
- Random access: O(1) with index
- DataLoader with 4 workers: ~500-1000 batches/sec

**GPU transfer:**
- Pin memory enabled: ~10GB/s to GPU
- Batch size 32 × 8K tokens: ~0.5 MB per batch
- Negligible transfer time vs compute

## Alternative: PyTorch Tensors (.pt)

If you prefer PyTorch's native format:

```python
# Save
torch.save({
    'token_ids': [torch.tensor(r['token_ids']) for r in records],
    'metadata': [...],
}, 'wikipedia_tokenized.pt')

# Load
data = torch.load('wikipedia_tokenized.pt', map_location='cpu')
```

**Tradeoffs:**
- ✓ Native PyTorch integration
- ✓ Simpler code
- ✗ Larger file size (~60-70 GB vs 50 GB)
- ✗ Slower for sequential access
- ✗ Less control over loading

## Recommendation

Use `.wikitok` binary format because:
1. **Smallest storage** (100 GB vs 200 GB JSONL)
2. **Fastest loading** (no parsing, memory-mapped)
3. **GPU-friendly** (integrates well with PyTorch DataLoader)
4. **Consistent with .wikibin/.wikiembd** architecture

The format is optimized for the typical case while handling edge cases like articles with >255 sections.