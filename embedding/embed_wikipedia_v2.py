#!/usr/bin/env python3
"""
Wikipedia Embedding Generation Pipeline (Updated for 1024-dim embeddings)

Converts .wikitok → .wikiembd format with Matryoshka embeddings:
- Uses bucketed batching for optimal throughput
- Saves work incrementally to temp shards
- Resumes from last checkpoint
- Sorts and merges shards at the end
- Output format: 0:256, 256:512, 512:1024 dimensions

Usage:
    # Basic usage
    python embed_wikipedia_v2.py wikipedia_tokenized.wikitok -o wikipedia_embeddings
    
    # With custom config
    python embed_wikipedia_v2.py wikipedia_tokenized.wikitok -o wikipedia_embeddings \
        --config profiling_results.json --device cuda
    
    # Resume from checkpoint
    python embed_wikipedia_v2.py wikipedia_tokenized.wikitok -o wikipedia_embeddings --resume
"""

import struct
import time
import argparse
import numpy as np
import torch
from pathlib import Path
from typing import List, Dict, Optional, Iterator, Tuple
from dataclasses import dataclass
from tqdm import tqdm
import pickle
import tempfile
import os
import heapq
import json


# Default batch size configuration (from profiling)
# These are conservative defaults - replace with your profiled values
DEFAULT_BATCH_SIZE_CONFIG = {
    '0-256': 128,
    '257-512': 10,
    '513-1024': 10,
    '1025-2048': 8,
    '2049-4096': 2,
    '4097-8192': 1,
}


@dataclass
class EmbeddingRecord:
    """Record ready to write to .wikiembd files"""
    page_id: int
    chunk_idx: int
    embedding: np.ndarray  # float16 array [1024]
    is_chunked: bool
    total_chunks: int
    start_char: int
    end_char: int
    sections: List[str]
    
    def __lt__(self, other):
        """For sorting by (page_id, chunk_idx)"""
        return (self.page_id, self.chunk_idx) < (other.page_id, other.chunk_idx)


class CheckpointManager:
    """Manages checkpointing for resumable embedding generation"""
    
    def __init__(self, output_prefix: Path):
        self.checkpoint_path = Path(str(output_prefix) + '.checkpoint')
        self.last_processed_idx = -1
        self.shard_paths = []
        
    def load(self) -> Optional[Dict]:
        """Load checkpoint if it exists"""
        if self.checkpoint_path.exists():
            try:
                with open(self.checkpoint_path, 'rb') as f:
                    checkpoint = pickle.load(f)
                self.last_processed_idx = checkpoint['last_processed_idx']
                self.shard_paths = checkpoint['shard_paths']
                print(f"✓ Loaded checkpoint: resuming from record {self.last_processed_idx + 1}")
                return checkpoint
            except Exception as e:
                print(f"Warning: Could not load checkpoint: {e}")
                return None
        return None
    
    def save(self, last_idx: int, shard_paths: List[str]):
        """Save checkpoint"""
        checkpoint = {
            'last_processed_idx': last_idx,
            'shard_paths': shard_paths,
            'timestamp': time.time()
        }
        with open(self.checkpoint_path, 'wb') as f:
            pickle.dump(checkpoint, f)
        self.last_processed_idx = last_idx
        self.shard_paths = shard_paths
    
    def delete(self):
        """Delete checkpoint file"""
        if self.checkpoint_path.exists():
            self.checkpoint_path.unlink()


class WikiTokenDataset:
    """Memory-efficient reader for .wikitok files"""
    
    def __init__(self, filepath: Path):
        self.filepath = filepath
        self.file = open(filepath, 'rb')
        self.header = self._read_header()
        self.record_offsets = self._build_index()
    
    def _read_header(self) -> Dict:
        """Read .wikitok file header"""
        self.file.seek(0)
        magic, version, record_count, total_tokens = struct.unpack('<IIqq', self.file.read(24))
        
        if magic != 0x544F4B45:  # "TOKE"
            raise ValueError(f"Invalid .wikitok file: bad magic number")
        
        tokenizer = self.file.read(16).decode('utf-8').rstrip('\x00')
        max_seq_len = struct.unpack('<I', self.file.read(4))[0]
        self.file.read(20)  # Skip reserved
        
        return {
            'version': version,
            'record_count': record_count,
            'total_tokens': total_tokens,
            'tokenizer': tokenizer,
            'max_seq_len': max_seq_len
        }
    
    def _build_index(self) -> List[int]:
        """Build index of record offsets for O(1) access"""
        print("Building index of .wikitok file...")
        offsets = []
        self.file.seek(64)  # Skip header
        
        for _ in tqdm(range(self.header['record_count']), desc="Indexing"):
            offset = self.file.tell()
            offsets.append(offset)
            
            # Read token count and section count to skip
            self.file.seek(offset + 8)
            token_count = struct.unpack('<I', self.file.read(4))[0]
            self.file.seek(offset + 25)
            section_count = struct.unpack('<H', self.file.read(2))[0]
            
            # Skip to next record
            self.file.seek(offset + 28 + token_count * 4)
            
            # Skip section titles
            for _ in range(section_count):
                title_len = struct.unpack('<H', self.file.read(2))[0]
                self.file.read(title_len)
        
        print(f"✓ Indexed {len(offsets):,} records")
        return offsets
    
    def __len__(self) -> int:
        return self.header['record_count']
    
    def __getitem__(self, idx: int) -> Dict:
        """Get a single record"""
        offset = self.record_offsets[idx]
        self.file.seek(offset)
        
        # Read record header
        page_id, chunk_idx, token_count = struct.unpack('<III', self.file.read(12))
        is_chunked = struct.unpack('<B', self.file.read(1))[0]
        total_chunks = struct.unpack('<I', self.file.read(4))[0]
        start_char, end_char = struct.unpack('<II', self.file.read(8))
        section_count = struct.unpack('<H', self.file.read(2))[0]
        self.file.read(1)  # Skip padding
        
        # Read token IDs
        token_data = self.file.read(token_count * 4)
        token_ids = np.frombuffer(token_data, dtype=np.uint32)
        
        # Read section titles
        sections = []
        for _ in range(section_count):
            title_len = struct.unpack('<H', self.file.read(2))[0]
            title = self.file.read(title_len).decode('utf-8')
            sections.append(title)
        
        return {
            'token_ids': token_ids,
            'token_count': token_count,
            'page_id': page_id,
            'chunk_idx': chunk_idx,
            'is_chunked': bool(is_chunked),
            'total_chunks': total_chunks,
            'start_char': start_char,
            'end_char': end_char,
            'sections': sections
        }
    
    def close(self):
        self.file.close()


def load_all_records_to_memory(dataset: WikiTokenDataset, max_tokens: int = None) -> List[Dict]:
    """
    Load all records into memory for bucketing.

    If max_tokens is set, token sequences longer than that are truncated
    before bucketing. This is useful for testing on a corpus that was
    tokenized with a higher limit (e.g. 8k) but where you want to run
    quickly with a lower effective limit (e.g. 4096).
    
    Returns: list of all records
    """
    print(f"\n{'='*80}")
    print(f"Loading all records to memory")
    if max_tokens:
        print(f"Truncating sequences to max {max_tokens} tokens")
    print(f"{'='*80}\n")
    
    start_time = time.time()
    records = []
    
    for i in tqdm(range(len(dataset)), desc="Loading records"):
        record = dataset[i]
        if max_tokens and len(record['token_ids']) > max_tokens:
            record['token_ids'] = record['token_ids'][:max_tokens]
            record['token_count'] = max_tokens
        records.append(record)
    
    elapsed = time.time() - start_time
    
    print(f"\n✓ Loaded {len(records):,} records in {elapsed:.2f}s")
    
    # Estimate memory usage
    total_tokens = sum(len(r['token_ids']) for r in records)
    memory_estimate_gb = (total_tokens * 4) / 1e9  # 4 bytes per uint32 token
    print(f"  Estimated memory usage: ~{memory_estimate_gb:.2f} GB")
    
    return records


def create_length_buckets(
    records: List[Dict],
    batch_size_config: Dict[str, int]
) -> Dict[str, List[Tuple[int, Dict]]]:
    """
    Sort records into length buckets
    
    Returns: dict mapping bucket name to list of (index, record) tuples
    """
    print(f"\n{'='*80}")
    print(f"Creating length buckets")
    print(f"{'='*80}\n")
    
    # Parse bucket ranges from config
    buckets = {bucket_name: [] for bucket_name in batch_size_config.keys()}
    
    bucket_ranges = {}
    for bucket_name in batch_size_config.keys():
        min_len, max_len = map(int, bucket_name.split('-'))
        bucket_ranges[bucket_name] = (min_len, max_len)
    
    # Assign records to buckets
    for idx, record in enumerate(tqdm(records, desc="Bucketing")):
        token_count = record['token_count']
        
        # Find appropriate bucket
        assigned = False
        for bucket_name, (min_len, max_len) in bucket_ranges.items():
            if min_len <= token_count <= max_len:
                buckets[bucket_name].append((idx, record))
                assigned = True
                break
        
        if not assigned:
            # Handle edge case: token_count exceeds all buckets
            # Assign to last bucket
            last_bucket = max(bucket_ranges.keys(), key=lambda k: bucket_ranges[k][1])
            buckets[last_bucket].append((idx, record))
    
    # Print bucket statistics
    print(f"\nBucket statistics:")
    for bucket_name in sorted(buckets.keys(), key=lambda k: bucket_ranges[k][0]):
        count = len(buckets[bucket_name])
        if count > 0:
            min_len, max_len = bucket_ranges[bucket_name]
            batch_size = batch_size_config[bucket_name]
            print(f"  {bucket_name:12s}: {count:8,} records, batch_size={batch_size:4d}")
        else:
            print(f"  {bucket_name:12s}: {count:8,} records (empty)")
    
    return buckets


def load_model(model_name: str = "Qwen/Qwen3-Embedding-0.6B", device: str = "cpu"):
    """Load embedding model"""
    try:
        from transformers import AutoModel, AutoTokenizer
        
        print(f"Loading model: {model_name}")
        print(f"Device: {device}")
        
        model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True
        )
        
        if device != "cpu":
            model = model.to(device)
        
        model.eval()
        
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        
        print(f"✓ Model loaded")
        return model, tokenizer
        
    except ImportError as e:
        print("ERROR: Required libraries not installed")
        print("Install with: pip install transformers torch")
        raise
    except Exception as e:
        print(f"ERROR loading model: {e}")
        raise


def embed_batch(model, token_ids_batch: List[np.ndarray], device: str) -> np.ndarray:
    """
    Generate embeddings for a batch of token sequences
    
    Returns: np.ndarray of shape [batch_size, 1024] in float16
    """
    # Find max length in batch
    max_len = max(len(ids) for ids in token_ids_batch)
    
    # Pad sequences
    padded_ids = np.zeros((len(token_ids_batch), max_len), dtype=np.int64)
    attention_mask = np.zeros((len(token_ids_batch), max_len), dtype=np.int64)
    
    for i, ids in enumerate(token_ids_batch):
        seq_len = len(ids)
        padded_ids[i, :seq_len] = ids
        attention_mask[i, :seq_len] = 1
    
    # Convert to tensors
    input_ids = torch.from_numpy(padded_ids)
    attention_mask = torch.from_numpy(attention_mask)
    
    if device != "cpu":
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
    
    # Generate embeddings
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        
        # Mean pooling
        last_hidden = outputs.last_hidden_state
        mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
        sum_embeddings = torch.sum(last_hidden * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        embeddings = sum_embeddings / sum_mask
        
        # Normalize
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
    
    # Convert to numpy float16
    embeddings_np = embeddings.cpu().numpy().astype(np.float16)
    
    return embeddings_np


def process_bucket_to_shard(
    bucket_records: List[Tuple[int, Dict]],
    model,
    device: str,
    batch_size: int,
    shard_path: str
) -> int:
    """
    Process all records in a bucket and write to a shard file
    
    Returns: number of records processed
    """
    embedding_records = []
    
    # Process in batches
    for i in range(0, len(bucket_records), batch_size):
        batch = bucket_records[i:i+batch_size]
        
        # Extract token IDs and metadata
        token_ids_batch = [record['token_ids'] for _, record in batch]
        
        # Generate embeddings
        embeddings = embed_batch(model, token_ids_batch, device)
        
        # Create embedding records
        for j, (original_idx, record) in enumerate(batch):
            emb_record = EmbeddingRecord(
                page_id=record['page_id'],
                chunk_idx=record['chunk_idx'],
                embedding=embeddings[j],
                is_chunked=record['is_chunked'],
                total_chunks=record['total_chunks'],
                start_char=record['start_char'],
                end_char=record['end_char'],
                sections=record['sections']
            )
            embedding_records.append(emb_record)
    
    # Write shard
    with open(shard_path, 'wb') as f:
        pickle.dump(embedding_records, f)
    
    return len(embedding_records)


def merge_sorted_shards(shard_paths: List[str], desc: str = "Merging") -> Iterator[EmbeddingRecord]:
    """Merge pre-sorted shards using heap"""
    class ShardReader:
        def __init__(self, path):
            with open(path, 'rb') as f:
                self.records = pickle.load(f)
            self.records.sort()  # Ensure sorted
            self.idx = 0
        
        def __iter__(self):
            return self
        
        def __next__(self):
            if self.idx >= len(self.records):
                raise StopIteration
            record = self.records[self.idx]
            self.idx += 1
            return record
    
    # Open all shards
    readers = [ShardReader(path) for path in shard_paths]
    
    # Use heap to merge sorted sequences
    heap = []
    for i, reader in enumerate(readers):
        try:
            first_record = next(reader)
            heapq.heappush(heap, (first_record, i, reader))
        except StopIteration:
            pass
    
    # Merge
    while heap:
        record, reader_idx, reader = heapq.heappop(heap)
        yield record
        
        try:
            next_record = next(reader)
            heapq.heappush(heap, (next_record, reader_idx, reader))
        except StopIteration:
            pass


def write_wikiembd_files(
    output_prefix: Path,
    sorted_records_iter: Iterator[EmbeddingRecord],
    total_records: int
):
    """
    Write final .wikiembd files in the updated Matryoshka format:
    - _256.wikiembd (dims 0:256)
    - _256_512.wikiembd (dims 256:512)
    - _512_1024.wikiembd (dims 512:1024)
    - _metadata.wikiembd
    """
    # Open all output files
    files_256 = open(f"{output_prefix}_256.wikiembd", 'wb')
    files_256_512 = open(f"{output_prefix}_256_512.wikiembd", 'wb')
    files_512_1024 = open(f"{output_prefix}_512_1024.wikiembd", 'wb')
    files_metadata = open(f"{output_prefix}_metadata.wikiembd", 'wb')
    
    # Write embedding file headers
    for f, dim_start, dim_count in [
        (files_256, 0, 256),
        (files_256_512, 256, 256),
        (files_512_1024, 512, 512)
    ]:
        magic = 0x5157454D  # "QWEM"
        version = 1
        data_offset = 32
        f.write(struct.pack('<IIQ', magic, version, total_records))
        f.write(struct.pack('<II', dim_start, dim_count))
        f.write(struct.pack('<Q', data_offset))
    
    # Write metadata header
    magic = 0x5157454D
    version = 1
    files_metadata.write(struct.pack('<IIQ', magic, version, total_records))
    files_metadata.write(b'\x00' * 16)  # Reserved
    
    # Write records
    for record in tqdm(sorted_records_iter, total=total_records, desc="Writing final files"):
        # Write embedding slices
        emb = record.embedding.astype(np.float16)
        
        for f, start, end in [
            (files_256, 0, 256),
            (files_256_512, 256, 512),
            (files_512_1024, 512, 1024)
        ]:
            f.write(struct.pack('<II', record.page_id, record.chunk_idx))
            f.write(emb[start:end].tobytes())
        
        # Write metadata
        files_metadata.write(struct.pack('<II', record.page_id, record.chunk_idx))
        files_metadata.write(struct.pack('<B', int(record.is_chunked)))
        files_metadata.write(struct.pack('<I', record.total_chunks))
        files_metadata.write(struct.pack('<II', record.start_char, record.end_char))
        files_metadata.write(struct.pack('<B', len(record.sections)))
        files_metadata.write(b'\x00' * 2)  # Padding
        
        for section in record.sections:
            section_bytes = section.encode('utf-8')
            files_metadata.write(struct.pack('<H', len(section_bytes)))
            files_metadata.write(section_bytes)
    
    # Close all files
    for f in [files_256, files_256_512, files_512_1024, files_metadata]:
        f.close()


def create_embeddings(
    wikitok_path: Path,
    output_prefix: Path,
    model_name: str,
    device: str,
    batch_size_config: Dict[str, int],
    shard_size: int,
    resume: bool,
    max_tokens: int = None
):
    """Main pipeline for creating .wikiembd files with bucketed batching"""
    
    start_time = time.time()
    
    # Setup checkpoint manager
    checkpoint_mgr = CheckpointManager(output_prefix)
    
    # Load checkpoint if resuming
    start_idx = 0
    existing_shards = []
    if resume:
        checkpoint = checkpoint_mgr.load()
        if checkpoint:
            start_idx = checkpoint['last_processed_idx'] + 1
            existing_shards = checkpoint['shard_paths']
    
    # Load dataset
    print(f"\n{'='*80}")
    print(f"Loading .wikitok file: {wikitok_path}")
    print(f"{'='*80}\n")
    dataset = WikiTokenDataset(wikitok_path)
    total_records = len(dataset)
    
    print(f"Total records: {total_records:,}")
    if start_idx > 0:
        print(f"Starting from: {start_idx:,}")
        print(f"Remaining: {total_records - start_idx:,}\n")
    
    # Load all records to memory
    all_records = load_all_records_to_memory(dataset, max_tokens=max_tokens)
    dataset.close()
    
    # Create length buckets
    buckets = create_length_buckets(all_records, batch_size_config)
    
    # Load model
    print(f"\n{'='*80}")
    print(f"Loading model")
    print(f"{'='*80}\n")
    model, tokenizer = load_model(model_name, device)
    
    # --- PHASE 1: GENERATE EMBEDDINGS AND CREATE SHARDS ---
    print(f"\n{'='*80}")
    print(f"PHASE 1: Generating embeddings with bucketed batching")
    print(f"{'='*80}\n")
    
    all_shard_paths = existing_shards.copy()
    
    try:
        # Process each bucket
        for bucket_name in sorted(buckets.keys(), key=lambda k: int(k.split('-')[0])):
            bucket_records = buckets[bucket_name]
            
            if len(bucket_records) == 0:
                continue
            
            batch_size = batch_size_config[bucket_name]
            
            print(f"\nProcessing bucket {bucket_name} ({len(bucket_records):,} records, batch_size={batch_size})")
            
            # Process bucket in shard-sized chunks
            for shard_start in tqdm(range(0, len(bucket_records), shard_size), 
                                   desc=f"Bucket {bucket_name}"):
                shard_end = min(shard_start + shard_size, len(bucket_records))
                shard_records = bucket_records[shard_start:shard_end]
                
                # Create temp shard file
                with tempfile.NamedTemporaryFile(mode='wb', delete=False, suffix='.shard') as tmp:
                    shard_path = tmp.name
                
                # Process and write shard
                num_processed = process_bucket_to_shard(
                    shard_records,
                    model,
                    device,
                    batch_size,
                    shard_path
                )
                
                all_shard_paths.append(shard_path)
                
                # Save checkpoint
                checkpoint_mgr.save(len(all_records) - 1, all_shard_paths)
        
        phase1_time = time.time() - start_time
        print(f"\n✓ Phase 1 complete in {phase1_time:.2f}s")
        print(f"  Generated {len(all_shard_paths)} shards\n")
        
        # --- PHASE 2: MERGE SHARDS ---
        print(f"{'='*80}")
        print(f"PHASE 2: Merging shards into final format")
        print(f"{'='*80}\n")
        
        merge_start = time.time()
        
        # Merge shards and write final files
        merged_iter = merge_sorted_shards(all_shard_paths, desc="Merging shards")
        write_wikiembd_files(output_prefix, merged_iter, total_records)
        
        merge_time = time.time() - merge_start
        print(f"\n✓ Phase 2 complete in {merge_time:.2f}s\n")
        
        # --- PHASE 3: CLEANUP ---
        print(f"{'='*80}")
        print(f"PHASE 3: Cleaning up")
        print(f"{'='*80}\n")
        
        for shard_path in all_shard_paths:
            try:
                os.remove(shard_path)
            except OSError as e:
                print(f"Warning: could not delete {shard_path}: {e}")
        
        checkpoint_mgr.delete()
        
        # Final summary
        total_time = time.time() - start_time
        print(f"{'='*80}")
        print(f"Pipeline Complete")
        print(f"{'='*80}")
        print(f"Total Time: {total_time/60:.2f} minutes")
        print(f"Records: {total_records:,}")
        print(f"\nOutput files:")
        for suffix in ['_256', '_256_512', '_512_1024', '_metadata']:
            path = Path(f"{output_prefix}{suffix}.wikiembd")
            if path.exists():
                size_gb = path.stat().st_size / (1024**3)
                print(f"  {path.name}: {size_gb:.2f} GB")
        print(f"{'='*80}\n")
        
    finally:
        pass


def main():
    parser = argparse.ArgumentParser(
        description='Generate embeddings from .wikitok files with bucketed batching',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with default config
  python embed_wikipedia_v2.py wikipedia_tokenized.wikitok -o wikipedia_embeddings
  
  # Use profiled batch sizes
  python embed_wikipedia_v2.py wikipedia_tokenized.wikitok -o wikipedia_embeddings \\
      --config profiling_results.json --device cuda
  
  # Resume from checkpoint
  python embed_wikipedia_v2.py wikipedia_tokenized.wikitok -o wikipedia_embeddings --resume
        """
    )
    
    parser.add_argument('wikitok_path', help='Input .wikitok file')
    parser.add_argument('-o', '--output', required=True, 
                       help='Output prefix (will create *_256.wikiembd, etc.)')
    parser.add_argument('--model', type=str, default='Qwen/Qwen3-Embedding-0.6B',
                       help='Model name (default: Qwen/Qwen3-Embedding-0.6B)')
    parser.add_argument('--device', type=str, default='cpu',
                       help='Device: cpu, cuda, mps (default: cpu)')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to profiling_results.json with batch size config')
    parser.add_argument('--shard-size', type=int, default=10000,
                       help='Records per shard (default: 10000)')
    parser.add_argument('--max-tokens', type=int, default=None,
                       help='Truncate token sequences to this length before embedding (e.g. 4096)')
    parser.add_argument('--resume', action='store_true',
                       help='Resume from last checkpoint')
    
    args = parser.parse_args()

    # Validate paths
    if not Path(args.wikitok_path).exists():
        print(f"ERROR: Input file not found: {args.wikitok_path}")
        return 1
    
    # Load batch size configuration
    if args.config and Path(args.config).exists():
        print(f"Loading batch size config from: {args.config}")
        with open(args.config, 'r') as f:
            config_data = json.load(f)
            batch_size_config = config_data.get('optimal_batch_sizes', DEFAULT_BATCH_SIZE_CONFIG)
    else:
        print(f"Using default batch size configuration")
        batch_size_config = DEFAULT_BATCH_SIZE_CONFIG

    print(f"\nBatch size configuration:")
    for bucket, batch_size in sorted(batch_size_config.items()):
        print(f"  {bucket}: {batch_size}")
    print()

    # Run pipeline
    try:
        create_embeddings(
            Path(args.wikitok_path),
            Path(args.output),
            args.model,
            args.device,
            batch_size_config,
            args.shard_size,
            args.resume,
            max_tokens=args.max_tokens,
        )
    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Checkpoint saved, use --resume to continue.")
        return 1
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())