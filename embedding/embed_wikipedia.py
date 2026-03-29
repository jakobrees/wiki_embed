#!/usr/bin/env python3
"""
Wikipedia Embedding Generation Pipeline

Converts .wikitok → .wikiembd format with Matryoshka embeddings:
- Uses int8 quantized model for memory efficiency
- Saves work incrementally to temp shards
- Resumes from last checkpoint
- Sorts and merges shards at the end

Usage:
    # Basic usage
    python embed_wikipedia.py wikipedia_tokenized.wikitok -o wikipedia_embeddings
    
    # With custom batch size
    python embed_wikipedia.py wikipedia_tokenized.wikitok -o wikipedia_embeddings --batch-size 64
    
    # Resume from checkpoint
    python embed_wikipedia.py wikipedia_tokenized.wikitok -o wikipedia_embeddings --resume
    
    # Use GPU
    python embed_wikipedia.py wikipedia_tokenized.wikitok -o wikipedia_embeddings --device mps --batch-size 128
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


@dataclass
class EmbeddingRecord:
    """Record ready to write to .wikiembd files"""
    page_id: int
    chunk_idx: int
    embedding: np.ndarray  # float16 array [2560]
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
            self.file.seek(offset + 26)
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


def load_quantized_model(model_name: str = "Qwen/Qwen3-Embedding-4B", device: str = "cpu"):
    """Load embedding model with int8 quantization"""
    try:
        from transformers import AutoModel
        import torch
        
        print(f"Loading quantized model: {model_name}")
        print(f"Device: {device}")
        
        # Load model with int8 quantization
        model = AutoModel.from_pretrained(
            model_name,
            load_in_8bit=True,
            device_map=device if device != "cpu" else None,
            trust_remote_code=True
        )
        model.eval()
        
        print(f"✓ Model loaded with int8 quantization")
        return model
        
    except ImportError as e:
        print("ERROR: Required libraries not installed")
        print("Install with: pip install transformers bitsandbytes accelerate --break-system-packages")
        raise
    except Exception as e:
        print(f"ERROR loading model: {e}")
        raise


def embed_batch(model, token_ids_batch: List[np.ndarray], device: str) -> np.ndarray:
    """
    Generate embeddings for a batch of token sequences
    
    Returns: np.ndarray of shape [batch_size, 2560] in float16
    """
    # Find max length in batch
    max_len = max(len(ids) for ids in token_ids_batch)
    
    # Create padded tensor and attention mask
    batch_size = len(token_ids_batch)
    input_ids = torch.zeros((batch_size, max_len), dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    
    for i, ids in enumerate(token_ids_batch):
        seq_len = len(ids)
        input_ids[i, :seq_len] = torch.from_numpy(ids.astype(np.int64))
        attention_mask[i, :seq_len] = 1
    
    # Move to device
    if device != "cpu":
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
    
    # Generate embeddings
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        # Use last hidden state, mean pooling over sequence
        embeddings = outputs.last_hidden_state.mean(dim=1)
    
    # Convert to numpy float16
    embeddings = embeddings.cpu().numpy().astype(np.float16)
    
    return embeddings


def process_and_shard_batch(
    dataset: WikiTokenDataset,
    start_idx: int,
    end_idx: int,
    model,
    device: str,
    batch_size: int
) -> Optional[Tuple[str, int]]:
    """
    Process a range of records, generate embeddings, sort, and write to shard
    
    Returns: (shard_path, num_records) or None on error
    """
    records = []
    
    # Process in mini-batches for embedding generation
    for batch_start in range(start_idx, end_idx, batch_size):
        batch_end = min(batch_start + batch_size, end_idx)
        
        # Load batch data
        batch_data = [dataset[i] for i in range(batch_start, batch_end)]
        token_ids_batch = [d['token_ids'] for d in batch_data]
        
        # Generate embeddings
        embeddings = embed_batch(model, token_ids_batch, device)
        
        # Create records
        for data, embedding in zip(batch_data, embeddings):
            records.append(EmbeddingRecord(
                page_id=data['page_id'],
                chunk_idx=data['chunk_idx'],
                embedding=embedding,
                is_chunked=data['is_chunked'],
                total_chunks=data['total_chunks'],
                start_char=data['start_char'],
                end_char=data['end_char'],
                sections=data['sections']
            ))
    
    if not records:
        return None
    
    # Sort in memory
    records.sort()
    
    # Write to temporary shard file
    try:
        with tempfile.NamedTemporaryFile(delete=False, dir=None, prefix="wikiembd_shard_") as f_temp:
            temp_path = f_temp.name
            
            for record in records:
                write_embedding_record_binary(f_temp, record)
        
        return (temp_path, len(records))
    
    except Exception as e:
        print(f"Error writing shard: {e}")
        return None


def write_embedding_record_binary(f, record: EmbeddingRecord):
    """Write a record in binary format for temporary shard"""
    # Write fixed-size header
    f.write(struct.pack('<II', record.page_id, record.chunk_idx))
    f.write(struct.pack('<B', int(record.is_chunked)))
    f.write(struct.pack('<I', record.total_chunks))
    f.write(struct.pack('<II', record.start_char, record.end_char))
    f.write(struct.pack('<H', len(record.sections)))
    
    # Write embedding (2560 float16 values)
    f.write(record.embedding.tobytes())
    
    # Write section titles
    for section in record.sections:
        section_bytes = section.encode('utf-8')
        f.write(struct.pack('<H', len(section_bytes)))
        f.write(section_bytes)


def read_embedding_record_binary(f) -> Optional[EmbeddingRecord]:
    """Read a record from binary shard file"""
    # Read fixed-size header (24 bytes)
    header_data = f.read(24)
    if len(header_data) < 24:
        return None
    
    page_id, chunk_idx = struct.unpack('<II', header_data[:8])
    is_chunked = struct.unpack('<B', header_data[8:9])[0]
    total_chunks = struct.unpack('<I', header_data[9:13])[0]
    start_char, end_char = struct.unpack('<II', header_data[13:21])
    section_count = struct.unpack('<H', header_data[21:23])[0]
    
    # Read embedding (2560 float16 = 5120 bytes)
    emb_data = f.read(5120)
    if len(emb_data) < 5120:
        return None
    embedding = np.frombuffer(emb_data, dtype=np.float16)
    
    # Read section titles
    sections = []
    for _ in range(section_count):
        len_data = f.read(2)
        if len(len_data) < 2:
            return None
        title_len = struct.unpack('<H', len_data)[0]
        title = f.read(title_len).decode('utf-8')
        sections.append(title)
    
    return EmbeddingRecord(
        page_id=page_id,
        chunk_idx=chunk_idx,
        embedding=embedding,
        is_chunked=bool(is_chunked),
        total_chunks=total_chunks,
        start_char=start_char,
        end_char=end_char,
        sections=sections
    )


def merge_sorted_shards(shard_paths: List[str], desc: str = "Merging") -> Iterator[EmbeddingRecord]:
    """
    Merge sorted shard files using a min-heap
    
    Yields records in sorted order by (page_id, chunk_idx)
    """
    # Open all shard files
    shard_files = [open(path, 'rb') for path in shard_paths]
    
    # Initialize heap with first record from each shard
    heap = []
    for i, f in enumerate(shard_files):
        record = read_embedding_record_binary(f)
        if record:
            heapq.heappush(heap, (record, i))
    
    # Merge
    pbar = tqdm(desc=desc)
    while heap:
        record, shard_idx = heapq.heappop(heap)
        yield record
        pbar.update(1)
        
        # Try to read next record from same shard
        next_record = read_embedding_record_binary(shard_files[shard_idx])
        if next_record:
            heapq.heappush(heap, (next_record, shard_idx))
    
    pbar.close()
    
    # Close all files
    for f in shard_files:
        f.close()


def write_wikiembd_files(
    output_prefix: Path,
    sorted_records_iter: Iterator[EmbeddingRecord],
    total_records: int
):
    """
    Write final .wikiembd files in the Matryoshka format:
    - _320.wikiembd (dims 0:320)
    - _320_640.wikiembd (dims 320:640)
    - _640_1280.wikiembd (dims 640:1280)
    - _1280_2560.wikiembd (dims 1280:2560)
    - _metadata.wikiembd
    """
    files_320 = open(f"{output_prefix}_320.wikiembd", 'wb')
    files_320_640 = open(f"{output_prefix}_320_640.wikiembd", 'wb')
    files_640_1280 = open(f"{output_prefix}_640_1280.wikiembd", 'wb')
    files_1280_2560 = open(f"{output_prefix}_1280_2560.wikiembd", 'wb')
    files_metadata = open(f"{output_prefix}_metadata.wikiembd", 'wb')
    
    # Write headers
    for f, dim_start, dim_count in [
        (files_320, 0, 320),
        (files_320_640, 320, 320),
        (files_640_1280, 640, 640),
        (files_1280_2560, 1280, 1280)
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
            (files_320, 0, 320),
            (files_320_640, 320, 640),
            (files_640_1280, 640, 1280),
            (files_1280_2560, 1280, 2560)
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
    for f in [files_320, files_320_640, files_640_1280, files_1280_2560, files_metadata]:
        f.close()


def create_embeddings(
    wikitok_path: Path,
    output_prefix: Path,
    model_name: str,
    device: str,
    batch_size: int,
    shard_size: int,
    resume: bool
):
    """Main pipeline for creating .wikiembd files"""
    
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
    print(f"Starting from: {start_idx:,}")
    print(f"Remaining: {total_records - start_idx:,}\n")
    
    # Load model
    print(f"{'='*80}")
    print(f"Loading model")
    print(f"{'='*80}\n")
    model = load_quantized_model(model_name, device)
    
    # --- PHASE 1: GENERATE EMBEDDINGS AND CREATE SHARDS ---
    print(f"\n{'='*80}")
    print(f"PHASE 1: Generating embeddings and creating shards")
    print(f"{'='*80}\n")
    print(f"Batch size: {batch_size}")
    print(f"Shard size: {shard_size}\n")
    
    all_shard_paths = existing_shards.copy()
    
    try:
        # Process in shard-sized chunks
        for shard_start in tqdm(range(start_idx, total_records, shard_size), desc="Creating shards"):
            shard_end = min(shard_start + shard_size, total_records)
            
            result = process_and_shard_batch(
                dataset,
                shard_start,
                shard_end,
                model,
                device,
                batch_size
            )
            
            if result:
                shard_path, num_records = result
                all_shard_paths.append(shard_path)
                
                # Save checkpoint every shard
                checkpoint_mgr.save(shard_end - 1, all_shard_paths)
        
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
        for suffix in ['_320', '_320_640', '_640_1280', '_1280_2560', '_metadata']:
            path = Path(f"{output_prefix}{suffix}.wikiembd")
            if path.exists():
                size_gb = path.stat().st_size / (1024**3)
                print(f"  {path.name}: {size_gb:.2f} GB")
        print(f"{'='*80}\n")
        
    finally:
        dataset.close()


def main():
    parser = argparse.ArgumentParser(
        description='Generate embeddings from .wikitok files',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python embed_wikipedia.py wikipedia_tokenized.wikitok -o wikipedia_embeddings
  
  # With custom batch size
  python embed_wikipedia.py wikipedia_tokenized.wikitok -o wikipedia_embeddings --batch-size 64
  
  # Resume from checkpoint
  python embed_wikipedia.py wikipedia_tokenized.wikitok -o wikipedia_embeddings --resume
  
  # Use GPU (MPS for M3 Max)
  python embed_wikipedia.py wikipedia_tokenized.wikitok -o wikipedia_embeddings --device mps --batch-size 128
        """
    )
    
    parser.add_argument('wikitok_path', help='Input .wikitok file')
    parser.add_argument('-o', '--output', required=True, 
                       help='Output prefix (will create *_320.wikiembd, etc.)')
    parser.add_argument('--model', type=str, default='Qwen/Qwen3-Embedding-4B',
                       help='Model name (default: Qwen/Qwen3-Embedding-4B)')
    parser.add_argument('--device', type=str, default='cpu',
                       help='Device: cpu, cuda, mps (default: cpu)')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size for embedding generation (default: 32)')
    parser.add_argument('--shard-size', type=int, default=10000,
                       help='Records per shard (default: 10000)')
    parser.add_argument('--resume', action='store_true',
                       help='Resume from last checkpoint')
    
    args = parser.parse_args()
    
    # Validate paths
    if not Path(args.wikitok_path).exists():
        print(f"ERROR: Input file not found: {args.wikitok_path}")
        return 1
    
    # Run pipeline
    try:
        create_embeddings(
            Path(args.wikitok_path),
            Path(args.output),
            args.model,
            args.device,
            args.batch_size,
            args.shard_size,
            args.resume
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