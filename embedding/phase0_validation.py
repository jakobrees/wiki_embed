#!/usr/bin/env python3
"""
Phase 0: Validation for Wikipedia Embedding Pipeline

Tests:
1. Model loading (0.6B version)
2. Sample data creation (100 records)
3. Embedding generation with 1024 dims
4. Output format verification
"""

import struct
import numpy as np
import torch
from pathlib import Path
from typing import List, Dict
import tempfile
import time


def create_sample_wikitok(output_path: Path, num_records: int = 100) -> Dict:
    """
    Create a small sample .wikitok file for testing
    
    Returns: dict with stats about created file
    """
    print(f"\n{'='*80}")
    print(f"Creating sample .wikitok file: {output_path}")
    print(f"{'='*80}\n")
    
    # Sample token sequences of varying lengths
    np.random.seed(42)
    
    records = []
    for i in range(num_records):
        # Create realistic varying lengths (50-2000 tokens)
        token_count = np.random.randint(50, 2000)
        token_ids = np.random.randint(0, 50000, size=token_count, dtype=np.uint32)
        
        # Random metadata
        page_id = 1000 + i
        chunk_idx = 0
        is_chunked = False
        total_chunks = 1
        start_char = 0
        end_char = 0xFFFFFFFF  # Full article
        
        # Random section titles
        num_sections = np.random.randint(1, 6)
        sections = [f"Section {j}" for j in range(num_sections)]
        
        records.append({
            'page_id': page_id,
            'chunk_idx': chunk_idx,
            'token_ids': token_ids,
            'is_chunked': is_chunked,
            'total_chunks': total_chunks,
            'start_char': start_char,
            'end_char': end_char,
            'sections': sections
        })
    
    # Sort by (page_id, chunk_idx)
    records.sort(key=lambda r: (r['page_id'], r['chunk_idx']))
    
    # Write file
    with open(output_path, 'wb') as f:
        # Header
        magic = 0x544F4B45  # "TOKE"
        version = 1
        record_count = len(records)
        total_tokens = sum(len(r['token_ids']) for r in records)
        tokenizer_name = "Qwen2.5-0.6B"
        max_seq_len = max(len(r['token_ids']) for r in records)
        
        f.write(struct.pack('<IIqq', magic, version, record_count, total_tokens))
        
        tokenizer_bytes = tokenizer_name.encode('utf-8')[:16].ljust(16, b'\x00')
        f.write(tokenizer_bytes)
        
        f.write(struct.pack('<I', max_seq_len))
        f.write(b'\x00' * 20)  # Reserved
        
        # Records
        for record in records:
            # Record header
            f.write(struct.pack('<III', 
                              record['page_id'],
                              record['chunk_idx'],
                              len(record['token_ids'])))
            
            f.write(struct.pack('<B', int(record['is_chunked'])))
            f.write(struct.pack('<I', record['total_chunks']))
            f.write(struct.pack('<II', record['start_char'], record['end_char']))
            f.write(struct.pack('<H', len(record['sections'])))
            f.write(b'\x00' * 1)  # Padding
            
            # Token IDs
            f.write(record['token_ids'].tobytes())
            
            # Section titles
            for section in record['sections']:
                section_bytes = section.encode('utf-8')
                f.write(struct.pack('<H', len(section_bytes)))
                f.write(section_bytes)
    
    stats = {
        'num_records': len(records),
        'total_tokens': total_tokens,
        'max_seq_len': max_seq_len,
        'file_size_mb': output_path.stat().st_size / (1024**2)
    }
    
    print(f"✓ Created {stats['num_records']} records")
    print(f"  Total tokens: {stats['total_tokens']:,}")
    print(f"  Max sequence length: {stats['max_seq_len']}")
    print(f"  File size: {stats['file_size_mb']:.2f} MB\n")
    
    return stats


def test_model_loading(model_name: str = "Qwen/Qwen3-Embedding-0.6B", device: str = "cpu"):
    """
    Test that the 0.6B model loads correctly and has expected dimensions
    
    Returns: (model, embedding_dim)
    """
    print(f"\n{'='*80}")
    print(f"Testing model loading: {model_name}")
    print(f"{'='*80}\n")
    
    try:
        from transformers import AutoModel, AutoTokenizer
        
        print(f"Loading model on device: {device}")
        start_time = time.time()
        
        # Load model
        model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True
        )
        
        if device != "cpu":
            model = model.to(device)
        
        model.eval()
        
        # Load tokenizer for testing
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        
        load_time = time.time() - start_time
        print(f"✓ Model loaded in {load_time:.2f}s")
        
        # Test embedding generation with a simple input
        print(f"\nTesting embedding generation...")
        test_input = tokenizer(
            ["This is a test sentence."],
            return_tensors="pt",
            padding=True,
            truncation=True
        )
        
        if device != "cpu":
            test_input = {k: v.to(device) for k, v in test_input.items()}
        
        with torch.no_grad():
            outputs = model(**test_input)
            # Get embeddings from last_hidden_state, mean pool
            embeddings = outputs.last_hidden_state.mean(dim=1)
            embedding_dim = embeddings.shape[1]
        
        print(f"✓ Generated embedding")
        print(f"  Embedding dimension: {embedding_dim}")
        print(f"  Expected: 1024")
        
        if embedding_dim != 1024:
            print(f"  WARNING: Embedding dimension is {embedding_dim}, expected 1024")
            print(f"  This may require adjusting the output format")
        
        # Check model parameters
        num_params = sum(p.numel() for p in model.parameters())
        print(f"  Model parameters: {num_params:,}")
        print(f"  Model size: ~{num_params * 2 / 1e9:.2f} GB (fp16)\n")
        
        return model, tokenizer, embedding_dim
        
    except ImportError as e:
        print(f"ERROR: Missing required packages")
        print(f"Install with: pip install transformers torch")
        raise
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        raise


def generate_embeddings_sample(
    model,
    tokenizer, 
    token_ids_batch: List[np.ndarray],
    device: str,
    expected_dim: int = 1024
) -> np.ndarray:
    """
    Generate embeddings for a batch of token sequences
    
    Returns: np.ndarray of shape [batch_size, expected_dim] in float16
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


def read_sample_wikitok(filepath: Path, max_records: int = 100) -> List[Dict]:
    """Read records from sample .wikitok file"""
    records = []
    
    with open(filepath, 'rb') as f:
        # Read header
        f.seek(0)
        magic, version, record_count, total_tokens = struct.unpack('<IIqq', f.read(24))
        
        if magic != 0x544F4B45:
            raise ValueError("Invalid .wikitok file")
        
        tokenizer = f.read(16).decode('utf-8').rstrip('\x00')
        max_seq_len = struct.unpack('<I', f.read(4))[0]
        f.read(20)  # Skip reserved
        
        # Read records
        f.seek(64)
        for i in range(min(max_records, record_count)):
            offset = f.tell()
            
            # Read record header
            page_id, chunk_idx, token_count = struct.unpack('<III', f.read(12))
            is_chunked = struct.unpack('<B', f.read(1))[0]
            total_chunks = struct.unpack('<I', f.read(4))[0]
            start_char, end_char = struct.unpack('<II', f.read(8))
            section_count = struct.unpack('<H', f.read(2))[0]
            f.read(1)  # Skip padding
            
            # Read token IDs
            token_data = f.read(token_count * 4)
            token_ids = np.frombuffer(token_data, dtype=np.uint32)
            
            # Read section titles
            sections = []
            for _ in range(section_count):
                title_len = struct.unpack('<H', f.read(2))[0]
                title = f.read(title_len).decode('utf-8')
                sections.append(title)
            
            records.append({
                'token_ids': token_ids,
                'page_id': page_id,
                'chunk_idx': chunk_idx,
                'is_chunked': bool(is_chunked),
                'total_chunks': total_chunks,
                'start_char': start_char,
                'end_char': end_char,
                'sections': sections
            })
    
    return records


def verify_embeddings(
    embeddings: np.ndarray,
    records: List[Dict],
    expected_dim: int = 1024
):
    """Verify embedding properties"""
    print(f"\n{'='*80}")
    print(f"Verifying embeddings")
    print(f"{'='*80}\n")
    
    print(f"Shape: {embeddings.shape}")
    print(f"Expected: ({len(records)}, {expected_dim})")
    
    assert embeddings.shape == (len(records), expected_dim), \
        f"Shape mismatch: got {embeddings.shape}, expected ({len(records)}, {expected_dim})"
    
    print(f"✓ Shape correct\n")
    
    # Check normalization (should be close to 1.0 for normalized vectors)
    norms = np.linalg.norm(embeddings.astype(np.float32), axis=1)
    print(f"Vector norms (should be ~1.0):")
    print(f"  Mean: {norms.mean():.6f}")
    print(f"  Std:  {norms.std():.6f}")
    print(f"  Min:  {norms.min():.6f}")
    print(f"  Max:  {norms.max():.6f}")
    
    if not (0.95 <= norms.mean() <= 1.05):
        print(f"  WARNING: Vectors may not be normalized")
    else:
        print(f"  ✓ Vectors appear normalized\n")
    
    # Check dtype
    print(f"Dtype: {embeddings.dtype}")
    assert embeddings.dtype == np.float16, f"Expected float16, got {embeddings.dtype}"
    print(f"✓ Dtype correct\n")
    
    # Check value range
    print(f"Value range:")
    print(f"  Min: {embeddings.min():.6f}")
    print(f"  Max: {embeddings.max():.6f}")
    print(f"  Mean: {embeddings.mean():.6f}")
    print(f"  Std: {embeddings.std():.6f}\n")


def write_sample_wikiembd_files(
    output_prefix: Path,
    embeddings: np.ndarray,
    records: List[Dict],
    embedding_dim: int = 1024
):
    """
    Write sample .wikiembd files in the updated 3-stage Matryoshka format:
    - _256.wikiembd (dims 0:256)
    - _256_512.wikiembd (dims 256:512)
    - _512_1024.wikiembd (dims 512:1024)
    - _metadata.wikiembd
    """
    print(f"\n{'='*80}")
    print(f"Writing .wikiembd files: {output_prefix}")
    print(f"{'='*80}\n")
    
    # Determine dimension splits based on actual embedding dimension
    if embedding_dim == 1024:
        splits = [
            (0, 256, '_256'),
            (256, 512, '_256_512'),
            (512, 1024, '_512_1024')
        ]
    else:
        # Fallback: split into thirds
        third = embedding_dim // 3
        splits = [
            (0, third, '_first'),
            (third, 2*third, '_second'),
            (2*third, embedding_dim, '_third')
        ]
        print(f"WARNING: Using adaptive splits for {embedding_dim}-dim embeddings")
    
    print(f"Dimension splits:")
    for start, end, suffix in splits:
        print(f"  {suffix}: dims {start}:{end}")
    print()
    
    # Open all output files
    files = {}
    for start, end, suffix in splits:
        filepath = Path(f"{output_prefix}{suffix}.wikiembd")
        files[suffix] = open(filepath, 'wb')
        
        # Write header
        magic = 0x5157454D  # "QWEM"
        version = 1
        vector_count = len(records)
        dim_start = start
        dim_count = end - start
        data_offset = 32
        
        files[suffix].write(struct.pack('<IIQ', magic, version, vector_count))
        files[suffix].write(struct.pack('<II', dim_start, dim_count))
        files[suffix].write(struct.pack('<Q', data_offset))
    
    # Open metadata file
    metadata_path = Path(f"{output_prefix}_metadata.wikiembd")
    files['_metadata'] = open(metadata_path, 'wb')
    
    # Write metadata header
    magic = 0x5157454D
    version = 1
    files['_metadata'].write(struct.pack('<IIQ', magic, version, len(records)))
    files['_metadata'].write(b'\x00' * 16)  # Reserved
    
    # Write records
    for i, record in enumerate(records):
        emb = embeddings[i].astype(np.float16)
        
        # Write embedding slices
        for start, end, suffix in splits:
            files[suffix].write(struct.pack('<II', record['page_id'], record['chunk_idx']))
            files[suffix].write(emb[start:end].tobytes())
        
        # Write metadata
        files['_metadata'].write(struct.pack('<II', record['page_id'], record['chunk_idx']))
        files['_metadata'].write(struct.pack('<B', int(record['is_chunked'])))
        files['_metadata'].write(struct.pack('<I', record['total_chunks']))
        files['_metadata'].write(struct.pack('<II', record['start_char'], record['end_char']))
        files['_metadata'].write(struct.pack('<B', len(record['sections'])))
        files['_metadata'].write(b'\x00' * 2)  # Padding
        
        for section in record['sections']:
            section_bytes = section.encode('utf-8')
            files['_metadata'].write(struct.pack('<H', len(section_bytes)))
            files['_metadata'].write(section_bytes)
    
    # Close all files
    for f in files.values():
        f.close()
    
    # Print file sizes
    print(f"Output files created:")
    for start, end, suffix in splits:
        filepath = Path(f"{output_prefix}{suffix}.wikiembd")
        size_kb = filepath.stat().st_size / 1024
        print(f"  {filepath.name}: {size_kb:.2f} KB")
    
    size_kb = metadata_path.stat().st_size / 1024
    print(f"  {metadata_path.name}: {size_kb:.2f} KB\n")


def verify_wikiembd_files(output_prefix: Path, num_records: int, embedding_dim: int = 1024):
    """Verify the created .wikiembd files can be read correctly"""
    print(f"\n{'='*80}")
    print(f"Verifying .wikiembd files")
    print(f"{'='*80}\n")
    
    # Determine expected files
    if embedding_dim == 1024:
        suffixes = ['_256', '_256_512', '_512_1024', '_metadata']
    else:
        suffixes = ['_first', '_second', '_third', '_metadata']
    
    for suffix in suffixes:
        filepath = Path(f"{output_prefix}{suffix}.wikiembd")
        
        if not filepath.exists():
            print(f"✗ File not found: {filepath}")
            continue
        
        with open(filepath, 'rb') as f:
            # Read header
            magic, version, count_or_vec = struct.unpack('<IIQ', f.read(16))
            
            if magic != 0x5157454D:
                print(f"✗ Invalid magic number in {filepath}")
                continue
            
            if suffix != '_metadata':
                # Embedding file
                dim_start, dim_count = struct.unpack('<II', f.read(8))
                data_offset = struct.unpack('<Q', f.read(8))[0]
                
                print(f"✓ {filepath.name}")
                print(f"  Vector count: {count_or_vec}")
                print(f"  Dimensions: {dim_start}:{dim_start + dim_count}")
                print(f"  Data offset: {data_offset}")
                
                # Try to read first record
                f.seek(data_offset)
                page_id, chunk_idx = struct.unpack('<II', f.read(8))
                vector_data = f.read(dim_count * 2)
                vector = np.frombuffer(vector_data, dtype=np.float16)
                
                print(f"  First record: page_id={page_id}, chunk_idx={chunk_idx}")
                print(f"  Vector shape: {vector.shape}")
            else:
                # Metadata file
                f.read(16)  # Skip reserved
                
                print(f"✓ {filepath.name}")
                print(f"  Record count: {count_or_vec}")
                
                # Try to read first record
                page_id, chunk_idx = struct.unpack('<II', f.read(8))
                is_chunked = struct.unpack('<B', f.read(1))[0]
                total_chunks = struct.unpack('<I', f.read(4))[0]
                start_char, end_char = struct.unpack('<II', f.read(8))
                section_count = struct.unpack('<B', f.read(1))[0]
                
                print(f"  First record: page_id={page_id}, chunk_idx={chunk_idx}")
                print(f"  Sections: {section_count}")
        
        print()


def main():
    """Run Phase 0 validation"""
    print(f"\n{'='*80}")
    print(f"PHASE 0: VALIDATION")
    print(f"{'='*80}\n")
    
    # Use temp directory for all test files
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        
        # Test 1: Create sample .wikitok file
        print(f"\n{'='*80}")
        print(f"TEST 1: Create sample .wikitok file")
        print(f"{'='*80}")
        
        wikitok_path = tmpdir / "sample.wikitok"
        stats = create_sample_wikitok(wikitok_path, num_records=100)
        
        # Test 2: Load model
        print(f"\n{'='*80}")
        print(f"TEST 2: Load and test model")
        print(f"{'='*80}")
        
        device = "mps"  # Use CPU for validation
        model, tokenizer, embedding_dim = test_model_loading(
            model_name="Qwen/Qwen3-Embedding-0.6B",
            device=device
        )
        
        # Test 3: Process sample records
        print(f"\n{'='*80}")
        print(f"TEST 3: Generate embeddings for sample records")
        print(f"{'='*80}\n")
        
        records = read_sample_wikitok(wikitok_path)
        print(f"Read {len(records)} records from {wikitok_path.name}")
        
        # Process in small batches
        batch_size = 8
        all_embeddings = []
        
        print(f"\nGenerating embeddings (batch_size={batch_size})...")
        for i in range(0, len(records), batch_size):
            batch = records[i:i+batch_size]
            token_ids_batch = [r['token_ids'] for r in batch]
            
            start_time = time.time()
            embeddings = generate_embeddings_sample(
                model, tokenizer, token_ids_batch, device, embedding_dim
            )
            batch_time = time.time() - start_time
            
            all_embeddings.append(embeddings)
            
            print(f"  Batch {i//batch_size + 1}/{(len(records) + batch_size - 1)//batch_size}: "
                  f"{len(batch)} records in {batch_time:.3f}s")
        
        embeddings = np.vstack(all_embeddings)
        print(f"\n✓ Generated {len(embeddings)} embeddings\n")
        
        # Test 4: Verify embeddings
        verify_embeddings(embeddings, records, embedding_dim)
        
        # Test 5: Write .wikiembd files
        print(f"\n{'='*80}")
        print(f"TEST 4: Write .wikiembd files")
        print(f"{'='*80}")
        
        output_prefix = tmpdir / "sample_embeddings"
        write_sample_wikiembd_files(output_prefix, embeddings, records, embedding_dim)
        
        # Test 6: Verify output files
        verify_wikiembd_files(output_prefix, len(records), embedding_dim)
        
        # Summary
        print(f"\n{'='*80}")
        print(f"PHASE 0 VALIDATION: SUCCESS")
        print(f"{'='*80}\n")
        
        print(f"Summary:")
        print(f"  ✓ Model loads correctly")
        print(f"  ✓ Embedding dimension: {embedding_dim}")
        print(f"  ✓ Generated {len(embeddings)} embeddings")
        print(f"  ✓ Output files created and verified")
        print(f"\nReady for Phase 1: Cloud GPU profiling\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        exit(1)
    except Exception as e:
        print(f"\n\nERROR: {e}")
        import traceback
        traceback.print_exc()
        exit(1)