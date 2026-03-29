#!/usr/bin/env python3
"""
Performance test for multi-stage Matryoshka embedding retrieval

Tests the feasibility of progressive refinement:
  Stage 1: All vectors @ 320 dims → top 1k
  Stage 2: 1k vectors @ 640 dims → top 100
  Stage 3: 100 vectors @ 1280 dims → top 10
  Stage 4: 10 vectors @ 2560 dims → top 1-2

Compares CPU vs MPS (GPU) performance on M3 Max.
"""

import numpy as np
import time
import struct
import tempfile
import os
from pathlib import Path
from typing import Tuple, List
import torch

# Default configuration (can be overridden via command line)
DEFAULT_FULL_DIMS = 2560
DEFAULT_STAGE_DIMS = [320, 640, 1280, 2560]
DEFAULT_STAGE_TOPK = [1000, 100, 10, 2]

def create_test_embedding_file(
    filepath: str,
    dim_start: int,
    dim_count: int,
    num_vectors: int
) -> str:
    """
    Create a test embedding file with random vectors
    
    Returns: filepath
    """
    print(f"Creating test file: {filepath}")
    print(f"  Vectors: {num_vectors:,}, Dims: {dim_start}-{dim_start+dim_count}")
    
    with open(filepath, 'wb') as f:
        # Write header (32 bytes)
        magic = 0x5157454D  # "QWEM"
        version = 1
        data_offset = 32
        
        f.write(struct.pack('<IIQQII', 
                          magic, version, num_vectors, 
                          dim_start, dim_count, data_offset))
        f.write(b'\x00' * 8)  # Padding to 32 bytes
        
        # Generate and write random vectors in chunks to avoid memory issues
        chunk_size = 10000
        entry_size = 8 + (dim_count * 2)  # page_id + chunk_idx + vector
        
        for chunk_start in range(0, num_vectors, chunk_size):
            chunk_end = min(chunk_start + chunk_size, num_vectors)
            chunk_vectors = chunk_end - chunk_start
            
            # Generate random normalized vectors
            vectors = np.random.randn(chunk_vectors, dim_count).astype(np.float32)
            # Normalize for cosine similarity
            vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors.astype(np.float16)
            
            # Write entries
            for i, vector in enumerate(vectors):
                page_id = chunk_start + i
                chunk_idx = 0
                f.write(struct.pack('<II', page_id, chunk_idx))
                f.write(vector.tobytes())
            
            if (chunk_end) % 100000 == 0:
                print(f"  Written {chunk_end:,}/{num_vectors:,} vectors", end='\r')
        
        print(f"  Written {num_vectors:,}/{num_vectors:,} vectors")
    
    file_size = os.path.getsize(filepath)
    print(f"  File size: {file_size:,} bytes ({file_size / (1024**3):.2f} GB)\n")
    
    return filepath


def load_vectors_memmap(filepath: str, dim_count: int, num_vectors: int) -> np.ndarray:
    """Load vectors using memory mapping for efficiency"""
    # Each entry: 4 bytes page_id + 4 bytes chunk_idx + (dim_count * 2) bytes vector
    dtype = np.dtype([
        ('page_id', np.uint32),
        ('chunk_idx', np.uint32),
        ('vector', np.float16, (dim_count,))
    ])
    
    data = np.memmap(filepath, dtype=dtype, mode='r', offset=32, shape=(num_vectors,))
    return data['vector']


def load_vectors_at_indices(filepath: str, dim_count: int, indices: np.ndarray) -> np.ndarray:
    """Load specific vectors by their indices (for stages 2+)"""
    vectors = []
    entry_size = 8 + (dim_count * 2)
    
    with open(filepath, 'rb') as f:
        for idx in indices:
            f.seek(32 + idx * entry_size)
            f.read(8)  # Skip page_id and chunk_idx
            vector_bytes = f.read(dim_count * 2)
            vector = np.frombuffer(vector_bytes, dtype=np.float16)
            vectors.append(vector)
    
    return np.array(vectors)


def cosine_similarity_cpu(vectors: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Compute cosine similarity on CPU"""
    # Ensure float32 for better precision
    vectors_f32 = vectors.astype(np.float32)
    query_f32 = query.astype(np.float32)
    
    # Cosine similarity (assuming normalized vectors)
    scores = vectors_f32 @ query_f32
    return scores


def cosine_similarity_mps(vectors: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Compute cosine similarity on MPS (GPU)"""
    # Convert to torch tensors and move to MPS
    vectors_torch = torch.from_numpy(vectors.astype(np.float32)).to('mps')
    query_torch = torch.from_numpy(query.astype(np.float32)).to('mps')
    
    # Matrix multiply
    scores = torch.matmul(vectors_torch, query_torch)
    
    # Move back to CPU
    return scores.cpu().numpy()


def test_stage_retrieval(
    vectors: np.ndarray,
    query: np.ndarray,
    top_k: int,
    device: str = 'cpu'
) -> Tuple[np.ndarray, float]:
    """
    Test retrieval at one stage
    
    Returns: (top_k_indices, time_elapsed)
    """
    start_time = time.time()
    
    if device == 'mps':
        scores = cosine_similarity_mps(vectors, query)
    else:
        scores = cosine_similarity_cpu(vectors, query)
    
    # Get top-k indices
    if len(scores) <= top_k:
        top_k_indices = np.argsort(scores)[::-1]
    else:
        # Use argpartition for efficiency with large arrays
        top_k_indices = np.argpartition(scores, -top_k)[-top_k:]
        top_k_indices = top_k_indices[np.argsort(scores[top_k_indices])][::-1]
    
    elapsed = time.time() - start_time
    
    return top_k_indices, elapsed


def run_multistage_retrieval_test(
    embedding_files: List[str],
    num_vectors: int,
    query_embedding: np.ndarray,
    stage_dims: List[int],
    stage_topk: List[int],
    device: str = 'cpu'
):
    """
    Run complete multi-stage retrieval pipeline
    
    Args:
        embedding_files: List of paths to embedding files
        num_vectors: Number of vectors in dataset
        query_embedding: Full-dimensional query vector
        stage_dims: Cumulative dimensions for each stage (e.g., [320, 640, 1280, 2560])
        stage_topk: Top-K to retrieve at each stage (e.g., [1000, 100, 10, 2])
        device: 'cpu' or 'mps'
    """
    print(f"\n{'='*80}")
    print(f"Multi-Stage Retrieval Test - Device: {device.upper()}")
    print(f"{'='*80}\n")
    
    num_stages = len(stage_dims)
    if len(stage_topk) != num_stages:
        raise ValueError(f"stage_dims and stage_topk must have same length")
    
    if len(embedding_files) != num_stages:
        raise ValueError(f"Need {num_stages} embedding files for {num_stages} stages")
    
    total_start = time.time()
    stage_times = []
    
    # Track cumulative vectors as we refine
    current_vectors = None
    current_indices = np.arange(num_vectors)  # Start with all indices
    
    for stage_idx in range(num_stages):
        dim = stage_dims[stage_idx]
        topk = stage_topk[stage_idx]
        prev_dim = stage_dims[stage_idx - 1] if stage_idx > 0 else 0
        dim_count = dim - prev_dim
        
        print(f"Stage {stage_idx + 1}: ", end="")
        if stage_idx == 0:
            print(f"Searching {num_vectors:,} vectors @ {dim} dims → top {topk}")
        else:
            print(f"Refining {len(current_indices)} vectors @ {dim} dims → top {topk}")
        
        stage_start = time.time()
        
        # Load vectors for this stage
        if stage_idx == 0:
            # Stage 1: Load all vectors using memmap
            vectors = load_vectors_memmap(embedding_files[stage_idx], dim_count, num_vectors)
            load_time = time.time() - stage_start
            print(f"  Loaded vectors in {load_time:.3f}s")
        else:
            # Later stages: Load only the vectors we need
            load_start = time.time()
            
            # Concatenate previous vectors with new dimension slice
            new_dims = load_vectors_at_indices(
                embedding_files[stage_idx],
                dim_count,
                current_indices
            )
            
            if current_vectors is None:
                current_vectors = new_dims.astype(np.float32)
            else:
                current_vectors = np.hstack([
                    current_vectors.astype(np.float32),
                    new_dims.astype(np.float32)
                ])
            
            load_time = time.time() - load_start
            print(f"  Loaded vectors in {load_time:.3f}s")
            
            vectors = current_vectors
        
        # Search at this stage
        query_at_dim = query_embedding[:dim]
        
        topk_local, search_time = test_stage_retrieval(
            vectors, query_at_dim, topk, device
        )
        
        stage_total = time.time() - stage_start
        print(f"  Search time: {search_time:.3f}s")
        print(f"  Stage {stage_idx + 1} total: {stage_total:.3f}s")
        
        if stage_idx == 0:
            print(f"  Throughput: {num_vectors/stage_total:,.0f} vectors/sec")
        
        print()
        
        stage_times.append(stage_total)
        
        # Update for next stage
        if stage_idx == 0:
            current_indices = topk_local
            current_vectors = vectors[topk_local].astype(np.float32)
        else:
            current_indices = current_indices[topk_local]
            current_vectors = current_vectors[topk_local]
    
    # Summary
    total_time = time.time() - total_start
    print(f"{'─'*80}")
    print(f"Total retrieval time: {total_time:.3f}s")
    print(f"Final top-{len(current_indices)} indices: {current_indices[:5]}...")
    print(f"{'='*80}\n")
    
    return {
        'stage_times': stage_times,
        'total_time': total_time,
        'final_indices': current_indices
    }


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Test multi-stage Matryoshka embedding retrieval performance',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Default 4-stage configuration (320, 640, 1280, 2560 dims)
  python test_multistage_retrieval.py -n 1000000
  
  # Custom 3-stage configuration
  python test_multistage_retrieval.py -n 1000000 \\
    --stage-dims 512 1024 2560 \\
    --stage-topk 500 50 5
  
  # Aggressive early filtering (2-stage)
  python test_multistage_retrieval.py -n 1000000 \\
    --stage-dims 256 2560 \\
    --stage-topk 100 10
  
  # Fine-grained 5-stage approach
  python test_multistage_retrieval.py -n 1000000 \\
    --stage-dims 128 256 512 1024 2560 \\
    --stage-topk 5000 1000 200 20 3
  
  # Test only on CPU
  python test_multistage_retrieval.py -n 1000000 --device cpu
        """
    )
    parser.add_argument('-n', '--num-vectors', type=int, default=1_000_000,
                       help='Number of vectors to test with (default: 1M)')
    parser.add_argument('--device', choices=['cpu', 'mps', 'both'], default='both',
                       help='Device to test on (default: both)')
    parser.add_argument('--full-dims', type=int, default=DEFAULT_FULL_DIMS,
                       help=f'Full embedding dimensionality (default: {DEFAULT_FULL_DIMS})')
    parser.add_argument('--stage-dims', type=int, nargs='+', default=None,
                       help=f'Cumulative dimensions for each stage (default: {DEFAULT_STAGE_DIMS})')
    parser.add_argument('--stage-topk', type=int, nargs='+', default=None,
                       help=f'Top-K to retrieve at each stage (default: {DEFAULT_STAGE_TOPK})')
    parser.add_argument('--temp-dir', type=str, default=None,
                       help='Temporary directory for test files (default: system temp)')
    
    args = parser.parse_args()
    
    # Use defaults if not specified
    stage_dims = args.stage_dims if args.stage_dims else DEFAULT_STAGE_DIMS
    stage_topk = args.stage_topk if args.stage_topk else DEFAULT_STAGE_TOPK
    full_dims = args.full_dims
    
    # Validation
    if len(stage_dims) != len(stage_topk):
        parser.error(f"--stage-dims and --stage-topk must have the same number of values")
    
    if stage_dims[-1] != full_dims:
        parser.error(f"Last stage dimension ({stage_dims[-1]}) must equal full dimensionality ({full_dims})")
    
    if stage_dims != sorted(stage_dims):
        parser.error(f"Stage dimensions must be in ascending order")
    
    if stage_topk != sorted(stage_topk, reverse=True):
        parser.error(f"Top-K values should generally be in descending order (more → fewer)")
    
    # Check MPS availability
    has_mps = torch.backends.mps.is_available()
    if args.device in ['mps', 'both'] and not has_mps:
        print("WARNING: MPS requested but not available. Falling back to CPU only.")
        args.device = 'cpu'
    
    print(f"\n{'='*80}")
    print(f"Multi-Stage Retrieval Performance Test")
    print(f"{'='*80}")
    print(f"Test size: {args.num_vectors:,} vectors")
    print(f"Full dimensionality: {full_dims}")
    print(f"Stages: {stage_dims}")
    print(f"Top-K per stage: {stage_topk}")
    print(f"Device: {args.device}")
    print(f"MPS available: {has_mps}")
    print(f"{'='*80}\n")
    
    # Create temporary directory
    if args.temp_dir:
        temp_dir = args.temp_dir
        os.makedirs(temp_dir, exist_ok=True)
    else:
        temp_dir = tempfile.mkdtemp(prefix='embedding_perf_test_')
    
    print(f"Using temporary directory: {temp_dir}\n")
    
    try:
        # Create test embedding files
        print("Creating test embedding files...")
        print("This may take a few minutes for large datasets...\n")
        
        embedding_files = []
        
        # Create dimension ranges for file creation
        dim_ranges = []
        for i, cumulative_dim in enumerate(stage_dims):
            dim_start = stage_dims[i-1] if i > 0 else 0
            dim_count = cumulative_dim - dim_start
            dim_ranges.append((dim_start, dim_count))
        
        for i, (dim_start, dim_count) in enumerate(dim_ranges):
            filepath = os.path.join(temp_dir, f'test_embeddings_{i}.wikiembd')
            create_test_embedding_file(filepath, dim_start, dim_count, args.num_vectors)
            embedding_files.append(filepath)
        
        # Generate a random query embedding
        print("Generating random query embedding...")
        query_embedding = np.random.randn(full_dims).astype(np.float32)
        query_embedding = query_embedding / np.linalg.norm(query_embedding)
        print()
        
        # Run tests
        results = {}
        
        if args.device in ['cpu', 'both']:
            results['cpu'] = run_multistage_retrieval_test(
                embedding_files, args.num_vectors, query_embedding,
                stage_dims, stage_topk, device='cpu'
            )
        
        if args.device in ['mps', 'both']:
            results['mps'] = run_multistage_retrieval_test(
                embedding_files, args.num_vectors, query_embedding,
                stage_dims, stage_topk, device='mps'
            )
        
        # Comparison
        if args.device == 'both':
            print(f"\n{'='*80}")
            print(f"Performance Comparison")
            print(f"{'='*80}\n")
            
            cpu_total = results['cpu']['total_time']
            mps_total = results['mps']['total_time']
            speedup = cpu_total / mps_total
            
            print(f"CPU total time:  {cpu_total:.3f}s")
            print(f"MPS total time:  {mps_total:.3f}s")
            print(f"Speedup:         {speedup:.2f}x")
            print()
            
            print(f"Stage breakdown:")
            for i in range(len(stage_dims)):
                cpu_time = results['cpu']['stage_times'][i]
                mps_time = results['mps']['stage_times'][i]
                ratio = cpu_time / mps_time if mps_time > 0 else 0
                print(f"  Stage {i+1}: CPU {cpu_time:.3f}s, "
                      f"MPS {mps_time:.3f}s ({ratio:.2f}x)")
            print(f"\n{'='*80}\n")
        
        # Recommendations
        print("💡 RECOMMENDATIONS:\n")
        
        if args.num_vectors < 10_000_000:
            scale_factor = 10_000_000 / args.num_vectors
            best_device = min(results.keys(), key=lambda k: results[k]['total_time'])
            scaled_time = results[best_device]['total_time'] * scale_factor
            print(f"⚠️  Test used {args.num_vectors:,} vectors")
            print(f"   For 10M vectors, expect ~{scaled_time:.1f}s per query")
            print()
        
        best_device = min(results.keys(), key=lambda k: results[k]['total_time'])
        print(f"✓ Best device: {best_device.upper()}")
        print(f"  Total time: {results[best_device]['total_time']:.3f}s per query")
        
        if results[best_device]['total_time'] < 0.5:
            print(f"  ⚡ Excellent! Sub-500ms query time is great for real-time search")
        elif results[best_device]['total_time'] < 1.0:
            print(f"  ✓ Good! Sub-1s query time is acceptable for most applications")
        else:
            print(f"  ⚠️  Query time > 1s may need optimization for interactive use")
        
        print()
        
    finally:
        # Cleanup
        if not args.temp_dir:  # Only cleanup if we created the temp dir
            print(f"Cleaning up temporary files in {temp_dir}...")
            import shutil
            try:
                shutil.rmtree(temp_dir)
                print("✓ Cleanup complete")
            except Exception as e:
                print(f"⚠️  Cleanup failed: {e}")
                print(f"   You may need to manually delete: {temp_dir}")


if __name__ == "__main__":
    main()