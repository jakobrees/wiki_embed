#!/usr/bin/env python3
"""
Phase 1: Memory Profiling for Optimal Batch Sizes

Tests various (batch_size, seq_length) combinations to determine:
- Peak memory usage for each configuration
- Optimal batch size for different sequence length buckets
- Maximum throughput configuration

Usage:
    python phase1_profile.py --model Qwen/Qwen3-Embedding-0.6B --device cuda
"""

import argparse
import torch
import numpy as np
from typing import Dict, List, Tuple
import json
from pathlib import Path
import time


def get_memory_stats(device: str) -> Dict[str, float]:
    """Get current memory statistics in GB"""
    if device.startswith("cuda"):
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        max_allocated = torch.cuda.max_memory_allocated() / 1e9
        return {
            'allocated_gb': allocated,
            'reserved_gb': reserved,
            'max_allocated_gb': max_allocated
        }
    elif device == "mps":
        # MPS doesn't have detailed memory stats, estimate from model size
        # This is approximate
        return {
            'allocated_gb': 0.0,
            'reserved_gb': 0.0,
            'max_allocated_gb': 0.0
        }
    else:
        return {
            'allocated_gb': 0.0,
            'reserved_gb': 0.0,
            'max_allocated_gb': 0.0
        }


def reset_memory_stats(device: str):
    """Reset peak memory statistics"""
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


def test_batch_configuration(
    model,
    tokenizer,
    batch_size: int,
    seq_length: int,
    device: str,
    num_trials: int = 3
) -> Dict:
    """
    Test a specific (batch_size, seq_length) configuration
    
    Returns: dict with timing and memory stats
    """
    # Reset memory tracking
    reset_memory_stats(device)
    
    # Create synthetic batch
    # Use random token IDs in valid range
    token_ids = torch.randint(0, 50000, (batch_size, seq_length), dtype=torch.long)
    attention_mask = torch.ones(batch_size, seq_length, dtype=torch.long)
    
    if device != "cpu":
        token_ids = token_ids.to(device)
        attention_mask = attention_mask.to(device)
    
    # Warmup
    try:
        with torch.no_grad():
            _ = model(input_ids=token_ids, attention_mask=attention_mask)
        
        if device.startswith("cuda"):
            torch.cuda.synchronize()
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            return {
                'success': False,
                'error': 'OOM',
                'batch_size': batch_size,
                'seq_length': seq_length
            }
        raise
    
    # Measure timing over multiple trials
    times = []
    for _ in range(num_trials):
        reset_memory_stats(device)
        
        start_time = time.time()
        
        with torch.no_grad():
            outputs = model(input_ids=token_ids, attention_mask=attention_mask)
            
            # Mean pooling (to simulate full pipeline)
            last_hidden = outputs.last_hidden_state
            mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
            sum_embeddings = torch.sum(last_hidden * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            embeddings = sum_embeddings / sum_mask
            
            # Normalize
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        
        elapsed = time.time() - start_time
        times.append(elapsed)
        
        mem_stats = get_memory_stats(device)
    
    # Calculate statistics
    mean_time = np.mean(times)
    std_time = np.std(times)
    throughput = batch_size / mean_time  # sequences per second
    
    return {
        'success': True,
        'batch_size': batch_size,
        'seq_length': seq_length,
        'mean_time_s': mean_time,
        'std_time_s': std_time,
        'throughput_seq_per_s': throughput,
        'memory_gb': mem_stats['max_allocated_gb']
    }


def profile_configurations(
    model,
    tokenizer,
    device: str,
    seq_lengths: List[int],
    batch_sizes: List[int],
    max_memory_gb: float
) -> List[Dict]:
    """
    Profile all combinations of sequence lengths and batch sizes
    
    Returns: list of results for successful configurations
    """
    results = []
    
    total_configs = len(seq_lengths) * len(batch_sizes)
    config_num = 0
    
    print(f"\n{'='*80}")
    print(f"Profiling {total_configs} configurations")
    print(f"Max memory budget: {max_memory_gb:.1f} GB")
    print(f"{'='*80}\n")
    
    for seq_length in seq_lengths:
        print(f"\nSequence Length: {seq_length}")
        print(f"{'-'*80}")
        
        for batch_size in batch_sizes:
            config_num += 1
            
            print(f"[{config_num}/{total_configs}] Testing batch_size={batch_size}, seq_length={seq_length}...", end=" ")
            
            try:
                result = test_batch_configuration(
                    model, tokenizer, batch_size, seq_length, device
                )
                
                if result['success']:
                    memory_gb = result['memory_gb']
                    throughput = result['throughput_seq_per_s']
                    
                    if memory_gb > max_memory_gb:
                        print(f"⚠️  OOM ({memory_gb:.2f} GB > {max_memory_gb:.1f} GB)")
                        result['note'] = 'Exceeds memory budget'
                    else:
                        print(f"✓ {throughput:.1f} seq/s, {memory_gb:.2f} GB")
                    
                    results.append(result)
                else:
                    print(f"✗ {result['error']}")
                    results.append(result)
            
            except Exception as e:
                print(f"✗ Error: {e}")
                results.append({
                    'success': False,
                    'error': str(e),
                    'batch_size': batch_size,
                    'seq_length': seq_length
                })
    
    return results


def find_optimal_batch_sizes(
    results: List[Dict],
    seq_length_buckets: List[Tuple[int, int]],
    max_memory_gb: float
) -> Dict[str, int]:
    """
    For each sequence length bucket, find the optimal batch size
    that maximizes throughput while staying within memory budget
    
    Returns: dict mapping bucket name to optimal batch size
    """
    optimal = {}
    
    print(f"\n{'='*80}")
    print(f"Finding optimal batch sizes for buckets")
    print(f"{'='*80}\n")
    
    for bucket_min, bucket_max in seq_length_buckets:
        bucket_name = f"{bucket_min}-{bucket_max}"
        
        # Find results within this bucket (use max length as worst case)
        relevant_results = [
            r for r in results
            if r['success']
            and bucket_min <= r['seq_length'] <= bucket_max
            and r.get('memory_gb', float('inf')) <= max_memory_gb
        ]
        
        if not relevant_results:
            print(f"Bucket {bucket_name}: No valid configurations found")
            optimal[bucket_name] = 1  # Fallback to batch_size=1
            continue
        
        # Group by seq_length, find best batch size for worst case (max seq_length)
        max_seq_in_bucket = max(r['seq_length'] for r in relevant_results)
        worst_case_results = [
            r for r in relevant_results
            if r['seq_length'] == max_seq_in_bucket
        ]
        
        # Find configuration with highest throughput
        best_config = max(worst_case_results, key=lambda r: r['throughput_seq_per_s'])
        
        optimal[bucket_name] = best_config['batch_size']
        
        print(f"Bucket {bucket_name}:")
        print(f"  Optimal batch size: {best_config['batch_size']}")
        print(f"  Throughput: {best_config['throughput_seq_per_s']:.1f} seq/s")
        print(f"  Memory: {best_config['memory_gb']:.2f} GB")
        print(f"  (Based on worst case seq_length={max_seq_in_bucket})")
    
    return optimal


def save_results(results: List[Dict], optimal: Dict[str, int], output_path: Path):
    """Save profiling results to JSON"""
    data = {
        'profiling_results': results,
        'optimal_batch_sizes': optimal,
        'timestamp': time.time()
    }
    
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"\n✓ Saved results to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Profile embedding generation for optimal batch sizes')
    parser.add_argument('--model', type=str, default='Qwen/Qwen3-Embedding-0.6B',
                       help='Model name')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device: cpu, cuda, cuda:0, mps')
    parser.add_argument('--max-memory-gb', type=float, default=None,
                       help='Maximum memory budget in GB (auto-detect if not specified)')
    parser.add_argument('--output', type=str, default='profiling_results.json',
                       help='Output JSON file for results')
    
    args = parser.parse_args()
    
    # Load model
    print(f"\n{'='*80}")
    print(f"Loading model: {args.model}")
    print(f"Device: {args.device}")
    print(f"{'='*80}\n")
    
    try:
        from transformers import AutoModel, AutoTokenizer
        
        model = AutoModel.from_pretrained(
            args.model,
            trust_remote_code=True
        )
        
        if args.device != "cpu":
            model = model.to(args.device)
        
        model.eval()
        
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        
        print(f"✓ Model loaded\n")
        
    except Exception as e:
        print(f"ERROR loading model: {e}")
        return 1
    
    # Determine max memory
    if args.max_memory_gb is None:
        if args.device.startswith("cuda"):
            total_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            # Use 90% of available memory as budget
            max_memory_gb = total_memory * 0.9
            print(f"Auto-detected GPU memory: {total_memory:.1f} GB")
            print(f"Using 90% as budget: {max_memory_gb:.1f} GB\n")
        else:
            max_memory_gb = 32.0  # Conservative default
            print(f"Using default memory budget: {max_memory_gb:.1f} GB\n")
    else:
        max_memory_gb = args.max_memory_gb
    
    # Define test configurations
    # Test representative sequence lengths
    seq_lengths = [128, 256, 512, 1024, 2048, 4096]
    
    # Test batch sizes (powers of 2 and some intermediate values)
    batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    
    # Run profiling
    results = profile_configurations(
        model, tokenizer, args.device,
        seq_lengths, batch_sizes, max_memory_gb
    )
    
    # Define buckets (based on typical Wikipedia article lengths)
    seq_length_buckets = [
        (0, 256),
        (257, 512),
        (513, 1024),
        (1025, 2048),
        (2049, 4096),
        (4097, 8192),
        (4097, 8192),
        (8192, 12288),
        (12288, 16385),
        (16385, 20481),
        (20481, 24577),
        (24577, 28673),
        (28673, 32769)
    ]
    
    # Find optimal batch sizes for each bucket
    optimal = find_optimal_batch_sizes(results, seq_length_buckets, max_memory_gb)
    
    # Save results
    save_results(results, optimal, Path(args.output))
    
    # Print summary
    print(f"\n{'='*80}")
    print(f"PHASE 1 PROFILING: COMPLETE")
    print(f"{'='*80}\n")
    
    print(f"Recommended batch sizes for bucketed processing:\n")
    print(f"BATCH_SIZE_CONFIG = {{")
    for bucket_name, batch_size in optimal.items():
        print(f"    '{bucket_name}': {batch_size},")
    print(f"}}\n")
    
    print(f"Copy this configuration to your embedding generation script.\n")
    
    return 0


if __name__ == "__main__":
    try:
        exit(main())
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        exit(1)
    except Exception as e:
        print(f"\n\nERROR: {e}")
        import traceback
        traceback.print_exc()
        exit(1)