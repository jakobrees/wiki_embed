#!/usr/bin/env python3
"""
Analyze token length distribution of Wikipedia articles using Qwen tokenizer
to determine if articles fit within 32K token context window

Optimized for:
- Sequential disk I/O (no random seeks)
- Batch tokenization (much faster than one-at-a-time)
- Multiprocessing support for CPU-bound tokenization
"""

import sys
import time
import struct
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
from multiprocessing import Pool, cpu_count

# Import from section_detector.py in same directory
from tokenization_scheme_tests.section_detector import BinaryContentReader

def load_qwen_tokenizer():
    """Load the appropriate tokenizer for Qwen3 embedding model"""
    try:
        from transformers import AutoTokenizer
        
        # Try Qwen2.5 tokenizer (likely used by qwen3-embedding)
        model_names = [
            "Qwen/Qwen2.5-7B",  # Try Qwen2.5 first
            "Qwen/Qwen2-7B",     # Fallback to Qwen2
        ]
        
        for model_name in model_names:
            try:
                print(f"Attempting to load tokenizer: {model_name}")
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                print(f"✓ Successfully loaded tokenizer from {model_name}")
                return tokenizer
            except Exception as e:
                print(f"  Failed: {e}")
                continue
        
        raise RuntimeError("Could not load any Qwen tokenizer")
        
    except ImportError:
        print("ERROR: transformers library not installed")
        print("Install with: pip install transformers --break-system-packages")
        return None


def tokenize_batch(texts: List[str], tokenizer) -> List[int]:
    """
    Tokenize a batch of texts efficiently
    Returns list of token counts
    """
    # Batch encode is much faster than encoding one at a time
    encodings = tokenizer(texts, add_special_tokens=False, return_length=True)
    return encodings['length']


def tokenize_worker(args):
    """
    Worker function for multiprocessing
    Each worker loads its own tokenizer and processes a batch of texts
    """
    texts, tokenizer_name = args
    from transformers import AutoTokenizer
    
    # Each worker needs its own tokenizer instance
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    encodings = tokenizer(texts, add_special_tokens=False, return_length=True)
    return encodings['length']

def iterate_documents_sequential(reader: BinaryContentReader, start_idx: int, count: int):
    """
    Generator that yields documents sequentially by reading index entries in order
    This is much faster than random page_id lookups due to sequential disk I/O
    """
    end_idx = min(start_idx + count, reader.header.record_count)
    
    for i in range(start_idx, end_idx):
        # Read index entry to get page_id
        entry_offset = reader.header.index_offset + i * 12
        reader.file.seek(entry_offset)
        page_id, data_offset = struct.unpack('<IQ', reader.file.read(12))
        
        # Use existing get_document method with the page_id
        doc = reader.get_document(page_id)
        if doc is not None:
            yield doc


def analyze_token_lengths(
    wikibin_path: str,
    sample_size: int = 10000,
    max_context_length: int = 32000,
    batch_size: int = 1000,
    num_workers: int = None,
    sequential: bool = True
) -> Dict:
    """
    Analyze token lengths of Wikipedia articles
    
    Args:
        wikibin_path: Path to .wikibin file
        sample_size: Number of articles to analyze
        max_context_length: Maximum token length (32K for qwen3-embedding:4b-fp16)
        batch_size: Number of articles to tokenize at once (larger = faster)
        num_workers: Number of processes for parallel tokenization (None = auto)
        sequential: Use sequential reading (True) or sampled reading (False)
    
    Returns:
        Dictionary with statistics
    """
    print(f"\n{'='*80}")
    print(f"Wikipedia Token Length Analysis")
    print(f"{'='*80}")
    print(f"Binary file: {wikibin_path}")
    print(f"Sample size: {sample_size:,} articles")
    print(f"Context limit: {max_context_length:,} tokens")
    print(f"Batch size: {batch_size:,}")
    print(f"Sequential read: {sequential}")
    
    if num_workers is None:
        num_workers = min(cpu_count(), 8)  # Cap at 8 to avoid overhead
    print(f"Workers: {num_workers}")
    print(f"{'='*80}\n")
    
    # Load tokenizer
    print("Loading Qwen tokenizer...")
    tokenizer = load_qwen_tokenizer()
    if tokenizer is None:
        return None
    
    # Get tokenizer name for multiprocessing
    tokenizer_name = tokenizer.name_or_path
    
    # Open binary file
    print(f"\nOpening binary file...")
    reader = BinaryContentReader(wikibin_path)
    
    total_articles = reader.header.record_count
    actual_sample_size = min(sample_size, total_articles)
    
    print(f"Total articles in file: {total_articles:,}")
    print(f"Analyzing: {actual_sample_size:,} articles")
    print(f"{'─'*80}")
    
    # Collect statistics
    token_lengths = []
    char_lengths = []
    articles_processed = 0
    
    start_time = time.time()
    io_time = 0
    tokenize_time = 0
    
    try:
        if sequential:
            # Sequential reading - much better for disk I/O
            print(f"\nReading articles sequentially (better disk I/O)...")
            remaining = actual_sample_size
            current_idx = 0
            
            while remaining > 0:
                # Read a batch of articles
                read_start = time.time()
                batch_count = min(batch_size, remaining)
                
                # Collect articles from generator
                articles = []
                for doc in iterate_documents_sequential(reader, current_idx, batch_count):
                    articles.append(doc)
                
                io_time += time.time() - read_start
                
                if not articles:
                    break
                
                # Extract texts for batch tokenization
                texts = [doc['text_content'] for doc in articles]
                chars = [len(text) for text in texts]
                
                # Tokenize batch
                tokenize_start = time.time()
                if num_workers > 1:
                    # Parallel tokenization - split batch across workers
                    chunk_size = len(texts) // num_workers
                    if chunk_size < 10:  # Don't parallelize tiny batches
                        token_counts = tokenize_batch(texts, tokenizer)
                    else:
                        chunks = [texts[i:i+chunk_size] for i in range(0, len(texts), chunk_size)]
                        with Pool(num_workers) as pool:
                            results = pool.map(tokenize_worker, 
                                             [(chunk, tokenizer_name) for chunk in chunks])
                        token_counts = [count for result in results for count in result]
                else:
                    # Single-process batch tokenization
                    token_counts = tokenize_batch(texts, tokenizer)
                
                tokenize_time += time.time() - tokenize_start
                
                # Store results
                token_lengths.extend(token_counts)
                char_lengths.extend(chars)
                
                articles_processed += len(articles)
                current_idx += batch_count
                remaining -= len(articles)
                
                # Progress update
                elapsed = time.time() - start_time
                rate = articles_processed / elapsed if elapsed > 0 else 0
                eta = (actual_sample_size - articles_processed) / rate if rate > 0 else 0
                
                print(f"Progress: {articles_processed:,}/{actual_sample_size:,} "
                      f"({articles_processed/actual_sample_size*100:.1f}%) | "
                      f"Rate: {rate:.1f} art/s | "
                      f"ETA: {eta:.1f}s", end='\r')
        
        else:
            # Sampled reading - for representative distribution but slower I/O
            print(f"\nReading sampled articles (representative distribution)...")
            stride = max(1, total_articles // actual_sample_size)
            
            for batch_start in range(0, actual_sample_size, batch_size):
                batch_end = min(batch_start + batch_size, actual_sample_size)
                
                # Read batch
                read_start = time.time()
                articles = []
                for i in range(batch_start, batch_end):
                    idx = i * stride
                    # Read page_id from index
                    entry_offset = reader.header.index_offset + idx * 12
                    reader.file.seek(entry_offset)
                    page_id = struct.unpack('<I', reader.file.read(4))[0]
                    
                    # Get document using page_id
                    doc = reader.get_document(page_id)
                    if doc is not None:
                        articles.append(doc)
                io_time += time.time() - read_start
                
                if not articles:
                    continue
                
                # Extract texts
                texts = [doc['text_content'] for doc in articles]
                chars = [len(text) for text in texts]
                
                # Tokenize batch
                tokenize_start = time.time()
                token_counts = tokenize_batch(texts, tokenizer)
                tokenize_time += time.time() - tokenize_start
                
                # Store results
                token_lengths.extend(token_counts)
                char_lengths.extend(chars)
                articles_processed += len(articles)
                
                # Progress
                elapsed = time.time() - start_time
                rate = articles_processed / elapsed if elapsed > 0 else 0
                eta = (actual_sample_size - articles_processed) / rate if rate > 0 else 0
                
                print(f"Progress: {articles_processed:,}/{actual_sample_size:,} "
                      f"({articles_processed/actual_sample_size*100:.1f}%) | "
                      f"Rate: {rate:.1f} art/s | "
                      f"ETA: {eta:.1f}s", end='\r')
    
    finally:
        reader.close()
    
    elapsed_time = time.time() - start_time
    
    # Clear progress line
    print(f"{' '*100}", end='\r')
    
    print(f"{'─'*80}")
    print(f"\n✓ Processed {articles_processed:,} articles in {elapsed_time:.2f}s")
    print(f"  Overall rate: {articles_processed/elapsed_time:.1f} articles/sec")
    print(f"  I/O time: {io_time:.2f}s ({io_time/elapsed_time*100:.1f}%)")
    print(f"  Tokenization time: {tokenize_time:.2f}s ({tokenize_time/elapsed_time*100:.1f}%)")
    
    if not token_lengths:
        print("ERROR: No articles processed")
        return None
    
    # Calculate statistics
    token_lengths = np.array(token_lengths)
    char_lengths = np.array(char_lengths)
    
    stats = {
        'articles_analyzed': articles_processed,
        'elapsed_time': elapsed_time,
        'rate': articles_processed / elapsed_time,
        
        # Token statistics
        'token_mean': float(np.mean(token_lengths)),
        'token_median': float(np.median(token_lengths)),
        'token_std': float(np.std(token_lengths)),
        'token_min': int(np.min(token_lengths)),
        'token_max': int(np.max(token_lengths)),
        'token_p95': float(np.percentile(token_lengths, 95)),
        'token_p99': float(np.percentile(token_lengths, 99)),
        
        # Character statistics
        'char_mean': float(np.mean(char_lengths)),
        'char_median': float(np.median(char_lengths)),
        
        # Context length analysis
        'articles_over_32k': int(np.sum(token_lengths > max_context_length)),
        'pct_over_32k': float(np.sum(token_lengths > max_context_length) / len(token_lengths) * 100),
        
        'articles_over_16k': int(np.sum(token_lengths > max_context_length / 2)),
        'pct_over_16k': float(np.sum(token_lengths > max_context_length / 2) / len(token_lengths) * 100),
        
        'articles_under_32k': int(np.sum(token_lengths <= max_context_length)),
        'pct_under_32k': float(np.sum(token_lengths <= max_context_length) / len(token_lengths) * 100),
        
        # Char to token ratio
        'chars_per_token': float(np.mean(char_lengths / token_lengths)),
    }
    
    # Print statistics
    print(f"\n{'='*80}")
    print(f"TOKEN LENGTH STATISTICS")
    print(f"{'='*80}")
    print(f"\n📊 Distribution:")
    print(f"   Mean:     {stats['token_mean']:>10,.0f} tokens")
    print(f"   Median:   {stats['token_median']:>10,.0f} tokens")
    print(f"   Std Dev:  {stats['token_std']:>10,.0f} tokens")
    print(f"   Min:      {stats['token_min']:>10,} tokens")
    print(f"   Max:      {stats['token_max']:>10,} tokens")
    print(f"   95th %ile:{stats['token_p95']:>10,.0f} tokens")
    print(f"   99th %ile:{stats['token_p99']:>10,.0f} tokens")
    
    print(f"\n📏 Character Statistics:")
    print(f"   Mean:     {stats['char_mean']:>10,.0f} characters")
    print(f"   Median:   {stats['char_median']:>10,.0f} characters")
    print(f"   Chars/Token: {stats['chars_per_token']:>7.2f}")
    
    print(f"\n🎯 Context Length Analysis (32K limit):")
    print(f"   Articles ≤ 32K: {stats['articles_under_32k']:>10,} ({stats['pct_under_32k']:>5.2f}%)")
    print(f"   Articles > 32K: {stats['articles_over_32k']:>10,} ({stats['pct_over_32k']:>5.2f}%)")
    print(f"   Articles > 16K: {stats['articles_over_16k']:>10,} ({stats['pct_over_16k']:>5.2f}%)")
    
    # Histogram of token lengths
    print(f"\n📈 Distribution Histogram:")
    bins = [0, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000, float('inf')]
    bin_labels = ['0-1K', '1K-2K', '2K-4K', '4K-8K', '8K-16K', '16K-32K', '32K-64K', '64K-128K', '>128K']
    
    hist, _ = np.histogram(token_lengths, bins=bins)
    
    for label, count in zip(bin_labels, hist):
        pct = count / len(token_lengths) * 100
        bar_length = int(pct / 2)  # Scale bar to fit terminal
        bar = '█' * bar_length
        print(f"   {label:>10}: {bar} {count:>7,} ({pct:>5.2f}%)")
    
    print(f"\n{'='*80}")
    
    # Recommendations
    print(f"\n💡 RECOMMENDATIONS:")
    
    if stats['pct_over_32k'] < 1.0:
        print(f"   ✓ Only {stats['pct_over_32k']:.2f}% of articles exceed 32K tokens")
        print(f"   ✓ You can likely embed most articles directly without chunking")
        print(f"   ✓ Consider handling the {stats['pct_over_32k']:.2f}% edge cases separately")
    elif stats['pct_over_32k'] < 10.0:
        print(f"   ⚠ {stats['pct_over_32k']:.1f}% of articles exceed 32K tokens")
        print(f"   • You should implement chunking for these articles")
        print(f"   • Consider using your section_detector for semantic chunking")
    else:
        print(f"   ✗ {stats['pct_over_32k']:.1f}% of articles exceed 32K tokens")
        print(f"   • Chunking is essential for your use case")
        print(f"   • Use your section_detector to create semantic chunks")
        print(f"   • Consider chunking at {max_context_length // 2:,} tokens for safety")
    
    print(f"\n{'='*80}\n")
    
    return stats

def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Analyze Wikipedia article token lengths',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick test with 10k articles (sequential reading)
  python test_tokenization.py wikipedia.wikibin -n 10000
  
  # Larger sample with 100k articles
  python test_tokenization.py wikipedia.wikibin -n 100000
  
  # Use sampled reading for representative distribution
  python test_tokenization.py wikipedia.wikibin -n 10000 --sampled
  
  # Adjust batch size for your RAM
  python test_tokenization.py wikipedia.wikibin -n 10000 --batch-size 2000
  
  # Control parallelization
  python test_tokenization.py wikipedia.wikibin -n 10000 --workers 4
        """
    )
    parser.add_argument('wikibin_path', help='Path to .wikibin file')
    parser.add_argument('-n', '--sample-size', type=int, default=10000,
                       help='Number of articles to sample (default: 10000)')
    parser.add_argument('--max-tokens', type=int, default=32000,
                       help='Maximum context length (default: 32000)')
    parser.add_argument('--batch-size', type=int, default=1000,
                       help='Articles to tokenize per batch (default: 1000)')
    parser.add_argument('--workers', type=int, default=None,
                       help='Number of worker processes (default: auto)')
    parser.add_argument('--sampled', action='store_true',
                       help='Use sampled reading instead of sequential (slower I/O but representative)')
    
    args = parser.parse_args()
    
    if not Path(args.wikibin_path).exists():
        print(f"ERROR: File not found: {args.wikibin_path}")
        return 1
    
    stats = analyze_token_lengths(
        args.wikibin_path,
        sample_size=args.sample_size,
        max_context_length=args.max_tokens,
        batch_size=args.batch_size,
        num_workers=args.workers,
        sequential=not args.sampled
    )
    
    if stats is None:
        return 1
    
    # Suggest next steps
    if args.sample_size < 100000 and stats['elapsed_time'] < 60:
        print(f"💡 TIP: Analysis was fast ({stats['elapsed_time']:.1f}s)")
        print(f"   Consider running with larger sample: --sample-size 100000")
        print(f"   Command: python test_tokenization.py {args.wikibin_path} -n 100000\n")
    
    return 0

if __name__ == "__main__":
    exit(main())