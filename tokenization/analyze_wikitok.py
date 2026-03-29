#!/usr/bin/env python3
"""
Analyzes a .wikitok file to find the distribution of token lengths.

Reads the file record by record and collects statistics on the 'token_count'
for each record (article or chunk).

It reports:
1.  Summary statistics (mean, median, min, max, percentiles)
2.  The top 20 most frequent token sizes.
3.  A 20-bin histogram of the token length distribution.

Usage:
    python analyze_wikitok.py path/to/your/wikipedia_tokenized.wikitok
"""

import struct
import sys
import argparse
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass
from collections import Counter
from tqdm import tqdm

#
# --- This is the record structure from tokenize_wikipedia.py ---
#

@dataclass
class TokenizedRecord:
    """A tokenized record read from a .wikitok file"""
    page_id: int
    chunk_idx: int
    token_ids: np.ndarray  # uint32 array
    is_chunked: bool
    total_chunks: int
    start_char: int
    end_char: int
    sections: List[str]
    
    def __lt__(self, other):
        """For sorting by (page_id, chunk_idx)"""
        return (self.page_id, self.chunk_idx) < (other.page_id, other.chunk_idx)

def read_wikitok_record(f) -> Optional[TokenizedRecord]:
    """
    Read a single .wikitok record from a file stream.
    This is the inverse of write_wikitok_record from tokenize_wikipedia.py
    Returns None if EOF is reached.
    """
    # 1. Read fixed-size header (28 bytes)
    header_data = f.read(28)
    if not header_data:
        return None # EOF
    if len(header_data) < 28:
        raise IOError("Truncated record header.")
        
    page_id, chunk_idx, token_len = struct.unpack('<III', header_data[:12])
    is_chunked_int, = struct.unpack('<B', header_data[12:13])
    total_chunks, = struct.unpack('<I', header_data[13:17])
    start_char, end_char = struct.unpack('<II', header_data[17:25])
    
    # Read section count (uint16, 2 bytes)
    section_count, = struct.unpack('<H', header_data[25:27]) # Reads 2 bytes
    # 1 byte padding (header_data[27]) is skipped
    
    # 2. Read token IDs
    token_bytes = f.read(token_len * 4) # 4 bytes per uint32
    if len(token_bytes) != token_len * 4:
        raise IOError(f"Truncated token data for page {page_id} (expected {token_len*4}, got {len(token_bytes)}).")
    token_ids = np.frombuffer(token_bytes, dtype=np.uint32)
    
    # 3. Read section titles
    sections = []
    for _ in range(section_count):
        len_bytes = f.read(2)
        if len(len_bytes) < 2:
            raise IOError("Truncated section length.")
        section_len = struct.unpack('<H', len_bytes)[0]
        
        section_bytes = f.read(section_len)
        if len(section_bytes) < section_len:
            raise IOError("Truncated section data.")
        sections.append(section_bytes.decode('utf-8'))
        
    return TokenizedRecord(
        page_id=page_id,
        chunk_idx=chunk_idx,
        token_ids=token_ids,
        is_chunked=bool(is_chunked_int),
        total_chunks=total_chunks,
        start_char=start_char,
        end_char=end_char,
        sections=sections
    )

def read_file_header(f) -> Dict:
    """Read the 64-byte .wikitok file header"""
    f.seek(0)
    header_data = f.read(64)
    if len(header_data) < 64:
        raise IOError("File is smaller than 64 bytes, not a valid .wikitok file.")
    
    magic, version, record_count, total_tokens = struct.unpack(
        '<IIQQ', header_data[:24]
    )
    
    if magic != 0x544F4B45: # "TOKE"
        print("Warning: Magic number does not match 'TOKE'.")
        
    tokenizer = header_data[24:40].decode('utf-8').rstrip('\x00')
    max_seq_len = struct.unpack('<I', header_data[40:44])[0]
    
    return {
        'magic': magic,
        'version': version,
        'record_count': record_count,
        'total_tokens': total_tokens,
        'tokenizer': tokenizer,
        'max_seq_len': max_seq_len
    }

def analyze_file(filepath: str):
    """
    Main analysis function.
    Reads all records and computes stats on token_count.
    """
    print(f"Analyzing {filepath}...")
    
    token_lengths = []
    
    try:
        with open(filepath, 'rb') as f:
            # Read file header to get total record count
            header = read_file_header(f)
            record_count = header['record_count']
            
            print(f"File contains {record_count:,} records.")
            print(f"Tokenizer: {header['tokenizer']}")
            print(f"Total Tokens: {header['total_tokens']:,}")
            print(f"Max Seq Len (Header): {header['max_seq_len']:,}")
            print("-" * 40)
            
            # Set file pointer to the end of the header
            f.seek(64)
            
            # Loop 'record_count' times to read all records
            for _ in tqdm(range(record_count), desc="Reading records"):
                record = read_wikitok_record(f)
                if record is None:
                    print("Warning: Reached end of file unexpectedly.")
                    break
                
                # Store the length of the token sequence
                token_lengths.append(len(record.token_ids))
                
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        return
    except Exception as e:
        print(f"An error occurred while reading the file: {e}")
        import traceback
        traceback.print_exc()
        return

    if not token_lengths:
        print("No token lengths were recorded. File might be empty or corrupt.")
        return

    # --- Analysis ---
    
    print("\n" + "=" * 40)
    print("TOKEN LENGTH ANALYSIS")
    print("=" * 40)
    
    arr = np.array(token_lengths)
    
    # 1. Summary Statistics
    print("\n📊 Summary Statistics:")
    print(f"   Mean:     {np.mean(arr):>10,.1f} tokens")
    print(f"   Median:   {np.median(arr):>10,.0f} tokens")
    print(f"   Std Dev:  {np.std(arr):>10,.1f} tokens")
    print(f"   Min:      {np.min(arr):>10,} tokens")
    print(f"   Max:      {np.max(arr):>10,} tokens")
    print(f"   95th %ile:{np.percentile(arr, 95):>10,.0f} tokens")
    print(f"   99th %ile:{np.percentile(arr, 99):>10,.0f} tokens")
    
    # 2. Top 20 Most Frequent Token Sizes
    print("\n📈 Top 20 Most Frequent Token Sizes:")
    counter = Counter(token_lengths)
    top_20 = counter.most_common(20)
    
    print(f"   {'Token Size':>10} | {'Count':>10}")
    print(f"   {'-'*10} | {'-'*10}")
    for size, count in top_20:
        print(f"   {size:>10,} | {count:>10,}")

    # 3. Histogram (20 bins)
    print("\n📉 Histogram (20 Bins):")
    
    # Create 20 bins between min and max
    min_len = arr.min()
    max_len = arr.max()
    
    # Use 21 edges for 20 bins
    bins = np.linspace(min_len, max_len, 21)
    hist, bin_edges = np.histogram(arr, bins=bins)
    
    max_hist_count = hist.max()
    
    print(f"   {'Bin Range':>20} | {'Count':>10} | Histogram")
    print(f"   {'-'*20} | {'-'*10} | {'-'*30}")
    
    for i in range(len(hist)):
        bin_start = bin_edges[i]
        bin_end = bin_edges[i+1]
        count = hist[i]
        
        range_str = f"{bin_start:,.0f} - {bin_end:,.0f}"
        
        # Scale bar
        pct = count / max_hist_count if max_hist_count > 0 else 0
        bar_length = int(pct * 30)  # Scale bar to 30 chars
        bar = '█' * bar_length
        
        print(f"   {range_str:>20} | {count:>10,} | {bar}")
        
    print("=" * 40)

def main():
    parser = argparse.ArgumentParser(
        description='Analyze token length distribution in a .wikitok file.'
    )
    parser.add_argument(
        'wikitok_path', 
        help='Path to the .wikitok file to analyze'
    )
    args = parser.parse_args()
    
    filepath = Path(args.wikitok_path)
    if not filepath.exists():
        print(f"Error: File not found: {filepath}")
        return 1
        
    analyze_file(str(filepath))
    return 0

if __name__ == "__main__":
    sys.exit(main())