#!/usr/bin/env python3
"""
Wikipedia Tokenization Pipeline

Converts .wikibin → .wikitok format:
1. Read articles from .wikibin
2. Apply semantic chunking with token constraints
3. Tokenize each chunk using Qwen tokenizer
4. Write to sorted .wikitok binary format

This version uses an external merge sort to handle datasets larger
than system RAM.

Usage:
    python tokenize_wikipedia.py wikipedia_content.wikibin -o wikipedia_tokenized.wikitok --workers 16
"""

import struct
import time
import argparse
import numpy as np
from pathlib import Path
from typing import List, Dict, Iterator, Optional, Tuple

# --- NEW IMPORTS ---
from multiprocessing import Pool, cpu_count
from functools import partial
from tqdm import tqdm
import heapq
import tempfile
import os
from dataclasses import dataclass
# --- END NEW IMPORTS ---

# Import our modules
from section_detector import BinaryContentReader
from semantic_chunker_v2 import SemanticChunker, ChunkConfig, Chunk


@dataclass
class TokenizedRecord:
    """A tokenized record ready to write to .wikitok file"""
    page_id: int
    chunk_idx: int
    token_ids: np.ndarray  # uint32 array (as per original logic)
    is_chunked: bool
    total_chunks: int
    start_char: int
    end_char: int
    sections: List[str]
    
    def __lt__(self, other):
        """For sorting by (page_id, chunk_idx)"""
        return (self.page_id, self.chunk_idx) < (other.page_id, other.chunk_idx)


def load_tokenizer(model_name: str = "Qwen/Qwen3-Embedding-4B"):
    """Load the Qwen tokenizer"""
    try:
        from transformers import AutoTokenizer
        # Use slow tokenizer to avoid tokenizers library version issues
        # The error "data did not match any variant of untagged enum ModelWrapper" 
        # occurs when fast tokenizer version doesn't match tokenizer.json format
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        return tokenizer
    except ImportError:
        print("ERROR: transformers library not installed")
        print("Install with: pip install transformers --break-system-packages")
        return None
    except Exception as e:
        print(f"ERROR loading tokenizer: {e}")
        return None


def tokenize_chunk_batch(chunks: List[Chunk], tokenizer) -> List[TokenizedRecord]:
    """
    Tokenize a batch of chunks efficiently
    
    Returns list of TokenizedRecords with token IDs
    """
    # Extract texts for batch tokenization
    texts = [chunk.text for chunk in chunks]
    
    # Batch tokenize (much faster than one-at-a-time)
    encodings = tokenizer(texts, add_special_tokens=False)
    
    # Create TokenizedRecords
    records = []
    for chunk, encoding in zip(chunks, encodings['input_ids']):
        # Using uint32 as in the original script's logic
        token_ids = np.array(encoding, dtype=np.uint32)
        
        records.append(TokenizedRecord(
            page_id=chunk.page_id,
            chunk_idx=chunk.chunk_idx,
            token_ids=token_ids,
            is_chunked=chunk.is_chunked,
            total_chunks=chunk.total_chunks,
            start_char=chunk.start_char,
            end_char=chunk.end_char if chunk.end_char != -1 else 0xFFFFFFFF,
            sections=chunk.sections
        ))
    
    return records


# --- NEW: WORKER FUNCTIONS FOR PARALLEL SHARDING ---

# Global variables for worker processes
G_TOKENIZER = None
G_CHUNKER = None

def _worker_init(tokenizer_name: str, chunker_config: ChunkConfig):
    """
    Initializer function for each worker process.
    Loads the tokenizer and chunker into the global context of the worker.
    """
    global G_TOKENIZER, G_CHUNKER
    G_TOKENIZER = load_tokenizer(tokenizer_name)
    if G_TOKENIZER is None:
        raise RuntimeError(f"Failed to load tokenizer: {tokenizer_name}")
    G_CHUNKER = SemanticChunker(chunker_config)

def _process_and_shard_batch(article_batch: List[Dict]) -> Optional[Tuple[str, int, int, int]]:
    """
    The function executed by each worker.
    1. Processes a batch of articles
    2. Sorts them in memory
    3. Writes them to a temporary sorted file ("shard")
    4. Returns the (path, record_count, token_count, max_seq_len)
    """
    global G_TOKENIZER, G_CHUNKER
    
    if G_TOKENIZER is None or G_CHUNKER is None:
        raise RuntimeError("Worker process not initialized correctly.")

    all_chunks = []
    
    # 1. Chunk all articles in the batch
    for article in article_batch:
        try:
            chunks = G_CHUNKER.chunk_article(
                article['page_id'], 
                article['text_content'], 
                article['title']
            )
            all_chunks.extend(chunks)
        except Exception as e:
            # logging.error(f"Error chunking page {article['page_id']}: {e}")
            continue # Skip faulty article
    
    # 2. Tokenize all chunks
    if not all_chunks:
        return None
        
    try:
        batch_records = tokenize_chunk_batch(all_chunks, G_TOKENIZER)
        if not batch_records:
            return None
    except Exception as e:
        # logging.error(f"Error batch tokenizing chunks: {e}")
        return None

    # 3. Sort this small batch in memory
    batch_records.sort()
    
    # 4. Write to a temporary file
    try:
        with tempfile.NamedTemporaryFile(delete=False, dir=None, prefix="wikitok_shard_") as f_temp:
            temp_file_path = f_temp.name
            
            # Calculate stats for this batch
            batch_token_count = 0
            batch_max_seq = 0
            
            for record in batch_records:
                write_wikitok_record(f_temp, record) # Use our existing writer
                batch_token_count += len(record.token_ids)
                batch_max_seq = max(batch_max_seq, len(record.token_ids))
        
        # 5. Return stats and path
        return (temp_file_path, len(batch_records), batch_token_count, batch_max_seq)

    except Exception as e:
        print(f"Error writing temp shard: {e}")
        # Optionally re-raise to see the full traceback in the worker
        # raise e
        return None

# --- END: WORKER FUNCTIONS ---


def write_wikitok_header(
    f,
    record_count: int,
    total_tokens: int,
    tokenizer_name: str,
    max_seq_length: int
):
    """Write .wikitok file header (64 bytes)"""
    magic = 0x544F4B45  # "TOKE"
    version = 1
    
    # Write header fields
    f.write(struct.pack('<II', magic, version))
    f.write(struct.pack('<QQ', record_count, total_tokens))
    
    # Tokenizer name (padded to 16 bytes)
    tokenizer_bytes = tokenizer_name.encode('utf-8')[:16]
    tokenizer_bytes = tokenizer_bytes.ljust(16, b'\x00')
    f.write(tokenizer_bytes)
    
    f.write(struct.pack('<I', max_seq_length))
    f.write(b'\x00' * 20)  # Reserved


def write_wikitok_record(f, record: TokenizedRecord):
    """Write a single .wikitok record"""
    # Record header (28 bytes fixed)
    f.write(struct.pack('<III', 
                       record.page_id,
                       record.chunk_idx,
                       len(record.token_ids)))
    
    f.write(struct.pack('<B', int(record.is_chunked)))
    f.write(struct.pack('<I', record.total_chunks))
    f.write(struct.pack('<II', record.start_char, record.end_char))
    
    num_sections = len(record.sections)
    # --- CHANGED FROM '<B' (1 byte) TO '<H' (2 bytes) ---
    f.write(struct.pack('<H', num_sections))
    f.write(b'\x00' * 1)  # --- CHANGED PADDING from 2 to 1 ---
    # Total header size is still 28 bytes
    
    # Token IDs (variable length, uint32)
    f.write(record.token_ids.astype(np.uint32).tobytes())
    
    # Section titles (variable length)
    for section in record.sections:
        section_bytes = section.encode('utf-8')
        f.write(struct.pack('<H', len(section_bytes))) # uint16 length
        f.write(section_bytes)


def read_wikitok_record(f) -> Optional[TokenizedRecord]:
    """
    Read a single .wikitok record from a file stream.
    This is the inverse of write_wikitok_record.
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
    
    # --- CHANGED from '<B' at offset 25 to '<H' at offset 25 ---
    section_count, = struct.unpack('<H', header_data[25:27]) # Reads 2 bytes
    # 1 byte padding (header_data[27]) is skipped
    
    # 2. Read token IDs
    token_bytes = f.read(token_len * 4) # 4 bytes per uint32
    if len(token_bytes) != token_len * 4:
        raise IOError("Truncated token data.")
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


# --- MODIFIED: merge_sorted_chunks ---
def merge_sorted_chunks(
    temp_file_paths: List[str], 
    f_out, 
    total_record_count: Optional[int],
    desc: str = "Merging shards"
):
    """
    Performs a k-way merge of all sorted temporary shard files.
    Uses heapq to manage the merge.
    """
    print(f"Starting k-way merge of {len(temp_file_paths)} shard files...")
    
    heap = []
    open_files = []
    
    try:
        # 1. Open all temp files and read the first record from each
        for i, file_path in enumerate(temp_file_paths):
            f = open(file_path, 'rb')
            open_files.append(f)
            
            record = read_wikitok_record(f)
            if record:
                # Push (record, file_index) onto heap
                # record implements __lt__
                heapq.heappush(heap, (record, i, f))
                
        # 2. Start the merge process
        pbar = tqdm(total=total_record_count, desc=desc)
        records_written = 0
        
        while heap:
            # Pop the smallest record
            record, file_index, f = heapq.heappop(heap)
            
            # Write it to the final output file
            write_wikitok_record(f_out, record)
            records_written += 1
            pbar.update(1)
            
            # Read the next record from the *same file*
            next_record = read_wikitok_record(f)
            if next_record:
                # Push the new record from that file onto the heap
                heapq.heappush(heap, (next_record, file_index, f))
        
        pbar.close()
        print(f"\n✓ Merge complete. Wrote {records_written:,} records.")
        
    finally:
        # 3. Close all temporary files
        for f in open_files:
            f.close()


# --- MODIFIED: create_wikitok_file ---
def create_wikitok_file(
    wikibin_path: str,
    output_path: str,
    chunker: SemanticChunker,
    tokenizer_name: str, # Changed from tokenizer object to name
    batch_size: int = 1000,
    num_workers: int = None # Added num_workers
):
    """
    Main pipeline: create .wikitok file from .wikibin
    
    PHASE 1: Parallel sharding (tokenize, sort, write to temp files)
    PHASE 2: Serial merge (merge temp files into final output)
    """
    if num_workers is None:
        num_workers = cpu_count()
        
    print(f"\n{'='*80}")
    print(f"Wikipedia Tokenization Pipeline (External Sort)")
    print(f"{'='*80}")
    print(f"Input:  {wikibin_path}")
    print(f"Output: {output_path}")
    print(f"Workers: {num_workers}")
    print(f"Batch size: {batch_size:,} articles per worker")
    print(f"{'='*80}\n")
    
    reader = BinaryContentReader(wikibin_path)
    total_articles = reader.header.record_count
    
    print(f"Total articles to process: {total_articles:,}\n")
    
    # Pre-load tokenizer in main process to avoid race condition
    # where all workers try to download simultaneously
    print(f"Pre-loading tokenizer: {tokenizer_name}")
    test_tokenizer = load_tokenizer(tokenizer_name)
    if test_tokenizer is None:
        print("ERROR: Failed to load tokenizer in main process")
        return
    print(f"✓ Tokenizer ready (vocab size: {len(test_tokenizer)})\n")
    del test_tokenizer  # Free memory
    
    # This generator reads article batches in the main process
    def _article_batch_generator() -> Iterator[List[Dict]]:
        """Yields batches of articles (List[Dict]) from the reader."""
        for batch_start in range(0, total_articles, batch_size):
            batch_articles = []
            for i in range(batch_start, min(batch_start + batch_size, total_articles)):
                entry_offset = reader.header.index_offset + i * 12
                reader.file.seek(entry_offset)
                page_id = struct.unpack('<I', reader.file.read(4))[0]
                
                doc = reader.get_document(page_id)
                if doc:
                    batch_articles.append(doc)
            
            if batch_articles:
                yield batch_articles

    # Statistics to aggregate from workers
    temp_file_paths = []
    total_record_count = 0
    total_token_count = 0
    max_seq_length = 0
    
    start_time = time.time()
    
    # --- NEW: List to track *all* temp files for cleanup ---
    all_temp_files_to_clean = []
    
    try:
        # --- PHASE 1: PARALLEL SHARDING ---
        print(f"--- PHASE 1: Starting parallel tokenization and sharding ---")
        
        article_batches_iter = _article_batch_generator()
        num_batches = (total_articles + batch_size - 1) // batch_size
        
        init_func = partial(
            _worker_init,
            tokenizer_name=tokenizer_name,
            chunker_config=chunker.config
        )
        
        with Pool(processes=num_workers, initializer=init_func) as pool:
            results_iter = pool.imap_unordered(
                _process_and_shard_batch,
                article_batches_iter,
                chunksize=1
            )
            
            for result in tqdm(results_iter, total=num_batches, desc="Tokenizing"):
                if result:
                    path, n_rec, n_tok, max_seq = result
                    temp_file_paths.append(path)
                    total_record_count += n_rec
                    total_token_count += n_tok
                    max_seq_length = max(max_seq_length, max_seq)

        phase1_time = time.time() - start_time
        print(f"\n✓ Phase 1 (Sharding) complete in {phase1_time:.2f}s")
        print(f"  Generated {len(temp_file_paths)} temporary shard files.")
        print(f"  Total records: {total_record_count:,}")
        print(f"  Total tokens: {total_token_count:,}")
        print(f"  Max sequence length: {max_seq_length:,}")
        
        # Add phase 1 files to cleanup list
        all_temp_files_to_clean.extend(temp_file_paths)
        
        # --- PHASE 2: SERIAL MERGE (with Multi-Pass) ---
        print(f"\n--- PHASE 2: Starting external merge ---")
        
        if not temp_file_paths:
            print("No records generated. Exiting.")
            return

        merge_start_time = time.time()
        
        # --- NEW: Multi-Pass Merge Logic ---
        MAX_OPEN_FILES = 64  # Safe limit for open files
        
        files_to_merge = temp_file_paths
        merge_pass = 1
        
        # Keep merging in passes until we have a list small enough for the final merge
        while len(files_to_merge) > MAX_OPEN_FILES:
            print(f"--- Intermediate Merge Pass {merge_pass}: {len(files_to_merge)} files -> merging in groups of {MAX_OPEN_FILES} ---")
            next_level_files = []
            
            # Iterate over the files in chunks of MAX_OPEN_FILES
            for i in range(0, len(files_to_merge), MAX_OPEN_FILES):
                group = files_to_merge[i : i + MAX_OPEN_FILES]
                
                # Create a new temp file for this group's merged output
                with tempfile.NamedTemporaryFile(delete=False, dir=None, prefix=f"wikitok_merge_pass{merge_pass}_") as f_temp_out:
                    temp_output_path = f_temp_out.name
                
                all_temp_files_to_clean.append(temp_output_path) # Add for cleanup
                next_level_files.append(temp_output_path)      # Add for next pass
                
                # Open the file and merge the group into it
                try:
                    with open(temp_output_path, 'wb') as f_out_obj:
                        merge_sorted_chunks(
                            group, 
                            f_out_obj, 
                            total_record_count=None,  # We don't know the exact count, so just show progress
                            desc=f"Merge Pass {merge_pass} (Group {i//MAX_OPEN_FILES + 1})"
                        )
                except Exception as e:
                    print(f"Error during intermediate merge on group {i}: {e}")
                    raise # Propagate error
            
            # The *next* loop will merge the files we just created
            files_to_merge = next_level_files
            merge_pass += 1
        
        # --- End Multi-Pass Loop ---
        
        # Now, open the *final* output file and do the *final* merge
        print(f"--- FINAL Merge Pass: Merging {len(files_to_merge)} files into final output ---")
        
        with open(output_path, 'wb') as f_out:
            # 1. Write the final header
            write_wikitok_header(
                f_out,
                record_count=total_record_count,
                total_tokens=total_token_count,
                tokenizer_name=tokenizer_name,
                max_seq_length=max_seq_length
            )
            
            # 2. Merge the last level of files into the final output file
            merge_sorted_chunks(
                files_to_merge, 
                f_out, 
                total_record_count=total_record_count,
                desc="Final Merge"
            )
        
        merge_time = time.time() - merge_start_time
        print(f"✓ Phase 2 (Merge) complete in {merge_time:.2f}s")

    finally:
        reader.close()
        
        # --- PHASE 3: CLEANUP ---
        print(f"\n--- PHASE 3: Cleaning up temporary files ---")
        cleaned_count = 0
        for path in all_temp_files_to_clean:
            try:
                os.remove(path)
                cleaned_count += 1
            except OSError as e:
                print(f"Warning: could not delete temp file {path}: {e}")
        print(f"✓ Cleaned up {cleaned_count}/{len(all_temp_files_to_clean)} files.")

        # Final summary
        total_time = time.time() - start_time
        
        # Check if output file exists and has size > 0 before stat
        final_file_size = 0
        try:
            final_file_size = Path(output_path).stat().st_size
        except FileNotFoundError:
            print("Output file was not created (likely due to an error).")

        
        print(f"\n{'='*80}")
        print(f"Pipeline Complete")
        print(f"{'='*80}")
        print(f"Total Time: {total_time/60:.2f} minutes ({total_time:.1f}s)")
        print(f"Rate: {total_articles/total_time:.1f} articles/sec")
        print(f"Output size: {final_file_size:,} bytes ({final_file_size/(1024**3):.2f} GB)")
        print(f"Records: {total_record_count:,}")
        print(f"Tokens: {total_token_count:,}")
        print(f"{'='*80}\n")


def main():
    parser = argparse.ArgumentParser(
        description='Tokenize Wikipedia articles from .wikibin to .wikitok format',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage (uses all cores)
  python tokenize_wikipedia.py wikipedia_content.wikibin -o wikipedia_tokenized.wikitok
  
  # Specify number of workers
  python tokenize_wikipedia.py wikipedia_content.wikibin -o output.wikitok --workers 16
  
  # With custom chunking parameters
  python tokenize_wikipedia.py wikipedia_content.wikibin -o output.wikitok \\
    --min-tokens 5000 --target-tokens 10000 --max-tokens 16000
        """
    )
    
    parser.add_argument('wikibin_path', help='Input .wikibin file')
    parser.add_argument('-o', '--output', required=True, help='Output .wikitok file')
    parser.add_argument('--min-tokens', type=int, default=5000,
                       help='Minimum chunk size in tokens (default: 5000)')
    parser.add_argument('--target-tokens', type=int, default=10000,
                       help='Target chunk size in tokens (default: 10000)')
    parser.add_argument('--max-tokens', type=int, default=16000,
                       help='Maximum chunk size in tokens (default: 16000)')
    parser.add_argument('--batch-size', type=int, default=1000,
                       help='Articles to process per worker batch (default: 1000)')
    parser.add_argument('--tokenizer', type=str, default='Qwen/Qwen3-Embedding-4B',
                       help='Tokenizer model name (default: Qwen/Qwen3-Embedding-4B)')
    
    # --- ARGUMENT IS THE SAME ---
    parser.add_argument('--workers', type=int, default=None,
                       help='Number of worker processes (default: all available cores)')
    
    args = parser.parse_args()
    
    # Validate paths
    if not Path(args.wikibin_path).exists():
        print(f"ERROR: Input file not found: {args.wikibin_path}")
        return 1
    
    if Path(args.output).exists():
        response = input(f"Output file {args.output} exists. Overwrite? [y/N] ")
        if response.lower() != 'y':
            print("Aborted.")
            return 0
    
    # Create chunker
    config = ChunkConfig(
        min_chunk_tokens=args.min_tokens,
        target_chunk_tokens=args.target_tokens,
        max_chunk_tokens=args.max_tokens
    )
    chunker = SemanticChunker(config)
    
    # Determine number of workers
    num_workers = args.workers if args.workers else cpu_count()
    
    # Run pipeline
    try:
        create_wikitok_file(
            args.wikibin_path,
            args.output,
            chunker,
            args.tokenizer,    # Pass tokenizer name
            batch_size=args.batch_size,
            num_workers=num_workers # Pass num_workers
        )
    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
        return 1
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())