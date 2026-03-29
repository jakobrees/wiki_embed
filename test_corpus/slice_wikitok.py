#!/usr/bin/env python3
"""
Slice a .wikitok file to the first N records.

Writes a new .wikitok file with an updated header and outputs
a list of page_ids that were included, for use with slice_wikibin.py.

Usage:
    python slice_wikitok.py wikipedia_tokens.wikitok -n 5000 -o test_corpus.wikitok
    python slice_wikitok.py wikipedia_tokens.wikitok -n 5000 -o test_corpus.wikitok --random
    python slice_wikitok.py wikipedia_tokens.wikitok -n 5000 -o test_corpus.wikitok --random --seed 42

Without --random: takes the first N records (fast, no index scan needed).
With --random:    samples N records at random — requires a full index scan
                  first to find all record offsets, then writes them in
                  original file order (so the output is still a valid sorted
                  .wikitok file).

Pass the output directly to slice_wikibin.py — page_ids are read from the
.wikitok record headers, no intermediate file needed.
"""

import struct
import argparse
import sys
from pathlib import Path
from tqdm import tqdm


# .wikitok file header is 64 bytes
HEADER_SIZE = 64
MAGIC = 0x544F4B45  # "TOKE"


def read_header(f) -> dict:
    f.seek(0)
    data = f.read(HEADER_SIZE)
    if len(data) < HEADER_SIZE:
        raise ValueError("File too small to be a valid .wikitok file")

    magic, version, record_count, total_tokens = struct.unpack_from('<IIqq', data, 0)
    if magic != MAGIC:
        raise ValueError(f"Invalid magic number: expected 0x{MAGIC:08X}, got 0x{magic:08X}")

    tokenizer = data[24:40].decode('utf-8').rstrip('\x00')
    max_seq_len = struct.unpack_from('<I', data, 40)[0]

    return {
        'version': version,
        'record_count': record_count,
        'total_tokens': total_tokens,
        'tokenizer': tokenizer,
        'max_seq_len': max_seq_len,
    }


def write_header(f, version: int, record_count: int, total_tokens: int,
                 tokenizer: str, max_seq_len: int):
    f.seek(0)
    f.write(struct.pack('<II', MAGIC, version))
    f.write(struct.pack('<qq', record_count, total_tokens))

    tokenizer_bytes = tokenizer.encode('utf-8')[:16].ljust(16, b'\x00')
    f.write(tokenizer_bytes)

    f.write(struct.pack('<I', max_seq_len))
    f.write(b'\x00' * 20)  # Reserved


def copy_record(src, dst) -> tuple[int, int]:
    """
    Copy one record from src to dst at their current positions.
    Returns (page_id, token_count).
    Reads the fixed 28-byte header, then the variable token + section data.
    """
    header_bytes = src.read(28)
    if not header_bytes:
        return None, None
    if len(header_bytes) < 28:
        raise IOError("Truncated record header")

    page_id, chunk_idx, token_count = struct.unpack_from('<III', header_bytes, 0)
    # is_chunked (1) + total_chunks (4) + start_char (4) + end_char (4) = 13 bytes at offset 12
    section_count = struct.unpack_from('<H', header_bytes, 25)[0]

    # Variable-length data: tokens then section titles
    token_bytes = src.read(token_count * 4)
    if len(token_bytes) != token_count * 4:
        raise IOError(f"Truncated token data for page_id {page_id}")

    section_data = b''
    for _ in range(section_count):
        len_bytes = src.read(2)
        if len(len_bytes) < 2:
            raise IOError("Truncated section length")
        title_len = struct.unpack('<H', len_bytes)[0]
        title_bytes = src.read(title_len)
        if len(title_bytes) < title_len:
            raise IOError("Truncated section title")
        section_data += len_bytes + title_bytes

    dst.write(header_bytes)
    dst.write(token_bytes)
    dst.write(section_data)

    return page_id, token_count


def main():
    parser = argparse.ArgumentParser(
        description='Slice a .wikitok file to the first N records'
    )
    parser.add_argument('input', help='Input .wikitok file')
    parser.add_argument('-n', '--num-records', type=int, required=True,
                        help='Number of records to include')
    parser.add_argument('-o', '--output', required=True,
                        help='Output .wikitok file')
    parser.add_argument('--random', action='store_true',
                        help='Sample N records at random instead of taking the first N')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducibility (only used with --random)')
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"ERROR: Input file not found: {input_path}")
        return 1

    if output_path == input_path:
        print("ERROR: Output path must differ from input path")
        return 1

    with open(input_path, 'rb') as src:
        header = read_header(src)
        total_records = header['record_count']

        n = min(args.num_records, total_records)
        if args.num_records > total_records:
            print(f"Warning: requested {args.num_records} but file only has "
                  f"{total_records}. Slicing all.")

        print(f"Input records:  {total_records:,}")
        print(f"Slicing:        {n:,} ({'random sample' if args.random else 'first N'})")
        print(f"Output:         {output_path}")

        # --- Determine which record indices to copy ---
        if args.random:
            import random
            rng = random.Random(args.seed)
            # Build a full offset index so we can seek to arbitrary records.
            # We need to scan the file once to find all offsets.
            print("Building full index for random sampling...")
            all_offsets = []
            src.seek(HEADER_SIZE)
            for _ in tqdm(range(total_records), desc="Indexing"):
                offset = src.tell()
                all_offsets.append(offset)
                # Read just enough to know how far to skip
                header_bytes = src.read(28)
                token_count   = struct.unpack_from('<I', header_bytes, 8)[0]
                section_count = struct.unpack_from('<H', header_bytes, 25)[0]
                src.seek(src.tell() + token_count * 4)
                for _ in range(section_count):
                    title_len = struct.unpack('<H', src.read(2))[0]
                    src.seek(src.tell() + title_len)

            # Sample without replacement, then sort to preserve file order
            chosen = sorted(rng.sample(range(total_records), n))
            offsets_to_copy = [all_offsets[i] for i in chosen]
        else:
            # Sequential: just start at HEADER_SIZE and copy forward
            offsets_to_copy = None  # sentinel: copy sequentially

        # --- Copy records ---
        page_ids = []  # tracked only for the header patch (record count)
        total_tokens_out = 0
        max_seq_len_out  = 0

        with open(output_path, 'wb') as dst:
            write_header(dst, header['version'], 0, 0,
                         header['tokenizer'], header['max_seq_len'])

            if offsets_to_copy is not None:
                # Random mode: seek to each chosen offset in turn
                for off in tqdm(offsets_to_copy, desc="Copying records"):
                    src.seek(off)
                    page_id, token_count = copy_record(src, dst)
                    if page_id is None:
                        print("Warning: unexpected EOF")
                        break
                    page_ids.append(page_id)
                    total_tokens_out += token_count
                    if token_count > max_seq_len_out:
                        max_seq_len_out = token_count
            else:
                # Sequential mode: stream from start
                src.seek(HEADER_SIZE)
                for _ in tqdm(range(n), desc="Copying records"):
                    page_id, token_count = copy_record(src, dst)
                    if page_id is None:
                        print("Warning: reached end of file early")
                        break
                    page_ids.append(page_id)
                    total_tokens_out += token_count
                    if token_count > max_seq_len_out:
                        max_seq_len_out = token_count

        # Patch header with real counts
        with open(output_path, 'r+b') as dst:
            write_header(dst, header['version'], len(page_ids), total_tokens_out,
                         header['tokenizer'], max_seq_len_out)

    print(f"\n✓ Wrote {len(page_ids):,} records to {output_path}")
    print(f"  Total tokens:   {total_tokens_out:,}")
    print(f"  Max seq length: {max_seq_len_out:,}")

    return 0


if __name__ == '__main__':
    sys.exit(main())