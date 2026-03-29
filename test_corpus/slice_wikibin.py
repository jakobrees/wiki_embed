#!/usr/bin/env python3
"""
Slice a .wikibin file to match a sliced .wikitok file.

Reads page_ids directly from the .wikitok record headers, then extracts
those pages from the .wikibin file using binary search on the sorted index.
Output is a valid .wikibin file with the same format as the original.

Usage:
    python slice_wikibin.py wikipedia_content.wikibin test_corpus.wikitok -o test_corpus.wikibin
"""

import struct
import argparse
import sys
from pathlib import Path
from tqdm import tqdm


# .wikibin constants
WIKIBIN_HEADER_SIZE = 32
WIKIBIN_MAGIC = 0x57494B49  # "WIKI"
INDEX_ENTRY_SIZE = 12  # 4 (page_id) + 8 (data_offset)

# .wikitok constants
WIKITOK_HEADER_SIZE = 64
WIKITOK_MAGIC = 0x544F4B45  # "TOKE"


# ---------------------------------------------------------------------------
# .wikitok helpers
# ---------------------------------------------------------------------------

def read_page_ids_from_wikitok(wikitok_path: Path) -> list:
    """
    Scan a .wikitok file and return the list of page_ids in record order.
    Only reads the fixed record header bytes; skips token and section data.
    """
    page_ids = []

    with open(wikitok_path, 'rb') as f:
        # Validate magic
        f.seek(0)
        magic = struct.unpack('<I', f.read(4))[0]
        if magic != WIKITOK_MAGIC:
            raise ValueError(f"Not a valid .wikitok file: {wikitok_path}")

        # Read record count from header
        f.seek(8)
        record_count = struct.unpack('<q', f.read(8))[0]

        # Scan records
        f.seek(WIKITOK_HEADER_SIZE)
        for _ in tqdm(range(record_count), desc="Reading page_ids from .wikitok"):
            record_start = f.tell()

            # Fixed header: page_id(4) chunk_idx(4) token_count(4)
            #               is_chunked(1) total_chunks(4) start_char(4) end_char(4)
            #               section_count(2) reserved(1) = 28 bytes total
            header = f.read(28)
            if len(header) < 28:
                raise IOError("Truncated record header in .wikitok file")

            page_id    = struct.unpack_from('<I', header, 0)[0]
            token_count   = struct.unpack_from('<I', header, 8)[0]
            section_count = struct.unpack_from('<H', header, 25)[0]

            page_ids.append(page_id)

            # Skip token data (uint32 per token)
            f.seek(record_start + 28 + token_count * 4)

            # Skip section titles (each: uint16 length + utf-8 bytes)
            for _ in range(section_count):
                title_len = struct.unpack('<H', f.read(2))[0]
                f.seek(f.tell() + title_len)

    return page_ids


# ---------------------------------------------------------------------------
# .wikibin helpers
# ---------------------------------------------------------------------------

def read_wikibin_header(f) -> dict:
    f.seek(0)
    data = f.read(WIKIBIN_HEADER_SIZE)
    if len(data) < WIKIBIN_HEADER_SIZE:
        raise ValueError("File too small to be a valid .wikibin file")

    magic, version = struct.unpack_from('<II', data, 0)
    if magic != WIKIBIN_MAGIC:
        raise ValueError(f"Invalid magic: expected 0x{WIKIBIN_MAGIC:08X}, got 0x{magic:08X}")

    record_count = struct.unpack_from('<Q', data, 8)[0]
    index_offset = struct.unpack_from('<Q', data, 16)[0]
    data_offset  = struct.unpack_from('<Q', data, 24)[0]

    return {
        'version':      version,
        'record_count': record_count,
        'index_offset': index_offset,
        'data_offset':  data_offset,
    }


def write_wikibin_header(f, version: int, record_count: int,
                         index_offset: int, data_offset: int):
    f.seek(0)
    f.write(struct.pack('<II', WIKIBIN_MAGIC, version))
    f.write(struct.pack('<Q', record_count))
    f.write(struct.pack('<Q', index_offset))
    f.write(struct.pack('<Q', data_offset))


def binary_search_page_id(f, target: int, index_offset: int, record_count: int):
    """Binary search the sorted .wikibin index. Returns data_offset or None."""
    left, right = 0, record_count - 1
    while left <= right:
        mid = (left + right) // 2
        f.seek(index_offset + mid * INDEX_ENTRY_SIZE)
        page_id     = struct.unpack('<I', f.read(4))[0]
        data_offset = struct.unpack('<Q', f.read(8))[0]
        if page_id == target:
            return data_offset
        elif page_id < target:
            left = mid + 1
        else:
            right = mid - 1
    return None


def read_data_record_bytes(f, data_offset: int) -> tuple:
    """
    Read a full data record verbatim from data_offset.
    Returns (page_id, raw_bytes) — raw_bytes is byte-for-byte identical
    to what is in the source file, preserving the original format exactly.
    """
    f.seek(data_offset)

    def read_lp() -> bytes:
        """Read a uint32-length-prefixed string, returning prefix + payload."""
        length_bytes = f.read(4)
        length = struct.unpack('<I', length_bytes)[0]
        return length_bytes + f.read(length)

    page_id_bytes   = f.read(4)
    page_id         = struct.unpack('<I', page_id_bytes)[0]

    title_bytes     = read_lp()
    content_bytes   = read_lp()
    url_bytes       = read_lp()
    timestamp_bytes = read_lp()

    # Categories: uint32 count then count × length-prefixed strings
    cat_count_bytes = f.read(4)
    cat_count       = struct.unpack('<I', cat_count_bytes)[0]
    cats_bytes = b''
    for _ in range(cat_count):
        cats_bytes += read_lp()

    record_bytes = (page_id_bytes + title_bytes + content_bytes +
                    url_bytes + timestamp_bytes + cat_count_bytes + cats_bytes)

    return page_id, record_bytes


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Slice a .wikibin file to match a sliced .wikitok file'
    )
    parser.add_argument('wikibin', help='Source .wikibin file')
    parser.add_argument('wikitok', help='Sliced .wikitok file (page_ids read from here)')
    parser.add_argument('-o', '--output', required=True, help='Output .wikibin file')
    args = parser.parse_args()

    wikibin_path = Path(args.wikibin)
    wikitok_path = Path(args.wikitok)
    output_path  = Path(args.output)

    for p in [wikibin_path, wikitok_path]:
        if not p.exists():
            print(f"ERROR: File not found: {p}")
            return 1
    if output_path == wikibin_path:
        print("ERROR: Output path must differ from input .wikibin path")
        return 1

    # Step 1: read page_ids from the sliced wikitok file
    print(f"Reading page_ids from: {wikitok_path}")
    page_ids = read_page_ids_from_wikitok(wikitok_path)
    print(f"Found {len(page_ids):,} page_ids\n")

    # Step 2: fetch matching records from wikibin via binary search
    with open(wikibin_path, 'rb') as src:
        header = read_wikibin_header(src)
        print(f"Source .wikibin records: {header['record_count']:,}")
        print(f"Output:                  {output_path}\n")

        records   = []  # list of (page_id, record_bytes)
        not_found = []

        for pid in tqdm(page_ids, desc="Fetching records from .wikibin"):
            offset = binary_search_page_id(
                src, pid, header['index_offset'], header['record_count']
            )
            if offset is None:
                not_found.append(pid)
                continue
            page_id, record_bytes = read_data_record_bytes(src, offset)
            records.append((page_id, record_bytes))

    if not_found:
        print(f"\nWarning: {len(not_found):,} page_ids not found in .wikibin")
        if len(not_found) <= 20:
            print(f"  Missing: {not_found}")

    # Sort by page_id so the output index is valid for binary search
    records.sort(key=lambda r: r[0])

    # Step 3: write output .wikibin with the same format as the source
    # Layout: [HEADER 32b][INDEX n*12b][DATA variable]
    index_offset_out   = WIKIBIN_HEADER_SIZE
    data_section_start = index_offset_out + len(records) * INDEX_ENTRY_SIZE

    with open(output_path, 'wb') as dst:
        # Placeholder header — patched at end once layout is known
        write_wikibin_header(dst, header['version'], len(records),
                             index_offset_out, data_section_start)

        # Compute each record's absolute offset in the output data section
        current_offset = data_section_start
        index_entries = []
        for page_id, record_bytes in records:
            index_entries.append((page_id, current_offset))
            current_offset += len(record_bytes)

        # Write index section
        dst.seek(index_offset_out)
        for page_id, offset in tqdm(index_entries, desc="Writing index"):
            dst.write(struct.pack('<I', page_id))
            dst.write(struct.pack('<Q', offset))

        # Write data section
        dst.seek(data_section_start)
        for _, record_bytes in tqdm(records, desc="Writing records"):
            dst.write(record_bytes)

        # Patch header with final counts
        write_wikibin_header(dst, header['version'], len(records),
                             index_offset_out, data_section_start)

    size_mb = output_path.stat().st_size / (1024 ** 2)
    print(f"\n✓ Wrote {len(records):,} records to {output_path} ({size_mb:.1f} MB)")
    return 0


if __name__ == '__main__':
    sys.exit(main())