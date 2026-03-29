# Wikipedia Content Binary Format Specification

## Overview

This binary format stores Wikipedia page content with efficient binary search capabilities on page_id. It provides significant space savings and O(log n) lookup time compared to linear JSONL scanning.

## File Format

### File Extension
- `.wikibin` (Wikipedia binary file)
- Example: `wikipedia_content.wikibin`

### Binary Layout

```
[FILE_HEADER][INDEX_SECTION][DATA_SECTION]
```

## File Header (32 bytes)

| Field               | Size (bytes) | Type                   | Description                    |
|--------------------|--------------|------------------------|--------------------------------|
| Magic Number       | 4            | uint32 (little-endian) | Always `0x57494B49` ("WIKI")   |
| Version            | 4            | uint32 (little-endian) | Format version (currently 1)   |
| Record Count       | 8            | uint64 (little-endian) | Number of Wikipedia pages      |
| Index Offset       | 8            | uint64 (little-endian) | Byte offset to index section  |
| Data Offset        | 8            | uint64 (little-endian) | Byte offset to data section   |

## Index Section

Sorted array of index entries for binary search:

| Field        | Size (bytes) | Type                   | Description                    |
|-------------|--------------|------------------------|--------------------------------|
| Page ID     | 4            | uint32 (little-endian) | Wikipedia page ID              |
| Data Offset | 8            | uint64 (little-endian) | Byte offset to record in data section |

**Total index entry size: 12 bytes per page**

## Data Section

Variable-length records, one per Wikipedia page:

| Field              | Size (bytes)     | Type                   | Description                    |
|-------------------|------------------|------------------------|--------------------------------|
| Page ID           | 4                | uint32 (little-endian) | Wikipedia page ID              |
| Title Length      | 4                | uint32 (little-endian) | Length of title string         |
| Title             | Variable         | UTF-8 string           | Page title                     |
| Content Length    | 4                | uint32 (little-endian) | Length of content string       |
| Content           | Variable         | UTF-8 string           | Page text content              |
| URL Length        | 4                | uint32 (little-endian) | Length of source URL string    |
| URL               | Variable         | UTF-8 string           | Source URL                     |
| Timestamp Length  | 4                | uint32 (little-endian) | Length of timestamp string     |
| Timestamp         | Variable         | UTF-8 string           | Last modification timestamp    |
| Category Count    | 4                | uint32 (little-endian) | Number of categories           |
| Categories        | Variable         | Repeated strings       | Category1_len + Category1 + ... |

### Category Storage Format
For each category:
```
[Category Length (4 bytes)][Category String (UTF-8)]
```

## File Structure Example

```
Offset   | Content
---------|--------
0x0000   | Magic: 0x57494B49 ("WIKI")
0x0004   | Version: 1
0x0008   | Record Count: 1000000
0x0010   | Index Offset: 32
0x0018   | Data Offset: 12000032
0x0020   | Reserved (8 bytes)
0x0020   | Index Entry 1: PageID=1579, Offset=12000032
0x002C   | Index Entry 2: PageID=1580, Offset=12003156
...      | ... (sorted by page_id)
12000032 | Data Record 1: PageID=1579, "Albert Einstein", content...
12003156 | Data Record 2: PageID=1580, "Physics", content...
...      | ...
```

## Performance Characteristics

### Lookup Speed
- **Binary search**: O(log n) to find page_id in index
- **Direct access**: O(1) to read record at known offset
- **Overall**: O(log n) lookup time vs O(n) for JSONL scanning

### Storage Efficiency
- **Index overhead**: 12 bytes per page (small compared to content)
- **No JSON parsing**: Direct binary reads
- **Compressed strings**: No JSON escaping overhead

### Memory Usage
- **Index loading**: Can load entire index into memory for faster searches
- **Streaming**: Can process without loading entire file
- **Cache-friendly**: Sequential data layout

## Binary Search Algorithm

```python
def binary_search_page_id(file, target_page_id, index_offset, record_count):
    left, right = 0, record_count - 1
    
    while left <= right:
        mid = (left + right) // 2
        entry_offset = index_offset + mid * 12  # 12 bytes per index entry
        
        file.seek(entry_offset)
        page_id = struct.unpack('<I', file.read(4))[0]
        data_offset = struct.unpack('<Q', file.read(8))[0]
        
        if page_id == target_page_id:
            return data_offset
        elif page_id < target_page_id:
            left = mid + 1
        else:
            right = mid - 1
    
    return None  # Not found
```

## Migration Benefits

### Current JSONL Issues
- Linear scan through all files: O(n)
- JSON parsing overhead
- Unsorted data requires full scan
- Multiple file I/O operations

### Binary Format Advantages
- Single file with sorted index
- Binary search: O(log n)
- No parsing overhead
- Direct memory mapping possible
- Smaller file size (no JSON overhead)

## Implementation Notes

### Endianness
- All multi-byte integers use little-endian format
- Cross-platform compatibility ensured

### String Encoding
- All strings stored as UTF-8
- Length prefixes enable fast skipping

### Error Handling
- Magic number validation
- Version checking for future compatibility
- Bounds checking on all reads

### Future Extensions
- Compression (per-record or per-section)
- Memory mapping for very large datasets
- Bloom filters for negative lookups
- Partial index loading for memory-constrained systems