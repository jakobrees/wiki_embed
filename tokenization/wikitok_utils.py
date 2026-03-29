#!/usr/bin/env python3
"""
.wikitok File Utilities

Provides tools for:
- Validating .wikitok file integrity
- Converting endianness (if needed for different architectures)
- Inspecting file contents
- Verifying sort order
"""

import struct
import numpy as np
import argparse
from pathlib import Path
from typing import Dict, Optional, List
import sys


class WikiTokReader:
    """Read and validate .wikitok files"""
    
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.file = open(filepath, 'rb')
        self.header = self._read_header()
    
    def _read_header(self) -> Dict:
        """Read and parse file header"""
        self.file.seek(0)
        
        # Read header (64 bytes)
        magic, version = struct.unpack('<II', self.file.read(8))
        record_count, total_tokens = struct.unpack('<QQ', self.file.read(16))
        
        tokenizer_bytes = self.file.read(16)
        tokenizer_name = tokenizer_bytes.decode('utf-8').rstrip('\x00')
        
        max_seq_length = struct.unpack('<I', self.file.read(4))[0]
        self.file.read(20)  # Skip reserved
        
        return {
            'magic': magic,
            'version': version,
            'record_count': record_count,
            'total_tokens': total_tokens,
            'tokenizer': tokenizer_name,
            'max_seq_length': max_seq_length,
            'header_size': 64
        }
    
    def validate_header(self) -> bool:
        """Validate header magic number and version"""
        if self.header['magic'] != 0x544F4B45: # "TOKE"
            print(f"Error: Invalid magic number {self.header['magic']:#x}")
            return False
        if self.header['version'] != 1:
            print(f"Error: Unsupported version {self.header['version']}")
            return False
        return True
    
    def read_record(self, offset: int) -> Optional[Dict]:
        """Read a single record from a specific offset"""
        self.file.seek(offset)
        
        # Read fixed-size header (28 bytes)
        header_data = self.file.read(28)
        if len(header_data) < 28:
            print(f"Error: Truncated header at offset {offset}")
            return None
        
        page_id, chunk_idx, token_len = struct.unpack('<III', header_data[:12])
        is_chunked_int, = struct.unpack('<B', header_data[12:13])
        total_chunks, = struct.unpack('<I', header_data[13:17])
        start_char, end_char = struct.unpack('<II', header_data[17:25])
        
        # --- MODIFICATION ---
        # Changed from <B (1 byte) + 2 reserved
        # to <H (2 bytes) + 1 reserved
        section_count, = struct.unpack('<H', header_data[25:27])
        # self.file.read(1) is implicit (header_data[27])
        # --- END MODIFICATION ---
        
        # Read variable-length token IDs
        # --- MODIFICATION ---
        # Changed from uint16 (2 bytes) to uint32 (4 bytes)
        token_bytes = self.file.read(token_len * 4)
        if len(token_bytes) != token_len * 4:
            print(f"Error: Truncated token data at offset {offset}")
            return None
        token_ids = np.frombuffer(token_bytes, dtype=np.uint32)
        # --- END MODIFICATION ---
        
        # Read variable-length section titles
        sections = []
        for _ in range(section_count):
            try:
                section_len_bytes = self.file.read(2)
                if len(section_len_bytes) < 2:
                     raise IOError("Truncated section length")
                section_len = struct.unpack('<H', section_len_bytes)[0]
                
                section_bytes = self.file.read(section_len)
                if len(section_bytes) < section_len:
                    raise IOError("Truncated section data")
                sections.append(section_bytes.decode('utf-8'))
            except Exception as e:
                print(f"Error reading sections at offset {offset}: {e}")
                return None
        
        return {
            'page_id': page_id,
            'chunk_idx': chunk_idx,
            'token_count': token_len,
            'is_chunked': bool(is_chunked_int),
            'total_chunks': total_chunks,
            'start_char': start_char,
            'end_char': end_char,
            'section_count': section_count,
            'sections': sections,
            'token_ids': token_ids
        }

    def iterate_records(self, num_records: Optional[int] = None) -> iter:
        """Iterate over records in the file"""
        self.file.seek(self.header['header_size'])
        count = 0
        
        while True:
            if num_records is not None and count >= num_records:
                break
            
            offset = self.file.tell()
            
            # Read fixed-size header (28 bytes)
            header_data = self.file.read(28)
            if not header_data:
                break  # EOF
            if len(header_data) < 28:
                print(f"Error: Truncated header at offset {offset}")
                break
            
            token_len, section_count = self._get_variable_lengths(header_data)
            
            record = {
                'offset': offset,
                'header_data': header_data,
                'token_len': token_len,
                'section_count': section_count
            }
            
            # Skip variable-length data
            try:
                self._skip_variable_data(token_len, section_count)
                yield record
                count += 1
            except (IOError, struct.error) as e:
                print(f"Error skipping variable data at offset {offset}: {e}")
                break
                
    def _get_variable_lengths(self, header_data: bytes) -> (int, int):
        """Extract token and section counts from header bytes"""
        token_len = struct.unpack('<I', header_data[8:12])[0]
        # --- MODIFICATION ---
        section_count, = struct.unpack('<H', header_data[25:27])
        # --- END MODIFICATION ---
        return token_len, section_count

    def _skip_variable_data(self, token_len: int, section_count: int):
        """Skip variable-length fields"""
        # --- MODIFICATION ---
        self.file.seek(token_len * 4, 1)  # 4 bytes per token
        # --- END MODIFICATION ---
        
        for _ in range(section_count):
            section_len_bytes = self.file.read(2)
            if len(section_len_bytes) < 2:
                raise IOError("Truncated section length")
            section_len = struct.unpack('<H', section_len_bytes)[0]
            self.file.seek(section_len, 1)

    def sample_records(self, sample_size: int) -> List[Dict]:
        """Sample records from file"""
        # Estimate offsets (approximate)
        file_size = self.file.seek(0, 2)
        avg_record_size = (file_size - self.header['header_size']) / self.header['record_count']
        
        if avg_record_size < 50: # Handle small/test files
             avg_record_size = 50
        
        sampled_records = []
        for i in range(sample_size):
            # Pick a random offset
            max_offset = file_size - avg_record_size * 2 # Avoid EOF
            if max_offset <= self.header['header_size']:
                max_offset = self.header['header_size']
                
            rand_offset = np.random.randint(self.header['header_size'], max_offset)
            
            # Find next valid record (this is imperfect but good enough)
            self.file.seek(rand_offset)
            
            # Read until we find a header (this is a simple sync)
            # This part is tricky and not guaranteed, but let's try
            # A full index is needed for perfect random sampling
            # For validation, let's just read sequentially
            # TODO: Improve random sampling
            pass
        
        # For now, just sample sequentially from start
        self.file.seek(self.header['header_size'])
        for _ in range(sample_size):
            offset = self.file.tell()
            record = self.read_record(offset)
            if record:
                sampled_records.append(record)
            else:
                break # EOF
        
        return sampled_records

    def close(self):
        self.file.close()


def validate_wikitok_file(filepath: str, sample_size: int) -> bool:
    """Validate .wikitok file integrity"""
    print(f"Validating file: {filepath}")
    
    try:
        reader = WikiTokReader(filepath)
        
        # 1. Validate header
        if not reader.validate_header():
            return False
        
        print("✓ Header is valid")
        print(f"  Record count: {reader.header['record_count']:,}")
        print(f"  Total tokens: {reader.header['total_tokens']:,}")
        print(f"  Tokenizer: {reader.header['tokenizer']}")
        print(f"  Max seq len: {reader.header['max_seq_length']:,}")
        
        # 2. Sample and validate records
        print(f"\nSampling {sample_size} records...")
        records = reader.sample_records(sample_size)
        
        if not records:
            print("Error: No records could be read")
            return False
            
        print(f"✓ Read {len(records)} records")
        
        # 3. Check sort order
        last_page_id = -1
        last_chunk_idx = -1
        sort_order_ok = True
        
        for record in records:
            page_id = record['page_id']
            chunk_idx = record['chunk_idx']
            
            if page_id < last_page_id:
                sort_order_ok = False
                print(f"Error: Sort order violation (page_id) {page_id} < {last_page_id}")
                break
            elif page_id == last_page_id and chunk_idx < last_chunk_idx:
                sort_order_ok = False
                print(f"Error: Sort order violation (chunk_idx) {chunk_idx} < {last_chunk_idx}")
                break
            
            last_page_id = page_id
            last_chunk_idx = chunk_idx
        
        if sort_order_ok:
            print("✓ Sort order appears correct in sample")
            
        print("\nValidation complete.")
        return True

    except Exception as e:
        print(f"An error occurred: {e}")
        return False
    finally:
        if 'reader' in locals() and reader:
            reader.close()


def inspect_wikitok_file(filepath: str, num_records: int):
    """Inspect the first N records"""
    print(f"Inspecting first {num_records} records from: {filepath}\n")
    
    try:
        reader = WikiTokReader(filepath)
        if not reader.validate_header():
            return
            
        print(f"--- Header ---")
        print(reader.header)
        print(f"--------------\n")
        
        for i, record_header in enumerate(reader.iterate_records(num_records)):
            offset = record_header['offset']
            record = reader.read_record(offset)
            
            if not record:
                print(f"Error reading record {i+1} at offset {offset}")
                break
                
            print(f"--- Record {i+1} (Offset: {offset}) ---")
            print(f"  Page ID: {record['page_id']}, Chunk: {record['chunk_idx']}")
            print(f"  Token count: {record['token_count']}")
            print(f"  Is chunked: {record['is_chunked']} (Total: {record['total_chunks']})")
            print(f"  Char offset: {record['start_char']} to {record['end_char']}")
            print(f"  Section count: {record['section_count']}")
            print(f"  Sections: {record['sections']}")
            print(f"  Token IDs: {record['token_ids'][:10]}...")
            print()

    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        if 'reader' in locals() and reader:
            reader.close()


def convert_endianness(input_path: str, output_path: str):
    """Convert .wikitok file to opposite endianness"""
    print(f"Converting endianness...")
    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    
    # Determine target endianness (always LE for now)
    # This tool assumes we are converting *to* LE
    # A more robust tool would detect source
    
    try:
        reader = WikiTokReader(input_path)
        
        with open(output_path, 'wb') as f_out:
            # Write header (assuming conversion to LE)
            _write_header_le(f_out, reader.header)
            
            # Iterate and write records
            total_records = reader.header['record_count']
            
            for i, record_header in enumerate(reader.iterate_records()):
                offset = record_header['offset']
                record = reader.read_record(offset)
                
                if not record:
                    print(f"Error reading record at offset {offset}")
                    break
                    
                _write_record_le(f_out, record, record['token_ids'])
                
                if (i + 1) % 10000 == 0:
                    print(f"Processed {i+1}/{total_records} records...", end='\r')
            
            print(f"\nConversion complete. Wrote {total_records} records.")

    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        if 'reader' in locals() and reader:
            reader.close()


def _write_header_le(f, header: Dict):
    """Write header in little-endian format"""
    f.write(struct.pack('<II', header['magic'], header['version']))
    f.write(struct.pack('<QQ', header['record_count'], header['total_tokens']))
    
    tokenizer_bytes = header['tokenizer'].encode('utf-8')[:16]
    tokenizer_bytes = tokenizer_bytes.ljust(16, b'\x00')
    f.write(tokenizer_bytes)
    
    f.write(struct.pack('<I', header['max_seq_length']))
    f.write(b'\x00' * 20)  # Reserved


def _write_record_le(f, record: Dict, token_ids: np.ndarray):
    """Write a single record in little-endian format"""
    # Record header (28 bytes fixed)
    f.write(struct.pack('<III', 
                       record['page_id'],
                       record['chunk_idx'],
                       record['token_count'])) # token_len
    
    f.write(struct.pack('<B', int(record['is_chunked'])))
    f.write(struct.pack('<I', record['total_chunks']))
    f.write(struct.pack('<II', record['start_char'], record['end_char']))
    
    # --- MODIFICATION ---
    f.write(struct.pack('<H', record['section_count'])) # 2 bytes
    f.write(b'\x00' * 1)  # 1 byte reserved
    # --- END MODIFICATION ---
    
    # Token IDs (variable length)
    # --- MODIFICATION ---
    f.write(token_ids.astype(np.uint32).tobytes())
    # --- END MODIFICATION ---
    
    # Section titles (variable length)
    for section in record['sections']:
        section_bytes = section.encode('utf-8')
        f.write(struct.pack('<H', len(section_bytes)))
        f.write(section_bytes)


def main():
    parser = argparse.ArgumentParser(description='Wikipedia .wikitok file utilities')
    subparsers = parser.add_subparsers(dest='command', help='Command to run', required=True)
    
    # Validate command
    validate_parser = subparsers.add_parser('validate', help='Validate file')
    validate_parser.add_argument('filepath', help='.wikitok file to validate')
    validate_parser.add_argument('--sample-size', type=int, default=100,
                                help='Number of records to sample (default: 100)')
    
    # Inspect command
    inspect_parser = subparsers.add_parser('inspect', help='Inspect file contents')
    inspect_parser.add_argument('filepath', help='.wikitok file to inspect')
    inspect_parser.add_argument('-n', '--num-records', type=int, default=10,
                               help='Number of records to show (default: 10)')
    
    # Convert command
    convert_parser = subparsers.add_parser('convert', help='Convert endianness (Not fully implemented)')
    convert_parser.add_argument('input', help='Input .wikitok file')
    convert_parser.add_argument('output', help='Output .wikitok file')
    
    args = parser.parse_args()
    
    if args.command == 'validate':
        success = validate_wikitok_file(args.filepath, args.sample_size)
        return 0 if success else 1
    
    elif args.command == 'inspect':
        inspect_wikitok_file(args.filepath, args.num_records)
        return 0
    
    elif args.command == 'convert':
        print("Note: Endianness conversion is experimental.")
        convert_endianness(args.input, args.output)
        return 0

if __name__ == "__main__":
    sys.exit(main())