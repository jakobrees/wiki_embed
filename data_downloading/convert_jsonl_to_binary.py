#!/usr/bin/env python3

import json
import struct
import os
import glob
import time
import tempfile
import heapq
from typing import List, Dict, Tuple, Iterator

class WikipediaRecord:
	def __init__(self, page_id: int, title: str, text_content: str, 
				 source_url: str, timestamp: str, categories: List[str]):
		self.page_id = page_id
		self.title = title
		self.text_content = text_content
		self.source_url = source_url
		self.timestamp = timestamp
		self.categories = categories

	def serialize(self) -> bytes:
		"""Serialize record to binary format"""
		data = bytearray()
		
		# Page ID
		data.extend(struct.pack('<I', self.page_id))
		
		# Title
		title_bytes = self.title.encode('utf-8')
		data.extend(struct.pack('<I', len(title_bytes)))
		data.extend(title_bytes)
		
		# Content
		content_bytes = self.text_content.encode('utf-8')
		data.extend(struct.pack('<I', len(content_bytes)))
		data.extend(content_bytes)
		
		# URL
		url_bytes = self.source_url.encode('utf-8')
		data.extend(struct.pack('<I', len(url_bytes)))
		data.extend(url_bytes)
		
		# Timestamp
		timestamp_bytes = self.timestamp.encode('utf-8')
		data.extend(struct.pack('<I', len(timestamp_bytes)))
		data.extend(timestamp_bytes)
		
		# Categories
		data.extend(struct.pack('<I', len(self.categories)))
		for category in self.categories:
			cat_bytes = category.encode('utf-8')
			data.extend(struct.pack('<I', len(cat_bytes)))
			data.extend(cat_bytes)
		
		return bytes(data)

	@classmethod
	def deserialize(cls, data: bytes, offset: int = 0):
		"""Deserialize record from binary format, returns (record, bytes_consumed)"""
		pos = offset
		
		# Page ID
		page_id = struct.unpack('<I', data[pos:pos+4])[0]
		pos += 4
		
		# Title
		title_len = struct.unpack('<I', data[pos:pos+4])[0]
		pos += 4
		title = data[pos:pos+title_len].decode('utf-8')
		pos += title_len
		
		# Content
		content_len = struct.unpack('<I', data[pos:pos+4])[0]
		pos += 4
		content = data[pos:pos+content_len].decode('utf-8')
		pos += content_len
		
		# URL
		url_len = struct.unpack('<I', data[pos:pos+4])[0]
		pos += 4
		url = data[pos:pos+url_len].decode('utf-8')
		pos += url_len
		
		# Timestamp
		timestamp_len = struct.unpack('<I', data[pos:pos+4])[0]
		pos += 4
		timestamp = data[pos:pos+timestamp_len].decode('utf-8')
		pos += timestamp_len
		
		# Categories
		cat_count = struct.unpack('<I', data[pos:pos+4])[0]
		pos += 4
		categories = []
		for _ in range(cat_count):
			cat_len = struct.unpack('<I', data[pos:pos+4])[0]
			pos += 4
			category = data[pos:pos+cat_len].decode('utf-8')
			pos += cat_len
			categories.append(category)
		
		record = cls(page_id, title, content, url, timestamp, categories)
		return record, pos - offset

def estimate_memory_usage() -> int:
	"""Estimate available memory and return safe chunk size"""
	try:
		import psutil
		available_gb = psutil.virtual_memory().available / (1024**3)
		print(f"Available memory: {available_gb:.1f} GB")
		
		# Use at most 25% of available memory for chunk processing
		safe_gb = available_gb * 0.25
		
		# Estimate ~3KB average per record (conservative)
		# This gives us a safe chunk size
		chunk_size = int(safe_gb * 1024 * 1024 * 1024 / 3000)
		
	except ImportError:
		print("psutil not available, using conservative defaults")
		chunk_size = 200000  # Conservative default for 20GB systems
	
	# Ensure reasonable bounds
	chunk_size = max(50000, min(chunk_size, 500000))
	print(f"Using chunk size: {chunk_size:,} records")
	return chunk_size

def read_jsonl_chunk(jsonl_files: List[str], chunk_size: int) -> Iterator[List[WikipediaRecord]]:
	"""Generator that yields chunks of records from JSONL files"""
	current_chunk = []
	total_processed = 0
	
	for i, jsonl_file in enumerate(jsonl_files):
		print(f"Processing file {i+1}/{len(jsonl_files)}: {os.path.basename(jsonl_file)}")
		
		try:
			with open(jsonl_file, 'r', encoding='utf-8') as f:
				for line_num, line in enumerate(f, 1):
					line = line.strip()
					if not line:
						continue
					
					try:
						data = json.loads(line)
						record = WikipediaRecord(
							page_id=data['page_id'],
							title=data['title'],
							text_content=data['text_content'],
							source_url=data['source_url'],
							timestamp=data['timestamp'],
							categories=data.get('categories', [])
						)
						current_chunk.append(record)
						total_processed += 1
						
						# Yield chunk when it's full
						if len(current_chunk) >= chunk_size:
							print(f"  Yielding chunk of {len(current_chunk):,} records (total: {total_processed:,})")
							yield current_chunk
							current_chunk = []
						
						if total_processed % 100000 == 0:
							print(f"  Processed {total_processed:,} records so far...")
						
					except (json.JSONDecodeError, KeyError) as e:
						if line_num <= 10:  # Only show first few errors
							print(f"  Warning: Error in {jsonl_file} line {line_num}: {e}")
						continue
		
		except Exception as e:
			print(f"  Error reading {jsonl_file}: {e}")
			continue
	
	# Yield final chunk if it has records
	if current_chunk:
		print(f"  Yielding final chunk of {len(current_chunk):,} records (total: {total_processed:,})")
		yield current_chunk

def create_sorted_temp_files(jsonl_dir: str, temp_dir: str, chunk_size: int) -> List[str]:
	"""Create sorted temporary files from JSONL input"""
	print(f"Creating sorted temporary files in: {temp_dir}")
	
	# Find all JSONL files
	jsonl_pattern = os.path.join(jsonl_dir, "*.jsonl")
	jsonl_files = glob.glob(jsonl_pattern)
	
	if not jsonl_files:
		raise ValueError(f"No .jsonl files found in {jsonl_dir}")
	
	print(f"Found {len(jsonl_files)} JSONL files")
	
	temp_files = []
	chunk_num = 0
	
	# Process chunks and create sorted temp files
	for chunk in read_jsonl_chunk(jsonl_files, chunk_size):
		chunk_num += 1
		print(f"Sorting chunk {chunk_num} ({len(chunk):,} records)...")
		
		# Sort chunk by page_id
		chunk.sort(key=lambda r: r.page_id)
		
		# Write sorted chunk to temporary file
		temp_file_path = os.path.join(temp_dir, f"sorted_chunk_{chunk_num:04d}.tmp")
		with open(temp_file_path, 'wb') as f:
			# Write number of records in this chunk
			f.write(struct.pack('<Q', len(chunk)))
			
			# Write each serialized record
			for record in chunk:
				serialized = record.serialize()
				f.write(struct.pack('<Q', len(serialized)))  # Record length
				f.write(serialized)
		
		temp_files.append(temp_file_path)
		print(f"Wrote sorted chunk to: {os.path.basename(temp_file_path)}")
		
		# Clear chunk from memory
		del chunk
	
	print(f"Created {len(temp_files)} sorted temporary files")
	return temp_files

def read_temp_file_records(temp_file_path: str) -> Iterator[WikipediaRecord]:
	"""Generator to read records from a temporary file"""
	with open(temp_file_path, 'rb') as f:
		# Read number of records
		record_count = struct.unpack('<Q', f.read(8))[0]
		
		for _ in range(record_count):
			# Read record length
			record_len = struct.unpack('<Q', f.read(8))[0]
			
			# Read and deserialize record
			record_data = f.read(record_len)
			record, _ = WikipediaRecord.deserialize(record_data)
			yield record

def merge_sorted_files(temp_files: List[str], output_file: str):
	"""Merge sorted temporary files into final binary format"""
	print(f"Merging {len(temp_files)} sorted files into: {output_file}")
	
	HEADER_SIZE = 32
	INDEX_ENTRY_SIZE = 12
	
	# First pass: count total records to determine final layout
	print("Counting total records...")
	total_records = 0
	for temp_file in temp_files:
		with open(temp_file, 'rb') as f:
			record_count = struct.unpack('<Q', f.read(8))[0]
			total_records += record_count
	
	# Calculate final file layout
	index_offset = HEADER_SIZE
	index_size = total_records * INDEX_ENTRY_SIZE
	data_offset = index_offset + index_size
	
	print(f"Total records: {total_records:,}")
	print(f"Index offset: {index_offset}")
	print(f"Index size: {index_size:,} bytes")
	print(f"Data offset: {data_offset:,}")
	
	# Second pass: write the file in correct order
	print("Writing binary file...")
	
	with open(output_file, 'wb') as f:
		# Write header
		f.write(struct.pack('<I', 0x57494B49))     # Magic "WIKI"
		f.write(struct.pack('<I', 1))              # Version
		f.write(struct.pack('<Q', total_records))  # Record count
		f.write(struct.pack('<Q', index_offset))   # Index offset
		f.write(struct.pack('<Q', data_offset))    # Data offset
		
		# Reserve space for index (write zeros for now)
		f.write(b'\x00' * index_size)
		
		# Verify we're at the data offset
		assert f.tell() == data_offset, f"File position {f.tell()} != expected data offset {data_offset}"
		
		# Initialize heap for merging and collect index entries
		heap = []
		iterators = {}
		index_entries = []
		
		for i, temp_file in enumerate(temp_files):
			iterator = read_temp_file_records(temp_file)
			try:
				first_record = next(iterator)
				iterators[i] = iterator
				heapq.heappush(heap, (first_record.page_id, i, first_record))
			except StopIteration:
				pass
		
		# Write data records and collect index entries
		records_written = 0
		last_page_id = -1
		
		while heap:
			page_id, file_idx, record = heapq.heappop(heap)
			
			# Skip duplicates
			if page_id != last_page_id:
				current_pos = f.tell()
				
				# Serialize and write record
				serialized_data = record.serialize()
				f.write(serialized_data)
				
				# Store index entry (offset relative to data section start)
				relative_offset = current_pos - data_offset
				index_entries.append((page_id, relative_offset))
				
				records_written += 1
				last_page_id = page_id
				
				if records_written % 100000 == 0:
					print(f"  Wrote {records_written:,} records...")
			
			# Get next record from this file
			try:
				next_record = next(iterators[file_idx])
				heapq.heappush(heap, (next_record.page_id, file_idx, next_record))
			except StopIteration:
				del iterators[file_idx]
		
		print(f"Total unique records written: {records_written:,}")
		
		# Verify we have the expected number of records
		if records_written != total_records:
			print(f"WARNING: Expected {total_records} records, but wrote {records_written}")
		
		# Now write the index at the correct location
		print("Writing index...")
		f.seek(index_offset)
		
		for i, (page_id, relative_offset) in enumerate(index_entries):
			# Convert relative offset back to absolute offset in file
			absolute_offset = data_offset + relative_offset
			
			f.write(struct.pack('<I', page_id))
			f.write(struct.pack('<Q', absolute_offset))
			
			if (i + 1) % 100000 == 0:
				print(f"    Wrote index for {i + 1:,}/{len(index_entries):,} records...")
	
	file_size = os.path.getsize(output_file)
	print(f"Binary file created: {output_file}")
	print(f"File size: {file_size:,} bytes ({file_size / (1024**3):.2f} GB)")
	print(f"Records written: {records_written:,}")
	print(f"Index entries: {len(index_entries):,}")

def verify_binary_file(binary_file: str, sample_size: int = 100):
	"""Verify the binary file can be read correctly"""
	print(f"Verifying binary file: {binary_file}")
	
	file_size = os.path.getsize(binary_file)
	print(f"  File size: {file_size:,} bytes")
	
	with open(binary_file, 'rb') as f:
		# Read header
		try:
			magic = struct.unpack('<I', f.read(4))[0]
			version = struct.unpack('<I', f.read(4))[0]
			record_count = struct.unpack('<Q', f.read(8))[0]
			index_offset = struct.unpack('<Q', f.read(8))[0]
			data_offset = struct.unpack('<Q', f.read(8))[0]
		except struct.error as e:
			print(f"ERROR reading header: {e}")
			return False
		
		print(f"  Magic: 0x{magic:08X} ({'WIKI' if magic == 0x57494B49 else 'INVALID'})")
		print(f"  Version: {version}")
		print(f"  Record count: {record_count:,}")
		print(f"  Index offset: {index_offset}")
		print(f"  Data offset: {data_offset}")
		
		if magic != 0x57494B49:
			print("ERROR: Invalid magic number!")
			return False
		
		# Verify file structure
		expected_index_size = record_count * 12
		expected_data_offset = index_offset + expected_index_size
		
		print(f"  Expected index size: {expected_index_size:,} bytes")
		print(f"  Expected data offset: {expected_data_offset:,}")
		
		if data_offset != expected_data_offset:
			print(f"ERROR: Data offset mismatch! Expected {expected_data_offset}, got {data_offset}")
			return False
		
		if file_size < data_offset:
			print(f"ERROR: File too small! Data section should start at {data_offset}")
			return False
		
		# Test reading a few records (first few and last few)
		test_indices = list(range(min(5, record_count)))  # First 5
		if record_count > 10:
			test_indices.extend(range(max(5, record_count - 5), record_count))  # Last 5
		
		print(f"Testing {len(test_indices)} records...")
		
		for i, test_idx in enumerate(test_indices):
			try:
				# Read index entry
				index_entry_offset = index_offset + test_idx * 12
				f.seek(index_entry_offset)
				
				page_id = struct.unpack('<I', f.read(4))[0]
				record_offset = struct.unpack('<Q', f.read(8))[0]
				
				# Verify record offset is reasonable
				if record_offset < data_offset:
					print(f"ERROR: Record offset {record_offset} before data section at {data_offset} (index {test_idx})")
					return False
				
				if record_offset >= file_size:
					print(f"ERROR: Record offset {record_offset} beyond file size {file_size} (index {test_idx})")
					return False
				
				# Read and verify the record
				f.seek(record_offset)
				
				# Read page ID from record
				stored_page_id = struct.unpack('<I', f.read(4))[0]
				if page_id != stored_page_id:
					print(f"ERROR: Page ID mismatch at index {test_idx}: index={page_id}, record={stored_page_id}")
					return False
				
				# Read title length and verify it's reasonable
				title_len = struct.unpack('<I', f.read(4))[0]
				if title_len > 1000000:  # 1MB title is unreasonable
					print(f"ERROR: Unreasonable title length {title_len} at index {test_idx}")
					return False
				
				# Check if title extends beyond file
				if record_offset + 8 + title_len > file_size:
					print(f"ERROR: Title extends beyond file end at index {test_idx}")
					return False
				
				# Read and decode title
				title_data = f.read(title_len)
				if len(title_data) != title_len:
					print(f"ERROR: Could not read full title at index {test_idx}")
					return False
				
				try:
					title = title_data.decode('utf-8')
				except UnicodeDecodeError:
					print(f"ERROR: Invalid UTF-8 in title at index {test_idx}")
					return False
				
				if i < 3:  # Show first few examples
					print(f"    Record {test_idx}: Page ID {page_id}, Title: '{title[:50]}{'...' if len(title) > 50 else ''}'")
				
			except Exception as e:
				print(f"ERROR reading record at index {test_idx}: {e}")
				return False
		
		# Verify index is sorted
		print("Verifying index is sorted...")
		prev_page_id = -1
		for i in range(0, min(1000, record_count)):  # Check first 1000 entries
			f.seek(index_offset + i * 12)
			page_id = struct.unpack('<I', f.read(4))[0]
			if page_id <= prev_page_id:
				print(f"ERROR: Index not sorted at position {i}: {prev_page_id} -> {page_id}")
				return False
			prev_page_id = page_id
	
	print("Verification completed successfully!")
	return True

def main():
	import argparse
	
	parser = argparse.ArgumentParser(description='Convert Wikipedia JSONL files to efficient binary format (memory-efficient)')
	parser.add_argument('jsonl_dir', help='Directory containing .jsonl files')
	parser.add_argument('-o', '--output', default='wikipedia_content.wikibin', 
					   help='Output binary file (default: wikipedia_content.wikibin)')
	parser.add_argument('--verify', action='store_true', 
					   help='Verify the output file after creation')
	parser.add_argument('--chunk-size', type=int, 
					   help='Records per chunk (auto-detected if not specified)')
	parser.add_argument('--temp-dir', 
					   help='Temporary directory for sorting (default: system temp)')
	
	args = parser.parse_args()
	
	start_time = time.time()
	
	# Determine chunk size
	chunk_size = args.chunk_size if args.chunk_size else estimate_memory_usage()
	
	# Create temporary directory
	if args.temp_dir:
		temp_dir = args.temp_dir
		os.makedirs(temp_dir, exist_ok=True)
	else:
		temp_dir = tempfile.mkdtemp(prefix='wiki_convert_')
	
	print(f"Using temporary directory: {temp_dir}")
	
	try:
		# Step 1: Create sorted temporary files
		temp_files = create_sorted_temp_files(args.jsonl_dir, temp_dir, chunk_size)
		
		if not temp_files:
			print("No records found. Exiting.")
			return
		
		# Step 2: Merge sorted files into binary format
		merge_sorted_files(temp_files, args.output)
		
		# Step 3: Verify if requested
		if args.verify:
			verify_binary_file(args.output)
		
		# Cleanup temporary files
		print("Cleaning up temporary files...")
		for temp_file in temp_files:
			try:
				os.remove(temp_file)
			except OSError:
				pass
		
		if not args.temp_dir:  # Only remove if we created it
			try:
				os.rmdir(temp_dir)
			except OSError:
				pass
		
		total_elapsed = time.time() - start_time
		print(f"\nConversion completed in {total_elapsed:.2f}s")
		
	except Exception as e:
		print(f"Error: {e}")
		import traceback
		traceback.print_exc()
		
		# Cleanup on error
		if temp_dir and not args.temp_dir:
			try:
				import shutil
				shutil.rmtree(temp_dir)
			except:
				pass

if __name__ == "__main__":
	main()