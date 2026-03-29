import bz2
import json
import re
from lxml import etree # Using lxml for robust XML parsing
import mwparserfromhell # For parsing MediaWiki wikitext
from urllib.parse import quote as url_quote
import multiprocessing
import requests # For downloading files
import os
import sys
import time

# --- Configuration from previous script ---
MW_NAMESPACE_URI_STR = "http://www.mediawiki.org/xml/export-0.11/"
PAGE_TAG_CLARK = f"{{{MW_NAMESPACE_URI_STR}}}page"
TITLE_TAG_CLARK = f"{{{MW_NAMESPACE_URI_STR}}}title"
NS_TAG_CLARK = f"{{{MW_NAMESPACE_URI_STR}}}ns"
ID_TAG_CLARK = f"{{{MW_NAMESPACE_URI_STR}}}id" # Page ID
REDIRECT_TAG_CLARK = f"{{{MW_NAMESPACE_URI_STR}}}redirect"
REVISION_TAG_CLARK = f"{{{MW_NAMESPACE_URI_STR}}}revision"
TIMESTAMP_TAG_CLARK = f"{{{MW_NAMESPACE_URI_STR}}}timestamp"
TEXT_TAG_CLARK = f"{{{MW_NAMESPACE_URI_STR}}}text"

STOP_SECTION_HEADER_TEXTS = [
	"see also", "references", "external links", "bibliography", "notes",
	"other", "further reading", "citations", "general and cited sources",
	"primary sources", "secondary sources", "sources"
]
SECTION_HEADER_REGEX = re.compile(r"^\s*(={2,6})\s*(.+?)\s*(\1)\s*$", re.MULTILINE | re.IGNORECASE)
MIN_CONTENT_LENGTH = 50
# --- End Configuration ---

# --- Helper Functions from previous script (wikitext processing, URL construction) ---
def construct_wiki_url(title, base_url="https://en.wikipedia.org/wiki/"):
	return base_url + url_quote(title.replace(" ", "_"))

def clean_section_header_text(header_text):
	return header_text.strip().lower()

def process_page_content_worker(page_data_tuple):
	page_id, title, wikitext, timestamp = page_data_tuple
	
	# First: Parse the FULL wikitext to extract categories (like original)
	try:
		parsed_wikitext_full = mwparserfromhell.parse(wikitext)
	except Exception: # Catching broad exception from mwparserfromhell
		# print(f"WARNING: mwparserfromhell failed for page '{title}' (ID: {page_id})") # Can be noisy
		return None

	# Extract categories from FULL wikitext (before any truncation)
	categories = []
	try:
		for cat_link in parsed_wikitext_full.filter_wikilinks():
			if str(cat_link.title).strip().lower().startswith("category:"):
				cat_name = str(cat_link.title)[len("category:"):].strip()
				if cat_name:
					categories.append(cat_name)
	except Exception:
		# print(f"WARNING: Could not parse categories for page '{title}' (ID: {page_id})") # Can be noisy
		pass

	# FIXED: Find stop sections in RAW wikitext BEFORE content processing
	lines = wikitext.splitlines()
	stop_line_index = None
	
	for i, line in enumerate(lines):
		match = SECTION_HEADER_REGEX.match(line)
		if match:
			header_content_text = clean_section_header_text(match.group(2))
			if header_content_text in STOP_SECTION_HEADER_TEXTS:
				stop_line_index = i
				break
	
	# Truncate wikitext at the stop section (if found) for content processing
	if stop_line_index is not None:
		truncated_wikitext = "\n".join(lines[:stop_line_index])
	else:
		truncated_wikitext = wikitext
	
	# Parse the truncated wikitext for content processing
	try:
		parsed_wikitext_truncated = mwparserfromhell.parse(truncated_wikitext)
	except Exception:
		return None

	# FIXED: Now convert to plain text while preserving section headers
	processed_text_content = preserve_section_headers_in_wikitext(parsed_wikitext_truncated)

	if not processed_text_content or len(processed_text_content) < MIN_CONTENT_LENGTH:
		return None

	return {
		"page_id": page_id,
		"title": title,
		"text_content": processed_text_content,
		"source_url": construct_wiki_url(title),
		"timestamp": timestamp,
		"categories": categories if categories else []
	}

def preserve_section_headers_in_wikitext(parsed_wikitext):
	"""
	Convert wikitext to plain text while preserving section headers.
	This maintains the content structure needed for section-aware chunking.
	"""
	# Get the original wikitext as string
	wikitext_str = str(parsed_wikitext)
	
	# Find all section headers before stripping code
	section_headers = []
	for match in SECTION_HEADER_REGEX.finditer(wikitext_str):
		section_headers.append({
			'start': match.start(),
			'end': match.end(),
			'full_match': match.group(0),
			'level': len(match.group(1)),  # Number of = signs
			'title': match.group(2).strip()
		})
	
	# Strip the wikitext markup to get clean text
	plain_text = parsed_wikitext.strip_code().strip()
	
	# If no section headers, just return the plain text
	if not section_headers:
		return plain_text
	
	# Strategy: Insert section headers at logical positions in the plain text
	# We'll use a simple heuristic - look for paragraph breaks near where sections should be
	
	lines = plain_text.split('\n')
	result_lines = []
	
	# Estimate character positions in the stripped text vs original
	# This is approximate since strip_code() removes varying amounts of markup
	original_length = len(wikitext_str)
	plain_length = len(plain_text)
	position_ratio = plain_length / original_length if original_length > 0 else 1
	
	current_header_idx = 0
	accumulated_length = 0
	
	for line_idx, line in enumerate(lines):
		# Check if we should insert a section header before this line
		while (current_header_idx < len(section_headers)):
			header = section_headers[current_header_idx]
			# Estimate where this header should appear in the plain text
			estimated_position = int(header['start'] * position_ratio)
			
			if accumulated_length >= estimated_position:
				# Insert the section header
				equals_signs = '=' * header['level']
				section_line = f"{equals_signs} {header['title']} {equals_signs}"
				result_lines.append(section_line)
				current_header_idx += 1
			else:
				break
		
		result_lines.append(line)
		accumulated_length += len(line) + 1  # +1 for newline
	
	# Add any remaining headers at the end
	while current_header_idx < len(section_headers):
		header = section_headers[current_header_idx]
		equals_signs = '=' * header['level']
		section_line = f"{equals_signs} {header['title']} {equals_signs}"
		result_lines.append(section_line)
		current_header_idx += 1
	
	return '\n'.join(result_lines)

def generate_raw_page_data_from_xml(page_element):
	title_elem = page_element.find(TITLE_TAG_CLARK)
	ns_elem = page_element.find(NS_TAG_CLARK)
	page_id_elem = page_element.find(ID_TAG_CLARK)
	redirect_elem = page_element.find(REDIRECT_TAG_CLARK)
	revision_elem = page_element.find(REVISION_TAG_CLARK)

	if redirect_elem is not None and redirect_elem.get("title"): return None
	if ns_elem is None or ns_elem.text != "0": return None
	if not all([title_elem is not None, title_elem.text, page_id_elem is not None, page_id_elem.text, revision_elem is not None]): return None

	timestamp_elem = revision_elem.find(TIMESTAMP_TAG_CLARK)
	text_elem = revision_elem.find(TEXT_TAG_CLARK)
	if not all([timestamp_elem is not None, timestamp_elem.text, text_elem is not None, text_elem.text is not None]): return None
		
	return (int(page_id_elem.text), title_elem.text, text_elem.text, timestamp_elem.text)

def page_element_iterator(bz2_filepath, file_index_for_debug=0):
	total_pages_encountered_by_iterator = 0
	print(f"DEBUG (XML Read - File {file_index_for_debug}): Starting to iterate XML elements...")
	try:
		with bz2.open(bz2_filepath, "rb") as bz2file:
			context = etree.iterparse(bz2file, events=("end",), tag=PAGE_TAG_CLARK)
			for event, page_element in context:
				total_pages_encountered_by_iterator += 1
				raw_data_tuple = generate_raw_page_data_from_xml(page_element)
				if raw_data_tuple:
					yield raw_data_tuple
				
				page_element.clear()
				while page_element.getprevious() is not None: del page_element.getparent()[0]
				
				if total_pages_encountered_by_iterator % 20000 == 0:
					print(f"PROGRESS (XML Read - File {file_index_for_debug}): Encountered {total_pages_encountered_by_iterator} <page> tags...")
			del context
	except EOFError:
		print(f"DEBUG (XML Read - File {file_index_for_debug}): Reached end of BZ2 stream after {total_pages_encountered_by_iterator} pages.")
	except Exception as e:
		print(f"FATAL ERROR during XML reading/iteration (File {file_index_for_debug}): {e}")
		import traceback; traceback.print_exc(); raise
	print(f"DEBUG (XML Read - File {file_index_for_debug}): Finished iterating XML. Total pages yielded for processing: (approx) {total_pages_encountered_by_iterator}")


def process_single_dump_file_mp(bz2_filepath, output_jsonl_filepath, num_processes=None, file_index_for_debug=0):
	print(f"--- Starting to process dump file #{file_index_for_debug}: {os.path.basename(bz2_filepath)} ---")
	print(f"Output will be: {output_jsonl_filepath}")

	processed_article_count = 0
	skipped_in_worker_count = 0
	items_submitted_to_pool = 0

	if num_processes is None: num_processes = multiprocessing.cpu_count()
	print(f"Using {num_processes} worker processes for file #{file_index_for_debug}.")

	# IMPORTANT: Open in 'w' mode to create a new file for each dump, not 'a'
	with open(output_jsonl_filepath, "w", encoding="utf-8") as outfile:
		with multiprocessing.Pool(processes=num_processes) as pool:
			chunksize = max(1, min(100, (2000 // num_processes))) # Adjusted chunksize
			
			# Create iterator specific to this file
			current_file_page_iterator = page_element_iterator(bz2_filepath, file_index_for_debug)
			results_iterator = pool.imap_unordered(process_page_content_worker, 
												   current_file_page_iterator, 
												   chunksize=chunksize)
			
			print(f"INFO (File {file_index_for_debug}): Submitting page data to worker pool...")
			for result_dict in results_iterator:
				items_submitted_to_pool += 1 # This counts items actually processed by pool from iterator
				if result_dict:
					outfile.write(json.dumps(result_dict) + "\n")
					processed_article_count += 1
					if processed_article_count % 500 == 0: # Adjusted progress print
						print(f"INFO (File {file_index_for_debug} Processed): {processed_article_count} articles written. Last: '{result_dict['title']}'")
				else:
					skipped_in_worker_count += 1
				
				if items_submitted_to_pool % 10000 == 0:
					print(f"PROGRESS (File {file_index_for_debug} Pool): ~{items_submitted_to_pool} pages processed by workers. Articles written: {processed_article_count}.")

	print(f"--- Finished processing file #{file_index_for_debug}: {os.path.basename(bz2_filepath)} ---")
	print(f"  Articles written: {processed_article_count}")
	print(f"  Pages skipped by worker (short content, wikitext parse errors): {skipped_in_worker_count}")
	print(f"  Output saved to: {output_jsonl_filepath}")
	return True # Indicate success

# --- New Download Function ---
def download_file(url, local_filename):
	print(f"Attempting to download: {url} to {local_filename}")
	try:
		with requests.get(url, stream=True, timeout=30) as r: # Added timeout
			r.raise_for_status() # Will raise an HTTPError if the HTTP request returned an unsuccessful status code
			total_size = int(r.headers.get('content-length', 0))
			downloaded_size = 0
			start_time = time.time()
			
			with open(local_filename, 'wb') as f:
				for chunk in r.iter_content(chunk_size=8192*4): # Increased chunk size
					f.write(chunk)
					downloaded_size += len(chunk)
					# Progress indication
					done = int(50 * downloaded_size / total_size) if total_size > 0 else 0
					elapsed_time = time.time() - start_time
					speed = (downloaded_size / (1024 * 1024) / elapsed_time) if elapsed_time > 0 else 0
					percent_done = (downloaded_size / total_size * 100) if total_size > 0 else 0
					
					sys.stdout.write(f"\r[{'=' * done}{' ' * (50-done)}] {percent_done:.2f}% ({downloaded_size/1024/1024:.2f}MB / {total_size/1024/1024:.2f}MB) {speed:.2f} MB/s")
					sys.stdout.flush()
			sys.stdout.write("\nDownload complete.\n")
		return True
	except requests.exceptions.RequestException as e:
		print(f"\nError downloading {url}: {e}")
		return False
	except Exception as e:
		print(f"\nAn unexpected error occurred during download of {url}: {e}")
		return False

# --- Main Orchestration Logic ---
def main():
	base_url = "https://dumps.wikimedia.org/enwiki/20251101/enwiki-20251101-pages-articles-"
	
	file_list_text = """
	multistream1.xml-p1p41242.bz2
	multistream2.xml-p41243p151573.bz2
	multistream3.xml-p151574p311329.bz2
	multistream4.xml-p311330p558391.bz2
	multistream5.xml-p558392p958045.bz2
	multistream6.xml-p958046p1483661.bz2
	multistream7.xml-p1483662p2134111.bz2
	multistream8.xml-p2134112p2936260.bz2
	multistream9.xml-p2936261p4045402.bz2
	multistream10.xml-p4045403p5399366.bz2
	multistream11.xml-p5399367p6899366.bz2
	multistream11.xml-p6899367p7054859.bz2
	multistream12.xml-p7054860p8554859.bz2
	multistream12.xml-p8554860p9172788.bz2
	multistream13.xml-p9172789p10672788.bz2
	multistream13.xml-p10672789p11659682.bz2
	multistream14.xml-p11659683p13159682.bz2
	multistream14.xml-p13159683p14324602.bz2
	multistream15.xml-p14324603p15824602.bz2
	multistream15.xml-p15824603p17324602.bz2
	multistream15.xml-p17324603p17460152.bz2
	multistream16.xml-p17460153p18960152.bz2
	multistream16.xml-p18960153p20460152.bz2
	multistream16.xml-p20460153p20570392.bz2
	multistream17.xml-p20570393p22070392.bz2
	multistream17.xml-p22070393p23570392.bz2
	multistream17.xml-p23570393p23716197.bz2
	multistream18.xml-p23716198p25216197.bz2
	multistream18.xml-p25216198p26716197.bz2
	multistream18.xml-p26716198p27121850.bz2
	multistream19.xml-p27121851p28621850.bz2
	multistream19.xml-p28621851p30121850.bz2
	multistream19.xml-p30121851p31308442.bz2
	multistream20.xml-p31308443p32808442.bz2
	multistream20.xml-p32808443p34308442.bz2
	multistream20.xml-p34308443p35522432.bz2
	multistream21.xml-p35522433p37022432.bz2
	multistream21.xml-p37022433p38522432.bz2
	multistream21.xml-p38522433p39996245.bz2
	multistream22.xml-p39996246p41496245.bz2
	multistream22.xml-p41496246p42996245.bz2
	multistream22.xml-p42996246p44496245.bz2
	multistream22.xml-p44496246p44788941.bz2
	multistream23.xml-p44788942p46288941.bz2
	multistream23.xml-p46288942p47788941.bz2
	multistream23.xml-p47788942p49288941.bz2
	multistream23.xml-p49288942p50564553.bz2
	multistream24.xml-p50564554p52064553.bz2
	multistream24.xml-p52064554p53564553.bz2
	multistream24.xml-p53564554p55064553.bz2
	multistream24.xml-p55064554p56564553.bz2
	multistream24.xml-p56564554p57025655.bz2
	multistream25.xml-p57025656p58525655.bz2
	multistream25.xml-p58525656p60025655.bz2
	multistream25.xml-p60025656p61525655.bz2
	multistream25.xml-p61525656p62585850.bz2
	multistream26.xml-p62585851p63975909.bz2
	multistream27.xml-p63975910p65475909.bz2
	multistream27.xml-p65475910p66975909.bz2
	multistream27.xml-p66975910p68475909.bz2
	multistream27.xml-p68475910p69975909.bz2
	multistream27.xml-p69975910p71475909.bz2
	multistream27.xml-p71475910p72975909.bz2
	multistream27.xml-p72975910p74475909.bz2
	multistream27.xml-p74475910p75975909.bz2
	multistream27.xml-p75975910p77475909.bz2
	multistream27.xml-p77475910p78975909.bz2
	multistream27.xml-p78975910p80475909.bz2
	multistream27.xml-p80475910p81491771.bz2
	"""
	
	# Filter out index files and get only the .xml.bz2 data files
	dump_files_to_process = []
	for line in file_list_text.strip().split('\n'):
		parts = line.split()
		if parts and parts[0].endswith(".bz2"):
			dump_files_to_process.append(parts[0])

	# Create a directory for the output .jsonl files if it doesn't exist
	output_dir = "wikipedia_jsonl"
	os.makedirs(output_dir, exist_ok=True)
	print(f"Output .jsonl files will be saved in: ./{output_dir}/")

	num_total_files = len(dump_files_to_process)
	print(f"Found {num_total_files} .xml.bz2 dump files to process.")

	for i, bz2_filename in enumerate(dump_files_to_process):
		file_url = base_url + bz2_filename
		local_bz2_filepath = bz2_filename # Save in current directory
		# Output filename will be like enwiki-...-multistreamX.xml.jsonl
		output_jsonl_filename = os.path.join(output_dir, bz2_filename.replace(".bz2", ".jsonl"))

		print(f"\n--- Processing file {i+1}/{num_total_files}: {bz2_filename} ---")

		# 1. Download a single file
		if os.path.exists(local_bz2_filepath):
			print(f"File '{local_bz2_filepath}' already exists locally. Skipping download.")
			download_successful = True
		else:
			download_successful = download_file(file_url, local_bz2_filepath)

		if not download_successful:
			print(f"Skipping processing for '{bz2_filename}' due to download failure.")
			continue

		# 2. Process into .jsonl file
		processing_successful = False
		try:
			# Call the multiprocessing dump processing function
			# It handles opening/closing its own output file in 'w' mode
			processing_successful = process_single_dump_file_mp(
				local_bz2_filepath, 
				output_jsonl_filename,
				num_processes=10, # Use default (cpu_count) or set a number
				file_index_for_debug=i+1
			)
		except Exception as e:
			print(f"ERROR: An exception occurred while trying to process '{local_bz2_filepath}': {e}")
			import traceback
			traceback.print_exc()
		
		# 3. Delete the old xml.bz2 file
		if download_successful: # Only delete if we downloaded it in this run or it existed
			try:
				print(f"Attempting to delete downloaded file: {local_bz2_filepath}")
				os.remove(local_bz2_filepath)
				print(f"Successfully deleted: {local_bz2_filepath}")
			except OSError as e:
				print(f"Error deleting file {local_bz2_filepath}: {e}")
		else:
			print(f"Skipped deletion for {local_bz2_filepath} as download failed or was skipped.")
			
		if not processing_successful:
			print(f"WARNING: Processing for {bz2_filename} did not complete successfully. Corresponding .jsonl file may be incomplete or missing.")
			# Decide if you want to stop or continue with next files
			# continue 

	print("\n--- All Wikipedia dump files processed. ---")

if __name__ == "__main__":
	# This ensures that multiprocessing works correctly when the script is frozen (e.g., with PyInstaller)
	# and is generally good practice.
	multiprocessing.freeze_support() 
	main()