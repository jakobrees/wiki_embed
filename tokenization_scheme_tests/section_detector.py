#!/usr/bin/env python3
"""
Wikipedia Section Detection Tool
Analyzes Wikipedia content to detect and display sections for calibration
"""

import re
import sys
import struct
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from pathlib import Path

@dataclass
class WikiSection:
    level: int          # 1=main (==), 2=sub (===), etc.
    title: str          # Section title
    start_pos: int      # Character position in text
    end_pos: int        # End position (start of next section or end of text)
    content: str        # Section content
    header_text: str    # The actual header markup (== Title ==)

@dataclass 
class BinaryHeader:
    magic: int
    version: int  
    record_count: int
    index_offset: int
    data_offset: int

class BinaryContentReader:
    """Reads Wikipedia content from binary file (from your existing code)"""
    
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.file = open(filepath, 'rb')
        self.header = self._read_header()
        
    def _read_header(self) -> BinaryHeader:
        self.file.seek(0)
        magic, version, record_count, index_offset, data_offset = struct.unpack('<IIQQQ', self.file.read(32))
        return BinaryHeader(magic, version, record_count, index_offset, data_offset)
    
    def _binary_search_page_id(self, page_id: int) -> Optional[int]:
        """Binary search for page_id in index. Returns data offset or None."""
        left, right = 0, self.header.record_count - 1
        
        while left <= right:
            mid = (left + right) // 2
            entry_offset = self.header.index_offset + mid * 12
            
            self.file.seek(entry_offset)
            stored_page_id, data_offset = struct.unpack('<IQ', self.file.read(12))
            
            if stored_page_id == page_id:
                return data_offset
            elif stored_page_id < page_id:
                left = mid + 1
            else:
                right = mid - 1
        
        return None
    
    def _read_string_at_offset(self, offset: int) -> Tuple[str, int]:
        """Read length-prefixed string. Returns (string, bytes_consumed)."""
        self.file.seek(offset)
        length = struct.unpack('<I', self.file.read(4))[0]
        data = self.file.read(length)
        return data.decode('utf-8'), 4 + length
    
    def get_document(self, page_id: int) -> Optional[Dict]:
        """Get full document by page_id."""
        data_offset = self._binary_search_page_id(page_id)
        if data_offset is None:
            return None
            
        self.file.seek(data_offset)
        stored_page_id = struct.unpack('<I', self.file.read(4))[0]
        
        if stored_page_id != page_id:
            return None
            
        current_offset = data_offset + 4
        
        title, consumed = self._read_string_at_offset(current_offset)
        current_offset += consumed
        
        content, consumed = self._read_string_at_offset(current_offset)
        current_offset += consumed
        
        url, consumed = self._read_string_at_offset(current_offset)
        current_offset += consumed
        
        timestamp, consumed = self._read_string_at_offset(current_offset) 
        current_offset += consumed
        
        # Read categories
        self.file.seek(current_offset)
        category_count = struct.unpack('<I', self.file.read(4))[0]
        current_offset += 4
        
        categories = []
        for _ in range(category_count):
            category, consumed = self._read_string_at_offset(current_offset)
            categories.append(category)
            current_offset += consumed
            
        return {
            'page_id': page_id,
            'title': title,
            'text_content': content,
            'source_url': url,
            'timestamp': timestamp,
            'categories': categories
        }
    
    def get_random_page_ids(self, count: int = 10) -> List[int]:
        """Get random page IDs for testing."""
        import random
        
        # Read some page IDs from the index
        page_ids = []
        sample_size = min(1000, self.header.record_count)  # Sample from first 1000
        
        for i in range(0, sample_size, max(1, sample_size // count)):
            entry_offset = self.header.index_offset + i * 12
            self.file.seek(entry_offset)
            page_id = struct.unpack('<I', self.file.read(4))[0]
            page_ids.append(page_id)
        
        return random.sample(page_ids, min(count, len(page_ids)))
    
    def close(self):
        if self.file:
            self.file.close()

class WikiSectionDetector:
    """Detects and extracts sections from Wikipedia content"""
    
    def __init__(self):
        # Pattern for MediaWiki section headers
        # Matches: == Title ==, === Subtitle ===, etc.
        self.section_pattern = re.compile(r'^(={2,6})\s*(.+?)\s*\1\s*$', re.MULTILINE)
        
        # Common Wikipedia structural elements to ignore/handle specially
        self.infobox_pattern = re.compile(r'\{\{[Ii]nfobox.*?\}\}', re.DOTALL)
        self.template_pattern = re.compile(r'\{\{.*?\}\}', re.DOTALL)
        self.reference_pattern = re.compile(r'<ref.*?</ref>', re.DOTALL | re.IGNORECASE)
        self.reference_simple_pattern = re.compile(r'<ref[^>]*?/>', re.IGNORECASE)
    
    def clean_content(self, content: str) -> str:
        """Clean Wikipedia markup for better section detection"""
        # Remove references first (they can contain section-like markup)
        content = self.reference_pattern.sub('', content)
        content = self.reference_simple_pattern.sub('', content)
        
        # Remove complex templates but keep simpler ones
        content = self.infobox_pattern.sub('[INFOBOX_REMOVED]', content)
        
        return content
    
    def detect_sections(self, content: str) -> List[WikiSection]:
        """Detect all sections in Wikipedia content"""
        cleaned_content = self.clean_content(content)
        
        sections = []
        matches = list(self.section_pattern.finditer(cleaned_content))
        
        if not matches:
            # No sections found, treat entire content as one section
            return [WikiSection(
                level=0,
                title="(No sections detected)",
                start_pos=0,
                end_pos=len(content),
                content=content.strip(),
                header_text=""
            )]
        
        # Add implicit intro section if content exists before first header
        first_match = matches[0]
        if first_match.start() > 0:
            intro_content = content[:first_match.start()].strip()
            if intro_content:
                sections.append(WikiSection(
                    level=0,
                    title="Introduction",
                    start_pos=0,
                    end_pos=first_match.start(),
                    content=intro_content,
                    header_text=""
                ))
        
        # Process each detected section
        for i, match in enumerate(matches):
            equals_signs = match.group(1)
            title = match.group(2).strip()
            level = len(equals_signs) - 1  # == is level 1, === is level 2, etc.
            
            start_pos = match.end()  # Content starts after the header
            
            # Find end position (start of next section or end of content)
            if i + 1 < len(matches):
                end_pos = matches[i + 1].start()
            else:
                end_pos = len(content)
            
            section_content = content[start_pos:end_pos].strip()
            
            sections.append(WikiSection(
                level=level,
                title=title,
                start_pos=start_pos,
                end_pos=end_pos,
                content=section_content,
                header_text=match.group(0)
            ))
        
        return sections
    
    def get_section_hierarchy(self, sections: List[WikiSection]) -> str:
        """Generate a hierarchical outline of sections"""
        outline = []
        for section in sections:
            indent = "  " * section.level
            outline.append(f"{indent}{'▶' if section.level > 0 else '📄'} {section.title}")
        return "\n".join(outline)

def build_section_context(sections: List[WikiSection], section_index: int) -> str:
    """Build hierarchical section context for a chunk"""
    if section_index >= len(sections):
        return ""
    
    current_section = sections[section_index]
    context_parts = []
    
    # Find the hierarchical path to this section
    path = []
    current_level = current_section.level
    
    # Go backwards to find parent sections
    for i in range(section_index, -1, -1):
        section = sections[i]
        if section.level < current_level:
            path.insert(0, section)
            current_level = section.level
        elif section.level == current_section.level and i == section_index:
            path.append(section)
    
    # Build the context header
    for section in path:
        if section.level == 0:
            context_parts.append(f"= {section.title} =")
        else:
            equals = "=" * (section.level + 1)
            context_parts.append(f"{equals} {section.title} {equals}")
    
    return "\n".join(context_parts) + "\n\n" if context_parts else ""

def find_paragraph_boundary(text: str, target_pos: int, direction: str = "backward") -> int:
    """Find the nearest paragraph boundary from target position"""
    if direction == "backward":
        # Look for double newlines going backward
        pos = target_pos
        while pos > 0:
            if text[pos:pos+2] == "\n\n" or text[pos:pos+1] == "\n":
                # Check if this creates a reasonable break
                if pos + 2 < len(text) and not text[pos+2].isspace():
                    return pos + 2 if text[pos:pos+2] == "\n\n" else pos + 1
            pos -= 1
        return max(0, target_pos - 100)  # Fallback: go back 100 chars max
    else:  # forward
        pos = target_pos
        while pos < len(text) - 2:
            if text[pos:pos+2] == "\n\n":
                return pos
            elif text[pos] == "\n" and not text[pos+1].isspace():
                return pos + 1
            pos += 1
        return min(len(text), target_pos + 100)  # Fallback: go forward 100 chars max

def is_major_section_break(sections: List[WikiSection], pos: int, section_positions: List) -> Tuple[bool, int]:
    """
    Check if position represents a major semantic break (level 2->1 or level 1->0).
    Returns (is_major_break, section_index_at_break)
    """
    # Find the section that starts at or after this position
    next_section_idx = None
    prev_section_idx = None
    
    for start_pos, end_pos, section_idx in section_positions:
        if start_pos >= pos:
            next_section_idx = section_idx
            break
        prev_section_idx = section_idx
    
    if next_section_idx is None or prev_section_idx is None:
        return False, -1
    
    if next_section_idx >= len(sections) or prev_section_idx >= len(sections):
        return False, -1
    
    prev_level = sections[prev_section_idx].level
    next_level = sections[next_section_idx].level
    
    # Major break: level 2->1 or level 1->0 (but not 3->2, 4->3, etc.)
    is_major = (prev_level == 2 and next_level == 1) or (prev_level == 1 and next_level == 0)
    
    return is_major, next_section_idx if is_major else -1

def analyze_chunking_strategy(sections: List[WikiSection], chunk_size: int = 4096, overlap: int = 3072) -> str:
    """Priority-based chunking: 1) Section breaks, 2) Paragraph breaks, 3) Token limit"""
    output = []
    output.append(f"\n📊 PRIORITY-BASED CHUNKING ANALYSIS")
    output.append(f"   Window: {chunk_size} tokens | Overlap: {overlap} tokens | Priority: Section > Paragraph > Token")
    output.append("─" * 80)
    
    # Reconstruct full text with sections
    full_text = ""
    section_positions = []  # (start_pos, end_pos, section_index)
    major_break_positions = []  # positions of major semantic breaks
    current_pos = 0
    
    for i, section in enumerate(sections):
        section_start = current_pos
        if section.level > 0:
            header = "=" * (section.level + 1) + f" {section.title} " + "=" * (section.level + 1)
            full_text += header + "\n\n"
            current_pos += len(header) + 2
        
        section_content_start = current_pos
        full_text += section.content + "\n\n"
        current_pos += len(section.content) + 2
        section_positions.append((section_content_start, current_pos - 2, i))
        
        # Check if this is a major break point
        if i > 0:
            is_major, _ = is_major_section_break(sections, section_start, section_positions)
            if is_major:
                major_break_positions.append(section_start)
    
    total_chars = len(full_text)
    approx_tokens = total_chars // 4
    chars_per_token = 4
    
    output.append(f"📏 Total content: ~{approx_tokens} tokens ({total_chars} characters)")
    output.append(f"🚧 Major section breaks: {len(major_break_positions)} (level 2→1, 1→0)")
    
    # Priority-based chunking algorithm
    chunks = []
    current_pos = 0
    major_breaks_used = 0
    paragraph_breaks_used = 0
    token_breaks_used = 0
    
    while current_pos < total_chars:
        target_end = current_pos + (chunk_size * chars_per_token)
        chunk_end = total_chars  # Default to end of document
        break_reason = "end_of_document"
        use_overlap = True
        
        if target_end < total_chars:
            # Priority 1: Check for major section breaks within target area
            major_break_in_range = None
            for break_pos in major_break_positions:
                if current_pos < break_pos <= target_end:
                    major_break_in_range = break_pos
                    break
            
            if major_break_in_range:
                chunk_end = major_break_in_range
                break_reason = "major_section_break"
                use_overlap = False  # No overlap across major semantic boundaries
                major_breaks_used += 1
            else:
                # Priority 2: Find paragraph boundary near target
                chunk_end = find_paragraph_boundary(full_text, target_end, "backward")
                break_reason = "paragraph_boundary"
                paragraph_breaks_used += 1
                
                # Ensure minimum chunk size (at least 50% of target)
                min_size = chunk_size * chars_per_token * 0.5
                if chunk_end - current_pos < min_size:
                    chunk_end = find_paragraph_boundary(full_text, target_end, "forward")
                    if chunk_end - current_pos < min_size:
                        # Priority 3: Hard token limit
                        chunk_end = target_end
                        break_reason = "token_limit"
                        token_breaks_used += 1
        
        # Find starting section for context
        start_section_idx = 0
        for start_pos, end_pos, section_idx in section_positions:
            if current_pos >= start_pos:
                start_section_idx = section_idx
            else:
                break
        
        # Build section context
        section_context = build_section_context(sections, start_section_idx)
        
        # Extract chunk content
        chunk_content = full_text[current_pos:chunk_end]
        chunk_with_context = section_context + chunk_content
        
        # Find sections covered by this chunk
        covered_sections = []
        for start_pos, end_pos, section_idx in section_positions:
            if not (chunk_end <= start_pos or current_pos >= end_pos):
                covered_sections.append(sections[section_idx].title)
        
        chunks.append({
            'start_pos': current_pos,
            'end_pos': chunk_end,
            'content': chunk_content,
            'content_with_context': chunk_with_context,
            'token_count': len(chunk_with_context) // chars_per_token,
            'sections': covered_sections,
            'context_lines': len(section_context.split('\n')) - 1 if section_context else 0,
            'break_reason': break_reason,
            'use_overlap': use_overlap
        })
        
        # Calculate next position
        if chunk_end >= total_chars:
            break
            
        if use_overlap:
            # Use overlap for same-semantic-level content
            target_next_start = chunk_end - (overlap * chars_per_token)
            current_pos = find_paragraph_boundary(full_text, target_next_start, "forward")
            
            # Ensure progress
            if current_pos <= chunks[-1]['start_pos']:
                current_pos = chunk_end - (overlap * chars_per_token // 2)
                current_pos = max(current_pos, chunks[-1]['start_pos'] + 100)
        else:
            # No overlap for major semantic breaks
            current_pos = chunk_end
        
        # Safety break
        if len(chunks) > 50:
            break
    
    output.append(f"🧩 Created {len(chunks)} chunks using priority-based algorithm")
    output.append(f"📊 Average chunk size: ~{sum(c['token_count'] for c in chunks) // len(chunks)} tokens")
    output.append(f"📈 Break statistics:")
    output.append(f"   Major section breaks: {major_breaks_used}")
    output.append(f"   Paragraph breaks: {paragraph_breaks_used}")
    output.append(f"   Token limit breaks: {token_breaks_used}")
    
    # Show detailed breakdown
    output.append(f"\n📋 CHUNK BREAKDOWN:")
    
    for i, chunk in enumerate(chunks):
        output.append(f"\n   📦 CHUNK {i+1}:")
        output.append(f"      Position: chars {chunk['start_pos']}-{chunk['end_pos']}")
        output.append(f"      Size: ~{chunk['token_count']} tokens ({chunk['end_pos'] - chunk['start_pos']} chars)")
        output.append(f"      Context: {chunk['context_lines']} header lines")
        output.append(f"      Sections: {', '.join(chunk['sections']) if chunk['sections'] else 'None'}")
        output.append(f"      Break reason: {chunk['break_reason']}")
        
        # Show content preview with context
        preview = chunk['content_with_context'][:200].replace('\n', ' ↩ ')
        output.append(f"      Preview: {preview}...")
        
        if i < len(chunks) - 1:
            if chunk['use_overlap']:
                next_chunk = chunks[i + 1]
                overlap_chars = chunk['end_pos'] - next_chunk['start_pos']
                overlap_tokens = overlap_chars // chars_per_token
                output.append(f"      Overlap with next: ~{overlap_tokens} tokens")
            else:
                output.append(f"      Next chunk: starts at semantic boundary (no overlap)")
    
    # Quality metrics
    output.append(f"\n📈 QUALITY METRICS:")
    
    # Calculate average overlap (excluding major breaks)
    overlaps = []
    for i in range(len(chunks) - 1):
        if chunks[i]['use_overlap']:
            overlap_chars = chunks[i]['end_pos'] - chunks[i+1]['start_pos']
            overlaps.append(overlap_chars)
    
    if overlaps:
        avg_overlap = sum(overlaps) // len(overlaps)
        output.append(f"   Average overlap (same-level sections): ~{avg_overlap // chars_per_token} tokens")
    
    chunks_with_context = sum(1 for c in chunks if c['context_lines'] > 0)
    output.append(f"   Chunks with section context: {chunks_with_context}/{len(chunks)} ({chunks_with_context/len(chunks)*100:.1f}%)")
    
    return "\n".join(output)

def format_section_display(doc: Dict, sections: List[WikiSection], max_content_length: int = 300) -> str:
    """Format sections for display with highlighting"""
    output = []
    
    # Header
    output.append("=" * 100)
    output.append(f"📄 ARTICLE: {doc['title']} (Page ID: {doc['page_id']})")
    output.append(f"🏷️  Categories: {', '.join(doc['categories'][:5])}")
    output.append(f"📊 Total Sections: {len(sections)}")
    output.append("=" * 100)
    
    # Section hierarchy
    detector = WikiSectionDetector()
    hierarchy = detector.get_section_hierarchy(sections)
    output.append("\n📋 SECTION HIERARCHY:")
    output.append(hierarchy)
    output.append("\n" + "─" * 100)
    
    # Detailed sections
    for i, section in enumerate(sections):
        output.append(f"\n🔸 SECTION {i+1}: {section.title}")
        output.append(f"   Level: {section.level} | Position: {section.start_pos}-{section.end_pos}")
        
        if section.header_text:
            output.append(f"   Header: {section.header_text}")
        
        # Content preview
        content_preview = section.content[:max_content_length]
        if len(section.content) > max_content_length:
            content_preview += "..."
        
        # Replace newlines with spaces for cleaner display
        content_preview = re.sub(r'\s+', ' ', content_preview).strip()
        output.append(f"   Content: {content_preview}")
        output.append("   " + "─" * 50)
    
    return "\n".join(output)

def main():
    if len(sys.argv) < 2:
        print("Usage: python section_detector.py <wikipedia_content.wikibin> [page_id1 page_id2 ...]")
        print("   Or: python section_detector.py <wikipedia_content.wikibin> --random [count]")
        sys.exit(1)
    
    binary_file = sys.argv[1]
    
    if not Path(binary_file).exists():
        print(f"Error: File {binary_file} not found")
        sys.exit(1)
    
    reader = BinaryContentReader(binary_file)
    detector = WikiSectionDetector()
    
    try:
        # Determine which pages to analyze
        if len(sys.argv) > 2 and sys.argv[2] == "--random":
            count = int(sys.argv[3]) if len(sys.argv) > 3 else 10
            page_ids = reader.get_random_page_ids(count)
            print(f"🎲 Analyzing {len(page_ids)} random pages: {page_ids}")
        elif len(sys.argv) > 2:
            page_ids = [int(pid) for pid in sys.argv[2:]]
            print(f"🎯 Analyzing specified pages: {page_ids}")
        else:
            page_ids = reader.get_random_page_ids(10)
            print(f"🎲 No pages specified, analyzing 10 random pages: {page_ids}")
        
        # Analyze each page
        all_output = []
        
        for page_id in page_ids:
            doc = reader.get_document(page_id)
            if doc is None:
                print(f"❌ Page {page_id} not found")
                continue
            
            sections = detector.detect_sections(doc['text_content'])
            display = format_section_display(doc, sections)
            chunking_analysis = analyze_chunking_strategy(sections)
            
            page_output = display + chunking_analysis + "\n\n"
            all_output.append(page_output)
            
            print(f"✅ Processed: {doc['title']}")
        
        # Write output to file
        output_file = "section_detection_analysis.txt"
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("WIKIPEDIA SECTION DETECTION ANALYSIS\n")
            f.write("Generated by section_detector.py\n")
            f.write("=" * 100 + "\n\n")
            f.write("\n".join(all_output))
        
        print(f"\n📝 Analysis written to: {output_file}")
        print(f"📊 Processed {len([x for x in all_output if x.strip()])} articles")
        
    finally:
        reader.close()

if __name__ == "__main__":
    main()