#!/usr/bin/env python3
"""
Enhanced Wikipedia Chunking with Token Constraints (v2)

Implements smart chunking strategy:
- Full article if ≤ target tokens
- Semantic chunking with size constraints if > target tokens
- Merges small sections, splits large ones
- **NEW**: Force-splits oversized sections/paragraphs with
           an overlapping window to guarantee max_chunk_tokens.

v2 changes:
- Added _split_text_with_overlap to handle brute-force chunking.
- Modified _split_large_group to use this fallback, preventing
  any chunk from ever exceeding max_chunk_tokens.
"""

from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
import re
import math

# Import section detection from existing module
from section_detector import WikiSectionDetector, WikiSection, BinaryContentReader


@dataclass
class ChunkConfig:
    """Configuration for chunking strategy"""
    min_chunk_tokens: int = 4000      # Avoid tiny chunks
    target_chunk_tokens: int = 8000   # Ideal chunk size
    max_chunk_tokens: int = 8000      # Hard limit for RAG
    chars_per_token: float = 3.76     # From tokenization analysis
    
    # Overlap settings
    overlap_tokens: int = 800         # Overlap between chunks
    
    @property
    def min_chunk_chars(self) -> int:
        return int(self.min_chunk_tokens * self.chars_per_token)
    
    @property
    def target_chunk_chars(self) -> int:
        return int(self.target_chunk_tokens * self.chars_per_token)
    
    @property
    def max_chunk_chars(self) -> int:
        # Use a 99% buffer to be safe with tokenization estimates
        return int(self.max_chunk_tokens * self.chars_per_token * 0.99)
    
    @property
    def overlap_chars(self) -> int:
        return int(self.overlap_tokens * self.chars_per_token)


@dataclass
class Chunk:
    """Represents a chunk of text ready for embedding"""
    page_id: int
    chunk_idx: int
    start_char: int
    end_char: int
    text: str
    is_chunked: bool
    total_chunks: int
    sections: List[str]  # Section titles covered by this chunk
    token_estimate: int
    
    def __repr__(self):
        return (f"Chunk(page_id={self.page_id}, idx={self.chunk_idx}, "
                f"chars={self.start_char}-{self.end_char}, "
                f"tokens≈{self.token_estimate}, sections={self.sections})")


class SemanticChunker:
    """Smart chunking with semantic boundaries and token constraints"""
    
    def __init__(self, config: ChunkConfig = None):
        self.config = config or ChunkConfig()
        # Update: Ensure max_tokens is respected by target_tokens
        if self.config.target_chunk_tokens > self.config.max_chunk_tokens:
            print("Warning: target_chunk_tokens > max_chunk_tokens. "
                  f"Setting target to {self.config.max_chunk_tokens}")
            self.config.target_chunk_tokens = self.config.max_chunk_tokens
            
        self.detector = WikiSectionDetector()
    
    def should_chunk(self, text: str) -> bool:
        """Determine if text needs chunking"""
        estimated_chars = len(text)
        return estimated_chars > self.config.target_chunk_chars
    
    def chunk_article(self, page_id: int, text: str, title: str = "") -> List[Chunk]:
        """
        Chunk an article intelligently
        
        Returns list of chunks. If article fits in max size, returns single chunk.
        Otherwise, creates semantically-aware chunks with size constraints.
        """
        estimated_chars = len(text)
        
        # Case 1: Article fits in target size → return as single chunk
        if estimated_chars <= self.config.target_chunk_chars:
            return [Chunk(
                page_id=page_id,
                chunk_idx=0,
                start_char=0,
                end_char=len(text),
                text=text,
                is_chunked=False,
                total_chunks=1,
                sections=[title] if title else [],
                token_estimate=int(estimated_chars / self.config.chars_per_token)
            )]
        
        # Case 2: Article needs chunking → use semantic boundaries
        sections = self.detector.detect_sections(text)
        
        # Add page title as root section
        root_section_title = title if title else sections[0].title
        
        chunks = self._create_constrained_chunks(page_id, text, sections, root_section_title)
        
        # Update total_chunks for all chunks
        for i, chunk in enumerate(chunks):
            chunk.total_chunks = len(chunks)
            chunk.chunk_idx = i # Re-index chunks sequentially
        
        return chunks
    
    def _create_constrained_chunks(
        self, 
        page_id: int, 
        text: str, 
        sections: List[WikiSection],
        root_section_title: str
    ) -> List[Chunk]:
        """
        Create chunks with min/max constraints, respecting semantic boundaries
        """
        chunks = []
        
        # Group sections into semantic chunks
        section_groups = self._group_sections(sections, root_section_title)
        
        for group in section_groups:
            start_char = group['start_char']
            end_char = group['end_char']
            group_text = text[start_char:end_char]
            group_chars = len(group_text)
            
            # If group fits in max size, create single chunk
            if group_chars <= self.config.max_chunk_chars:
                chunks.append(Chunk(
                    page_id=page_id,
                    chunk_idx=-1, # Will be re-indexed later
                    start_char=start_char,
                    end_char=end_char,
                    text=group_text,
                    is_chunked=True,
                    total_chunks=-1,  # Will be updated later
                    sections=group['section_titles'],
                    token_estimate=int(group_chars / self.config.chars_per_token)
                ))
            else:
                # Group is too large → split at paragraph boundaries
                sub_chunks = self._split_large_group(
                    page_id, text, start_char, end_char, group['section_titles']
                )
                chunks.extend(sub_chunks)
        
        return chunks
    
    def _group_sections(self, sections: List[WikiSection], root_section_title: str) -> List[Dict]:
        """
        Group sections to meet size constraints
        """
        if not sections:
            return []
        
        groups = []
        
        # Start with the first section (or intro)
        current_group = {
            'start_char': sections[0].start_pos,
            'end_char': sections[0].end_pos,
            'section_titles': [root_section_title] + ([sections[0].title] if sections[0].level > 0 else []),
            'char_count': sections[0].end_pos - sections[0].start_pos
        }
        
        for i in range(1, len(sections)):
            section = sections[i]
            section_chars = section.end_pos - section.start_pos
            if section_chars == 0:
                continue

            current_chars = current_group['char_count']
            
            # Check if adding this section would exceed max
            if current_chars + section_chars > self.config.max_chunk_chars:
                # Check if current group meets minimum
                if current_chars >= self.config.min_chunk_chars:
                    # Finalize current group and start new one
                    groups.append(current_group)
                    current_group = {
                        'start_char': section.start_pos,
                        'end_char': section.end_pos,
                        'section_titles': [root_section_title, section.title],
                        'char_count': section_chars
                    }
                else:
                    # Current group too small, extend it even if it exceeds max
                    # (will be split by paragraph/window later)
                    current_group['end_char'] = section.end_pos
                    current_group['section_titles'].append(section.title)
                    current_group['char_count'] += section_chars
            
            # Check if adding would be close to target
            elif current_chars + section_chars >= self.config.min_chunk_chars:
                # Decide whether to add to current or start new
                distance_to_target_if_add = abs(
                    (current_chars + section_chars) - self.config.target_chunk_chars
                )
                distance_to_target_if_not = abs(
                    current_chars - self.config.target_chunk_chars
                )
                
                if distance_to_target_if_add <= distance_to_target_if_not:
                    # Better to add to current group
                    current_group['end_char'] = section.end_pos
                    current_group['section_titles'].append(section.title)
                    current_group['char_count'] += section_chars
                else:
                    # Better to start new group
                    groups.append(current_group)
                    current_group = {
                        'start_char': section.start_pos,
                        'end_char': section.end_pos,
                        'section_titles': [root_section_title, section.title],
                        'char_count': section_chars
                    }
            else:
                # Well below target, safe to add
                current_group['end_char'] = section.end_pos
                current_group['section_titles'].append(section.title)
                current_group['char_count'] += section_chars
        
        # Add final group
        if current_group['char_count'] > 0:
            groups.append(current_group)
        
        return groups

    def _split_text_with_overlap(
        self,
        page_id: int,
        full_text: str,
        start_char_offset: int,
        section_titles: List[str]
    ) -> List[Chunk]:
        """
        NEW: Brute-force split text with a sliding window
        to guarantee max_chunk_tokens.
        """
        chunks = []
        text_len = len(full_text)
        
        window_size = self.config.max_chunk_chars
        step_size = window_size - self.config.overlap_chars
        
        # Ensure step_size is positive
        if step_size <= 0:
            step_size = int(window_size * 0.8) # Default to 80% step if overlap is too large
            
        for i in range(0, text_len, step_size):
            chunk_start = i
            chunk_end = i + window_size
            
            # Ensure last chunk captures the end
            if chunk_end >= text_len:
                chunk_end = text_len
            
            chunk_text = full_text[chunk_start:chunk_end]
            
            if chunk_text.strip(): # Only add non-empty chunks
                chunks.append(Chunk(
                    page_id=page_id,
                    chunk_idx=-1, # Will be re-indexed
                    start_char=start_char_offset + chunk_start,
                    end_char=start_char_offset + chunk_end,
                    text=chunk_text,
                    is_chunked=True,
                    total_chunks=-1,
                    sections=section_titles,
                    token_estimate=int(len(chunk_text) / self.config.chars_per_token)
                ))
            
            if chunk_end == text_len:
                break # We reached the end
        
        return chunks

    def _split_large_group(
        self,
        page_id: int,
        text: str,
        start_char: int,
        end_char: int,
        section_titles: List[str]
    ) -> List[Chunk]:
        """
        Split a large group at paragraph boundaries,
        with fallback to overlapping window split.
        """
        group_text = text[start_char:end_char]
        
        # Find paragraph boundaries
        para_pattern = re.compile(r'\n\n+') # Simple split on double newline
        para_breaks = [m.start() for m in para_pattern.finditer(group_text)]
        para_breaks = [0] + para_breaks + [len(group_text)]
        
        chunks = []
        current_chunk_start_idx = 0
        current_chunk_char_count = 0
        
        for i in range(1, len(para_breaks)):
            para_start_idx = para_breaks[i-1]
            para_end_idx = para_breaks[i]
            
            # Start of current chunk relative to group_text
            current_chunk_text_start = para_breaks[current_chunk_start_idx]
            
            # Text of the paragraph we're considering adding
            para_text = group_text[para_start_idx:para_end_idx]
            para_char_count = len(para_text)
            
            # This is the fail-safe: is this single paragraph too big?
            if para_char_count > self.config.max_chunk_chars:
                # 1. Finalize and add the chunk *before* this big para (if any)
                if current_chunk_char_count > 0:
                    chunk_text = group_text[current_chunk_text_start:para_start_idx].strip()
                    if chunk_text:
                        chunks.append(Chunk(
                            page_id=page_id,
                            chunk_idx=-1,
                            start_char=start_char + current_chunk_text_start,
                            end_char=start_char + para_start_idx,
                            text=chunk_text,
                            is_chunked=True,
                            total_chunks=-1,
                            sections=section_titles,
                            token_estimate=int(current_chunk_char_count / self.config.chars_per_token)
                        ))
                
                # 2. Split the oversized paragraph with overlap
                overlap_sub_chunks = self._split_text_with_overlap(
                    page_id,
                    para_text,
                    start_char + para_start_idx,
                    section_titles
                )
                chunks.extend(overlap_sub_chunks)
                
                # 3. Start a new chunk *after* this paragraph
                current_chunk_start_idx = i
                current_chunk_char_count = 0
                continue

            # Would adding this paragraph exceed max?
            if current_chunk_char_count + para_char_count > self.config.max_chunk_chars:
                # Finalize the current chunk *without* this paragraph
                chunk_text = group_text[current_chunk_text_start:para_start_idx].strip()
                if chunk_text:
                    chunks.append(Chunk(
                        page_id=page_id,
                        chunk_idx=-1,
                        start_char=start_char + current_chunk_text_start,
                        end_char=start_char + para_start_idx,
                        text=chunk_text,
                        is_chunked=True,
                        total_chunks=-1,
                        sections=section_titles,
                        token_estimate=int(current_chunk_char_count / self.config.chars_per_token)
                    ))
                
                # Start new chunk with the current paragraph
                current_chunk_start_idx = i - 1
                current_chunk_char_count = para_char_count
            else:
                # Add this paragraph to the current chunk
                current_chunk_char_count += para_char_count
        
        # Add the final remaining chunk
        current_chunk_text_start = para_breaks[current_chunk_start_idx]
        final_text = group_text[current_chunk_text_start:].strip()
        
        if final_text:
            final_char_count = len(final_text)
            
            # Final check: is the *last* chunk too big?
            if final_char_count > self.config.max_chunk_chars:
                overlap_sub_chunks = self._split_text_with_overlap(
                    page_id,
                    final_text,
                    start_char + current_chunk_text_start,
                    section_titles
                )
                chunks.extend(overlap_sub_chunks)
            else:
                chunks.append(Chunk(
                    page_id=page_id,
                    chunk_idx=-1,
                    start_char=start_char + current_chunk_text_start,
                    end_char=end_char,
                    text=final_text,
                    is_chunked=True,
                    total_chunks=-1,
                    sections=section_titles,
                    token_estimate=int(final_char_count / self.config.chars_per_token)
                ))
        
        return chunks


def process_article_for_embedding(
    page_id: int,
    text: str,
    title: str = "",
    config: ChunkConfig = None
) -> List[Chunk]:
    """
    Process a single article for embedding generation
    """
    chunker = SemanticChunker(config)
    return chunker.chunk_article(page_id, text, title)


def analyze_chunking_distribution(chunks_by_article: Dict[int, List[Chunk]]) -> Dict:
    """
    Analyze the distribution of chunks across articles
    """
    import numpy as np
    
    total_articles = len(chunks_by_article)
    if total_articles == 0:
        return {'total_articles': 0}

    full_articles = sum(1 for chunks in chunks_by_article.values() if len(chunks) == 1 and not chunks[0].is_chunked)
    chunked_articles = total_articles - full_articles
    
    chunk_counts = [len(chunks) for chunks in chunks_by_article.values()]
    token_estimates = [chunk.token_estimate for chunks in chunks_by_article.values() for chunk in chunks]
    
    if not token_estimates:
        return {
            'total_articles': total_articles,
            'full_articles': full_articles,
            'full_article_pct': 0,
            'chunked_articles': chunked_articles,
            'chunked_article_pct': 0,
            'total_chunks': 0,
        }

    return {
        'total_articles': total_articles,
        'full_articles': full_articles,
        'full_article_pct': full_articles / total_articles * 100,
        'chunked_articles': chunked_articles,
        'chunked_article_pct': chunked_articles / total_articles * 100,
        'total_chunks': sum(chunk_counts),
        'avg_chunks_per_article': np.mean(chunk_counts),
        'max_chunks_per_article': max(chunk_counts),
        'avg_chunk_tokens': np.mean(token_estimates),
        'median_chunk_tokens': np.median(token_estimates),
        'min_chunk_tokens': min(token_estimates),
        'max_chunk_tokens': max(token_estimates),
    }


def test_chunking():
    """Test the chunking strategy on sample articles"""
    import argparse
    import sys
    from pathlib import Path
    
    parser = argparse.ArgumentParser(description='Test semantic chunking (v2) with token constraints')
    parser.add_argument('wikibin_path', help='Path to .wikibin file')
    parser.add_argument('--sample-size', type=int, default=100,
                       help='Number of articles to test (default: 100)')
    parser.add_argument('--min-tokens', type=int, default=1000,
                       help='Minimum chunk size (default: 1000)')
    parser.add_argument('--target-tokens', type_int=int, default=4000,
                       help='Target chunk size (default: 4000)')
    parser.add_argument('--max-tokens', type=int, default=8000,
                       help='Maximum chunk size (default: 8000)')
    parser.add_argument('--overlap-tokens', type=int, default=200,
                       help='Overlap size (default: 200)')
    
    args = parser.parse_args()
    
    if not Path(args.wikibin_path).exists():
        print(f"ERROR: File not found: {args.wikibin_path}")
        sys.exit(1)

    # Create config
    config = ChunkConfig(
        min_chunk_tokens=args.min_tokens,
        target_chunk_tokens=args.target_tokens,
        max_chunk_tokens=args.max_tokens,
        overlap_tokens=args.overlap_tokens
    )
    
    print(f"\n{'='*80}")
    print(f"Semantic Chunking Test (v2)")
    print(f"{'='*80}")
    print(f"File: {args.wikibin_path}")
    print(f"Sample size: {args.sample_size} articles")
    print(f"Chunk constraints: min={args.min_tokens} ≤ target={args.target_tokens} ≤ max={args.max_tokens} tokens")
    print(f"Overlap: {args.overlap_tokens} tokens")
    print(f"Max Chars (internal): {config.max_chunk_chars:,}")
    print(f"{'='*80}\n")
    
    # Open binary reader
    reader = BinaryContentReader(args.wikibin_path)
    chunker = SemanticChunker(config)
    
    try:
        # Process sample articles
        chunks_by_article = {}
        
        print("Processing articles...\n")
        
        # Get random page IDs
        page_ids = reader.get_random_page_ids(args.sample_size)
        
        for i, page_id in enumerate(page_ids):
            doc = reader.get_document(page_id)
            if doc is None:
                continue
            
            chunks = chunker.chunk_article(doc['page_id'], doc['text_content'], doc['title'])
            chunks_by_article[doc['page_id']] = chunks
            
            # Show first few as examples
            if i < 5:
                print(f"Article {i+1}: {doc['title']} (ID: {doc['page_id']})")
                print(f"  Text length: {len(doc['text_content']):,} chars")
                print(f"  Estimated tokens: {len(doc['text_content'])/config.chars_per_token:,.0f}")
                print(f"  Chunks created: {len(chunks)}")
                for chunk in chunks:
                    print(f"    {chunk}")
                print()
        
        # Analyze distribution
        print(f"\n{'='*80}")
        print(f"Chunking Distribution Analysis")
        print(f"{'='*80}\n")
        
        stats = analyze_chunking_distribution(chunks_by_article)
        
        print(f"Articles processed: {stats['total_articles']:,}")
        print(f"  Full articles (1 chunk): {stats['full_articles']:,} ({stats.get('full_article_pct', 0):.1f}%)")
        print(f"  Chunked articles: {stats['chunked_articles']:,} ({stats.get('chunked_article_pct', 0):.1f}%)")
        print()
        print(f"Total chunks generated: {stats['total_chunks']:,}")
        if stats['total_chunks'] > 0:
            print(f"  Avg chunks per article: {stats['avg_chunks_per_article']:.2f}")
            print(f"  Max chunks in one article: {stats['max_chunks_per_article']}")
            print()
            print(f"Chunk sizes (token estimates):")
            print(f"  Average: {stats['avg_chunk_tokens']:,.0f} tokens")
            print(f"  Median: {stats['median_chunk_tokens']:,.0f} tokens")
            print(f"  Min: {stats['min_chunk_tokens']:,.0f} tokens")
            print(f"  Max: {stats['max_chunk_tokens']:,.0f} tokens")
            print()
            
            # Check constraint violations
            violations = [
                chunk for chunks in chunks_by_article.values()
                for chunk in chunks
                if chunk.token_estimate > args.max_tokens
            ]
            
            if violations:
                print(f"⚠️  Constraint violations: {len(violations)} chunks")
                for v in violations[:5]: # Print first 5
                    print(f"    - Violation: {v}")
            else:
                print(f"✓ All chunks within max_tokens constraint ({args.max_tokens})!")
        
        print(f"\n{'='*80}\n")
    
    finally:
        reader.close()


if __name__ == "__main__":
    test_chunking()