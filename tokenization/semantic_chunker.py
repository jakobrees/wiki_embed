#!/usr/bin/env python3
"""
Enhanced Wikipedia Chunking with Token Constraints

Implements smart chunking strategy:
- Full article if ≤ 8K tokens
- Semantic chunking with 4K-16K token constraints if > 8K tokens
- Merges small sections, splits large ones
- Respects paragraph boundaries
"""

from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
import re

# Import section detection from existing module
from section_detector import WikiSectionDetector, WikiSection, BinaryContentReader


@dataclass
class ChunkConfig:
    """Configuration for chunking strategy"""
    min_chunk_tokens: int = 4000      # Avoid tiny chunks
    target_chunk_tokens: int = 8000   # Ideal chunk size
    max_chunk_tokens: int = 16000     # Stay well under 32K limit
    chars_per_token: float = 3.86     # From tokenization analysis
    
    # Overlap settings for same-level sections
    overlap_tokens: int = 200         # Overlap between chunks at same semantic level
    
    @property
    def min_chunk_chars(self) -> int:
        return int(self.min_chunk_tokens * self.chars_per_token)
    
    @property
    def target_chunk_chars(self) -> int:
        return int(self.target_chunk_tokens * self.chars_per_token)
    
    @property
    def max_chunk_chars(self) -> int:
        return int(self.max_chunk_tokens * self.chars_per_token)
    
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
                f"tokens≈{self.token_estimate}, sections={len(self.sections)})")


class SemanticChunker:
    """Smart chunking with semantic boundaries and token constraints"""
    
    def __init__(self, config: ChunkConfig = None):
        self.config = config or ChunkConfig()
        self.detector = WikiSectionDetector()
    
    def should_chunk(self, text: str) -> bool:
        """Determine if text needs chunking"""
        estimated_tokens = len(text) / self.config.chars_per_token
        return estimated_tokens > self.config.target_chunk_tokens
    
    def chunk_article(self, page_id: int, text: str, title: str = "") -> List[Chunk]:
        """
        Chunk an article intelligently
        
        Returns list of chunks. If article fits in target size, returns single chunk.
        Otherwise, creates semantically-aware chunks with size constraints.
        """
        estimated_tokens = len(text) / self.config.chars_per_token
        
        # Case 1: Article fits in target size → return as single chunk
        if estimated_tokens <= self.config.target_chunk_tokens:
            return [Chunk(
                page_id=page_id,
                chunk_idx=0,
                start_char=0,
                end_char=len(text),
                text=text,
                is_chunked=False,
                total_chunks=1,
                sections=[],
                token_estimate=int(estimated_tokens)
            )]
        
        # Case 2: Article needs chunking → use semantic boundaries
        sections = self.detector.detect_sections(text)
        chunks = self._create_constrained_chunks(page_id, text, sections)
        
        # Update total_chunks for all chunks
        for chunk in chunks:
            chunk.total_chunks = len(chunks)
        
        return chunks
    
    def _create_constrained_chunks(
        self, 
        page_id: int, 
        text: str, 
        sections: List[WikiSection]
    ) -> List[Chunk]:
        """
        Create chunks with min/max constraints, respecting semantic boundaries
        
        Strategy:
        1. Merge sections smaller than min_chunk_tokens
        2. Split sections larger than max_chunk_tokens
        3. Aim for target_chunk_tokens
        """
        chunks = []
        chunk_idx = 0
        
        # Group sections into chunks
        section_groups = self._group_sections(sections)
        
        for group in section_groups:
            start_char = group['start_char']
            end_char = group['end_char']
            group_text = text[start_char:end_char]
            group_tokens = len(group_text) / self.config.chars_per_token
            
            # If group fits in max size, create single chunk
            if group_tokens <= self.config.max_chunk_tokens:
                chunks.append(Chunk(
                    page_id=page_id,
                    chunk_idx=chunk_idx,
                    start_char=start_char,
                    end_char=end_char,
                    text=group_text,
                    is_chunked=True,
                    total_chunks=-1,  # Will be updated later
                    sections=group['section_titles'],
                    token_estimate=int(group_tokens)
                ))
                chunk_idx += 1
            else:
                # Group is too large → split at paragraph boundaries
                sub_chunks = self._split_large_group(
                    page_id, chunk_idx, text, start_char, end_char, group['section_titles']
                )
                chunks.extend(sub_chunks)
                chunk_idx += len(sub_chunks)
        
        return chunks
    
    def _group_sections(self, sections: List[WikiSection]) -> List[Dict]:
        """
        Group sections to meet size constraints
        
        Returns list of groups, where each group is:
        {
            'start_char': int,
            'end_char': int,
            'section_titles': List[str],
            'estimated_tokens': int
        }
        """
        if not sections:
            return []
        
        groups = []
        current_group = {
            'start_char': sections[0].start_pos,
            'end_char': sections[0].end_pos,
            'section_titles': [sections[0].title],
            'char_count': sections[0].end_pos - sections[0].start_pos
        }
        
        for i in range(1, len(sections)):
            section = sections[i]
            section_chars = section.end_pos - section.start_pos
            section_tokens = section_chars / self.config.chars_per_token
            current_tokens = current_group['char_count'] / self.config.chars_per_token
            
            # Check if adding this section would exceed max
            if current_tokens + section_tokens > self.config.max_chunk_tokens:
                # Check if current group meets minimum
                if current_tokens >= self.config.min_chunk_tokens:
                    # Finalize current group and start new one
                    groups.append(current_group)
                    current_group = {
                        'start_char': section.start_pos,
                        'end_char': section.end_pos,
                        'section_titles': [section.title],
                        'char_count': section_chars
                    }
                else:
                    # Current group too small, extend it even if it exceeds max
                    # (will be split at paragraph level later)
                    current_group['end_char'] = section.end_pos
                    current_group['section_titles'].append(section.title)
                    current_group['char_count'] += section_chars
            
            # Check if adding would be close to target
            elif current_tokens + section_tokens >= self.config.min_chunk_tokens:
                # Decide whether to add to current or start new
                distance_to_target_if_add = abs(
                    (current_tokens + section_tokens) - self.config.target_chunk_tokens
                )
                distance_to_target_if_not = abs(
                    current_tokens - self.config.target_chunk_tokens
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
                        'section_titles': [section.title],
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
    
    def _split_large_group(
        self,
        page_id: int,
        start_chunk_idx: int,
        text: str,
        start_char: int,
        end_char: int,
        section_titles: List[str]
    ) -> List[Chunk]:
        """
        Split a large group at paragraph boundaries
        """
        group_text = text[start_char:end_char]
        
        # Find paragraph boundaries (double newline or single newline with sufficient gap)
        para_pattern = re.compile(r'\n\n+|\n(?=[A-Z])')
        para_breaks = [m.start() for m in para_pattern.finditer(group_text)]
        para_breaks = [0] + para_breaks + [len(group_text)]
        
        chunks = []
        chunk_idx = start_chunk_idx
        current_start = 0
        current_tokens = 0
        
        for i in range(len(para_breaks) - 1):
            para_start = para_breaks[i]
            para_end = para_breaks[i + 1]
            para_tokens = (para_end - para_start) / self.config.chars_per_token
            
            # Would adding this paragraph exceed max?
            if current_tokens + para_tokens > self.config.max_chunk_tokens and current_tokens > 0:
                # Finalize current chunk
                chunk_text = group_text[current_start:para_start].strip()
                if chunk_text:
                    chunks.append(Chunk(
                        page_id=page_id,
                        chunk_idx=chunk_idx,
                        start_char=start_char + current_start,
                        end_char=start_char + para_start,
                        text=chunk_text,
                        is_chunked=True,
                        total_chunks=-1,
                        sections=section_titles,
                        token_estimate=int(current_tokens)
                    ))
                    chunk_idx += 1
                
                # Start new chunk
                current_start = para_start
                current_tokens = para_tokens
            else:
                current_tokens += para_tokens
        
        # Add final chunk
        if current_start < len(group_text):
            chunk_text = group_text[current_start:].strip()
            if chunk_text:
                chunks.append(Chunk(
                    page_id=page_id,
                    chunk_idx=chunk_idx,
                    start_char=start_char + current_start,
                    end_char=end_char,
                    text=chunk_text,
                    is_chunked=True,
                    total_chunks=-1,
                    sections=section_titles,
                    token_estimate=int(current_tokens)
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
    
    Args:
        page_id: Wikipedia page ID
        text: Article text content
        title: Article title (optional)
        config: Chunking configuration
    
    Returns:
        List of Chunk objects ready for tokenization and embedding
    """
    chunker = SemanticChunker(config)
    return chunker.chunk_article(page_id, text, title)


def analyze_chunking_distribution(chunks_by_article: Dict[int, List[Chunk]]) -> Dict:
    """
    Analyze the distribution of chunks across articles
    
    Args:
        chunks_by_article: Dict mapping page_id to list of chunks
    
    Returns:
        Statistics about chunking
    """
    import numpy as np
    
    total_articles = len(chunks_by_article)
    full_articles = sum(1 for chunks in chunks_by_article.values() if len(chunks) == 1)
    chunked_articles = total_articles - full_articles
    
    chunk_counts = [len(chunks) for chunks in chunks_by_article.values()]
    token_estimates = [chunk.token_estimate for chunks in chunks_by_article.values() for chunk in chunks]
    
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


def main():
    """Test the chunking strategy on sample articles"""
    import argparse
    import sys
    
    parser = argparse.ArgumentParser(description='Test semantic chunking with token constraints')
    parser.add_argument('wikibin_path', help='Path to .wikibin file')
    parser.add_argument('--sample-size', type=int, default=100,
                       help='Number of articles to test (default: 100)')
    parser.add_argument('--min-tokens', type=int, default=4000,
                       help='Minimum chunk size in tokens (default: 4000)')
    parser.add_argument('--target-tokens', type=int, default=8000,
                       help='Target chunk size in tokens (default: 8000)')
    parser.add_argument('--max-tokens', type=int, default=16000,
                       help='Maximum chunk size in tokens (default: 16000)')
    
    args = parser.parse_args()
    
    # Create config
    config = ChunkConfig(
        min_chunk_tokens=args.min_tokens,
        target_chunk_tokens=args.target_tokens,
        max_chunk_tokens=args.max_tokens
    )
    
    print(f"\n{'='*80}")
    print(f"Semantic Chunking Test")
    print(f"{'='*80}")
    print(f"File: {args.wikibin_path}")
    print(f"Sample size: {args.sample_size} articles")
    print(f"Chunk constraints: {args.min_tokens} ≤ target={args.target_tokens} ≤ {args.max_tokens} tokens")
    print(f"{'='*80}\n")
    
    # Open binary reader
    reader = BinaryContentReader(args.wikibin_path)
    chunker = SemanticChunker(config)
    
    try:
        # Process sample articles by reading index sequentially
        chunks_by_article = {}
        
        print("Processing articles...\n")
        
        # Read page IDs from index sequentially
        for i in range(min(args.sample_size, reader.header.record_count)):
            # Read page_id from index
            entry_offset = reader.header.index_offset + i * 12
            reader.file.seek(entry_offset)
            import struct
            page_id = struct.unpack('<I', reader.file.read(4))[0]
            
            # Get document using page_id
            doc = reader.get_document(page_id)
            if doc is None:
                continue
            
            chunks = chunker.chunk_article(doc['page_id'], doc['text_content'], doc['title'])
            chunks_by_article[doc['page_id']] = chunks
            
            # Show first few as examples
            if i < 5:
                print(f"Article {i+1}: {doc['title']}")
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
        print(f"  Full articles (1 chunk): {stats['full_articles']:,} ({stats['full_article_pct']:.1f}%)")
        print(f"  Chunked articles: {stats['chunked_articles']:,} ({stats['chunked_article_pct']:.1f}%)")
        print()
        print(f"Total chunks generated: {stats['total_chunks']:,}")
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
            if chunk.token_estimate < args.min_tokens or chunk.token_estimate > args.max_tokens
        ]
        
        if violations:
            print(f"⚠️  Constraint violations: {len(violations)} chunks")
            print("   (May occur for very small articles or edge cases)")
        else:
            print(f"✓ All chunks within constraints!")
        
        print(f"\n{'='*80}\n")
    
    finally:
        reader.close()


if __name__ == "__main__":
    main()