"""Structure-aware document chunking.

Splits documents into overlapping chunks while respecting sentence
and paragraph boundaries.
"""
import re
import uuid
from typing import List, Dict, Any

class DocumentChunker:
    """Structure-aware text chunker."""
    
    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def chunk(self, pages: List[Dict], document_id: str = "") -> List[Dict]:
        """Chunk text while respecting structural boundaries.
        
        Args:
            pages: List of dictionaries containing 'text', 'page', 'source'
            document_id: Optional document ID for deterministic UUID generation
            
        Returns:
            List of chunk dictionaries with metadata
        """
        chunks = []
        chunk_index = 0
        current_section = ""
        
        for page_idx, page in enumerate(pages):
            page_num = page.get('page', page_idx + 1)
            source = page.get('source', '')
            text = page.get('text', '')
            
            if not text:
                continue
            
            # Split into paragraphs
            paragraphs = re.split(r'\n\s*\n', text)
            
            current_chunk_text = ""
            current_chunk_sentences = []
            char_start = 0
            current_pos = 0
            
            for para in paragraphs:
                para = para.strip()
                if not para:
                    continue
                
                # Check for section heading heuristic
                lines = para.split('\n')
                if lines:
                    first_line = lines[0].strip()
                    if (len(first_line) < 100 and len(lines) > 1) or \
                       first_line.isupper() or \
                       re.match(r'^(?:Chapter|Section|\d+\.)\s+', first_line, re.IGNORECASE):
                        current_section = first_line
                
                # Split paragraph into sentences
                sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', para)
                
                for sentence in sentences:
                    sentence = sentence.strip()
                    if not sentence:
                        continue
                    
                    # If a single sentence is larger than chunk_size, we keep it as one
                    if len(sentence) > self.chunk_size:
                        if current_chunk_text:
                            # Flush current chunk
                            self._add_chunk(chunks, current_chunk_text, page_num, source, document_id, current_section, chunk_index, char_start, current_pos)
                            chunk_index += 1
                            
                            # Handle overlap for the new chunk
                            current_chunk_sentences, current_chunk_text = self._get_overlap_text(current_chunk_sentences)
                            char_start = current_pos - len(current_chunk_text) if current_chunk_text else current_pos
                        
                        # Add huge sentence as its own chunk
                        self._add_chunk(chunks, sentence, page_num, source, document_id, current_section, chunk_index, current_pos, current_pos + len(sentence))
                        chunk_index += 1
                        current_pos += len(sentence) + 1 # +1 for space
                        current_chunk_text = ""
                        current_chunk_sentences = []
                        char_start = current_pos
                        continue
                    
                    # Check if adding this sentence exceeds chunk_size
                    if current_chunk_text and len(current_chunk_text) + 1 + len(sentence) > self.chunk_size:
                        # Flush current chunk
                        self._add_chunk(chunks, current_chunk_text, page_num, source, document_id, current_section, chunk_index, char_start, current_pos)
                        chunk_index += 1
                        
                        # Handle overlap for new chunk
                        current_chunk_sentences, current_chunk_text = self._get_overlap_text(current_chunk_sentences)
                        char_start = current_pos - len(current_chunk_text) if current_chunk_text else current_pos
                    
                    # Add sentence to current chunk
                    if current_chunk_text:
                        current_chunk_text += " " + sentence
                    else:
                        current_chunk_text = sentence
                    current_chunk_sentences.append(sentence)
                    current_pos += len(sentence) + 1 # +1 for space
            
            # Flush remaining chunk on the page
            if current_chunk_text:
                self._add_chunk(chunks, current_chunk_text, page_num, source, document_id, current_section, chunk_index, char_start, current_pos)
                chunk_index += 1
                
        return chunks

    def _get_overlap_text(self, sentences: List[str]) -> tuple:
        """Get the last N sentences that fit within chunk_overlap."""
        overlap_sentences = []
        overlap_len = 0
        
        for sentence in reversed(sentences):
            if overlap_len + len(sentence) + 1 <= self.chunk_overlap:
                overlap_sentences.insert(0, sentence)
                overlap_len += len(sentence) + 1
            else:
                break
                
        return overlap_sentences, " ".join(overlap_sentences)

    def _add_chunk(self, chunks_list: List[Dict], text: str, page: int, source: str, document_id: str, section: str, index: int, char_start: int, char_end: int):
        # Generate chunk_id
        if document_id:
            namespace = uuid.UUID('6ba7b810-9dad-11d1-80b4-00c04fd430c8')
            chunk_id_str = f"{document_id}:{page}:{index}"
            chunk_id = str(uuid.uuid5(namespace, chunk_id_str))
        else:
            chunk_id = str(uuid.uuid4())
            
        chunks_list.append({
            "text": text,
            "page": page,
            "source": source,
            "document_id": document_id,
            "section": section,
            "chunk_index": index,
            "char_start": char_start,
            "char_end": char_end,
            "chunk_id": chunk_id
        })