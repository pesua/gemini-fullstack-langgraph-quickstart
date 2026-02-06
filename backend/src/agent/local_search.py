import os
from pathlib import Path
from typing import List, Dict, Optional
import re
from collections import defaultdict


class LocalSearchEngine:
    """
    Simple local file search engine using keyword matching and scoring.

    Architecture choice: TF-IDF-like approach for relevance ranking
    - Simple to understand and maintain
    - No external dependencies (sklearn, embeddings, etc.)
    - Fast enough for moderate-sized directories
    - Good balance between accuracy and performance
    """

    SUPPORTED_EXTENSIONS = {'.txt', '.md', '.py', '.json', '.csv', '.rst', '.yaml', '.yml'}
    SNIPPET_CONTEXT = 200  # Characters before/after match
    MAX_RESULTS = 5

    def __init__(self, directory: str):
        """
        Initialize the local search engine.

        Args:
            directory: Root directory to search in
        """
        self.directory = Path(directory).resolve()
        if not self.directory.exists():
            raise ValueError(f"Directory does not exist: {directory}")
        if not self.directory.is_dir():
            raise ValueError(f"Path is not a directory: {directory}")

        self._file_cache: Dict[Path, str] = {}
        self._index_files()

    def _index_files(self):
        """Index all supported files in the directory."""
        self._file_cache = {}

        for file_path in self.directory.rglob('*'):
            if file_path.is_file() and file_path.suffix in self.SUPPORTED_EXTENSIONS:
                try:
                    # Skip very large files (>10MB)
                    if file_path.stat().st_size > 10 * 1024 * 1024:
                        continue

                    content = file_path.read_text(encoding='utf-8', errors='ignore')
                    self._file_cache[file_path] = content
                except Exception as e:
                    print(f"Warning: Could not read {file_path}: {e}")

    def _calculate_score(self, content: str, query_terms: List[str]) -> float:
        """
        Calculate relevance score based on term frequency.

        Args:
            content: File content to score
            query_terms: Search terms

        Returns:
            Relevance score (higher is better)
        """
        content_lower = content.lower()
        score = 0.0

        for term in query_terms:
            term_lower = term.lower()
            # Count occurrences
            count = content_lower.count(term_lower)
            # Weight by term length (longer terms are more specific)
            score += count * (1 + len(term) / 10)

        return score

    def _extract_snippets(self, content: str, query_terms: List[str], max_snippets: int = 3) -> List[str]:
        """
        Extract relevant snippets around query terms.

        Args:
            content: File content
            query_terms: Search terms
            max_snippets: Maximum number of snippets to extract

        Returns:
            List of text snippets
        """
        snippets = []
        content_lower = content.lower()

        for term in query_terms:
            term_lower = term.lower()
            start = 0

            while len(snippets) < max_snippets:
                pos = content_lower.find(term_lower, start)
                if pos == -1:
                    break

                # Extract context around the match
                snippet_start = max(0, pos - self.SNIPPET_CONTEXT)
                snippet_end = min(len(content), pos + len(term) + self.SNIPPET_CONTEXT)
                snippet = content[snippet_start:snippet_end]

                # Clean up snippet
                snippet = snippet.strip()
                if snippet_start > 0:
                    snippet = "..." + snippet
                if snippet_end < len(content):
                    snippet = snippet + "..."

                snippets.append(snippet)
                start = pos + len(term)

        return snippets[:max_snippets]

    def search(self, query: str) -> str:
        """
        Search for relevant files and content.

        Args:
            query: Search query

        Returns:
            Formatted search results with snippets
        """
        # Tokenize query into terms
        query_terms = [term for term in re.findall(r'\w+', query) if len(term) > 2]

        if not query_terms:
            return f"No valid search terms in query: {query}"

        # Score all files
        scored_files = []
        for file_path, content in self._file_cache.items():
            score = self._calculate_score(content, query_terms)
            if score > 0:
                scored_files.append((score, file_path, content))

        # Sort by score (descending)
        scored_files.sort(reverse=True, key=lambda x: x[0])

        if not scored_files:
            return f"No results found for query: {query}"

        # Format results
        results = []
        results.append(f"Search results for: {query}")
        results.append(f"Found {len(scored_files)} relevant files\n")

        for idx, (score, file_path, content) in enumerate(scored_files[:self.MAX_RESULTS], 1):
            rel_path = file_path.relative_to(self.directory)
            results.append(f"\n--- Result {idx} (Score: {score:.1f}) ---")
            results.append(f"File: {rel_path}")
            results.append(f"Size: {len(content)} characters")

            # Extract relevant snippets
            snippets = self._extract_snippets(content, query_terms)
            if snippets:
                results.append("\nRelevant snippets:")
                for snippet_idx, snippet in enumerate(snippets, 1):
                    results.append(f"\n[Snippet {snippet_idx}]")
                    results.append(snippet)

            results.append("\n")

        return "\n".join(results)

    def get_file_content(self, filename: str) -> Optional[str]:
        """
        Get full content of a specific file.

        Args:
            filename: Name or path of the file

        Returns:
            File content or None if not found
        """
        for file_path, content in self._file_cache.items():
            if file_path.name == filename or str(file_path).endswith(filename):
                return content
        return None

    def list_files(self) -> List[str]:
        """
        Get list of all indexed files.

        Returns:
            List of relative file paths
        """
        return [str(fp.relative_to(self.directory)) for fp in self._file_cache.keys()]