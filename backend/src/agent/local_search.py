"""BM25-based local document search for markdown files."""

import re
import threading
from pathlib import Path
from typing import Dict, List

from rank_bm25 import BM25Okapi

_index_cache: Dict[str, dict] = {}
_index_lock = threading.Lock()


def tokenize(text: str) -> List[str]:
    """Extract lowercase alphanumeric tokens from text."""
    return re.findall(r"[a-z0-9_]+", text.lower())


def skip_frontmatter(lines: List[str]) -> int:
    """Return number of lines to skip if YAML frontmatter is present."""
    if not lines or lines[0].strip() != "---":
        return 0
    for i in range(1, min(11, len(lines))):
        if lines[i].strip() == "---":
            return i + 1
    return 0


def split_sections(content: str, file_path: str) -> List[Dict]:
    """Split markdown into sections by headers, skipping code blocks."""
    lines = content.split("\n")
    skip_lines = skip_frontmatter(lines)
    lines = lines[skip_lines:]

    sections = []
    current_section = {
        "file": file_path,
        "title": "Introduction",
        "content": [],
        "line": skip_lines + 1,
    }

    header_pattern = re.compile(r"^(#{1,6})\s+(.+)$")
    in_code_block = False

    for i, line in enumerate(lines):
        if line.startswith("```"):
            in_code_block = not in_code_block
            current_section["content"].append(line)
            continue

        match = header_pattern.match(line) if not in_code_block else None
        if match:
            if current_section["content"]:
                current_section["content"] = "\n".join(current_section["content"])
                sections.append(current_section)
            current_section = {
                "file": file_path,
                "title": match.group(2).strip(),
                "content": [line],
                "line": skip_lines + i + 1,
            }
        else:
            current_section["content"].append(line)

    if current_section["content"]:
        current_section["content"] = "\n".join(current_section["content"])
        sections.append(current_section)

    return sections


def build_index(docs_dir: str) -> dict:
    """Build and cache a BM25 index over markdown files."""
    abs_path = str(Path(docs_dir).resolve())

    if abs_path in _index_cache:
        return _index_cache[abs_path]

    with _index_lock:
        # Double-check after lock (prevents race condition)
        if abs_path in _index_cache:
            return _index_cache[abs_path]

        print("Indexing docs...")
        docs_path = Path(docs_dir)
        md_files = list(docs_path.rglob("*.md"))

        all_sections = []
        for md_file in md_files:
            try:
                content = md_file.read_text(encoding="utf-8")
                rel_path = str(md_file.relative_to(docs_path))
                all_sections.extend(split_sections(content, rel_path))
            except Exception as e:
                print(f"Warning: Could not read {md_file}: {e}")

        tokenized = [tokenize(s["content"]) for s in all_sections]
        bm25 = BM25Okapi(tokenized)

        result = {"sections": all_sections, "bm25": bm25}
        _index_cache[abs_path] = result

        print(f"Indexed {len(all_sections)} sections from {len(md_files)} files")
        return result


def search(docs_dir: str, query: str, top_k: int = 12) -> List[Dict]:
    """Search documentation and return diverse results (max 2 per file)."""
    index = build_index(docs_dir)
    sections = index["sections"]
    bm25 = index["bm25"]

    query_tokens = tokenize(query)
    scores = bm25.get_scores(query_tokens)

    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]

    results = []
    file_counts: Dict[str, int] = {}

    for idx, score in ranked:
        if score <= 0:
            continue

        section = sections[idx]
        file_path = section["file"]

        if file_counts.get(file_path, 0) >= 2:
            continue

        results.append(section)
        file_counts[file_path] = file_counts.get(file_path, 0) + 1

        if len(results) >= 6:
            break

    # Ensure at least 2 files for diversity
    if len(file_counts) == 1 and len(results) > 0:
        current_file = list(file_counts.keys())[0]
        for idx, score in ranked:
            if score <= 0:
                continue
            section = sections[idx]
            if section["file"] != current_file:
                if len(results) >= 6:
                    results[-1] = section
                else:
                    results.append(section)
                break

    print(f"Query: {query}")
    print(f"Selected sources ({len(results)}):")
    for i, r in enumerate(results, 1):
        print(f"  {i}) {r['file']} — {r['title']}")

    return results


def format_results(results: List[Dict]) -> str:
    """Format search results as SOURCE blocks for LLM context."""
    if not results:
        return "No relevant sections found in the documentation."

    formatted = []
    for i, section in enumerate(results, 1):
        content = section["content"]
        if len(content) > 1500:
            content = content[:1500] + "\n\n[...truncated]"

        formatted.append(
            f"=== SOURCE {i} ===\n"
            f"File: {section['file']}\n"
            f"Section: {section['title']}\n"
            f"Lines: {section['line']}+\n"
            f"---\n"
            f"{content}\n"
            f"=== END SOURCE {i} ==="
        )

    return "\n\n".join(formatted)
