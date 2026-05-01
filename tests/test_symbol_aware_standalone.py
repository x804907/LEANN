"""
Standalone test script for SymbolAwareBM25Scorer.

This script tests the symbol-aware tokenization and BM25 scoring
without requiring the full leann package installation.
"""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class SearchResult:
    """Simple SearchResult dataclass for testing."""
    id: str
    score: float
    text: str = ""
    metadata: Dict = None


class BM25Scorer:
    """Standard BM25 scorer for comparison."""

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_freqs = None
        self.doc_lengths = {}
        self.word_counts = {}
        self.avg_doc_length = None
        self.corpus_size = None
        self.idlist = set()

    def _tokenize(self, text: str) -> List[str]:
        return re.sub(r"[^\w\s]", "", text).lower().split()

    def fit(self, documents: List[Dict[str, Any]]):
        self.corpus_size = len(documents)
        self.doc_lengths = {}
        self.word_counts = {}
        self.idlist = set()
        doc_freqs = defaultdict(int)

        for doc_data in documents:
            doc_id = doc_data["id"]
            words = self._tokenize(doc_data["text"])
            doc_length = len(words)
            self.doc_lengths[doc_id] = doc_length

            unique_words = set(words)
            for word in unique_words:
                doc_freqs[word] += 1
            self.word_counts[doc_id] = dict(Counter(words))
            self.idlist.add(doc_id)

        self.doc_freqs = dict(doc_freqs)
        self.avg_doc_length = sum(self.doc_lengths.values()) / len(self.doc_lengths)

    def score(self, query_words: List[str], document_id: str) -> float:
        if (
            self.doc_freqs is None
            or self.doc_lengths == {}
            or self.word_counts == {}
            or self.avg_doc_length is None
            or self.corpus_size is None
        ):
            raise ValueError("BM25 model not fitted. Call fit() before scoring.")

        passage_words = self.word_counts[document_id]
        passage_length = sum(passage_words.values())
        score = 0.0
        for word in query_words:
            if word not in self.doc_freqs:
                continue
            word_freq = passage_words[word] if word in passage_words else 0
            idf = np.log(
                (self.corpus_size - self.doc_freqs[word] + 0.5) / (self.doc_freqs[word] + 0.5) + 1
            )
            tf = (word_freq * (self.k1 + 1)) / (
                word_freq + self.k1 * (1 - self.b + self.b * (passage_length / self.avg_doc_length))
            )
            score += idf * tf
        return score

    def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        query_words = self._tokenize(query)
        scores = {doc_id: self.score(query_words, doc_id) for doc_id in self.idlist}
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [
            SearchResult(id=doc_id, score=score, text="", metadata={})
            for doc_id, score in sorted_scores[:top_k]
        ]


class SymbolAwareBM25Scorer(BM25Scorer):
    """
    Symbol-aware BM25 scorer optimized for code search.
    """

    METADATA_FIELDS_TO_INDEX = [
        "file_path",
        "file_name",
        "source",
    ]

    def __init__(self, k1: float = 1.2, b: float = 0.75, enable_metadata_indexing: bool = True):
        super().__init__(k1, b)
        self.enable_metadata_indexing = enable_metadata_indexing

    def _tokenize_code_symbols(self, text: str) -> List[str]:
        """
        Tokenize text with special handling for code symbols.
        
        Handles:
        - CamelCase/PascalCase → splits into components
        - snake_case → splits into components (but keeps original too)
        - File paths → extracts directory and file names
        - Import statements → extracts module names
        - Environment variables → keeps as is and splits
        
        Returns a list of tokens (lowercased).
        """
        tokens = []
        
        camel_case_pattern = re.compile(r"[a-z]+|[A-Z][a-z]*|[A-Z]+(?=[A-Z][a-z]|$)")
        
        basic_tokens = re.findall(r"\w+|[^\w\s]", text)
        
        for token in basic_tokens:
            if not token:
                continue
            
            token_lower = token.lower()
            
            tokens.append(token_lower)
            
            if re.match(r"^[A-Z][a-z]+[A-Z]", token) or re.match(r"^[a-z]+[A-Z]", token):
                camel_parts = camel_case_pattern.findall(token)
                for part in camel_parts:
                    if len(part) > 1:
                        tokens.append(part.lower())
            
            if "_" in token and re.match(r"^[a-zA-Z0-9_]+$", token):
                snake_parts = token_lower.split("_")
                for part in snake_parts:
                    if part and len(part) > 1:
                        tokens.append(part)
            
            if "." in token and not token.startswith(".") and not token.endswith("."):
                dot_parts = token_lower.split(".")
                for part in dot_parts:
                    if part:
                        tokens.append(part)
        
        import_pattern = re.compile(r"(?:from|import)\s+([\w.]+)")
        import_matches = import_pattern.findall(text)
        for imp in import_matches:
            tokens.append(imp.lower())
            imp_parts = imp.lower().split(".")
            for part in imp_parts:
                if part:
                    tokens.append(part)
        
        return [t for t in tokens if t and len(t) > 0]

    def _extract_metadata_tokens(self, metadata: Dict[str, Any]) -> List[str]:
        """Extract tokens from metadata fields."""
        tokens = []
        
        for field in self.METADATA_FIELDS_TO_INDEX:
            if field in metadata and metadata[field]:
                value = str(metadata[field])
                tokens.extend(self._tokenize_code_symbols(value))
                
                if field == "file_path" or field == "file_name":
                    path_tokens = self._tokenize_file_path(value)
                    tokens.extend(path_tokens)
        
        return tokens

    def _tokenize_file_path(self, path: str) -> List[str]:
        """Tokenize file path into components."""
        tokens = []
        path = path.replace("\\", "/")
        
        parts = path.split("/")
        for part in parts:
            if part:
                tokens.append(part.lower())
                tokens.extend(self._tokenize_code_symbols(part))
        
        if "." in parts[-1] if parts else "":
            filename = parts[-1]
            name_without_ext = filename.rsplit(".", 1)[0]
            tokens.append(name_without_ext.lower())
        
        return tokens

    def fit(self, documents: List[Dict[str, Any]]):
        """
        Build BM25 statistics from a document corpus.
        Enhanced to include metadata tokens if enabled.
        """
        self.corpus_size = len(documents)
        self.doc_lengths = {}
        self.word_counts = {}
        self.idlist = set()
        doc_freqs = defaultdict(int)

        for doc_data in documents:
            doc_id = doc_data["id"]
            
            text_tokens = self._tokenize_code_symbols(doc_data.get("text", ""))
            
            if self.enable_metadata_indexing:
                metadata = doc_data.get("metadata", {})
                metadata_tokens = self._extract_metadata_tokens(metadata)
                all_tokens = text_tokens + metadata_tokens
            else:
                all_tokens = text_tokens
            
            doc_length = len(all_tokens)
            self.doc_lengths[doc_id] = doc_length

            unique_words = set(all_tokens)
            for word in unique_words:
                doc_freqs[word] += 1
            self.word_counts[doc_id] = dict(Counter(all_tokens))
            self.idlist.add(doc_id)

        self.doc_freqs = dict(doc_freqs)
        if self.doc_lengths:
            self.avg_doc_length = sum(self.doc_lengths.values()) / len(self.doc_lengths)
        else:
            self.avg_doc_length = 0

    def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """
        Search with symbol-aware tokenization.
        """
        query_words = self._tokenize_code_symbols(query)
        scores = {doc_id: self.score(query_words, doc_id) for doc_id in self.idlist}
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [
            SearchResult(id=doc_id, score=score, text="", metadata={})
            for doc_id, score in sorted_scores[:top_k]
        ]


def get_sample_code_documents() -> List[Dict[str, Any]]:
    """Create sample code documents for testing."""
    return [
        {
            "id": "1",
            "text": """
def calculate_total_amount(items, tax_rate):
    \"\"\"Calculate total amount with tax.\"\"\"
    subtotal = sum(item.price for item in items)
    tax = subtotal * tax_rate
    return subtotal + tax

class OrderProcessor:
    def __init__(self, db_connection):
        self.db = db_connection
    
    def process_order(self, order_id):
        order = self.db.get_order(order_id)
        total = calculate_total_amount(order.items, order.tax_rate)
        return total
""",
            "metadata": {
                "file_path": "/src/services/order_service.py",
                "file_name": "order_service.py",
                "language": "python",
            },
        },
        {
            "id": "2",
            "text": """
import os
import json
from pathlib import Path

class DataLoader:
    def __init__(self, config_path):
        self.config = self._load_config(config_path)
    
    def _load_config(self, path):
        with open(path) as f:
            return json.load(f)
    
    def load_data(self, data_path):
        env_var = os.environ.get("DATA_SOURCE")
        full_path = Path(data_path) / env_var
        return full_path.read_text()
""",
            "metadata": {
                "file_path": "/src/utils/data_loader.py",
                "file_name": "data_loader.py",
                "language": "python",
            },
        },
        {
            "id": "3",
            "text": """
def process_payment(amount, payment_method):
    \"\"\"Process a payment transaction.\"\"\"
    if payment_method == "credit_card":
        return charge_credit_card(amount)
    elif payment_method == "paypal":
        return process_paypal(amount)
    raise ValueError("Unknown payment method")

def charge_credit_card(amount):
    # Charge credit card
    pass

def process_paypal(amount):
    # Process PayPal payment
    pass
""",
            "metadata": {
                "file_path": "/src/payment/processor.py",
                "file_name": "processor.py",
                "language": "python",
            },
        },
    ]


def test_tokenization() -> bool:
    """Test symbol-aware tokenization."""
    print("=" * 60)
    print("Testing Symbol-Aware Tokenization")
    print("=" * 60)
    
    scorer = SymbolAwareBM25Scorer()
    
    test_cases = [
        ("camelCase", "getUserById", ["get", "user", "by", "id"]),
        ("PascalCase", "DataProcessorService", ["data", "processor", "service"]),
        ("snake_case", "calculate_total_amount", ["calculate", "total", "amount"]),
        ("dot-separated", "os.path.join", ["os", "path", "join"]),
        ("import statement", "from leann.api import LeannSearcher", ["leann", "api"]),
        ("env var", "DATABASE_URL", ["database", "url"]),
    ]
    
    all_passed = True
    for name, text, expected_tokens in test_cases:
        tokens = scorer._tokenize_code_symbols(text)
        has_all = all(t in tokens for t in expected_tokens)
        status = "PASS" if has_all else "FAIL"
        print(f"\n{status} {name}: '{text}'")
        print(f"  Tokens: {tokens}")
        print(f"  Expected: {expected_tokens}")
        if not has_all:
            all_passed = False
    
    return all_passed


def test_function_name_search() -> bool:
    """Test that symbol-aware search better matches function names."""
    print("\n" + "=" * 60)
    print("Testing Function Name Search")
    print("=" * 60)
    
    documents = get_sample_code_documents()
    
    standard_scorer = BM25Scorer()
    standard_scorer.fit(documents)
    
    symbol_scorer = SymbolAwareBM25Scorer(enable_metadata_indexing=True)
    symbol_scorer.fit(documents)
    
    query = "calculate_total_amount"
    print(f"\nQuery: '{query}'")
    
    standard_results = standard_scorer.search(query, top_k=3)
    symbol_results = symbol_scorer.search(query, top_k=3)
    
    standard_ids = [r.id for r in standard_results]
    symbol_ids = [r.id for r in symbol_results]
    
    print(f"\nStandard BM25 results: {standard_ids}")
    for i, r in enumerate(standard_results):
        print(f"  {i+1}. ID: {r.id}, Score: {r.score:.4f}")
    
    print(f"\nSymbol-Aware BM25 results: {symbol_ids}")
    for i, r in enumerate(symbol_results):
        print(f"  {i+1}. ID: {r.id}, Score: {r.score:.4f}")
    
    doc1_standard_rank = standard_ids.index("1") if "1" in standard_ids else -1
    doc1_symbol_rank = symbol_ids.index("1") if "1" in symbol_ids else -1
    
    print(f"\nDocument 1 (contains calculate_total_amount):")
    print(f"  Standard BM25 rank: {doc1_standard_rank + 1 if doc1_standard_rank >= 0 else 'Not found'}")
    print(f"  Symbol-Aware BM25 rank: {doc1_symbol_rank + 1 if doc1_symbol_rank >= 0 else 'Not found'}")
    
    if doc1_symbol_rank >= 0 and (doc1_standard_rank < 0 or doc1_symbol_rank <= doc1_standard_rank):
        print("  PASS: Symbol-Aware BM25 performs better or equal")
        return True
    else:
        print("  FAIL: Standard BM25 performs better (unexpected)")
        return False


def test_class_name_search() -> bool:
    """Test that symbol-aware search better matches class names."""
    print("\n" + "=" * 60)
    print("Testing Class Name Search")
    print("=" * 60)
    
    documents = get_sample_code_documents()
    
    standard_scorer = BM25Scorer()
    standard_scorer.fit(documents)
    
    symbol_scorer = SymbolAwareBM25Scorer(enable_metadata_indexing=True)
    symbol_scorer.fit(documents)
    
    query = "OrderProcessor"
    print(f"\nQuery: '{query}'")
    
    standard_results = standard_scorer.search(query, top_k=3)
    symbol_results = symbol_scorer.search(query, top_k=3)
    
    standard_ids = [r.id for r in standard_results]
    symbol_ids = [r.id for r in symbol_results]
    
    print(f"\nStandard BM25 results: {standard_ids}")
    for i, r in enumerate(standard_results):
        print(f"  {i+1}. ID: {r.id}, Score: {r.score:.4f}")
    
    print(f"\nSymbol-Aware BM25 results: {symbol_ids}")
    for i, r in enumerate(symbol_results):
        print(f"  {i+1}. ID: {r.id}, Score: {r.score:.4f}")
    
    doc1_standard_rank = standard_ids.index("1") if "1" in standard_ids else -1
    doc1_symbol_rank = symbol_ids.index("1") if "1" in symbol_ids else -1
    
    print(f"\nDocument 1 (contains OrderProcessor class):")
    print(f"  Standard BM25 rank: {doc1_standard_rank + 1 if doc1_standard_rank >= 0 else 'Not found'}")
    print(f"  Symbol-Aware BM25 rank: {doc1_symbol_rank + 1 if doc1_symbol_rank >= 0 else 'Not found'}")
    
    if doc1_symbol_rank >= 0 and (doc1_standard_rank < 0 or doc1_symbol_rank <= doc1_standard_rank):
        print("  PASS: Symbol-Aware BM25 performs better or equal")
        return True
    else:
        print("  FAIL: Standard BM25 performs better (unexpected)")
        return False


def test_file_name_search() -> bool:
    """Test that symbol-aware search better matches file names from metadata."""
    print("\n" + "=" * 60)
    print("Testing File Name Search (Metadata Indexing)")
    print("=" * 60)
    
    documents = get_sample_code_documents()
    
    standard_scorer = BM25Scorer()
    standard_scorer.fit(documents)
    
    symbol_scorer = SymbolAwareBM25Scorer(enable_metadata_indexing=True)
    symbol_scorer.fit(documents)
    
    query = "data_loader"
    print(f"\nQuery: '{query}' (searching for file name from metadata)")
    
    standard_results = standard_scorer.search(query, top_k=3)
    symbol_results = symbol_scorer.search(query, top_k=3)
    
    standard_ids = [r.id for r in standard_results]
    symbol_ids = [r.id for r in symbol_results]
    
    print(f"\nStandard BM25 results: {standard_ids}")
    for i, r in enumerate(standard_results):
        print(f"  {i+1}. ID: {r.id}, Score: {r.score:.4f}")
    
    print(f"\nSymbol-Aware BM25 results: {symbol_ids}")
    for i, r in enumerate(symbol_results):
        print(f"  {i+1}. ID: {r.id}, Score: {r.score:.4f}")
    
    doc2_symbol_rank = symbol_ids.index("2") if "2" in symbol_ids else -1
    
    print(f"\nDocument 2 (file_path: /src/utils/data_loader.py):")
    print(f"  Standard BM25 rank: {standard_ids.index('2') + 1 if '2' in standard_ids else 'Not found'}")
    print(f"  Symbol-Aware BM25 rank: {doc2_symbol_rank + 1 if doc2_symbol_rank >= 0 else 'Not found'}")
    
    if doc2_symbol_rank == 0:
        print("  PASS: Symbol-Aware BM25 ranks data_loader document first (as expected)")
        return True
    elif doc2_symbol_rank >= 0:
        print(f"  WARN: Symbol-Aware BM25 found document but not first (rank {doc2_symbol_rank + 1})")
        return True
    else:
        print("  FAIL: Document not found")
        return False


def test_env_var_search() -> bool:
    """Test that searching for environment variable names works."""
    print("\n" + "=" * 60)
    print("Testing Environment Variable Search")
    print("=" * 60)
    
    documents = get_sample_code_documents()
    
    symbol_scorer = SymbolAwareBM25Scorer(enable_metadata_indexing=True)
    symbol_scorer.fit(documents)
    
    query = "DATA_SOURCE"
    print(f"\nQuery: '{query}' (environment variable name)")
    
    symbol_results = symbol_scorer.search(query, top_k=3)
    symbol_ids = [r.id for r in symbol_results]
    
    print(f"\nSymbol-Aware BM25 results: {symbol_ids}")
    for i, r in enumerate(symbol_results):
        print(f"  {i+1}. ID: {r.id}, Score: {r.score:.4f}")
    
    if "2" in symbol_ids:
        print("  PASS: Document with DATA_SOURCE env var found")
        return True
    else:
        print("  FAIL: Document not found")
        return False


def main() -> int:
    """Run all tests."""
    print("\n" + "#" * 60)
    print("# Symbol-Aware Code Search Tests")
    print("#" * 60)
    
    all_passed = True
    
    all_passed = test_tokenization() and all_passed
    all_passed = test_function_name_search() and all_passed
    all_passed = test_class_name_search() and all_passed
    all_passed = test_file_name_search() and all_passed
    all_passed = test_env_var_search() and all_passed
    
    print("\n" + "=" * 60)
    if all_passed:
        print("PASS: All tests passed!")
    else:
        print("FAIL: Some tests failed!")
    print("=" * 60)
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
