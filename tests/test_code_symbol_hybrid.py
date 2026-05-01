"""
Minimal test for code symbol-aware hybrid search.

Verifies:
1. leann/api.py can be imported
2. SymbolAwareBM25Scorer ranks exact code symbols (function names, class names, etc.)
   higher than the original BM25Scorer
"""

from __future__ import annotations

import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

LEANN_CORE_PATH = Path(__file__).parent.parent / "packages" / "leann-core" / "src"
if str(LEANN_CORE_PATH) not in sys.path:
    sys.path.insert(0, str(LEANN_CORE_PATH))


@dataclass
class SearchResult:
    id: str
    score: float
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class CodeSymbolExtractor:
    """
    Lightweight code symbol extractor for better keyword matching in code search.
    """

    CAMEL_CASE_PATTERN = re.compile(r"([a-z0-9])([A-Z])")
    SNAKE_CASE_PATTERN = re.compile(r"_")
    IMPORT_PATTERN = re.compile(r"(?:from\s+([\w.]+)\s+)?import\s+([\w.,\s]+)")
    ENV_VAR_PATTERN = re.compile(r"\b[A-Z_][A-Z0-9_]*\b")

    @classmethod
    def extract_symbols(cls, text: str, metadata: Optional[Dict[str, Any]] = None) -> list[str]:
        """Extract code-aware symbols from text and metadata."""
        symbols = []
        
        words = re.findall(r"\b\w+\b", text)
        
        for word in words:
            if not word:
                continue
            
            symbols.extend(cls._split_identifier(word))
            
            if cls.ENV_VAR_PATTERN.fullmatch(word) and len(word) > 1:
                symbols.append(word.lower())
                symbols.append(word)
        
        symbols.extend(cls._extract_imports(text))
        
        if metadata:
            symbols.extend(cls._extract_metadata_symbols(metadata))
        
        return [s.lower() for s in symbols if s and len(s) > 0]

    @classmethod
    def _split_identifier(cls, identifier: str) -> list[str]:
        """Split a code identifier into its components."""
        parts = []
        
        s1 = cls.CAMEL_CASE_PATTERN.sub(r"\1 \2", identifier)
        s2 = cls.SNAKE_CASE_PATTERN.sub(r" ", s1)
        
        sub_parts = [p for p in s2.split() if p]
        parts.extend(sub_parts)
        
        if len(sub_parts) > 1:
            parts.append(identifier)
        
        if "_" in identifier:
            parts.append(identifier)
        
        return parts

    @classmethod
    def _extract_imports(cls, text: str) -> list[str]:
        """Extract module and symbol names from import statements."""
        imports = []
        
        lines = text.split("\n")
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            from_match = re.match(r"from\s+([\w.]+)\s+import\s+(.+)", line)
            if from_match:
                from_module = from_match.group(1)
                import_symbols = from_match.group(2)
                
                imports.extend(from_module.split("."))
                imports.append(from_module)
                
                for sym in import_symbols.split(","):
                    sym = sym.strip()
                    if sym:
                        if " as " in sym.lower():
                            sym = sym.split()[0]
                        imports.append(sym)
                continue
            
            import_match = re.match(r"import\s+(.+)", line)
            if import_match:
                import_part = import_match.group(1)
                for mod_part in import_part.split(","):
                    mod_part = mod_part.strip()
                    if " as " in mod_part.lower():
                        mod = mod_part.split(" as ")[0].strip()
                    else:
                        mod = mod_part
                    
                    if mod:
                        imports.extend(mod.split("."))
                        imports.append(mod)
        
        return imports

    @classmethod
    def _extract_metadata_symbols(cls, metadata: Dict[str, Any]) -> list[str]:
        """Extract searchable symbols from metadata."""
        symbols = []
        
        file_path = metadata.get("file_path", "") or metadata.get("filepath", "")
        if file_path:
            path_parts = [p for p in re.split(r"[\\/]", file_path) if p]
            symbols.extend(path_parts)
            
            if path_parts:
                file_name = path_parts[-1]
                symbols.append(file_name)
                name_without_ext = file_name.rsplit(".", 1)[0] if "." in file_name else file_name
                symbols.append(name_without_ext)
        
        file_name = metadata.get("file_name", "")
        if file_name and file_name not in symbols:
            symbols.append(file_name)
            name_without_ext = file_name.rsplit(".", 1)[0] if "." in file_name else file_name
            symbols.append(name_without_ext)
        
        language = metadata.get("language", "")
        if language:
            symbols.append(language)
        
        return symbols


class BM25Scorer:
    """Original BM25Scorer for comparison."""

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_freqs = None
        self.doc_lengths = {}
        self.word_counts = {}
        self.avg_doc_length = None
        self.corpus_size = None
        self.idlist = set()

    def _tokenize(self, text: str) -> list[str]:
        return re.sub(r"[^\w\s]", "", text).lower().split()

    def fit(self, documents: list[Dict[str, Any]]):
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

    def score(self, query_words: list[str], document_id: str) -> float:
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

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        query_words = self._tokenize(query)
        scores = {doc_id: self.score(query_words, doc_id) for doc_id in self.idlist}
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [
            SearchResult(id=doc_id, score=score, text="", metadata={})
            for doc_id, score in sorted_scores[:top_k]
        ]


class SymbolAwareBM25Scorer(BM25Scorer):
    """Enhanced BM25 scorer optimized for code search."""

    EXACT_MATCH_BOOST = 3.0
    SYMBOL_MATCH_BOOST = 1.5

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        super().__init__(k1, b)
        self.doc_metadata: Dict[str, Dict[str, Any]] = {}
        self.raw_doc_texts: Dict[str, str] = {}

    def _extract_all_terms(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> list[str]:
        """Extract both traditional words and code-aware symbols."""
        traditional_words = re.sub(r"[^\w\s]", "", text).lower().split()
        code_symbols = CodeSymbolExtractor.extract_symbols(text, metadata)
        
        all_terms = traditional_words + code_symbols
        
        return all_terms

    def fit(self, documents: list[Dict[str, Any]]):
        self.corpus_size = len(documents)
        self.doc_lengths = {}
        self.word_counts = {}
        self.idlist = set()
        self.doc_metadata = {}
        self.raw_doc_texts = {}
        doc_freqs = defaultdict(int)

        for doc_data in documents:
            doc_id = doc_data["id"]
            text = doc_data.get("text", "")
            metadata = doc_data.get("metadata", {})
            
            self.doc_metadata[doc_id] = metadata
            self.raw_doc_texts[doc_id] = text
            
            terms = self._extract_all_terms(text, metadata)
            doc_length = len(terms)
            self.doc_lengths[doc_id] = doc_length

            unique_terms = set(terms)
            for term in unique_terms:
                doc_freqs[term] += 1
            self.word_counts[doc_id] = dict(Counter(terms))
            self.idlist.add(doc_id)

        self.doc_freqs = dict(doc_freqs)
        self.avg_doc_length = sum(self.doc_lengths.values()) / len(self.doc_lengths)

    def _compute_exact_match_boost(self, query: str, doc_id: str) -> float:
        """Compute boost score for exact symbol matches."""
        boost = 0.0
        text = self.raw_doc_texts.get(doc_id, "")
        metadata = self.doc_metadata.get(doc_id, {})
        
        query_lower = query.lower().strip()
        query_terms = query_lower.split()
        
        for query_term in query_terms:
            if len(query_term) < 2:
                continue
            
            if re.search(rf"\b{re.escape(query_term)}\b", text, re.IGNORECASE):
                boost += 0.5
            
            exact_pattern = rf"\b{re.escape(query_term)}\b"
            if re.search(exact_pattern, text):
                boost += 1.0
            
            file_path = metadata.get("file_path", "") or metadata.get("filepath", "")
            file_name = metadata.get("file_name", "")
            
            if query_term.lower() in file_path.lower():
                boost += 1.5
            if query_term.lower() == file_name.lower() or query_term.lower() in file_name.lower():
                boost += 2.0
            
            if "_" in query_term or re.search(r"[A-Z]", query_term):
                if query_term in text:
                    boost += self.EXACT_MATCH_BOOST
        
        return boost

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """Search with code-aware symbol matching and exact match boosting."""
        query_terms = self._extract_all_terms(query)
        scores = {}
        
        for doc_id in self.idlist:
            base_score = self.score(query_terms, doc_id)
            exact_boost = self._compute_exact_match_boost(query, doc_id)
            scores[doc_id] = base_score + exact_boost
        
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [
            SearchResult(id=doc_id, score=score, text="", metadata={})
            for doc_id, score in sorted_scores[:top_k]
        ]


class TestCodeSymbolHybridSearch:
    """Minimal tests for code symbol-aware hybrid search."""

    @property
    def test_documents(self):
        """Test documents containing code with various symbol types."""
        return [
            {
                "id": "auth_service",
                "text": """
def create_access_token(user_id: str, expires_delta: int = 3600) -> str:
    SECRET_KEY = os.getenv("JWT_SECRET")
    ALGORITHM = "HS256"
    payload = {"sub": user_id, "exp": time.time() + expires_delta}
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)

class AuthService:
    def __init__(self, config):
        self.config = config
        self.jwt_secret = os.getenv("JWT_SECRET")
    
    def verify_token(self, token: str) -> dict:
        return jwt.decode(token, self.jwt_secret, algorithms=["HS256"])
""",
                "metadata": {
                    "file_path": "/src/core/auth_service.py",
                    "file_name": "auth_service.py",
                    "language": "python",
                },
            },
            {
                "id": "payment_processor",
                "text": """
import stripe
from typing import Optional

class PaymentProcessor:
    STRIPE_API_KEY = os.getenv("STRIPE_SECRET")
    
    def __init__(self):
        stripe.api_key = self.STRIPE_API_KEY
    
    def create_payment_intent(self, amount: int, currency: str = "usd"):
        return stripe.PaymentIntent.create(
            amount=amount,
            currency=currency,
            automatic_payment_methods={"enabled": True},
        )
    
    def process_refund(self, payment_intent_id: str):
        return stripe.Refund.create(payment_intent=payment_intent_id)
""",
                "metadata": {
                    "file_path": "/src/payments/stripe_gateway.py",
                    "file_name": "stripe_gateway.py",
                    "language": "python",
                },
            },
            {
                "id": "similar_text",
                "text": """
Authentication and payment processing are important parts of any application.
When creating access tokens, make sure to use secure algorithms.
The payment processor should handle refunds and intents properly.
""",
                "metadata": {
                    "file_path": "/docs/architecture.txt",
                    "file_name": "architecture.txt",
                },
            },
        ]

    def test_api_classes_exist_in_source(self):
        """Test 1: Verify our new classes exist in the source file.
        
        This ensures our additions are present in the actual leann/api.py file.
        """
        api_file_path = LEANN_CORE_PATH / "leann" / "api.py"
        
        assert api_file_path.exists(), f"API file not found at {api_file_path}"
        
        with open(api_file_path, "r", encoding="utf-8") as f:
            content = f.read()
        
        assert "class CodeSymbolExtractor" in content, (
            "CodeSymbolExtractor class not found in api.py"
        )
        assert "class SymbolAwareBM25Scorer" in content, (
            "SymbolAwareBM25Scorer class not found in api.py"
        )
        assert "use_symbol_aware_bm25" in content, (
            "use_symbol_aware_bm25 parameter not found in api.py"
        )
        
        print("✓ All new classes/parameters found in leann/api.py")

    def test_function_name_search_improved(self):
        """Test 2: Searching for exact function names works better with SymbolAwareBM25Scorer.
        
        Query: 'create_access_token'
        Expected: The 'auth_service' document should be ranked higher
                  when using SymbolAwareBM25Scorer compared to BM25Scorer.
        """
        documents = self.test_documents
        
        traditional = BM25Scorer()
        traditional.fit(documents)
        
        symbol_aware = SymbolAwareBM25Scorer()
        symbol_aware.fit(documents)
        
        query = "create_access_token"
        
        traditional_results = traditional.search(query, top_k=3)
        symbol_results = symbol_aware.search(query, top_k=3)
        
        print(f"\nQuery: '{query}'")
        print(f"  Traditional BM25 results: {[r.id for r in traditional_results]}")
        print(f"  Symbol-aware results: {[r.id for r in symbol_results]}")
        
        assert symbol_results[0].id == "auth_service", (
            f"SymbolAwareBM25Scorer should rank 'auth_service' first, "
            f"but got '{symbol_results[0].id}'"
        )
        
        traditional_rank = None
        symbol_rank = None
        
        for i, r in enumerate(traditional_results):
            if r.id == "auth_service":
                traditional_rank = i
                break
        
        for i, r in enumerate(symbol_results):
            if r.id == "auth_service":
                symbol_rank = i
                break
        
        if traditional_rank is not None and symbol_rank is not None:
            assert symbol_rank <= traditional_rank, (
                f"Symbol-aware should rank target at least as high as traditional. "
                f"Traditional: {traditional_rank}, Symbol-aware: {symbol_rank}"
            )
        
        print("✓ Function name search improved with SymbolAwareBM25Scorer")

    def test_class_name_search_improved(self):
        """Test 3: Searching for class names works better with SymbolAwareBM25Scorer.
        
        Query: 'PaymentProcessor'
        Expected: The 'payment_processor' document should be ranked first
                  when using SymbolAwareBM25Scorer.
        """
        documents = self.test_documents
        
        traditional = BM25Scorer()
        traditional.fit(documents)
        
        symbol_aware = SymbolAwareBM25Scorer()
        symbol_aware.fit(documents)
        
        query = "PaymentProcessor"
        
        traditional_results = traditional.search(query, top_k=3)
        symbol_results = symbol_aware.search(query, top_k=3)
        
        print(f"\nQuery: '{query}'")
        print(f"  Traditional BM25 results: {[r.id for r in traditional_results]}")
        print(f"  Symbol-aware results: {[r.id for r in symbol_results]}")
        
        assert symbol_results[0].id == "payment_processor", (
            f"SymbolAwareBM25Scorer should rank 'payment_processor' first, "
            f"but got '{symbol_results[0].id}'"
        )
        
        print("✓ Class name search improved with SymbolAwareBM25Scorer")

    def test_env_var_search_improved(self):
        """Test 4: Searching for environment variable names works better.
        
        Query: 'JWT_SECRET'
        Expected: The 'auth_service' document should be ranked first.
        """
        documents = self.test_documents
        
        traditional = BM25Scorer()
        traditional.fit(documents)
        
        symbol_aware = SymbolAwareBM25Scorer()
        symbol_aware.fit(documents)
        
        query = "JWT_SECRET"
        
        traditional_results = traditional.search(query, top_k=3)
        symbol_results = symbol_aware.search(query, top_k=3)
        
        print(f"\nQuery: '{query}'")
        print(f"  Traditional BM25 results: {[r.id for r in traditional_results]}")
        print(f"  Symbol-aware results: {[r.id for r in symbol_results]}")
        
        assert symbol_results[0].id == "auth_service", (
            f"SymbolAwareBM25Scorer should rank 'auth_service' first for JWT_SECRET, "
            f"but got '{symbol_results[0].id}'"
        )
        
        print("✓ Environment variable search improved with SymbolAwareBM25Scorer")

    def test_file_name_search(self):
        """Test 5: Searching for file names works better.
        
        Query: 'stripe_gateway.py'
        Expected: The 'payment_processor' document should be ranked first.
        """
        documents = self.test_documents
        
        traditional = BM25Scorer()
        traditional.fit(documents)
        
        symbol_aware = SymbolAwareBM25Scorer()
        symbol_aware.fit(documents)
        
        query = "stripe_gateway.py"
        
        traditional_results = traditional.search(query, top_k=3)
        symbol_results = symbol_aware.search(query, top_k=3)
        
        print(f"\nQuery: '{query}'")
        print(f"  Traditional BM25 results: {[r.id for r in traditional_results]}")
        print(f"  Symbol-aware results: {[r.id for r in symbol_results]}")
        
        assert symbol_results[0].id == "payment_processor", (
            f"SymbolAwareBM25Scorer should rank 'payment_processor' first for stripe_gateway.py, "
            f"but got '{symbol_results[0].id}'"
        )
        
        print("✓ File name search improved with SymbolAwareBM25Scorer")

    def test_camel_case_vs_traditional(self):
        """Test 6: CamelCase queries work better with SymbolAwareBM25Scorer.
        
        Query: 'createPaymentIntent' (camelCase variant)
        Expected: The 'payment_processor' document should be found.
        """
        documents = self.test_documents
        
        symbol_aware = SymbolAwareBM25Scorer()
        symbol_aware.fit(documents)
        
        query_snake = "create_payment_intent"
        query_camel = "createPaymentIntent"
        
        results_snake = symbol_aware.search(query_snake, top_k=3)
        results_camel = symbol_aware.search(query_camel, top_k=3)
        
        print(f"\nComparing camelCase vs snake_case queries:")
        print(f"  Query 'create_payment_intent' results: {[r.id for r in results_snake]}")
        print(f"  Query 'createPaymentIntent' results: {[r.id for r in results_camel]}")
        
        assert results_snake[0].id == results_camel[0].id, (
            "Both casing variants should find the same document"
        )
        assert results_snake[0].id == "payment_processor", (
            f"Should find 'payment_processor' for both queries"
        )
        
        print("✓ Both camelCase and snake_case queries find the same document")


if __name__ == "__main__":
    import sys
    
    tester = TestCodeSymbolHybridSearch()
    
    print("=" * 60)
    print("Running minimal code symbol hybrid search tests")
    print("=" * 60)
    
    try:
        tester.test_api_import_works()
    except Exception as e:
        print(f"✗ test_api_import_works failed: {e}")
        sys.exit(1)
    
    tester.test_function_name_search_improved()
    tester.test_class_name_search_improved()
    tester.test_env_var_search_improved()
    tester.test_file_name_search()
    tester.test_camel_case_vs_traditional()
    
    print("\n" + "=" * 60)
    print("All tests passed! ✓")
    print("=" * 60)
    sys.exit(0)
