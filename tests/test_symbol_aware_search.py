"""
Tests for symbol-aware code search functionality.

This module tests the SymbolAwareBM25Scorer which enhances code search
by better matching function names, class names, variable names, file paths,
and other code-specific symbols.
"""

import pytest

from leann.api import BM25Scorer, SymbolAwareBM25Scorer


class TestSymbolAwareTokenization:
    """Test symbol-aware tokenization for code symbols."""

    @pytest.fixture
    def symbol_scorer(self):
        """Create a SymbolAwareBM25Scorer instance."""
        return SymbolAwareBM25Scorer()

    def test_camel_case_tokenization(self, symbol_scorer):
        """Test that camelCase and PascalCase are properly tokenized."""
        tokens = symbol_scorer._tokenize_code_symbols("getUserById")
        assert "get" in tokens
        assert "user" in tokens
        assert "by" in tokens
        assert "id" in tokens
        assert "getuserbyid" in tokens

    def test_pascal_case_tokenization(self, symbol_scorer):
        """Test that PascalCase class names are properly tokenized."""
        tokens = symbol_scorer._tokenize_code_symbols("DataProcessorService")
        assert "data" in tokens
        assert "processor" in tokens
        assert "service" in tokens
        assert "dataprocessorservice" in tokens

    def test_snake_case_tokenization(self, symbol_scorer):
        """Test that snake_case identifiers are properly tokenized."""
        tokens = symbol_scorer._tokenize_code_symbols("calculate_total_amount")
        assert "calculate" in tokens
        assert "total" in tokens
        assert "amount" in tokens
        assert "calculate_total_amount" in tokens

    def test_dot_separated_tokenization(self, symbol_scorer):
        """Test that dot-separated paths are properly tokenized."""
        tokens = symbol_scorer._tokenize_code_symbols("os.path.join")
        assert "os" in tokens
        assert "path" in tokens
        assert "join" in tokens
        assert "os.path.join" in tokens

    def test_import_statement_tokenization(self, symbol_scorer):
        """Test that import statements extract module names."""
        tokens = symbol_scorer._tokenize_code_symbols("from leann.api import LeannSearcher")
        assert "leann" in tokens
        assert "api" in tokens
        assert "leann.api" in tokens

    def test_env_var_tokenization(self, symbol_scorer):
        """Test that environment variables are properly tokenized."""
        tokens = symbol_scorer._tokenize_code_symbols("DATABASE_URL")
        assert "database" in tokens
        assert "url" in tokens
        assert "database_url" in tokens


class TestSymbolAwareBM25Scorer:
    """Test SymbolAwareBM25Scorer functionality."""

    @pytest.fixture
    def sample_code_documents(self):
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

    @pytest.fixture
    def standard_scorer(self, sample_code_documents):
        """Create a standard BM25Scorer with sample documents."""
        scorer = BM25Scorer()
        scorer.fit(sample_code_documents)
        return scorer

    @pytest.fixture
    def symbol_scorer(self, sample_code_documents):
        """Create a SymbolAwareBM25Scorer with sample documents."""
        scorer = SymbolAwareBM25Scorer(enable_metadata_indexing=True)
        scorer.fit(sample_code_documents)
        return scorer

    def test_function_name_search_symbol_boost(self, symbol_scorer, standard_scorer):
        """Test that symbol-aware search better matches function names.
        
        When searching for 'calculate_total_amount', the symbol-aware scorer
        should rank the document containing this function higher than the
        standard scorer.
        """
        query = "calculate_total_amount"
        
        symbol_results = symbol_scorer.search(query, top_k=3)
        standard_results = standard_scorer.search(query, top_k=3)
        
        assert len(symbol_results) > 0
        assert len(standard_results) > 0
        
        symbol_ids = [r.id for r in symbol_results]
        standard_ids = [r.id for r in standard_results]
        
        assert "1" in symbol_ids, "Document with calculate_total_amount should be found"
        
        if "1" in symbol_ids and "1" in standard_ids:
            symbol_rank = symbol_ids.index("1")
            standard_rank = standard_ids.index("1")
            assert symbol_rank <= standard_rank, (
                f"Symbol-aware scorer should rank document 1 at least as well "
                f"(rank {symbol_rank}) as standard scorer (rank {standard_rank})"
            )

    def test_class_name_search_symbol_boost(self, symbol_scorer, standard_scorer):
        """Test that symbol-aware search better matches class names."""
        query = "OrderProcessor"
        
        symbol_results = symbol_scorer.search(query, top_k=3)
        standard_results = standard_scorer.search(query, top_k=3)
        
        symbol_ids = [r.id for r in symbol_results]
        standard_ids = [r.id for r in standard_results]
        
        assert "1" in symbol_ids, "Document with OrderProcessor should be found"
        
        if "1" in symbol_ids and "1" in standard_ids:
            symbol_rank = symbol_ids.index("1")
            standard_rank = standard_ids.index("1")
            assert symbol_rank <= standard_rank, (
                f"Symbol-aware scorer should rank document 1 at least as well "
                f"(rank {symbol_rank}) as standard scorer (rank {standard_rank})"
            )

    def test_file_name_search_symbol_boost(self, symbol_scorer, standard_scorer):
        """Test that symbol-aware search better matches file names from metadata."""
        query = "data_loader"
        
        symbol_results = symbol_scorer.search(query, top_k=3)
        standard_results = standard_scorer.search(query, top_k=3)
        
        symbol_ids = [r.id for r in symbol_results]
        standard_ids = [r.id for r in standard_results]
        
        assert "2" in symbol_ids, "Document with data_loader.py should be found"
        
        if "2" in symbol_ids:
            symbol_rank = symbol_ids.index("2")
            assert symbol_rank == 0, (
                f"Symbol-aware scorer should rank data_loader document first "
                f"(got rank {symbol_rank})"
            )

    def test_path_component_search(self, symbol_scorer):
        """Test that searching for path components finds the right documents."""
        query = "payment processor"
        
        results = symbol_scorer.search(query, top_k=3)
        result_ids = [r.id for r in results]
        
        assert "3" in result_ids, "Document in payment/ path should be found"

    def test_env_var_search(self, symbol_scorer):
        """Test that searching for environment variable names works."""
        query = "DATA_SOURCE"
        
        results = symbol_scorer.search(query, top_k=3)
        result_ids = [r.id for r in results]
        
        assert "2" in result_ids, "Document with DATA_SOURCE env var should be found"

    def test_backward_compatibility_standard_scorer(self, sample_code_documents):
        """Test that standard BM25Scorer still works as before."""
        scorer = BM25Scorer()
        scorer.fit(sample_code_documents)
        
        results = scorer.search("calculate total amount", top_k=3)
        
        assert len(results) > 0
        assert all(hasattr(r, "id") for r in results)
        assert all(hasattr(r, "score") for r in results)

    def test_symbol_aware_without_metadata_indexing(self, sample_code_documents):
        """Test SymbolAwareBM25Scorer without metadata indexing."""
        scorer = SymbolAwareBM25Scorer(enable_metadata_indexing=False)
        scorer.fit(sample_code_documents)
        
        results = scorer.search("OrderProcessor", top_k=3)
        
        assert len(results) > 0
        assert "1" in [r.id for r in results]


class TestSymbolAwareTokenizationEdgeCases:
    """Test edge cases for symbol-aware tokenization."""

    @pytest.fixture
    def scorer(self):
        return SymbolAwareBM25Scorer()

    def test_empty_text(self, scorer):
        """Test tokenization of empty text."""
        tokens = scorer._tokenize_code_symbols("")
        assert tokens == []

    def test_single_word(self, scorer):
        """Test tokenization of single word."""
        tokens = scorer._tokenize_code_symbols("test")
        assert "test" in tokens
        assert len(tokens) >= 1

    def test_numbers_in_identifier(self, scorer):
        """Test tokenization of identifiers with numbers."""
        tokens = scorer._tokenize_code_symbols("getUserById2")
        assert "get" in tokens
        assert "user" in tokens
        assert "by" in tokens
        assert "id" in tokens
        assert "2" in tokens or "id2" in tokens

    def test_mixed_case_with_underscores(self, scorer):
        """Test tokenization of mixed case with underscores."""
        tokens = scorer._tokenize_code_symbols("HTTP_Response_Handler")
        assert "http" in tokens
        assert "response" in tokens
        assert "handler" in tokens
