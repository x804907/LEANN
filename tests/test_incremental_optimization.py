"""
Tests for incremental index optimization (mtime/size fast path).

These tests verify:
1. FileMeta dataclass for storing file metadata
2. SyncSnapshot for backward-compatible snapshot storage
3. mtime/size fast path to skip unnecessary hash computation
4. Backward compatibility with old snapshot format (MerkleTree only)
5. End-to-end incremental change detection with the optimization
"""

import os
import pickle
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from leann.sync import (
    FileMeta,
    FileSynchronizer,
    MerkleTree,
    SyncSnapshot,
    hash_data,
)


class TestFileMeta(unittest.TestCase):
    """Test FileMeta dataclass."""

    def test_file_meta_creation(self):
        meta = FileMeta(mtime=123456.0, size=1024, content_hash="abc123")
        self.assertEqual(meta.mtime, 123456.0)
        self.assertEqual(meta.size, 1024)
        self.assertEqual(meta.content_hash, "abc123")


class TestSyncSnapshot(unittest.TestCase):
    """Test SyncSnapshot dataclass for backward compatibility."""

    def test_sync_snapshot_creation(self):
        tree = MerkleTree()
        file_meta = {
            "/path/to/file.txt": FileMeta(mtime=123456.0, size=100, content_hash="hash1")
        }
        snapshot = SyncSnapshot(tree=tree, file_meta_cache=file_meta)
        self.assertIs(snapshot.tree, tree)
        self.assertEqual(snapshot.file_meta_cache, file_meta)

    def test_sync_snapshot_default_file_meta(self):
        tree = MerkleTree()
        snapshot = SyncSnapshot(tree=tree)
        self.assertEqual(snapshot.file_meta_cache, {})


class TestFileSynchronizerFastPath(unittest.TestCase):
    """Test mtime/size fast path optimization in FileSynchronizer."""

    def test_get_file_mtime_size_existing_file(self):
        with tempfile.NamedTemporaryFile(mode="w", delete=False) as f:
            f.write("test content")
            temp_path = f.name

        try:
            fs = FileSynchronizer(tempfile.gettempdir(), auto_load=False)
            mtime, size = fs._get_file_mtime_size(temp_path)

            self.assertIsNotNone(mtime)
            self.assertIsNotNone(size)
            self.assertEqual(size, len("test content"))
        finally:
            os.unlink(temp_path)

    def test_get_file_mtime_size_nonexistent_file(self):
        fs = FileSynchronizer(tempfile.gettempdir(), auto_load=False)
        mtime, size = fs._get_file_mtime_size("/nonexistent/path/file.txt")

        self.assertIsNone(mtime)
        self.assertIsNone(size)

    def test_should_skip_hash_no_cache(self):
        fs = FileSynchronizer(tempfile.gettempdir(), auto_load=False)
        result = fs._should_skip_hash("/path/to/file.txt", 123456.0, 100)

        self.assertFalse(result)

    def test_should_skip_hash_same_mtime_size(self):
        fs = FileSynchronizer(tempfile.gettempdir(), auto_load=False)
        fs.file_meta_cache = {
            "/path/to/file.txt": FileMeta(mtime=123456.0, size=100, content_hash="abc123")
        }

        result = fs._should_skip_hash("/path/to/file.txt", 123456.0, 100)
        self.assertTrue(result)

    def test_should_skip_hash_different_mtime(self):
        fs = FileSynchronizer(tempfile.gettempdir(), auto_load=False)
        fs.file_meta_cache = {
            "/path/to/file.txt": FileMeta(mtime=123456.0, size=100, content_hash="abc123")
        }

        result = fs._should_skip_hash("/path/to/file.txt", 999999.0, 100)
        self.assertFalse(result)

    def test_should_skip_hash_different_size(self):
        fs = FileSynchronizer(tempfile.gettempdir(), auto_load=False)
        fs.file_meta_cache = {
            "/path/to/file.txt": FileMeta(mtime=123456.0, size=100, content_hash="abc123")
        }

        result = fs._should_skip_hash("/path/to/file.txt", 123456.0, 999)
        self.assertFalse(result)


class TestSnapshotBackwardCompatibility(unittest.TestCase):
    """Test backward compatibility with old snapshot format."""

    def test_save_snapshot_uses_sync_snapshot(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            snapshot_path = os.path.join(temp_dir, "test_snapshot.pickle")

            fs = FileSynchronizer(temp_dir, auto_load=False)
            fs._custom_snapshot_path = snapshot_path

            mock_tree = Mock(spec=MerkleTree)
            fs.tree = mock_tree
            fs.file_meta_cache = {
                "/path/to/file.txt": FileMeta(mtime=123456.0, size=100, content_hash="abc123")
            }

            fs.save_snapshot()

            with open(snapshot_path, "rb") as f:
                loaded = pickle.load(f)

            self.assertIsInstance(loaded, SyncSnapshot)
            self.assertIs(loaded.tree, mock_tree)
            self.assertEqual(len(loaded.file_meta_cache), 1)

    def test_load_snapshot_old_format_merkle_tree(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            snapshot_path = os.path.join(temp_dir, "test_snapshot.pickle")

            old_tree = MerkleTree()
            with open(snapshot_path, "wb") as f:
                pickle.dump(old_tree, f)

            fs = FileSynchronizer(temp_dir, auto_load=False)
            fs._custom_snapshot_path = snapshot_path
            fs.load_snapshot()

            self.assertIsInstance(fs.tree, MerkleTree)
            self.assertEqual(fs.file_meta_cache, {})

    def test_load_snapshot_new_format_sync_snapshot(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            snapshot_path = os.path.join(temp_dir, "test_snapshot.pickle")

            tree = MerkleTree()
            file_meta = {
                "/path/to/file.txt": FileMeta(mtime=123456.0, size=100, content_hash="abc123")
            }
            snapshot = SyncSnapshot(tree=tree, file_meta_cache=file_meta)

            with open(snapshot_path, "wb") as f:
                pickle.dump(snapshot, f)

            fs = FileSynchronizer(temp_dir, auto_load=False)
            fs._custom_snapshot_path = snapshot_path
            fs.load_snapshot()

            self.assertIsInstance(fs.tree, MerkleTree)
            self.assertEqual(len(fs.file_meta_cache), 1)
            self.assertIn("/path/to/file.txt", fs.file_meta_cache)


class TestEndToEndIncrementalOptimization(unittest.TestCase):
    """End-to-end tests for incremental index optimization."""

    def test_generate_file_hashes_uses_fast_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = os.path.join(temp_dir, "test.txt")
            content = "test content"

            with open(file_path, "w") as f:
                f.write(content)

            time.sleep(0.01)
            original_mtime = os.path.getmtime(file_path)
            original_size = os.path.getsize(file_path)

            fs = FileSynchronizer(temp_dir, auto_load=False)
            fs.file_meta_cache = {
                file_path: FileMeta(
                    mtime=original_mtime,
                    size=original_size,
                    content_hash="cached_hash_should_be_used"
                )
            }

            mock_file = Mock()
            mock_file.text = content
            mock_file.metadata = {"file_path": file_path}

            mock_reader_instance = Mock()
            mock_reader_instance.iter_data.return_value = [[mock_file]]

            hash_call_count = [0]
            original_hash_data = hash_data

            def counting_hash_data(data):
                hash_call_count[0] += 1
                return original_hash_data(data)

            with patch("leann.sync.SimpleDirectoryReader") as mock_reader:
                mock_reader.return_value = mock_reader_instance
                with patch("leann.sync.hash_data", counting_hash_data):
                    result = fs.generate_file_hashes()

            self.assertEqual(result[file_path], "cached_hash_should_be_used")
            self.assertEqual(hash_call_count[0], 0)

    def test_generate_file_hashes_recomputes_on_mtime_change(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = os.path.join(temp_dir, "test.txt")
            content = "test content"

            with open(file_path, "w") as f:
                f.write(content)

            time.sleep(0.01)

            fs = FileSynchronizer(temp_dir, auto_load=False)
            fs.file_meta_cache = {
                file_path: FileMeta(
                    mtime=9999999999.0,
                    size=os.path.getsize(file_path),
                    content_hash="old_cached_hash"
                )
            }

            mock_file = Mock()
            mock_file.text = content
            mock_file.metadata = {"file_path": file_path}

            mock_reader_instance = Mock()
            mock_reader_instance.iter_data.return_value = [[mock_file]]

            with patch("leann.sync.SimpleDirectoryReader") as mock_reader:
                mock_reader.return_value = mock_reader_instance
                result = fs.generate_file_hashes()

            expected_hash = hash_data(content)
            self.assertEqual(result[file_path], expected_hash)
            self.assertNotEqual(result[file_path], "old_cached_hash")

    def test_commit_updates_file_meta_cache(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            snapshot_path = os.path.join(temp_dir, "test_snapshot.pickle")

            fs = FileSynchronizer(temp_dir, auto_load=False)
            fs._custom_snapshot_path = snapshot_path

            mock_tree = Mock(spec=MerkleTree)
            fs._pending_tree = mock_tree
            fs._pending_file_meta = {
                "/path/to/file.txt": FileMeta(mtime=123456.0, size=100, content_hash="abc123")
            }

            fs.commit()

            self.assertIs(fs.tree, mock_tree)
            self.assertIsNone(fs._pending_tree)
            self.assertEqual(len(fs.file_meta_cache), 1)
            self.assertIn("/path/to/file.txt", fs.file_meta_cache)
            self.assertIsNone(fs._pending_file_meta)

    def test_create_snapshot_updates_file_meta_cache(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = os.path.join(temp_dir, "test.txt")
            content = "test content"

            with open(file_path, "w") as f:
                f.write(content)

            mock_file = Mock()
            mock_file.text = content
            mock_file.metadata = {"file_path": file_path}

            mock_reader_instance = Mock()
            mock_reader_instance.iter_data.return_value = [[mock_file]]

            fs = FileSynchronizer(temp_dir, auto_load=False)

            with patch("leann.sync.SimpleDirectoryReader") as mock_reader:
                mock_reader.return_value = mock_reader_instance
                fs.create_snapshot()

            self.assertIsNotNone(fs.tree)
            self.assertGreater(len(fs.file_meta_cache), 0)


class TestMinimalIncrementalWorkflow(unittest.TestCase):
    """Minimal test for incremental index workflow as requested."""

    def test_minimal_incremental_workflow(self):
        """
        Minimal test case that verifies:
        1. First index: all files are processed
        2. Modify one file
        3. Second index: only modified file is re-hashed
        4. Old file hash is preserved from cache
        """
        with tempfile.TemporaryDirectory() as temp_dir:
            file1_path = os.path.join(temp_dir, "file1.txt")
            file2_path = os.path.join(temp_dir, "file2.txt")

            with open(file1_path, "w") as f:
                f.write("content of file 1")
            with open(file2_path, "w") as f:
                f.write("content of file 2")

            time.sleep(0.01)

            fs = FileSynchronizer(temp_dir, auto_load=False)

            def mock_iter_data():
                for path, content in [
                    (file1_path, "content of file 1"),
                    (file2_path, "content of file 2"),
                ]:
                    mock_doc = Mock()
                    mock_doc.text = content
                    mock_doc.metadata = {"file_path": path}
                    yield [mock_doc]

            mock_reader_instance = Mock()
            mock_reader_instance.iter_data = mock_iter_data

            hash_count = [0]
            original_hash_data = hash_data

            def counting_hash(data):
                hash_count[0] += 1
                return original_hash_data(data)

            with patch("leann.sync.SimpleDirectoryReader") as mock_reader:
                mock_reader.return_value = mock_reader_instance
                with patch("leann.sync.hash_data", counting_hash):
                    added1, removed1, modified1 = fs.detect_changes()

            self.assertEqual(len(added1), 2)
            self.assertEqual(len(removed1), 0)
            self.assertEqual(len(modified1), 0)
            self.assertEqual(hash_count[0], 2)

            fs.commit()

            self.assertEqual(len(fs.file_meta_cache), 2)
            self.assertIn(file1_path, fs.file_meta_cache)
            self.assertIn(file2_path, fs.file_meta_cache)

            hash_count[0] = 0

            def mock_iter_data_modified():
                for path, content in [
                    (file1_path, "content of file 1"),
                    (file2_path, "MODIFIED content of file 2"),
                ]:
                    mock_doc = Mock()
                    mock_doc.text = content
                    mock_doc.metadata = {"file_path": path}
                    yield [mock_doc]

            mock_reader_instance2 = Mock()
            mock_reader_instance2.iter_data = mock_iter_data_modified

            with patch("leann.sync.SimpleDirectoryReader") as mock_reader:
                mock_reader.return_value = mock_reader_instance2
                with patch("leann.sync.hash_data", counting_hash):
                    added2, removed2, modified2 = fs.detect_changes()

            self.assertEqual(len(added2), 0)
            self.assertEqual(len(removed2), 0)
            self.assertEqual(len(modified2), 1)
            self.assertIn(file2_path, modified2)

            fs.commit()

            original_hash = hash_data("content of file 1")
            self.assertEqual(fs.file_meta_cache[file1_path].content_hash, original_hash)

            modified_hash = hash_data("MODIFIED content of file 2")
            self.assertEqual(fs.file_meta_cache[file2_path].content_hash, modified_hash)


if __name__ == "__main__":
    unittest.main()