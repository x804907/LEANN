import logging
import os
import pickle
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Optional

from llama_index.core import SimpleDirectoryReader

logger = logging.getLogger(__name__)


def hash_data(data: str | bytes):
    if isinstance(data, str):
        data = data.encode()
    return sha256(data).hexdigest()


@dataclass
class FileMeta:
    """File metadata for incremental change detection."""
    mtime: float
    size: int
    content_hash: str


@dataclass
class MerkleTreeNode:
    ## TODO: this merkle tree only has two layer, need to improve if we want to scale to large codebase
    hash: str
    data: str
    children: dict[str, "MerkleTreeNode"] = field(default_factory=dict)
    parent_id: str | None = None


class MerkleTree:
    def __init__(self):
        self.nodes: dict[str, MerkleTreeNode] = {}
        self.root: MerkleTreeNode | None = None

    def add_node(self, data: str, parent_id=None, hash: Optional[str] = None):
        hash = hash_data(data) if hash is None else hash

        node = MerkleTreeNode(hash=hash, data=data, parent_id=parent_id)
        self.nodes[hash] = node

        if parent_id is None:
            self.root = node
        else:
            self.nodes[parent_id].children[hash] = node

        return hash

    def compare_with(self, other: "MerkleTree"):
        """
        Simple comparison of two flat trees. Check the individual file hashes
        only if the root has changed, otherwise return no changes.
        """
        assert self.root is not None and other.root is not None

        if self.root.hash == other.root.hash:
            return [], [], []

        old_files = self.root.children
        new_files = other.root.children

        all_nodes = new_files.keys() | old_files.keys()

        added, removed, modified = [], [], []
        for path in all_nodes:
            if path in new_files and path in old_files:
                if new_files[path].data != old_files[path].data:
                    modified.append(path)
            elif path in new_files and path not in old_files:
                added.append(path)
            else:
                removed.append(path)

        return added, removed, modified


@dataclass
class SyncSnapshot:
    """Complete snapshot for incremental sync, including Merkle tree and file metadata."""
    tree: MerkleTree
    file_meta_cache: dict[str, FileMeta] = field(default_factory=dict)


class FileSynchronizer:
    def __init__(
        self,
        root_dir: str,
        ignore_patterns: Optional[list] = None,
        include_extensions: Optional[list] = None,
        auto_load=True,
        snapshot_path: Optional[str] = None,
    ):
        if not os.path.isdir(root_dir):
            raise ValueError("This is not a valid directory")
        self.root_dir = root_dir
        self.ignore_patterns = ignore_patterns
        self.include_extensions = include_extensions
        self._custom_snapshot_path = snapshot_path
        self._pending_tree: Optional[MerkleTree] = None
        self._pending_file_meta: Optional[dict[str, FileMeta]] = None
        self.tree: Optional[MerkleTree] = None
        self.file_meta_cache: dict[str, FileMeta] = {}
        if auto_load:
            self.load_snapshot()

    def _get_file_mtime_size(self, file_path: str) -> tuple[Optional[float], Optional[int]]:
        """Get file modification time and size for quick change detection."""
        try:
            stat = os.stat(file_path)
            return stat.st_mtime, stat.st_size
        except (OSError, FileNotFoundError):
            return None, None

    def _should_skip_hash(self, file_path: str, mtime: float, size: int) -> bool:
        """Check if we can skip hash computation based on cached metadata."""
        if file_path not in self.file_meta_cache:
            return False
        cached = self.file_meta_cache[file_path]
        return cached.mtime == mtime and cached.size == size

    def generate_file_hashes(self):
        """
        Generate file content hashes with mtime/size optimization.
        
        Uses file modification time and size as a quick check to skip
        unnecessary content reading and hash computation for unchanged files.
        """
        file_hashes = {}
        new_file_meta_cache: dict[str, FileMeta] = {}
        
        try:
            reader = SimpleDirectoryReader(
                self.root_dir,
                recursive=True,
                exclude=self.ignore_patterns,
                required_exts=self.include_extensions,
                exclude_empty=False,
            )
        except ValueError:
            # Empty directory — no files to hash
            return file_hashes

        for file in reader.iter_data():
            if not file:
                continue
            file_path = file[0].metadata.get("file_path", "")
            if not file_path:
                continue
            
            mtime, size = self._get_file_mtime_size(file_path)
            
            try:
                if mtime is not None and size is not None:
                    if self._should_skip_hash(file_path, mtime, size):
                        cached = self.file_meta_cache[file_path]
                        file_hashes[file_path] = cached.content_hash
                        new_file_meta_cache[file_path] = cached
                        continue
                
                combined_text = "".join(doc.text for doc in file)
                content_hash = hash_data(combined_text)
                file_hashes[file_path] = content_hash
                
                if mtime is not None and size is not None:
                    new_file_meta_cache[file_path] = FileMeta(
                        mtime=mtime,
                        size=size,
                        content_hash=content_hash
                    )
            except Exception:
                logger.error(f"Cannot hash file {file_path}")
                continue
        
        self._pending_file_meta = new_file_meta_cache
        return file_hashes

    def build_merkle_tree(self, file_hashes):
        """
        Build a flat merkle tree suitable for quick checking of file changes.
        """
        tree = MerkleTree()

        sorted_paths = sorted(file_hashes)
        root_data = "".join(path + file_hashes[path] for path in sorted_paths)

        root_id = tree.add_node(root_data)

        for path in sorted_paths:
            tree.add_node(file_hashes[path], parent_id=root_id, hash=path)

        return tree

    def detect_changes(self) -> tuple[list[str], list[str], list[str]]:
        """Detect changes without persisting. Call commit() after successful processing."""
        file_hashes = self.generate_file_hashes()
        new_tree = self.build_merkle_tree(file_hashes)
        self._pending_tree = new_tree

        if self.tree is None:
            return list(file_hashes.keys()), [], []

        return self.tree.compare_with(new_tree)

    def commit(self):
        """Persist the pending snapshot after successful processing."""
        if self._pending_tree is not None:
            self.tree = self._pending_tree
            self._pending_tree = None
            if self._pending_file_meta is not None:
                self.file_meta_cache = self._pending_file_meta
                self._pending_file_meta = None
            self.save_snapshot()

    def create_snapshot(self):
        """Build and persist a snapshot from the current file state (for initial / forced builds)."""
        file_hashes = self.generate_file_hashes()
        self.tree = self.build_merkle_tree(file_hashes)
        if self._pending_file_meta is not None:
            self.file_meta_cache = self._pending_file_meta
            self._pending_file_meta = None
        self.save_snapshot()

    def check_for_changes(self) -> tuple[list[str], list[str], list[str]]:
        """Detect and auto-commit changes (convenience wrapper)."""
        changes = self.detect_changes()
        self.commit()
        return changes

    @property
    def snapshot_path(self):
        if self._custom_snapshot_path:
            return self._custom_snapshot_path
        return f"{self.root_dir}.sync_context.pickle"

    def save_snapshot(self):
        """Save snapshot using SyncSnapshot wrapper for backward compatibility."""
        assert self.tree is not None

        snapshot = SyncSnapshot(
            tree=self.tree,
            file_meta_cache=self.file_meta_cache.copy()
        )

        with open(self.snapshot_path, "wb") as f:
            pickle.dump(snapshot, f)

    def load_snapshot(self):
        """
        Load snapshot with backward compatibility.
        
        Supports:
        - New format: SyncSnapshot (with tree and file_meta_cache)
        - Old format: MerkleTree only (no file_meta_cache)
        """
        try:
            with open(self.snapshot_path, "rb") as f:
                data = pickle.load(f)
            
            if isinstance(data, SyncSnapshot):
                self.tree = data.tree
                self.file_meta_cache = data.file_meta_cache
            elif isinstance(data, MerkleTree):
                self.tree = data
                self.file_meta_cache = {}
            else:
                logger.warning(f"Unexpected snapshot format: {type(data)}")
                self.tree = None
                self.file_meta_cache = {}
        except FileNotFoundError:
            self.tree = None
            self.file_meta_cache = {}
        except Exception as e:
            logger.error(f"Failed to load snapshot: {e}")
            self.tree = None
            self.file_meta_cache = {}
