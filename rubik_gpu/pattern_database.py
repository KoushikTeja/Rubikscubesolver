"""
Pattern database module: Vectorized Corner Pattern Database with Lehmer ranking and NibbleArray deserialization.
"""
from __future__ import annotations
import os
import numpy as np
import torch
from .cube import RubiksCubeBatch
from .moves import MOVE_PERMUTATIONS

# 8 corners, 3 facelet sticker positions each:
# 0: URF -> [U(2,2)=8,  F(0,2)=20, R(0,0)=27]
# 1: UFL -> [U(2,0)=6,  F(0,0)=18, L(0,2)=11]
# 2: ULB -> [U(0,0)=0,  B(0,2)=38, L(0,0)=9]
# 3: UBR -> [U(0,2)=2,  B(0,0)=36, R(0,2)=29]
# 4: DFR -> [D(0,2)=47, F(2,2)=26, R(2,0)=33]
# 5: DLF -> [D(0,0)=45, F(2,0)=24, L(2,2)=15]
# 6: DRB -> [D(2,2)=53, B(2,0)=42, R(2,2)=35]
# 7: DBL -> [D(2,0)=51, B(2,2)=44, L(2,0)=17]
CORNER_FACELET_INDICES = [
    [8, 20, 27],
    [6, 18, 11],
    [0, 38, 9],
    [2, 36, 29],
    [47, 26, 33],
    [45, 24, 15],
    [53, 42, 35],
    [51, 44, 17]
]

CORNER_DB_SIZE = 100179840  # Allocated capacity in C++ codebase (88,179,840 valid states)
SOLVED_CORNER_INDEX = 262440  # Exact mathematical Lehmer + orientation index for solved cube
FACTORIAL_WEIGHTS = [5040, 720, 120, 24, 6, 2, 1, 0]
ORIENTATION_WEIGHTS = [729, 243, 81, 27, 9, 3, 1]


def compute_corner_indices(states: torch.Tensor) -> torch.Tensor:
    """
    Vectorized computation of Corner Pattern Database indices for batch of states (B, 54).
    Returns (B,) int64 tensor in range [0, 88179840).
    Solved state returns 262440.
    """
    if states.dim() == 1:
        states = states.unsqueeze(0)
    device = states.device

    corner_indices = torch.tensor(CORNER_FACELET_INDICES, dtype=torch.long, device=device)  # (8, 3)
    corner_stickers = states[:, corner_indices]  # (B, 8, 3)

    # 1. Corner Piece Identity (0..7)
    # Colors: White=0, Green=1, Red=2, Blue=3, Orange=4, Yellow=5
    # Yellow (5) -> bit 2 (4)
    # Orange (4) -> bit 1 (2)
    # Green (1)  -> bit 0 (1)
    has_yellow = (corner_stickers == 5).any(dim=-1).long() * 4
    has_orange = (corner_stickers == 4).any(dim=-1).long() * 2
    has_green  = (corner_stickers == 1).any(dim=-1).long() * 1
    corner_perms = has_yellow | has_orange | has_green  # (B, 8)

    # 2. Corner Orientations (0..2)
    is_wy = (corner_stickers == 0) | (corner_stickers == 5)  # (B, 8, 3)
    orientations = is_wy[:, :, 1].long() * 1 + is_wy[:, :, 2].long() * 2  # (B, 8)

    # 3. Vectorized Lehmer Code Rank for 8-permutation
    p_i = corner_perms.unsqueeze(2)  # (B, 8, 1)
    p_j = corner_perms.unsqueeze(1)  # (B, 1, 8)
    smaller = (p_j < p_i).long()     # (B, 8, 8)
    triu_mask = torch.triu(torch.ones(8, 8, dtype=torch.long, device=device), diagonal=1).unsqueeze(0)
    lehmer = (smaller * triu_mask).sum(dim=2)  # (B, 8)

    factorials = torch.tensor(FACTORIAL_WEIGHTS, dtype=torch.long, device=device)
    ranks = (lehmer * factorials).sum(dim=1)  # (B,)

    # 4. Orientation Number (first 7 corners)
    orient_weights = torch.tensor(ORIENTATION_WEIGHTS, dtype=torch.long, device=device)
    orient_nums = (orientations[:, :7] * orient_weights).sum(dim=1)  # (B,)

    # 5. Composite Database Index
    return ranks * 2187 + orient_nums


class CornerPatternDatabase:
    """
    Corner Pattern Database with packed nibble loading, auto-generation, and vectorized GPU/CPU heuristic lookup.
    Compatible with C++ CornerPatternDatabase format (index 262440 for solved cube).
    """

    def __init__(
        self,
        file_path: str | None = None,
        size: int = CORNER_DB_SIZE,
        device: torch.device | str | None = None,
        auto_build_depth: int = 5
    ) -> None:
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.size = size
        self.database: torch.Tensor | None = None

        # Try loading specified file or candidate files
        loaded = False
        candidate_paths = []
        if file_path is not None:
            candidate_paths.append(file_path)
        candidate_paths.extend([
            "Database/cornerDepth6.txt",
            "Database/cornerDepth5_canonical.txt",
            "Database/cornerDepth5V1.txt",
            "Database/cornerDepth9V1.txt",
        ])

        for p in candidate_paths:
            if os.path.exists(p):
                try:
                    self.load_from_file(p)
                    # Check if loaded file has valid solved cube index
                    if self.database[SOLVED_CORNER_INDEX].item() == 0:
                        loaded = True
                        break
                except Exception:
                    pass

        if not loaded and auto_build_depth > 0:
            # Build canonical database in memory via fast PyTorch BFS
            self.build_database(max_depth=auto_build_depth)

    def load_from_file(self, file_path: str) -> None:
        """
        Loads precomputed binary pattern database file (NibbleArray format) into a PyTorch tensor.
        Unpacks 4-bit nibbles into a 1D uint8 tensor of shape (size,) on the configured device.
        """
        raw_bytes = np.fromfile(file_path, dtype=np.uint8)
        expected_bytes = self.size // 2 + 1
        if len(raw_bytes) < expected_bytes:
            raise ValueError(
                f"File size {len(raw_bytes)} bytes is smaller than expected {expected_bytes} bytes for size {self.size}"
            )

        num_entries = self.size
        num_pairs = num_entries // 2

        # Fast unpacking of even (upper 4 bits) and odd (lower 4 bits) nibbles
        raw_tensor = torch.from_numpy(raw_bytes[:num_pairs + 1])
        unpacked = torch.full((num_entries,), 0xFF, dtype=torch.uint8)

        # Upper nibble -> even indices: pos % 2 == 0
        unpacked[0::2] = (raw_tensor[:num_pairs] >> 4) & 0x0F
        # Lower nibble -> odd indices: pos % 2 == 1
        unpacked[1::2] = raw_tensor[:num_pairs] & 0x0F

        self.database = unpacked.to(self.device)

    def save_to_file(self, file_path: str) -> None:
        """
        Packs the in-memory database into 4-bit nibbles and saves to binary file.
        """
        if self.database is None:
            raise ValueError("No database loaded to save.")
        
        num_pairs = self.size // 2
        packed = np.full(num_pairs + 1, 0xFF, dtype=np.uint8)
        db_cpu = self.database.cpu().numpy()
        even_vals = db_cpu[0::2]
        odd_vals = db_cpu[1::2]
        packed[:num_pairs] = ((even_vals & 0x0F) << 4) | (odd_vals & 0x0F)

        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        packed.tofile(file_path)

    def build_database(self, max_depth: int = 5, save_path: str | None = None) -> None:
        """
        Constructs the corner pattern database up to max_depth using vectorized SIMD BFS.
        """
        perms = MOVE_PERMUTATIONS.to(self.device)
        db = torch.full((self.size,), 0xFF, dtype=torch.uint8, device=self.device)

        solved = RubiksCubeBatch(batch_size=1, device=self.device)
        solved_idx = compute_corner_indices(solved.states)
        db[solved_idx] = 0

        frontier = solved.states
        for depth in range(1, max_depth + 1):
            next_states = frontier[:, perms].reshape(-1, 54)
            indices = compute_corner_indices(next_states)
            unvisited = db[indices] == 0xFF
            valid_indices = indices[unvisited]
            valid_states = next_states[unvisited]

            if len(valid_indices) == 0:
                break

            # Deduplicate by unique indices
            valid_idx_np = valid_indices.cpu().numpy()
            u_idx, first_pos = np.unique(valid_idx_np, return_index=True)
            db[torch.from_numpy(u_idx).to(self.device)] = depth
            frontier = valid_states[first_pos]

        self.database = db
        if save_path is not None:
            self.save_to_file(save_path)

    def get_corner_index_batch(self, states: torch.Tensor | RubiksCubeBatch) -> torch.Tensor:
        """
        Vectorized computation of corner pattern indices for batch of cubes.
        Returns (B,) int64 tensor.
        """
        if isinstance(states, RubiksCubeBatch):
            states_tensor = states.states
        else:
            states_tensor = states
        return compute_corner_indices(states_tensor)

    def get_corner_index(self, state: torch.Tensor | RubiksCubeBatch) -> int:
        """Computes corner pattern index for a single cube."""
        idx_tensor = self.get_corner_index_batch(state)
        return idx_tensor[0].item()

    def get_heuristic_batch(self, states: torch.Tensor | RubiksCubeBatch) -> torch.Tensor:
        """
        Vectorized heuristic evaluation for a batch of cubes.
        Returns (B,) uint8 tensor with lower bound distances.
        """
        indices = self.get_corner_index_batch(states)
        if self.database is not None:
            safe_indices = torch.clamp(indices, 0, self.size - 1)
            h = self.database[safe_indices]
            # If not found in database (value 0x0F / 0xFF), return 0 if solved, else 1
            h = torch.where(
                h >= 0x0F,
                torch.where(indices == SOLVED_CORNER_INDEX, torch.zeros_like(h), torch.ones_like(h)),
                h
            )
            return h
        else:
            return torch.where(
                indices == SOLVED_CORNER_INDEX,
                torch.zeros_like(indices, dtype=torch.uint8),
                torch.ones_like(indices, dtype=torch.uint8)
            )

    def get_heuristic(self, state: torch.Tensor | RubiksCubeBatch) -> int:
        """Evaluates heuristic for a single cube."""
        h_batch = self.get_heuristic_batch(state)
        return h_batch[0].item()
