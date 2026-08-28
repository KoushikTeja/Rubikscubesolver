"""
rubik_gpu: High-performance GPU/CPU SIMD Rubik's Cube Solver in PyTorch.
"""

from .moves import (
    MOVE_NAMES,
    MOVE_TO_INDEX,
    INVERSE_MOVES,
    INVERSE_MOVES_LIST,
    MOVE_PERMUTATIONS,
    MOVE_PERMUTATIONS_LIST,
    get_move_permutations,
    get_inverse_moves,
    apply_batch_moves,
    expand_all_moves
)
from .cube import (
    RubiksCubeBatch,
    SOLVED_STATE_LIST,
    COLOR_LETTERS,
    LETTER_TO_COLOR
)
from .pattern_database import (
    CornerPatternDatabase,
    compute_corner_indices
)
from .search import (
    ParallelGPUBFSSolver,
    ParallelIDAstarSolver
)

__all__ = [
    "RubiksCubeBatch",
    "SOLVED_STATE_LIST",
    "COLOR_LETTERS",
    "LETTER_TO_COLOR",
    "MOVE_NAMES",
    "MOVE_TO_INDEX",
    "INVERSE_MOVES",
    "INVERSE_MOVES_LIST",
    "MOVE_PERMUTATIONS",
    "MOVE_PERMUTATIONS_LIST",
    "get_move_permutations",
    "get_inverse_moves",
    "apply_batch_moves",
    "expand_all_moves",
    "CornerPatternDatabase",
    "compute_corner_indices",
    "ParallelGPUBFSSolver",
    "ParallelIDAstarSolver"
]
