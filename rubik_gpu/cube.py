"""
Cube module: RubiksCubeBatch class representing batches of Rubik's cubes as PyTorch SIMD tensors.
"""
from __future__ import annotations
import torch
from .moves import (
    MOVE_NAMES,
    MOVE_TO_INDEX,
    get_move_permutations,
    get_inverse_moves,
    apply_batch_moves,
    expand_all_moves
)

# Canonical Solved State: 6 faces x 9 stickers
# Face 0 (UP): White (0)
# Face 1 (LEFT): Green (1)
# Face 2 (FRONT): Red (2)
# Face 3 (RIGHT): Blue (3)
# Face 4 (BACK): Orange (4)
# Face 5 (DOWN): Yellow (5)
SOLVED_STATE_LIST = [
    0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3, 3,
    4, 4, 4, 4, 4, 4, 4, 4, 4,
    5, 5, 5, 5, 5, 5, 5, 5, 5
]

COLOR_LETTERS = ['W', 'G', 'R', 'B', 'O', 'Y']
LETTER_TO_COLOR = {'W': 0, 'G': 1, 'R': 2, 'B': 3, 'O': 4, 'Y': 5}


class RubiksCubeBatch:
    """
    Batched Rubik's Cube state representation backed by PyTorch 2D tensor of shape (B, 54).
    Enables GPU/CPU SIMD parallel operations across thousands of cubes concurrently.
    """

    def __init__(
        self,
        batch_size: int = 1,
        states: torch.Tensor | None = None,
        device: torch.device | str | None = None
    ) -> None:
        if device is None:
            if states is not None and isinstance(states, torch.Tensor):
                self.device = states.device
            else:
                self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        if states is not None:
            if not isinstance(states, torch.Tensor):
                states = torch.tensor(states, dtype=torch.uint8)
            if states.dim() == 1:
                states = states.unsqueeze(0)
            self.states = states.to(device=self.device, dtype=torch.uint8)
            self.batch_size = self.states.shape[0]
        else:
            self.batch_size = batch_size
            solved = torch.tensor(SOLVED_STATE_LIST, dtype=torch.uint8, device=self.device)
            self.states = solved.unsqueeze(0).repeat(batch_size, 1)

        self.move_permutations = get_move_permutations(self.device)
        self.inverse_moves = get_inverse_moves(self.device)
        self.solved_state = torch.tensor(SOLVED_STATE_LIST, dtype=torch.uint8, device=self.device)

    def is_solved(self) -> torch.Tensor:
        """
        Vectorized goal check. Returns boolean tensor of shape (B,) indicating
        if each cube in the batch is in the solved state.
        """
        return (self.states == self.solved_state).all(dim=-1)

    def apply_move(self, move: int | str) -> RubiksCubeBatch:
        """
        Applies a single move to all cubes in the batch.
        Returns a new RubiksCubeBatch instance.
        """
        if isinstance(move, str):
            move_idx = MOVE_TO_INDEX[move]
        else:
            move_idx = int(move)
        new_states = self.states[:, self.move_permutations[move_idx]]
        return RubiksCubeBatch(states=new_states, device=self.device)

    def apply_moves(self, moves: list[int | str]) -> RubiksCubeBatch:
        """
        Applies a sequence of moves to all cubes in the batch.
        Returns a new RubiksCubeBatch instance.
        """
        curr = self.states
        for move in moves:
            if isinstance(move, str):
                move_idx = MOVE_TO_INDEX[move]
            else:
                move_idx = int(move)
            curr = curr[:, self.move_permutations[move_idx]]
        return RubiksCubeBatch(states=curr, device=self.device)

    def random_shuffle(self, num_moves: int = 4) -> tuple[RubiksCubeBatch, list[list[int]]]:
        """
        Independently scrambles each cube in the batch with `num_moves` random moves.
        Returns:
            (scrambled_batch, list_of_move_sequences)
        """
        B = self.batch_size
        curr = self.states.clone()
        scramble_history: list[list[int]] = [[] for _ in range(B)]

        for _ in range(num_moves):
            m_indices = torch.randint(0, 18, (B,), device=self.device)
            perms = self.move_permutations[m_indices]
            curr = torch.gather(curr, 1, perms)
            for i in range(B):
                scramble_history[i].append(m_indices[i].item())

        return RubiksCubeBatch(states=curr, device=self.device), scramble_history

    def expand_all(self) -> torch.Tensor:
        """
        Expands all 18 moves for each cube in the batch.
        Returns tensor of shape (B * 18, 54).
        """
        return expand_all_moves(self.states, self.move_permutations)

    def to(self, device: torch.device | str) -> RubiksCubeBatch:
        """Transfers the batch to the target device."""
        target_device = torch.device(device)
        return RubiksCubeBatch(states=self.states.to(target_device), device=target_device)

    def clone(self) -> RubiksCubeBatch:
        """Returns a deep copy of the batch."""
        return RubiksCubeBatch(states=self.states.clone(), device=self.device)

    def __len__(self) -> int:
        return self.batch_size

    def __getitem__(self, idx: int | slice | torch.Tensor) -> RubiksCubeBatch:
        sub_states = self.states[idx]
        if sub_states.dim() == 1:
            sub_states = sub_states.unsqueeze(0)
        return RubiksCubeBatch(states=sub_states, device=self.device)

    def to_strings(self) -> list[str]:
        """
        Converts each cube state in the batch to a 54-character string of face colors
        ('W', 'G', 'R', 'B', 'O', 'Y').
        """
        cpu_states = self.states.cpu().numpy()
        return ["".join(COLOR_LETTERS[c] for c in row) for row in cpu_states]

    @classmethod
    def from_strings(
        cls,
        cube_strings: list[str] | str,
        device: torch.device | str | None = None
    ) -> RubiksCubeBatch:
        """Constructs a RubiksCubeBatch from 54-char string representation(s)."""
        if isinstance(cube_strings, str):
            cube_strings = [cube_strings]
        data = []
        for s in cube_strings:
            if len(s) != 54:
                raise ValueError(f"Cube string must have length 54, got {len(s)}")
            data.append([LETTER_TO_COLOR[c] for c in s])
        tensor_data = torch.tensor(data, dtype=torch.uint8)
        return cls(states=tensor_data, device=device)

    def __repr__(self) -> str:
        return f"RubiksCubeBatch(batch_size={self.batch_size}, device='{self.device}')"
