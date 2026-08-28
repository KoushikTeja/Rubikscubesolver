"""
Search module: GPU SIMD Parallel BFS Solver and Parallel IDA* Solver.
"""
from __future__ import annotations
import os
import torch
from .moves import (
    MOVE_NAMES,
    MOVE_TO_INDEX,
    INVERSE_MOVES_LIST,
    get_move_permutations,
    get_inverse_moves,
    expand_all_moves
)
from .cube import RubiksCubeBatch, SOLVED_STATE_LIST
from .pattern_database import CornerPatternDatabase


class ParallelGPUBFSSolver:
    """
    High-throughput multi-instance parallel Breadth-First Search (BFS) solver.
    Simultaneously explores move trees for a batch of cubes on GPU/CPU SIMD tensors.
    """

    def __init__(self, device: torch.device | str | None = None) -> None:
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.move_permutations = get_move_permutations(self.device)
        self.inverse_moves = get_inverse_moves(self.device)
        self.solved_state = torch.tensor(SOLVED_STATE_LIST, dtype=torch.uint8, device=self.device)

    def solve_batch(
        self,
        states: torch.Tensor | RubiksCubeBatch,
        max_depth: int = 6
    ) -> list[list[int] | None]:
        """
        Solves an entire batch of scrambled cubes concurrently using tensor parallel BFS.
        
        Args:
            states: (B, 54) uint8 tensor or RubiksCubeBatch.
            max_depth: Maximum BFS search depth (default 6).
            
        Returns:
            list of length B containing optimal move sequences (list[int]) for each cube.
        """
        if isinstance(states, RubiksCubeBatch):
            states_tensor = states.states.to(self.device)
        else:
            if states.dim() == 1:
                states = states.unsqueeze(0)
            states_tensor = states.to(device=self.device, dtype=torch.uint8)

        B = states_tensor.shape[0]
        solutions: list[list[int] | None] = [None] * B

        # Check depth 0 solved states
        solved_mask = (states_tensor == self.solved_state).all(dim=-1)
        remaining_indices = []
        for i in range(B):
            if solved_mask[i].item():
                solutions[i] = []
            else:
                remaining_indices.append(i)

        if not remaining_indices:
            return solutions

        active_states = states_tensor[remaining_indices]
        active_instance_ids = torch.tensor(remaining_indices, dtype=torch.long, device=self.device)

        # Level history for back-pointer path reconstruction
        level_history = []
        level_history.append({
            'parent_idx': torch.full((len(remaining_indices),), -1, dtype=torch.long, device=self.device),
            'move_taken': torch.full((len(remaining_indices),), -1, dtype=torch.long, device=self.device),
            'instance_ids': active_instance_ids
        })

        curr_states = active_states
        curr_instance_ids = active_instance_ids

        for depth in range(1, max_depth + 1):
            N = curr_states.shape[0]
            if N == 0:
                break

            # Vectorized expansion across all 18 moves: (N, 18, 54) -> (18*N, 54)
            expanded = curr_states[:, self.move_permutations]
            flat_expanded = expanded.reshape(-1, 54)

            flat_instance_ids = curr_instance_ids.repeat_interleave(18)
            flat_parent_idx = torch.arange(N, device=self.device).repeat_interleave(18)
            flat_moves_taken = torch.arange(18, device=self.device).repeat(N)

            # Vectorized goal check
            goal_reached = (flat_expanded == self.solved_state).all(dim=-1)

            if goal_reached.any():
                solved_positions = torch.where(goal_reached)[0]
                for p in solved_positions:
                    inst_id = flat_instance_ids[p].item()
                    if solutions[inst_id] is None:
                        # Backtrack path
                        path = [flat_moves_taken[p].item()]
                        curr_p = flat_parent_idx[p].item()
                        for prev_depth in range(depth - 1, 0, -1):
                            prev_hist = level_history[prev_depth]
                            path.append(prev_hist['move_taken'][curr_p].item())
                            curr_p = prev_hist['parent_idx'][curr_p].item()
                        path.reverse()
                        solutions[inst_id] = path

            # Early termination if all cubes are solved
            if all(s is not None for s in solutions):
                break

            if depth == max_depth:
                break

            # Filter out branches belonging to solved instances
            unsolved_instances = [inst.item() for inst in flat_instance_ids]
            unsolved_mask = torch.tensor(
                [solutions[inst] is None for inst in unsolved_instances],
                dtype=torch.bool,
                device=self.device
            )

            next_states = flat_expanded[unsolved_mask]
            next_inst_ids = flat_instance_ids[unsolved_mask]
            next_parents = flat_parent_idx[unsolved_mask]
            next_moves = flat_moves_taken[unsolved_mask]

            level_history.append({
                'parent_idx': next_parents,
                'move_taken': next_moves,
                'instance_ids': next_inst_ids
            })

            curr_states = next_states
            curr_instance_ids = next_inst_ids

        return solutions

    def solve_single(
        self,
        state: torch.Tensor | RubiksCubeBatch,
        max_depth: int = 6
    ) -> list[int] | None:
        """Solves a single cube state using parallel BFS."""
        solutions = self.solve_batch(state, max_depth=max_depth)
        return solutions[0]


class ParallelIDAstarSolver:
    """
    Parallel IDA* (Iterative Deepening A*) solver guided by the Corner Pattern Database heuristic.
    Capable of finding optimal solutions for deeper scramble depths.
    """

    def __init__(
        self,
        database_path: str | None = None,
        database: CornerPatternDatabase | None = None,
        device: torch.device | str | None = None
    ) -> None:
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        if database is not None:
            self.database = database
        else:
            self.database = CornerPatternDatabase(file_path=database_path, device=self.device)

        self.move_permutations = get_move_permutations(self.device)
        self.inverse_moves = INVERSE_MOVES_LIST
        self.solved_state = torch.tensor(SOLVED_STATE_LIST, dtype=torch.uint8, device=self.device)

    def solve(
        self,
        state: torch.Tensor | RubiksCubeBatch,
        max_depth: int = 15
    ) -> list[int] | None:
        """
        Solves a single cube using Iterative Deepening A* guided by the corner pattern database.
        """
        if isinstance(state, RubiksCubeBatch):
            state_tensor = state.states[0].to(self.device)
        else:
            if state.dim() == 2:
                state_tensor = state[0].to(self.device, dtype=torch.uint8)
            else:
                state_tensor = state.to(self.device, dtype=torch.uint8)

        if (state_tensor == self.solved_state).all():
            return []

        h_init = self.database.get_heuristic(state_tensor)
        bound = max(1, h_init)

        move_perms = self.move_permutations

        while bound <= max_depth:
            next_bound = float('inf')
            # Depth-first search branch and bound
            stack = [(state_tensor, 0, -1, [])]

            while stack:
                curr_state, g, last_move, path = stack.pop()

                if (curr_state == self.solved_state).all():
                    return path

                h = self.database.get_heuristic(curr_state)
                f = g + h
                if f > bound:
                    if f < next_bound:
                        next_bound = f
                    continue

                if g >= bound:
                    continue

                # Expand moves
                for m in range(17, -1, -1):
                    # Avoid immediate inverse move
                    if last_move != -1 and m == self.inverse_moves[last_move]:
                        continue

                    next_state = curr_state[move_perms[m]]
                    stack.append((next_state, g + 1, m, path + [m]))

            if next_bound == float('inf'):
                break
            bound = next_bound

        return None

    def solve_batch(
        self,
        states: torch.Tensor | RubiksCubeBatch,
        max_depth: int = 15
    ) -> list[list[int] | None]:
        """Solves a batch of cubes using IDA*."""
        if isinstance(states, RubiksCubeBatch):
            states_tensor = states.states
        else:
            states_tensor = states

        B = states_tensor.shape[0]
        results = []
        for i in range(B):
            sol = self.solve(states_tensor[i], max_depth=max_depth)
            results.append(sol)
        return results
