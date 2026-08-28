"""
Moves module: Face Turn Metric (FTM) moves, permutation tensors, and vectorized operations.
"""
import torch

MOVE_NAMES = [
    "L", "L'", "L2",
    "R", "R'", "R2",
    "U", "U'", "U2",
    "D", "D'", "D2",
    "F", "F'", "F2",
    "B", "B'", "B2"
]

MOVE_TO_INDEX = {name: i for i, name in enumerate(MOVE_NAMES)}

# Inverse move index mapping
# L (0) <-> L' (1), L2 (2) <-> L2 (2)
# R (3) <-> R' (4), R2 (5) <-> R2 (5)
# U (6) <-> U' (7), U2 (8) <-> U2 (8)
# D (9) <-> D' (10), D2 (11) <-> D2 (11)
# F (12) <-> F' (13), F2 (14) <-> F2 (14)
# B (15) <-> B' (16), B2 (17) <-> B2 (17)
INVERSE_MOVES_LIST = [1, 0, 2, 4, 3, 5, 7, 6, 8, 10, 9, 11, 13, 12, 14, 16, 15, 17]


def _build_move_permutations_list() -> list[list[int]]:
    """
    Constructs the 18 permutation vectors for the 54 facelet representation.
    
    Face layout:
      0: UP (White, W)    - indices 0..8
      1: LEFT (Green, G)  - indices 9..17
      2: FRONT (Red, R)   - indices 18..26
      3: RIGHT (Blue, B)  - indices 27..35
      4: BACK (Orange, O) - indices 36..44
      5: DOWN (Yellow, Y) - indices 45..53
    """
    face_cw = [6, 3, 0, 7, 4, 1, 8, 5, 2]

    def rotate_face(p: list[int], face_idx: int) -> None:
        base = face_idx * 9
        orig = list(p)
        for i in range(9):
            p[base + i] = orig[base + face_cw[i]]

    def get_identity() -> list[int]:
        return list(range(54))

    # 1. U (Up - Face 0 CW)
    p_u = get_identity()
    rotate_face(p_u, 0)
    p_u[38], p_u[11], p_u[20], p_u[29] = 11, 20, 29, 38
    p_u[37], p_u[10], p_u[19], p_u[28] = 10, 19, 28, 37
    p_u[36], p_u[9],  p_u[18], p_u[27] = 9,  18, 27, 36

    # 2. L (Left - Face 1 CW)
    p_l = get_identity()
    rotate_face(p_l, 1)
    p_l[0], p_l[44], p_l[45], p_l[18] = 44, 45, 18, 0
    p_l[3], p_l[41], p_l[48], p_l[21] = 41, 48, 21, 3
    p_l[6], p_l[38], p_l[51], p_l[24] = 38, 51, 24, 6

    # 3. F (Front - Face 2 CW)
    p_f = get_identity()
    rotate_face(p_f, 2)
    p_f[6], p_f[17], p_f[47], p_f[27] = 17, 47, 27, 6
    p_f[7], p_f[14], p_f[46], p_f[30] = 14, 46, 30, 7
    p_f[8], p_f[11], p_f[45], p_f[33] = 11, 45, 33, 8

    # 4. R (Right - Face 3 CW)
    p_r = get_identity()
    rotate_face(p_r, 3)
    p_r[8], p_r[26], p_r[53], p_r[36] = 26, 53, 36, 8
    p_r[5], p_r[23], p_r[50], p_r[39] = 23, 50, 39, 5
    p_r[2], p_r[20], p_r[47], p_r[42] = 20, 47, 42, 2

    # 5. B (Back - Face 4 CW)
    p_b = get_identity()
    rotate_face(p_b, 4)
    p_b[2], p_b[35], p_b[51], p_b[9]  = 35, 51, 9, 2
    p_b[1], p_b[32], p_b[52], p_b[12] = 32, 52, 12, 1
    p_b[0], p_b[29], p_b[53], p_b[15] = 29, 53, 15, 0

    # 6. D (Down - Face 5 CW)
    p_d = get_identity()
    rotate_face(p_d, 5)
    p_d[24], p_d[15], p_d[42], p_d[33] = 15, 42, 33, 24
    p_d[25], p_d[16], p_d[43], p_d[34] = 16, 43, 34, 25
    p_d[26], p_d[17], p_d[44], p_d[35] = 17, 44, 35, 26

    def compose(p1: list[int], p2: list[int]) -> list[int]:
        return [p1[p2[i]] for i in range(54)]

    base_moves = {'L': p_l, 'R': p_r, 'U': p_u, 'D': p_d, 'F': p_f, 'B': p_b}
    
    # 18 moves: L, L', L2, R, R', R2, U, U', U2, D, D', D2, F, F', F2, B, B', B2
    moves_18 = []
    for m_name in ['L', 'R', 'U', 'D', 'F', 'B']:
        m1 = base_moves[m_name]
        m2 = compose(m1, m1)
        m3 = compose(m2, m1)
        # Order: M (CW), M' (CCW = 3x CW), M2 (180 = 2x CW)
        moves_18.extend([m1, m3, m2])
        
    return moves_18


MOVE_PERMUTATIONS_LIST = _build_move_permutations_list()

# Default device agnostic constants
_DEFAULT_DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MOVE_PERMUTATIONS = torch.tensor(MOVE_PERMUTATIONS_LIST, dtype=torch.long, device=_DEFAULT_DEVICE)
INVERSE_MOVES = torch.tensor(INVERSE_MOVES_LIST, dtype=torch.long, device=_DEFAULT_DEVICE)


def get_move_permutations(device: torch.device | str | None = None) -> torch.Tensor:
    """Returns (18, 54) long tensor on the specified device."""
    if device is None:
        device = _DEFAULT_DEVICE
    return torch.tensor(MOVE_PERMUTATIONS_LIST, dtype=torch.long, device=device)


def get_inverse_moves(device: torch.device | str | None = None) -> torch.Tensor:
    """Returns (18,) long tensor on the specified device."""
    if device is None:
        device = _DEFAULT_DEVICE
    return torch.tensor(INVERSE_MOVES_LIST, dtype=torch.long, device=device)


def apply_batch_moves(
    states: torch.Tensor,
    move_indices: torch.Tensor | list[int] | int,
    permutations: torch.Tensor | None = None
) -> torch.Tensor:
    """
    Applies move(s) to a batch of cube states of shape (B, 54).
    
    - If move_indices is an int: applies that single move to all B cubes.
    - If move_indices is a 1D tensor / list of length B: applies move_indices[i] to cube i.
    - If move_indices is a sequence of moves: applies them sequentially.
    """
    if permutations is None:
        permutations = MOVE_PERMUTATIONS.to(states.device)
    else:
        permutations = permutations.to(states.device)

    if isinstance(move_indices, int):
        return states[:, permutations[move_indices]]

    if isinstance(move_indices, str):
        move_idx = MOVE_TO_INDEX[move_indices]
        return states[:, permutations[move_idx]]

    if isinstance(move_indices, list):
        if len(move_indices) == states.shape[0] and all(isinstance(x, int) for x in move_indices):
            # Per-cube move
            move_tensor = torch.tensor(move_indices, dtype=torch.long, device=states.device)
            perms = permutations[move_tensor] # (B, 54)
            return torch.gather(states, 1, perms)
        else:
            # Sequential moves
            curr = states
            for m in move_indices:
                idx = MOVE_TO_INDEX[m] if isinstance(m, str) else m
                curr = curr[:, permutations[idx]]
            return curr

    if isinstance(move_indices, torch.Tensor):
        if move_indices.dim() == 0:
            return states[:, permutations[move_indices.item()]]
        elif move_indices.shape[0] == states.shape[0]:
            perms = permutations[move_indices.to(states.device)]
            return torch.gather(states, 1, perms)
        else:
            # Sequence of moves
            curr = states
            for m in move_indices:
                curr = curr[:, permutations[m.item()]]
            return curr

    raise ValueError(f"Unsupported move_indices type: {type(move_indices)}")


def expand_all_moves(states: torch.Tensor, permutations: torch.Tensor | None = None) -> torch.Tensor:
    """
    Expands all 18 moves simultaneously for a batch of states (B, 54).
    Returns tensor of shape (B * 18, 54).
    """
    if permutations is None:
        permutations = MOVE_PERMUTATIONS.to(states.device)
    else:
        permutations = permutations.to(states.device)
        
    expanded = states[:, permutations] # (B, 18, 54)
    return expanded.reshape(-1, 54)
