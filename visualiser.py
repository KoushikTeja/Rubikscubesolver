import pygame
import torch
import sys
import threading
from rubik_gpu.cube import RubiksCubeBatch
from rubik_gpu.moves import get_move_permutations, MOVE_NAMES
from rubik_gpu.search import ParallelIDAstarSolver

# Colors based on state values 0-5
# 0:U(White), 1:L(Green), 2:F(Red), 3:R(Blue), 4:B(Orange), 5:D(Yellow)
COLORS = [
    (255, 255, 255),  # White
    (0, 200, 0),  # Green
    (200, 0, 0),  # Red
    (0, 0, 200),  # Blue
    (255, 128, 0),  # Orange
    (255, 255, 0)  # Yellow
]

# Face offsets in the 54-element array
FACE_OFFSETS = {
    'U': 0, 'L': 9, 'F': 18, 'R': 27, 'B': 36, 'D': 45
}

# Grid positions for the 2D unfolded view (col, row)
FACE_GRID_POS = {
    'U': (1, 0),
    'L': (0, 1),
    'F': (1, 1),
    'R': (2, 1),
    'B': (3, 1),
    'D': (1, 2)
}

SQUARE_SIZE = 40
MARGIN = 4
FACE_SIZE = 3 * SQUARE_SIZE + 4 * MARGIN


class RubiksVisualizer:
    def __init__(self):
        pygame.init()
        self.width = 4 * FACE_SIZE
        self.height = 3 * FACE_SIZE + 50
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Rubik's Cube GPU Solver Visualizer")

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.cube_batch = RubiksCubeBatch(batch_size=1, device=self.device)
        self.move_perms = get_move_permutations(self.device)

        self.solver = ParallelIDAstarSolver(device=self.device)
        self.font = pygame.font.SysFont('Arial', 24)

        self.is_solving = False
        self.solution_path = []
        self.status_msg = "Use U,D,L,R,F,B to scramble (Shift for reverse). Press SPACE to solve."

    def apply_move(self, move_idx):
        if 0 <= move_idx < 18:
            perm = self.move_perms[move_idx].unsqueeze(0)
            self.cube_batch.states = torch.gather(self.cube_batch.states, 1, perm)

    def draw_face(self, face_name, state_tensor):
        col, row = FACE_GRID_POS[face_name]
        offset = FACE_OFFSETS[face_name]

        start_x = col * FACE_SIZE
        start_y = row * FACE_SIZE

        for i in range(9):
            r = i // 3
            c = i % 3
            val = state_tensor[offset + i].item()
            color = COLORS[val]

            x = start_x + MARGIN + c * (SQUARE_SIZE + MARGIN)
            y = start_y + MARGIN + r * (SQUARE_SIZE + MARGIN)

            pygame.draw.rect(self.screen, color, (x, y, SQUARE_SIZE, SQUARE_SIZE))
            pygame.draw.rect(self.screen, (0, 0, 0), (x, y, SQUARE_SIZE, SQUARE_SIZE), 2)

    def draw(self):
        self.screen.fill((50, 50, 50))
        state_tensor = self.cube_batch.states[0]

        for face_name in FACE_OFFSETS.keys():
            self.draw_face(face_name, state_tensor)

        # Draw status message
        text = self.font.render(self.status_msg, True, (255, 255, 255))
        self.screen.blit(text, (20, 3 * FACE_SIZE + 10))

        pygame.display.flip()

    def solve_thread(self):
        self.status_msg = "Solving..."
        self.is_solving = True

        path = self.solver.solve_single(self.cube_batch)

        if path is not None:
            self.status_msg = f"Solved in {len(path)} moves! Animating..."
            for move_idx in path:
                self.apply_move(move_idx)
                self.draw()
                pygame.time.delay(300)
            self.status_msg = "Solved! Use keys to scramble."
        else:
            self.status_msg = "Failed to find solution within max depth."

        self.is_solving = False

    def handle_input(self, event):
        if self.is_solving:
            return

        if event.type == pygame.KEYDOWN:
            shift = pygame.key.get_mods() & pygame.KMOD_SHIFT
            move_map = {
                pygame.K_u: 0,
                pygame.K_d: 3,
                pygame.K_l: 6,
                pygame.K_r: 9,
                pygame.K_f: 12,
                pygame.K_b: 15
            }

            if event.key in move_map:
                base_move = move_map[event.key]
                move_idx = base_move + 2 if shift else base_move
                self.apply_move(move_idx)
                self.status_msg = f"Applied move: {MOVE_NAMES[move_idx]}"

            elif event.key == pygame.K_SPACE:
                threading.Thread(target=self.solve_thread, daemon=True).start()

    def run(self):
        running = True
        clock = pygame.time.Clock()

        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                else:
                    self.handle_input(event)

            self.draw()
            clock.tick(60)

        pygame.quit()
        sys.exit()


if __name__ == "__main__":
    app = RubiksVisualizer()
    app.run()
