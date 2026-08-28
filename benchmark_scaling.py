import time
import argparse
import torch
from rubik_gpu.cube import RubiksCubeBatch
from rubik_gpu.moves import get_move_permutations
from rubik_gpu.pattern_database import CornerPatternDatabase


def run_benchmark(batch_size: int, num_steps: int, device: str):
    print(f"--- Benchmarking Rubik's Cube SIMD GPU Solver ---")
    print(f"Device: {device}")
    print(f"Batch Size: {batch_size:,} cubes")
    print(f"Steps: {num_steps}")

    torch_device = torch.device(device)

    # 1. Initialize Cubes
    t0 = time.time()
    cubes = RubiksCubeBatch(batch_size=batch_size, device=torch_device)
    t1 = time.time()
    print(f"Initialization took: {t1 - t0:.4f}s")

    # 2. Get move permutations
    move_perms = get_move_permutations(torch_device)

    # 3. Benchmark Moves
    print("\nBenchmarking Random Moves...")
    states = cubes.states
    total_moves = batch_size * num_steps

    # Pre-generate random moves for the benchmark to isolate move execution time
    random_moves = torch.randint(0, 18, (num_steps, batch_size), device=torch_device)

    # Synchronize before timing if CUDA
    if torch_device.type == 'cuda':
        torch.cuda.synchronize()

    t_start_moves = time.time()

    for step in range(num_steps):
        moves = random_moves[step]
        # We need to gather the correct permutation for each cube based on its move.
        # move_perms is (18, 54). moves is (B,).
        # We want to select the permutation for each cube: selected_perms is (B, 54)
        selected_perms = move_perms[moves]
        # Now apply the permutation to each cube in the batch
        # states is (B, 54). We want to do states[b, i] = states[b, selected_perms[b, i]]
        # We can use torch.gather
        states = torch.gather(states, 1, selected_perms)

    if torch_device.type == 'cuda':
        torch.cuda.synchronize()

    t_end_moves = time.time()
    move_duration = t_end_moves - t_start_moves
    throughput = total_moves / move_duration if move_duration > 0 else 0

    print(f"Move Execution Time: {move_duration:.4f}s")
    print(f"Throughput (Nodes Per Second): {throughput:,.0f} NPS")

    # 4. Benchmark Pattern Database Loading & Lookup
    print("\nBenchmarking Pattern Database Heuristic...")
    t2 = time.time()
    # Let the DB try to load a canonical file, or build a small one if it doesn't exist
    pdb = CornerPatternDatabase(device=torch_device, auto_build_depth=4)
    t3 = time.time()
    print(f"PDB Initialization/Loading Time: {t3 - t2:.4f}s")

    if torch_device.type == 'cuda':
        torch.cuda.synchronize()

    t_start_heur = time.time()
    heuristics = pdb.get_heuristic_batch(states)
    if torch_device.type == 'cuda':
        torch.cuda.synchronize()

    t_end_heur = time.time()
    heur_duration = t_end_heur - t_start_heur
    heur_throughput = batch_size / heur_duration if heur_duration > 0 else 0

    print(f"Heuristic Lookup Time (Batch): {heur_duration:.4f}s")
    print(f"Heuristic Throughput: {heur_throughput:,.0f} Lookups/sec")

    print("\nBenchmark Complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark Rubik's Cube GPU Tensor Operations")
    parser.add_argument("--batch-size", type=int, default=100000, help="Number of cubes to process in parallel")
    parser.add_argument("--steps", type=int, default=100, help="Number of random moves to apply")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to run on (cuda/cpu)")

    args = parser.parse_args()

    try:
        run_benchmark(args.batch_size, args.steps, args.device)
    except Exception as e:
        print(f"Benchmark failed: {e}")
