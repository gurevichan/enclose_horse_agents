#!/usr/bin/env python3
import argparse
import random
import json
from typing import Optional
from utils import find_escape_path


def generate_puzzle(grid_size: int, water_density: float = 0.3, seed: Optional[int] = None) -> list:
    if seed is not None:
        random.seed(seed)
    
    grid = [[0 for _ in range(grid_size)] for _ in range(grid_size)]
    center = grid_size // 2
    
    for y in range(grid_size):
        for x in range(grid_size):
            if x == center and y == center:
                continue
            if random.random() < water_density:
                grid[y][x] = 1
    
    return grid


def print_grid(grid: list, show_horse: bool = True, escape_path: list = None):
    size = len(grid)
    center = size // 2
    path_set = set(escape_path) if escape_path else set()
    
    for y, row in enumerate(grid):
        line = ""
        for x, cell in enumerate(row):
            if show_horse and x == center and y == center:
                line += "🐴"
            elif (x, y) in path_set:
                line += "⬜"
            elif cell == 0:
                line += "🟩"
            else:
                line += "🟦"
        print(line)


def main():
    parser = argparse.ArgumentParser(description="Generate enclose.horse puzzle")
    parser.add_argument("grid_size", type=int, help="Size of the grid (e.g., 10 for 10x10)")
    parser.add_argument("--density", type=float, default=0.3, help="Water density (0.0-1.0)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--output", type=str, default=None, help="Output JSON file path")
    args = parser.parse_args()
    
    if args.grid_size < 3:
        parser.error("Grid size must be at least 3")
    if not 0 <= args.density <= 1:
        parser.error("Density must be between 0.0 and 1.0")
    
    grid = generate_puzzle(args.grid_size, args.density, args.seed)
    escape_path = find_escape_path(grid) or []
    
    print_grid(grid, escape_path=escape_path)
    print(f"\nGrid size: {args.grid_size}x{args.grid_size}")
    print(f"Horse position: ({args.grid_size // 2}, {args.grid_size // 2})")
    
    if escape_path:
        print(f"Escape path ({len(escape_path)} steps): {escape_path}")
    else:
        print("No escape possible - horse is trapped!")
    
    if args.output:
        puzzle_data = {
            "grid_size": args.grid_size,
            "horse_position": [args.grid_size // 2, args.grid_size // 2],
            "grid": grid
        }
        with open(args.output, "w") as f:
            json.dump(puzzle_data, f, indent=2)
        print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
