#!/usr/bin/env python3
from __future__ import annotations
from collections import deque
from typing import Union
import numpy as np

DIRECTIONS = [(0, -1), (0, 1), (-1, 0), (1, 0)]

Grid = Union[list[list[int]], np.ndarray]


def _get_cell(grid: Grid, x: int, y: int) -> int:
    if isinstance(grid, np.ndarray):
        return grid[y, x]
    return grid[y][x]


def _get_size(grid: Grid) -> int:
    if isinstance(grid, np.ndarray):
        return grid.shape[0]
    return len(grid)


def is_edge(x: int, y: int, size: int) -> bool:
    return x == 0 or x == size - 1 or y == 0 or y == size - 1


def find_escape_path(grid: Grid, start: tuple[int, int] = None) -> list[tuple[int, int]] | None:
    """BFS to find shortest path from start to any edge. Returns path or None if trapped."""
    size = _get_size(grid)
    if start is None:
        center = size // 2
        start = (center, center)
    
    if is_edge(start[0], start[1], size):
        return [start]
    
    queue = deque([(start, [start])])
    visited = {start}
    
    while queue:
        (x, y), path = queue.popleft()
        
        for dx, dy in DIRECTIONS:
            nx, ny = x + dx, y + dy
            
            if not (0 <= nx < size and 0 <= ny < size):
                continue
            if _get_cell(grid, nx, ny) != 0 or (nx, ny) in visited:
                continue
            
            new_path = path + [(nx, ny)]
            
            if is_edge(nx, ny, size):
                return new_path
            
            visited.add((nx, ny))
            queue.append(((nx, ny), new_path))
    
    return None


def can_escape(grid: Grid, start: tuple[int, int] = None) -> bool:
    """Check if there's any path from start to edge. More efficient than find_escape_path when path not needed."""
    size = _get_size(grid)
    if start is None:
        center = size // 2
        start = (center, center)
    
    if is_edge(start[0], start[1], size):
        return True
    
    queue = deque([start])
    visited = {start}
    
    while queue:
        x, y = queue.popleft()
        
        for dx, dy in DIRECTIONS:
            nx, ny = x + dx, y + dy
            
            if not (0 <= nx < size and 0 <= ny < size):
                continue
            if _get_cell(grid, nx, ny) != 0 or (nx, ny) in visited:
                continue
            
            if is_edge(nx, ny, size):
                return True
            
            visited.add((nx, ny))
            queue.append((nx, ny))
    
    return False


def get_enclosed_size(grid: Grid, start: tuple[int, int] = None) -> int:
    """Flood fill from start to count reachable cells (enclosed territory size)."""
    size = _get_size(grid)
    if start is None:
        center = size // 2
        start = (center, center)
    
    queue = deque([start])
    visited = {start}
    
    while queue:
        x, y = queue.popleft()
        
        for dx, dy in DIRECTIONS:
            nx, ny = x + dx, y + dy
            
            if not (0 <= nx < size and 0 <= ny < size):
                continue
            if _get_cell(grid, nx, ny) != 0 or (nx, ny) in visited:
                continue
            
            visited.add((nx, ny))
            queue.append((nx, ny))
    
    return len(visited)

