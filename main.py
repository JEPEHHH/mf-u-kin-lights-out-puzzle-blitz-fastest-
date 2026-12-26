#!/usr/bin/env python3
"""
Lights Out Puzzle Solver - Fastest Exact Solver
Standard library only, Python 3.13, offline.

Solves Lights Out puzzles using Gaussian elimination over GF(2)
with bitset (Python int) representation for efficiency.

Usage: python3 main.py <input_file>
  Input: first line "R C", then R lines of C chars ('1'=lit, '0'=dark)
  Output: R lines of C chars ('1'=press, '0'=no press)
"""

import sys
import time


def read_board(path: str):
    """Read puzzle from file. Returns (R, C, initial_board as list of int bitsets)."""
    with open(path, 'r') as f:
        lines = f.read().strip().split('\n')
    R, C = map(int, lines[0].split())
    board = []
    for i in range(1, R + 1):
        row = 0
        for j, ch in enumerate(lines[i].strip()):
            if ch == '1':
                row |= (1 << j)
        board.append(row)
    return R, C, board


def print_solution(presses, R, C):
    """Print solution to stdout: R lines of C chars."""
    for i in range(R):
        row = presses[i]
        line = ''
        for j in range(C):
            line += '1' if (row >> j) & 1 else '0'
        print(line)


def toggle(board, r, c, R, C):
    """Toggle cell (r,c) and its orthogonal neighbors. Returns new board."""
    new_board = board[:]
    # Toggle self
    new_board[r] ^= (1 << c)
    # Toggle up
    if r > 0:
        new_board[r-1] ^= (1 << c)
    # Toggle down
    if r < R - 1:
        new_board[r+1] ^= (1 << c)
    # Toggle left
    if c > 0:
        new_board[r] ^= (1 << (c-1))
    # Toggle right
    if c < C - 1:
        new_board[r] ^= (1 << (c+1))
    return new_board


def gaussian_elimination(R, C, initial_board):
    """
    Solve Lights Out using Gaussian elimination over GF(2).
    Uses bitset representation (Python int) for each row of the matrix.
    
    Variables: presses[r][c] for each cell, flattened as press[r*C + c].
    Equations: for each cell (r,c), sum of presses affecting it = initial[r][c] (mod 2).
    
    Returns list of press bitsets, or None if no solution.
    """
    N = R * C  # number of variables
    
    # Build augmented matrix: each row is (equation_bitset, rhs_bit)
    # equation_bitset[i] has bits set for variables that affect cell i
    # rhs is initial_board flattened
    
    # Precompute neighbor effects: for each cell, which presses affect it
    # A cell (r,c) is affected by presses at: (r,c), (r-1,c), (r+1,c), (r,c-1), (r,c+1)
    
    # Matrix rows: aug[i] = (coeff_bitset, rhs)
    aug = []
    for r in range(R):
        for c in range(C):
            coeff = 0
            # Press at (r,c) affects cell (r,c)
            coeff |= (1 << (r * C + c))
            # Press at (r-1,c) affects cell (r,c)
            if r > 0:
                coeff |= (1 << ((r-1) * C + c))
            # Press at (r+1,c) affects cell (r,c)
            if r < R - 1:
                coeff |= (1 << ((r+1) * C + c))
            # Press at (r,c-1) affects cell (r,c)
            if c > 0:
                coeff |= (1 << (r * C + (c-1)))
            # Press at (r,c+1) affects cell (r,c)
            if c < C - 1:
                coeff |= (1 << (r * C + (c+1)))
            
            rhs = (initial_board[r] >> c) & 1
            aug.append((coeff, rhs))
    
    # Gaussian elimination
    row = 0
    for col in range(N):
        # Find pivot row
        pivot = -1
        for i in range(row, N):
            if (aug[i][0] >> col) & 1:
                pivot = i
                break
        
        if pivot == -1:
            continue  # No pivot in this column, skip
        
        # Swap
        aug[row], aug[pivot] = aug[pivot], aug[row]
        
        # Eliminate this column from other rows
        for i in range(N):
            if i != row and ((aug[i][0] >> col) & 1):
                # XOR with pivot row
                aug[i] = (aug[i][0] ^ aug[row][0], aug[i][1] ^ aug[row][1])
        
        row += 1
    
    # Check for inconsistency
    for i in range(row, N):
        if aug[i][0] == 0 and aug[i][1] == 1:
            return None  # No solution
    
    # Back substitution: extract solution
    solution = [0] * N
    for i in range(row - 1, -1, -1):
        # Find the pivot column for this row
        pivot_col = -1
        for col in range(N):
            if (aug[i][0] >> col) & 1:
                pivot_col = col
                break
        if pivot_col == -1:
            continue
        solution[pivot_col] = aug[i][1]
    
    # Convert to press bitsets
    presses = []
    for r in range(R):
        row_val = 0
        for c in range(C):
            if solution[r * C + c]:
                row_val |= (1 << c)
        presses.append(row_val)
    
    return presses


def solve(R, C, initial_board):
    """Solve the Lights Out puzzle. Returns press board or None."""
    return gaussian_elimination(R, C, initial_board)


def verify(presses, initial_board, R, C):
    """Verify that applying presses solves the puzzle."""
    board = initial_board[:]
    for r in range(R):
        for c in range(C):
            if (presses[r] >> c) & 1:
                board = toggle(board, r, c, R, C)
    # Check all cells are 0
    for r in range(R):
        if board[r] != 0:
            return False
    return True


def main():
    if len(sys.argv) != 2:
        print("Usage: python3 main.py <input_file>", file=sys.stderr)
        sys.exit(1)
    
    path = sys.argv[1]
    start = time.perf_counter()
    
    R, C, initial_board = read_board(path)
    presses = solve(R, C, initial_board)
    
    if presses is None:
        print("No solution exists", file=sys.stderr)
        sys.exit(1)
    
    # Verify
    if not verify(presses, initial_board, R, C):
        print("Solution verification failed", file=sys.stderr)
        sys.exit(1)
    
    print_solution(presses, R, C)
    
    elapsed = time.perf_counter() - start
    # Write timing to stderr for performance measurement
    print(f"# TIME: {elapsed:.6f}s", file=sys.stderr)


if __name__ == '__main__':
    main()
