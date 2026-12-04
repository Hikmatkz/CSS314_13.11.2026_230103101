"""Shared deterministic cellular automaton kernel for Tasks 2 and 3."""
import hashlib

def initial_grid(n):
    # Deterministic binary state; avoid random module version differences.
    return bytearray(((i * 1103515245 + 12345) >> 16) & 1 for i in range(n))

def update_cell(left, center, right):
    # Elementary cellular automaton Rule 90 (XOR of neighbours).
    return left ^ right

def update_full(src):
    n = len(src)
    dst = bytearray(n)
    for i in range(n):
        dst[i] = update_cell(src[(i - 1) % n], src[i], src[(i + 1) % n])
    return dst

def sha(data):
    return hashlib.sha256(bytes(data)).hexdigest()
