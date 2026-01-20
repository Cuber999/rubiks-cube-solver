import random
from copy import deepcopy
import torch

MOVES = ['U','U\'','D','D\'','L','L\'','R','R\'','F','F\'','B','B\'']

INVERSE = {
    'U': "U'", "U'": 'U',
    'D': "D'", "D'": 'D',
    'F': "F'", "F'": 'F',
    'B': "B'", "B'": 'B',
    'L': "L'", "L'": 'L',
    'R': "R'", "R'": 'R'
}

# Each list contains indices to permute for that move
MOVE_MAP = {

    "U": [
        2,0,3,1,
        4,5,6,7,
        20,21,10,11,
        16,17,14,15,
        8,9,18,19,
        12,13,22,23
    ],

    "U'": [
        1,3,0,2,
        4,5,6,7,
        16,17,10,11,
        20,21,14,15,
        12,13,18,19,
        8,9,22,23
    ],

    "D": [
        0,1,2,3,
        6,4,7,5,
        8,9,20,21,
        12,13,16,17,
        18,19,10,11,
        22,23,14,15
    ],

    "D'": [
        0,1,2,3,
        5,7,4,6,
        8,9,18,19,
        12,13,22,23,
        16,17,10,11,
        20,21,14,15
    ],

    "F": [
        0,1,19,17,
        22,20,6,7,
        10,8,11,9,
        12,13,14,15,
        16,5,18,4,
        2,21,3,23
    ],

    "F'": [
        0,1,20,22,
        19,17,6,7,
        9,11,8,10,
        12,13,14,15,
        16,3,18,2,
        5,21,4,23
    ],

    "B": [
        21,23,2,3,
        4,5,16,18,
        8,9,10,11,
        14,12,15,13,
        0,17,1,19,
        20,6,22,7
    ],

    "B'": [
        16,18,2,3,
        4,5,21,23,
        8,9,10,11,
        13,15,12,14,
        7,17,6,19,
        20,0,22,1
    ],

    "L": [
        8,1,10,3,
        12,5,14,7,
        4,9,6,11,
        0,13,2,15,
        18,16,19,17,
        20,21,22,23
    ],

    "L'": [
        12,1,14,3,
        8,5,10,7,
        0,9,2,11,
        4,13,6,15,
        17,19,16,18,
        20,21,22,23
    ],

    "R": [
        0,9,2,11,
        4,13,6,15,
        8,5,10,7,
        12,1,14,3,
        16,17,18,19,
        22,20,23,21
    ],

    "R'": [
        0,13,2,15,
        4,9,6,11,
        8,1,10,3,
        12,5,14,7,
        16,17,18,19,
        21,23,20,22
    ],
}

def apply_move(state, move):
    perm = MOVE_MAP[move]
    return [state[perm[i]] for i in range(24)]

def solved_cube():
    return [
        0,0,0,0,  # U
        1,1,1,1,  # D
        2,2,2,2,  # F
        3,3,3,3,  # B
        4,4,4,4,  # L
        5,5,5,5   # R
    ]

def scramble_cube(cube, n=10):
    moves = random.choices(MOVES, k=n)
    scrambled = deepcopy(cube)
    for m in moves:
        scrambled = apply_move(scrambled, m)
    return scrambled, moves

def cube_to_tensor(cube):
    """Convert cube to a PyTorch tensor for network input"""
    return torch.tensor(cube, dtype=torch.float).unsqueeze(0)  # shape: [1,24]
