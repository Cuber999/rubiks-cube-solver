import random
import torch
from davi_net import DAVINet
from astar import a_star_solver
from utils import solved_cube, scramble_cube, MOVE_MAP

net = DAVINet()
net.load_state_dict(torch.load("models/cube_net.pth", map_location=torch.device('cpu')))
net.eval()

NUM_TESTS = 5
SCRAMBLE_LENGTH = 5

for i in range(NUM_TESTS):
    cube = solved_cube()
    scrambled, scramble_moves = scramble_cube(cube, n=SCRAMBLE_LENGTH)
    
    print(f"Test {i+1}:")
    print("Scramble moves:", scramble_moves)
    print("Scrambled cube:", scrambled)
    
    path, nodes_expanded = a_star_solver(scrambled, net, return_nodes=True)
    
    if path is not None:
        solved_test = scrambled[:]
        for move in path:
            solved_test = [solved_test[idx] for idx in MOVE_MAP[move]]
        
        print(f"Path length: {len(path)}, Nodes expanded: {nodes_expanded}")
        print("Solution moves:", path)
        print("Final cube state:", solved_test)
        print("Is solved:", solved_test == solved_cube())
    else:
        print("No solution found!")
    