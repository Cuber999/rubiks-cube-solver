import heapq
from copy import deepcopy
from davi_net import DAVINet
from utils import MOVES, INVERSE, apply_move, cube_to_tensor

def a_star_solver(start_cube, net, return_nodes=False):
    solved = [
        0,0,0,0, 1,1,1,1, 2,2,2,2,
        3,3,3,3, 4,4,4,4, 5,5,5,5
    ]
    start_tensor = cube_to_tensor(start_cube)
    net.eval()

    heap = [(net(start_tensor).item(), 0, start_cube, [])]
    visited = set()
    visited.add(tuple(start_cube))

    nodes_expanded = 0

    while heap:
        f, g, cube, path = heapq.heappop(heap)
        nodes_expanded += 1

        if cube == solved:
            if return_nodes:
                return path, nodes_expanded
            return path

        for move in MOVES:
            next_cube = apply_move(cube, move)
            next_tuple = tuple(next_cube)
            if next_tuple in visited:
                continue
            visited.add(next_tuple)
            h = net(cube_to_tensor(next_cube)).item()
            heapq.heappush(heap, (g + 1 + h, g + 1, next_cube, path + [move]))

    if return_nodes:
        return None, nodes_expanded
    return None
