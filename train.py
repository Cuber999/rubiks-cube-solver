import torch
import torch.nn as nn
import torch.optim as optim
from davi_net import DAVINet
from utils import solved_cube, scramble_cube
import os
import random

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = DAVINet().to(device)
optimizer = optim.Adam(net.parameters(), lr=1e-3)
criterion = nn.MSELoss()

EPOCHS = 20
STEPS_PER_EPOCH = 50000
MAX_SCRAMBLE_START = 5
MAX_SCRAMBLE_END = 20

for epoch in range(EPOCHS):
    total_loss = 0
    max_scramble = MAX_SCRAMBLE_START + (MAX_SCRAMBLE_END - MAX_SCRAMBLE_START) * (epoch / EPOCHS)

    for _ in range(STEPS_PER_EPOCH):
        cube = solved_cube()
        scramble_len = random.randint(1, int(max_scramble))
        scrambled, moves = scramble_cube(cube, n=scramble_len)

        x = torch.tensor(scrambled, dtype=torch.float32, device=device)
        y = torch.tensor([len(moves)], dtype=torch.float32, device=device)

        pred = net(x)
        loss = criterion(pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / STEPS_PER_EPOCH
    print(f"Epoch {epoch+1}/{EPOCHS} | Max scramble: {int(max_scramble)} | Avg Loss: {avg_loss:.4f}")

torch.save(net.state_dict(), "cube_net.pth")
print("Training complete")