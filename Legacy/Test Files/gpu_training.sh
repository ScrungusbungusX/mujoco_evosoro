#!/bin/bash
export HSA_OVERRIDE_GFX_VERSION=10.3.0

python - <<'PY'
import torch
import time

device = torch.device("cuda")

model = torch.nn.Sequential(
    torch.nn.Linear(119, 256),
    torch.nn.Tanh(),
    torch.nn.Linear(256, 256),
    torch.nn.Tanh(),
    torch.nn.Linear(256, 8),
).to(device)

x = torch.randn(1024, 119, device=device)

start = time.time()

for _ in range(1000):
    y = model(x)

torch.cuda.synchronize()

print(f"Device: {device}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"1000 forward passes: {time.time() - start:.3f}s")
print(f"Output device: {y.device}")
PY
