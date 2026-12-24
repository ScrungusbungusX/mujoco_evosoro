import torch

print("GPU:", torch.cuda.get_device_name(0))

a = torch.randn(4096, 4096, device="cuda")
b = torch.randn(4096, 4096, device="cuda")

c = a @ b

torch.cuda.synchronize()

print("Matrix multiplication successful")
print("Result device:", c.device)
print("Result mean:", c.mean().item())
