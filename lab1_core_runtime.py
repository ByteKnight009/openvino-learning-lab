import time
import numpy as np
import torch
import torch.nn as nn
import openvino as ov

class TinyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(128, 256),
            nn.GELU(),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        return self.net(x)

torch_model = TinyMLP().eval()
sample_input = torch.randn(1, 128)

# 1. Convert PyTorch model to OpenVINO Model
ov_model = ov.convert_model(torch_model, example_input=sample_input)

# 2. Save as OpenVINO IR (.xml graph + .bin weights)
ov.save_model(ov_model, "tiny_mlp.xml")

# 3. Compile for CPU
core = ov.Core()
print("Available devices:", core.available_devices)
compiled_model = core.compile_model(ov_model, "CPU")

# 4. Verify numerical accuracy against PyTorch
with torch.no_grad():
    pt_out = torch_model(sample_input).numpy()

np_input = sample_input.numpy()
ov_out = compiled_model(np_input)[0]
print(f"Max abs diff (PyTorch vs OpenVINO): {np.max(np.abs(pt_out - ov_out)):.2e}")

# 5. Latency comparison (1000 runs)
N = 1000
t0 = time.perf_counter()
with torch.no_grad():
    for _ in range(N):
        _ = torch_model(sample_input)
pt_ms = (time.perf_counter() - t0) * 1000 / N

t0 = time.perf_counter()
for _ in range(N):
    _ = compiled_model(np_input)
ov_ms = (time.perf_counter() - t0) * 1000 / N

print(f"PyTorch CPU avg:  {pt_ms:.4f} ms")
print(f"OpenVINO CPU avg: {ov_ms:.4f} ms")