import numpy as np
import torch
import torch.nn as nn
import openvino as ov

# 1. Define TinyMLP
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

torch.manual_seed(42)
model = TinyMLP().eval()
sample_input = torch.randn(1, 128)

# 2. Export PyTorch -> ONNX (static shape [1, 128])
onnx_path = "tiny_mlp.onnx"
torch.onnx.export(
    model,
    sample_input,
    onnx_path,
    input_names=["x"],
    output_names=["logits"],
    opset_version=18,
    dynamo=False,  # Uses standard exporter (avoids extra onnxscript dependency)
)
print(f"Exported to {onnx_path}")

# 3. Run PyTorch baseline
with torch.no_grad():
    pt_out = model(sample_input).numpy()

# 4. Load & Compile ONNX directly in OpenVINO (NO convert_model / NO .xml)
core = ov.Core()
ov_model = core.read_model(onnx_path)
print("ONNX Input :", ov_model.inputs[0])
print("ONNX Output:", ov_model.outputs[0])

compiled_model = core.compile_model(ov_model, "CPU")
infer_request = compiled_model.create_infer_request()

# 5. Explicit 5-step inference using ov.Tensor
input_tensor = ov.Tensor(sample_input.numpy())
infer_request.set_input_tensor(input_tensor)
infer_request.infer()
ov_out = infer_request.get_output_tensor().data

# 6. Verify numerical accuracy
max_diff = np.max(np.abs(pt_out - ov_out))
print(f"Max absolute diff (PyTorch vs OpenVINO-ONNX): {max_diff:.2e}")