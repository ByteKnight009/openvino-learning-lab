# OpenVINO Notes — User & Architecture Fundamentals  (ctrl+shift+V) for better view

## 1. Core Mental Model
* **PyTorch** is built for **training** (dynamic Python, autograd, flexible debugging).
* **OpenVINO** is an **inference and optimization toolkit**—think of it as **GCC/LLVM for neural networks**. It takes a trained model, strips away Python/training overhead, rewrites the math graph for speed, and compiles it into hardware-specific machine code (e.g., AVX/SIMD for CPU).
* **Weights alone are not enough:** Running a model always requires two things:
  1. **Weights** (the raw numbers / parameters)
  2. **Graph** (the sequence of operations, e.g., `MatMul -> Add -> GELU`)

---

## 2. The 4-Step OpenVINO User Pipeline
1. **Take a trained model** from PyTorch, ONNX, or Hugging Face.
2. **Convert to OpenVINO IR (Intermediate Representation)** via `ov.convert_model()` and `ov.save_model()`:
   * `.xml` — Graph topology (layers, connections, attributes like `transpose_b="true"`).
   * `.bin` — Raw model weights (compressed to FP16 by default when saved).
   * *Note:* Once exported to `.xml` + `.bin`, PyTorch is no longer needed to run the model.
3. **Optimize / Compress (Optional)** via NNCF or `optimum-intel` (e.g., FP32 $\rightarrow$ INT8 / INT4 quantization).
4. **Compile & Infer** via `ov.Core().compile_model(model, device_name="CPU")` (or `"GPU"`, `"AUTO"`).

---

## 3. Why OpenVINO Beats Eager PyTorch on CPU

| Aspect | PyTorch (Eager Mode) | OpenVINO Runtime |
| :--- | :--- | :--- |
| **Python Overhead** | Python executes `forward()` line-by-line, crossing the Python $\leftrightarrow$ C++ boundary **for every single layer**. | Crosses from Python to C++ **once** for the entire graph (or runs in pure C++ with zero Python). |
| **Graph Execution** | Runs one op at a time: `MatMul` $\rightarrow$ write to RAM $\rightarrow$ read from RAM $\rightarrow$ `Add` $\rightarrow$ write to RAM $\rightarrow$ `GELU`. RAM bandwidth becomes the bottleneck. | **Operator Fusion:** Sees the whole graph at compile time and fuses `MatMul + Add + GELU` into one kernel so intermediate values stay in **CPU registers / L1 cache**. |
| **Memory Management** | Dynamic allocations per layer + caching allocator + heavy Python/PyTorch baseline footprint. | **Static Memory Planning:** Runs liveness analysis at compile time, pre-allocates one minimal memory arena, and **reuses buffers** across non-overlapping layers. |
| **Memory Efficiency** | Higher baseline RAM usage. *(Can win only if input shapes vary wildly or the model sits idle.)* | **More memory-efficient** for steady inference (buffer reuse + weight compression + no Python runtime). |
| **Deployment & Threading** | Requires Python + PyTorch installed; Python's **GIL** limits multi-threaded concurrent inference. | Standalone C++ binary (`openvino.dll`); uses **oneTBB** thread pools (`InferRequest` / `AsyncInferQueue`) for true multi-core parallelism without the GIL. |

---

## 4. Lab 1 Recap (`lab1_core_runtime.py`)
* **Model:** `TinyMLP` (`Linear(128, 256) -> GELU -> Linear(256, 10)`)
* **Detected Devices:** `['CPU', 'GPU']`
* **Accuracy:** Max absolute difference vs. PyTorch = `1.19e-07` (FP32 machine epsilon, $2^{-23}$).
* **CPU Latency (1000 runs):**
  * PyTorch CPU: `0.4490 ms`
  * OpenVINO CPU: `0.2546 ms` (**~1.76x faster**)
* **Python 3.14+ Export Note:** `ov.convert_model(torch_model, example_input=...)` defaults to legacy `torch.jit.trace` (which triggers a `FutureWarning` on Python 3.14+). Modern approach:
  ```python
  exported = torch.export.export(torch_model, (sample_input,))
  ov_model = ov.convert_model(exported)