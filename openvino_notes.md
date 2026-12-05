# OpenVINO Notes — User & Architecture Fundamentals  (ctrl+shift+V) for better view

## 1. Core Mental Model
- **PyTorch** is built for **training** (dynamic Python, autograd, flexible debugging).
- **OpenVINO** is an **inference and optimization toolkit**—think of it as **GCC/LLVM for neural networks**. It takes a trained model, strips away Python/training overhead, rewrites the math graph for speed, and compiles it into hardware-specific machine code (e.g., AVX/SIMD for CPU).
- **Weights alone are not enough:** Running a model always requires two things:
  1. **Weights** (the raw numbers / parameters)
  2. **Graph** (the sequence of operations, e.g., `MatMul -> Add -> GELU`)

---

## 2. The 4-Step OpenVINO User Pipeline
1. **Take a trained model** from PyTorch, ONNX, or Hugging Face.
2. **Convert to OpenVINO IR (Intermediate Representation)** via `ov.convert_model()` and `ov.save_model()`:
   - `.xml` — Graph topology (layers, connections, attributes like `transpose_b="true"`).
   - `.bin` — Raw model weights (compressed to FP16 by default when saved).
   - *Note:* Once exported to `.xml` + `.bin`, PyTorch is no longer needed to run the model.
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
- **Model:** `TinyMLP` (`Linear(128, 256) -> GELU -> Linear(256, 10)`)
- **Detected Devices:** `['CPU', 'GPU']`
- **Accuracy:** Max absolute difference vs. PyTorch = `1.19e-07` (FP32 machine epsilon, $2^{-23}$).
- **CPU Latency (1000 runs):**
  - PyTorch CPU: `0.4490 ms`
  - OpenVINO CPU: `0.2546 ms` (**~1.76x faster**)
- **Python 3.14+ Export Note:** `ov.convert_model(torch_model, example_input=...)` defaults to legacy `torch.jit.trace` (which triggers a `FutureWarning` on Python 3.14+). Modern approach:
  ```python
  exported = torch.export.export(torch_model, (sample_input,))
  ov_model = ov.convert_model(exported)
  ```

---

## 5. Core API Methods (`ov.Model` vs. `ov.CompiledModel`)

- **`ov.Model`**: A hardware-independent math graph in memory. You can inspect it, reshape inputs, quantize it, or save it—**you cannot run inference on it yet**.
- **`ov.CompiledModel`**: A hardware-specific compiled executable (e.g., fused AVX kernels for CPU or shaders for GPU)—**ready to run inference**.

| Method | Input | Output | Available In | Key Detail |
| :--- | :--- | :--- | :--- | :--- |
| **`read_model`** | File on disk (IR, ONNX, TF, TFLite, Paddle) | `ov.Model` | C++ & Python | Reads IR directly; auto-converts other formats. **No PyTorch files.** |
| **`convert_model`** | File on disk **or** live Python object (PyTorch, TF, Paddle) | `ov.Model` | **Python only** | Required to bring a live PyTorch `nn.Module` into OpenVINO. |
| **`save_model`** | `ov.Model` | `.xml` + `.bin` on disk | **Python only** | Compresses FP32 weights to **FP16 by default** to halve file size (`compress_to_fp16=False` for FP32). |
| **`compile_model`** | `ov.Model` **or** File on disk | `ov.CompiledModel` | C++ & Python | Runs graph optimizations/fusion and compiles for target hardware (`CPU`, `GPU`, `AUTO`). |

- **Why PyTorch files aren't supported in `read_model` / `compile_model`:** ONNX, TF, and IR files contain a self-contained static graph + weights. A PyTorch `.pt`/`.pth` file is usually just a pickled `state_dict` of weights while the graph lives in Python code—so `convert_model` must trace/export the live Python object first.
- **Why `convert_model` / `save_model` are Python-only:** Conversion happens during offline preparation where Python/PyTorch are installed. Production C++ apps only need `read_model` or `compile_model`.
- **Shortcut:** If you already have `model.xml` (or `.onnx`) on disk and don't need to modify the graph, call `core.compile_model("model.xml", "CPU")` directly without `read_model`.

---

## 6. Detailed Workflow Stages

### A. Model Preparation
- **Translation (`ov.convert_model`):** Maps framework ops (e.g., `aten::linear`, `aten::gelu`) to OpenVINO's standard op set (`MatMul`, `Add`, `Gelu`).
- **Static vs. Dynamic Shapes:** Static shapes (e.g., `[1, 3, 224, 224]`) enable stronger compiler optimizations; dynamic shapes (e.g., `[-1, 128]`) allow variable batch sizes or sequence lengths.
- **Embedded Preprocessing (`PrePostProcessor`):** Bakes resizing, normalization, or layout conversions (`NHWC` $\rightarrow$ `NCHW`) directly into the `.xml` graph so they run in C++ instead of Python/NumPy.
- **Production vs. Convenience Workflow:** Convert once offline to `.xml`/`.bin` for production so the deployed app never touches PyTorch.

### B. Model Optimization & Compression (NNCF)
Reduces numerical precision (FP32/FP16 $\rightarrow$ INT8/INT4/3-bit) for 2x–4x faster CPU inference and lower RAM usage—without changing your inference code.
- **Post-Training Quantization (`nncf.quantize`):** Best for CNNs, vision models, and MLPs. Uses ~300 unlabeled calibration samples to measure activation ranges and quantizes both **weights and activations to INT8** (no retraining). *Accuracy-Aware Quantization* automatically reverts sensitive layers to FP16/FP32 if accuracy drops.
- **Weight Compression (`nncf.compress_weights`):** Best for **LLMs and Transformers** (memory-bandwidth-bound). Compresses only weights (`Linear`, `Convolution`, `Embedding`) to **INT8**, **INT4**, or **3-bit**—often data-free (or data-aware via GPTQ).
- **In-Training Compression (QAT & Pruning):** Inserts fake-quantization or pruning wrappers into the PyTorch training loop for a few epochs of fine-tuning if PTQ causes unacceptable accuracy loss.

### C. Running Inference (The 4-Object Lifecycle)
1. **`ov.Core()`:** Runtime manager that discovers hardware plugins (`CPU`, `GPU`, `NPU`) and manages global settings like model caching.
2. **`core.compile_model(model, device, config)`:** Performs operator fusion, static memory planning, and kernel selection. Supports **Performance Hints**:
   - `LATENCY` — Fastest single request (uses all CPU cores on 1 inference).
   - `THROUGHPUT` — Max total requests/sec (splits CPU cores into parallel streams).
3. **`InferRequest`:** Owns pre-allocated input/output buffers for an inference run.
   - **Synchronous (`compiled_model(x)` / `infer()`):** Blocks until finished; simplest for single-stream latency.
   - **Asynchronous (`AsyncInferQueue` / `start_async()`):** Runs multiple requests in parallel on OpenVINO's **oneTBB** C++ thread pool, bypassing Python's GIL.
4. **Device Routing (`AUTO` / `MULTI`):** Passing `"AUTO"` starts inference immediately on CPU while compiling for GPU in the background, then seamlessly switches to GPU once ready.

---

## 7. Deployment Options

| Option | How It Works | When to Use |
| :--- | :--- | :--- |
| **1. OpenVINO Runtime (Local)** | App loads `.xml` + `.bin` in-process and runs on local CPU/GPU/NPU. | Desktop apps, edge devices, robotics, standalone C++/Python services. |
| **2. OpenVINO Model Server (OVMS)** | Dedicated C++ inference server (usually Docker) accessed over **gRPC / REST** (including OpenAI-compatible APIs for LLMs). | Web backends or cloud setups where multiple clients share a central server. |
| **3. `torch.compile(..., backend="openvino")`** | Stays 100% inside PyTorch; automatically delegates supported subgraphs to OpenVINO and falls back to PyTorch for unsupported ops. | Complex PyTorch codebases where you want an instant speedup with a 1-line change and no manual IR export. |

---

## 8. High-Level Architecture & Inference Engineering

OpenVINO follows a decoupled, 5-layer architecture (mapping directly to the `src/` directories in the C++ repo):

```text
  [ PyTorch / ONNX / TF / IR ]
               │
               ▼
  1. Frontends (src/frontends/)     ──► Parses framework graphs into ov::Model
               │
               ▼
  2. Core & IR (src/core/)          ──► Hardware-independent graph (ov::Model),
               │                        shape inference, & common optimizations
               ▼
  3. Plugins (src/plugins/)         ──► Hardware backends (CPU, GPU, NPU, AUTO)
               │                        that fuse ops & emit ov::CompiledModel
               ▼
  4. Runtime Execution              ──► InferRequest executes on hardware (oneTBB)
```

- **Bindings (`src/bindings/`):** Thin wrappers exposing the C++ core to Python, C, and Node.js. Learning the Python API (`ov.Core`, `ov.Model`, `ov.Tensor`) mirrors ~90% of the C++ API (`ov::Core`, `ov::Model`, `ov::Tensor`).
- **Inference Engineering (Contribution Layers):**
  1. **Frontends (`src/frontends/`):** Translating framework ops (e.g., PyTorch `aten::*`) into OpenVINO ops + numerical layer tests *(best starting point for first PRs)*.
  2. **Core & Transformations (`src/core/`, `src/common/transformations/`):** Hardware-independent graph rewrite passes, dynamic shape inference, and `PrePostProcessor` ops.
  3. **Device Plugins (`src/plugins/intel_cpu/`, `intel_gpu/`):** Operator fusion rules, static memory planning, threading, and JIT SIMD/kernel emitters.
  4. **APIs & Bindings (`src/bindings/`):** Exposing C++ capabilities cleanly to Python/C/JS and `torch.compile`.

---

## 9. What Inference Actually Is (Step-by-Step)

- **Training** = Forward pass $\rightarrow$ loss $\rightarrow$ backpropagation $\rightarrow$ weight update.
- **Inference** = **Forward pass only** ($y = f(x)$ with frozen weights, zero gradients).

Once `compile_model()` finishes, every inference follows 5 explicit steps:
1. **Create Workspace (`create_infer_request`):** Allocates an `InferRequest` holding dedicated input, intermediate, and output buffers so parallel requests never overwrite each other.
2. **Preprocess & Wrap (`ov.Tensor`):** Converts raw data into the exact expected shape & dtype (`[1, 128]`, `f32`) and wraps the memory buffer (often zero-copy over NumPy or `float*`).
3. **Bind Input (`set_input_tensor`):** Attaches the input tensor to the model's input port.
4. **Execute (`infer()` or `start_async()`):** Runs the compiled, fused kernels on hardware (synchronous for single-request latency; asynchronous for parallel throughput).
5. **Read & Postprocess (`get_output_tensor`):** Reads raw output logits and converts them into final predictions (e.g., `argmax`, bounding boxes, decoded tokens).

---

## 10. `benchmark_app` Lab & Performance Analysis (`tiny_mlp.xml`)

### Commands Used
Because `tiny_mlp.xml` was exported with a dynamic input shape `[?,?]`, `-shape "[1,128]"` is required so `benchmark_app` knows what size random input tensor to generate:

```powershell
benchmark_app -m tiny_mlp.xml -d CPU -hint latency -shape "[1,128]" -t 10 -pc
benchmark_app -m tiny_mlp.xml -d CPU -hint throughput -shape "[1,128]" -t 10
benchmark_app -m tiny_mlp.xml -d GPU -hint latency -shape "[1,128]" -t 10
```

### Results Comparison (`TinyMLP`, Input `[1, 128]`, `float32`)

| Mode | Streams / Requests | Threads (HT) | Median Latency | Throughput (FPS) | Compile Time |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CPU Latency** | 1 stream (sync) | 10 (HT Off) | **41.10 µs** | 10,736.65 FPS | 449.76 ms |
| **CPU Throughput** | 8 streams (async) | 12 (HT On) | 116.60 µs | **18,388.37 FPS** | 163.33 ms |
| **GPU Latency** | 1 stream (sync) | — (`f16`, 80 EUs) | 328.10 µs | 2,468.73 FPS | 8,347.22 ms |

### Key Takeaways
- **Live Proof of Operator Fusion (`-pc` output):**
  ```text
  __module.net.0/...  EXECUTED   FullyConnected   brgemm_avx2_f32   0.030 ms
  __module.net.1/...  NOT_RUN    Gelu             undef             0.000 ms
  __module.net.2/...  EXECUTED   FullyConnected   brgemm_avx2_f32   0.009 ms
  ```
  `Gelu` shows `NOT_RUN` (`0.000 ms`) because oneDNN fused `MatMul + Bias + GELU` into a single JIT-compiled **`brgemm_avx2_f32`** (Batch-Reduce GEMM on 256-bit AVX2 registers, 8 `f32` values/instruction) kernel, keeping intermediate values in CPU registers instead of bouncing to RAM.
- **`LATENCY` vs. `THROUGHPUT`:**
  - **`LATENCY`** throws 10 threads at 1 synchronous request and disables Hyper-Threading to avoid core/cache contention (fastest single response: **41.10 µs**).
  - **`THROUGHPUT`** avoids Amdahl's Law on small ops by splitting the CPU into **8 async streams** with Hyper-Threading enabled—individual latency rises to 116.60 µs, but total throughput jumps **1.71x** to **18,388 FPS**.
- **Why CPU Beat Integrated GPU by ~8x Here:**
  - **Compile Time (`8.3s` vs. `~0.2s`):** GPU plugin generates OpenCL C code and compiles it via the Intel Graphics Compiler (mitigated in production using `CACHE_DIR`).
  - **Dispatch Overhead (`~300 µs`):** Host-to-device OpenCL command submission dwarfs ~39 µs of actual math. GPUs overtake CPUs only on large models or large batch sizes (high arithmetic intensity).
- **Reading `benchmark_app` Metrics:**
  - **Always trust `Median` latency** over `Average` (OS background interrupts cause `Max` spikes that skew the average).
  - **Cold Start:** `First inference` (e.g., `12.78 ms`) is excluded from steady-state stats because it includes thread wake-up, page faults, and cache warm-up.
  - **Throughput (FPS):** Total inputs processed per second:
    $$\text{Throughput} = \frac{\text{Count} \times \text{Batch Size}}{\text{Duration (s)}} = \frac{183,888 \times 1}{10.00023\text{ s}} = 18,388.37\text{ FPS}$$