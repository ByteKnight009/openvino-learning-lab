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

## 6. Core API Methods (`ov.Model` vs. `ov.CompiledModel`)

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

## 7. Detailed Workflow Stages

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

## 8. Deployment Options

| Option | How It Works | When to Use |
| :--- | :--- | :--- |
| **1. OpenVINO Runtime (Local)** | App loads `.xml` + `.bin` in-process and runs on local CPU/GPU/NPU. | Desktop apps, edge devices, robotics, standalone C++/Python services. |
| **2. OpenVINO Model Server (OVMS)** | Dedicated C++ inference server (usually Docker) accessed over **gRPC / REST** (including OpenAI-compatible APIs for LLMs). | Web backends or cloud setups where multiple clients share a central server. |
| **3. `torch.compile(..., backend="openvino")`** | Stays 100% inside PyTorch; automatically delegates supported subgraphs to OpenVINO and falls back to PyTorch for unsupported ops. | Complex PyTorch codebases where you want an instant speedup with a 1-line change and no manual IR export. |

---

## 9. High-Level Architecture & Inference Engineering

OpenVINO follows a decoupled architecture that maps directly to the `src/` directories in the C++ repository:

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
- **What Inference Engineering Means (Contribution Layers):**
  Instead of only calling `compile_model()` as a user, inference engineers optimize the C++ compiler, graph optimizer, and runtime *behind* those APIs:
1. **Frontends (`src/frontends/pytorch/`, `onnx/`, `jax/`):** Translating framework ops (e.g., PyTorch `aten::reverse` or `quantized::relu6`) into OpenVINO ops + numerical layer tests *(best starting point for first PRs)*.
2. **Core & Graph Transformations (`src/core/`, `src/common/transformations/`):** Hardware-independent compiler passes that rewrite `ov::Model` graphs, improve dynamic shape inference, or extend `PrePostProcessor`.
3. **Device Plugins (`src/plugins/intel_cpu/`, `intel_gpu/`):** Pure performance engineering—operator fusion rules, static memory planning, threading, and low-level JIT SIMD/kernel emitters (AVX, ARM, RISC-V).
4. **APIs & Bindings (`src/bindings/`):** Exposing C++ capabilities cleanly to Python/C/Node.js and improving `torch.compile` integration.

---

## 10. What Inference Actually Is (Step-by-Step)

- **Training** = Forward pass $\rightarrow$ calculate loss $\rightarrow$ backpropagation (gradients) $\rightarrow$ update weights.
- **Inference** = **Forward pass only**. Weights are frozen, no gradients are computed, and the model acts as a pure mathematical function $y = f(x)$.

Once `compile_model()` finishes, every inference follows **5 explicit steps**:
1. **Create an Inference Request (`create_infer_request`):** Allocates an `InferRequest` (workspace) holding dedicated input, intermediate, and output memory buffers so multiple requests can run in parallel without overwriting each other.
2. **Preprocess Input & Wrap in `ov.Tensor`:** Converts raw data into a numeric array matching the model's exact shape and dtype (e.g., `[1, 128]`, `float32`) and wraps it in an `ov.Tensor` (often zero-copy over NumPy or C++ `float*`).
3. **Bind Input (`set_input_tensor`):** Attaches the input `ov.Tensor` to the model's input port.
4. **Execute Forward Pass (`infer()` or `start_async()`):** Runs the compiled, fused kernels on target hardware:
  - **Synchronous (`infer()`):** Blocks until computation finishes.
  - **Asynchronous (`start_async()` + `wait()`):** Runs in the background on OpenVINO's thread pool so the app can preprocess the next input concurrently.
5. **Read Output & Postprocess (`get_output_tensor`):** Reads raw output logits and converts them into final predictions (e.g., `argmax`, bounding boxes, decoded tokens).

---

## 11. `benchmark_app` Lab & Performance Analysis (`tiny_mlp.xml`)

### Commands Used
Because `tiny_mlp.xml` was exported with a dynamic input shape `[?,?]`, `-shape "[1,128]"` is required so `benchmark_app` knows what size random input tensor to generate:

```powershell
# 1. CPU Latency + per-layer performance counters (-pc)
benchmark_app -m tiny_mlp.xml -d CPU -hint latency -shape "[1,128]" -t 10 -pc

# 2. CPU Throughput (parallel async streams)
benchmark_app -m tiny_mlp.xml -d CPU -hint throughput -shape "[1,128]" -t 10

# 3. GPU Latency
benchmark_app -m tiny_mlp.xml -d GPU -hint latency -shape "[1,128]" -t 10
```

### Results Comparison (`TinyMLP`, Input `[1, 128]`, `float32`)

| Mode | Streams / Requests | Threads (HT) | Median Latency | Throughput (FPS) | Compile Time |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CPU Latency** | 1 stream (sync) | 10 (HT Off) | **41.10 µs** | 10,736.65 FPS | 449.76 ms |
| **CPU Throughput** | 8 streams (async) | 12 (HT On) | 116.60 µs | **18,388.37 FPS** | 163.33 ms |
| **GPU Latency** | 1 stream (sync) | — (`f16`, 80 EUs) | 328.10 µs | 2,468.73 FPS | 8,347.22 ms |

### Deep-Dive Takeaways
- **Live Proof of Operator Fusion (`-pc` output):**
  ```text
  __module.net.0/...  Status.EXECUTED   layerType: FullyConnected   execType: brgemm_avx2_f32   realTime: 0.030 ms
  __module.net.1/...  Status.NOT_RUN    layerType: Gelu             execType: undef             realTime: 0.000 ms
  __module.net.2/...  Status.EXECUTED   layerType: FullyConnected   execType: brgemm_avx2_f32   realTime: 0.009 ms
  ```
- `Gelu` shows `Status.NOT_RUN` (`0.000 ms`) because oneDNN fused `MatMul + Bias + GELU` into a single JIT-compiled **`brgemm_avx2_f32`** kernel.
- **`brgemm`** = Batch-Reduce GEMM (cache-friendly matrix multiply); **`avx2`** = 256-bit SIMD vector registers (8 `float32` values per instruction via Xbyak JIT assembly); **`f32`** = 32-bit float. Bias + GELU execute directly inside `YMM` registers before writing to RAM once.
- **`LATENCY` vs. `THROUGHPUT` (Streams, Threads & Amdahl's Law):**
  - **`LATENCY`** runs 1 synchronous request with 10 threads (**intra-op parallelism**) and **disables Hyper-Threading** to prevent logical threads on the same physical core from fighting over L1/L2 cache and execution units (fastest single response: **41.10 µs**).
  - **`THROUGHPUT`** avoids Amdahl's Law on tiny matrices by splitting the CPU into **8 independent async streams** with **Hyper-Threading enabled** (**inter-op parallelism**). Individual request latency rises to 116.60 µs, but total system output jumps **1.71x** to **18,388.37 FPS**.
- **Why CPU Beat Integrated GPU by ~8x Here:**
  - **Compile Time (`8,347 ms` vs. `163–449 ms`):** CPU JIT-assembles x86 instructions in memory in milliseconds; GPU generates OpenCL C source and compiles it via the Intel Graphics Compiler (mitigated in production by setting `CACHE_DIR` in `ov.Core()`).
  - **Dispatch Overhead (`~300 µs`):** Host-to-device OpenCL command submission, driver handoff, and signaling dwarf ~39 µs of actual math. GPUs overtake CPUs only on large models or large batch sizes (high arithmetic intensity).
- **How to Read `benchmark_app` Logs:**
  - **Steps 4–7:** Check input/output shapes, dtypes, and `Compile model` time.
  - **Step 8:** Focus on `PERFORMANCE_HINT`, `OPTIMAL_NUMBER_OF_INFER_REQUESTS`, `NUM_STREAMS`, `INFERENCE_NUM_THREADS`, `INFERENCE_PRECISION_HINT`, and `RUNTIME_REQUIREMENTS` (`isa=Intel AVX2 with Intel DL Boost`).
  - **Step 10 (`First inference`):** Cold-start latency (e.g., `12.78 ms`) includes OS thread wake-up, page faults, and cache warm-up—excluded from steady-state stats.
  - **Step 11 (`Median` vs. `Average`):** Always trust **`Median`** latency; Windows background interrupts cause `Max` spikes that skew `Average`.
  - **Throughput (FPS):** Total inputs ("frames") processed per second:
    $$\text{Throughput} = \frac{\text{Count} \times \text{Batch Size}}{\text{Duration (s)}} = \frac{183,888 \times 1}{10.00023\text{ s}} = 18,388.37\text{ FPS}$$

---

## 12. Model Conversion & ONNX Basics (`lab2_onnx_basics.py`)

- **What ONNX Is:** *Open Neural Network Exchange* (`.onnx`) is a framework-agnostic Protocol Buffers format storing **both the static computation graph and weights** in a single self-contained file (models >2 GB store weights in external data files alongside `.onnx`).
- **Direct OpenVINO Execution:** OpenVINO's native C++ **ONNX Frontend** (`src/frontends/onnx/`) allows `core.read_model()`, `core.compile_model()`, and `benchmark_app` to load `.onnx` files directly—no manual `.xml`/`.bin` conversion required.
- **ONNX vs. OpenVINO IR:**
  - **ONNX:** Best for cross-runtime portability (OpenVINO, ONNX Runtime, TensorRT).
  - **OpenVINO IR (`.xml`/`.bin` via `ov.convert_model` / `ovc`):** Best for production OpenVINO deployments—faster startup (skips ONNX frontend parsing) and built-in FP16 weight compression.
- **Lab 2 Benchmark (`benchmark_app -m tiny_mlp.onnx -d CPU -hint latency -t 5 -pc`):**
  - Exported with static input shape `[1, 128]` (`x`) and output `[1, 10]` (`logits`) — no `-shape` flag required.
  - **Read / Compile:** `28.12 ms` read (`NETWORK_NAME: onnx_Frontend_IR`), `71.30 ms` compile.
  - **Fusion & Kernel Selection:** `Gelu` fused (`NOT_RUN`), Layer 1 used `brgemm_avx2_f32` (`0.023 ms`), Layer 2 switched to lightweight `gemm_mlas_f32` (`0.002 ms`).
  - **Performance:** Median latency dropped to **26.00 µs** (**14,531.49 FPS**).

---

## 13. CPU vs. GPU Batch-Size Crossover Experiment (`tiny_mlp.xml`)

### Benchmark Sweep Command
Used `tiny_mlp.xml` (which has a dynamic input shape `[?,?]`) to sweep batch sizes across CPU and integrated GPU:

```powershell
$batches = @(1, 256, 1024, 4096, 16384)
foreach ($b in$batches) {
    foreach ($dev in @("CPU", "GPU")) {
        Write-Host "`n=== $dev | Batch: $b ===" -ForegroundColor Cyan
        benchmark_app -m tiny_mlp.xml -d $dev -hint latency -shape "[$b,128]" -t 5 |
            Select-String -Pattern "Compile model took|Median:|Throughput:"
    }
}
```
*(Note: Because `tiny_mlp.xml` has no explicit batch layout, `benchmark_app` reports `Throughput` in batches/sec; compare **Median Latency** directly or compute `Throughput × Batch Size` for total samples/sec.)*

### Observed Behavior
- **Small Batches (`1`, `256`):** **CPU wins** easily.
- **Large Batches (`4096`, `16384`):** **GPU overtakes CPU.**

### Why the Crossover Happens
Every inference takes two components of time:

$$T_{\text{total}} = T_{\text{overhead}} + T_{\text{compute}}(B)$$

1. **Amortizing the Fixed Dispatch Tax ($T_{\text{overhead}}$):**
   - **CPU:** Virtually zero dispatch overhead (~1–5 µs) because the CPU is already running the host program and owns system RAM directly.
   - **GPU:** Pays a fixed **~250–300 µs** OpenCL host-to-device tax on *every* call (command packaging, Windows graphics driver handoff, waking the GPU, and signaling completion).
   - At $B = 1$, that ~300 µs tax is ~90% of total GPU runtime. At $B = 4096$, it averages to less than **0.07 µs per sample** and becomes negligible.
2. **Arithmetic Intensity (Memory-Bound $\rightarrow$ Compute-Bound):**
   - In Layer 1 (`[B, 128] × [128, 256]`), the weight matrix $W_1$ is read from memory once and reused across all $B$ input vectors.
   - At $B = 1$ (**memory-bound**), compute units sit idle waiting on weight reads for a single vector.
   - At $B = 4096$ (**compute-bound**), total math (FLOPs) scales **$4,096\times$** while weight memory reads stay **$1\times$**. High arithmetic intensity shifts the bottleneck from memory/dispatch latency to raw compute throughput.
3. **Hardware Parallelism & Precision (`FP32` vs. `FP16`):**

| Factor | CPU | Integrated GPU |
| :--- | :--- | :--- |
| **Parallelism** | 10 cores with AVX2 (fast cores, lower core count) | **80 Execution Units (EUs)** built for massive thread-level parallelism |
| **Default Precision** | `float32` | **`float16`** (2x less memory traffic, higher math throughput per EU) |
| **Scaling with $B$** | $T_{\text{compute}}$ grows steeply once all 10 cores are saturated | $T_{\text{compute}}$ stays flat until all 80 EUs are saturated |

At small batches, most of the GPU's 80 EUs sit idle; at large batches, all 80 EUs fire in parallel in `float16`, overtaking the 10-core CPU.

---

## 14. Standalone C++ Inference Application (`cpp_lab`)

### Setup & Prerequisites
- **SDK:** Downloaded the official OpenVINO `2026.5.0` Windows C++ Runtime archive and extracted it to `C:\OpenVINO_Workspace\openvino_cpp` (provides C++ headers, `.lib` import libraries, and `runtime\cmake\OpenVINOConfig.cmake`).
- **Toolchain:** CMake `4.4.3` + Visual Studio 18 Build Tools (MSVC `cl.exe`).

### CMake Configuration & Build
`CMakeLists.txt` locates the runtime via `find_package(OpenVINO REQUIRED COMPONENTS Runtime)` and links the `openvino::runtime` target:

```powershell
# 1. Configure
cmake -B build -DOpenVINO_DIR="C:\OpenVINO_Workspace\openvino_cpp\runtime\cmake"

# 2. Build Release binary
cmake --build build --config Release

# 3. Expose OpenVINO & oneTBB DLLs for the current session
$env:PATH = "C:\OpenVINO_Workspace\openvino_cpp\runtime\bin\intel64\Release;C:\OpenVINO_Workspace\openvino_cpp\runtime\3rdparty\tbb\bin;$env:PATH"

# 4. Run standalone binary (zero Python / zero PyTorch)
.\build\Release\tiny_mlp_infer.exe ..\tiny_mlp.xml CPU
```

### Key C++ API Takeaways (`main.cpp`)
- **Explicit Overload for Dynamic Shapes:** Passing a bare initializer list `{1, 128}` to `model->reshape()` causes an MSVC overload ambiguity (`error C2668`); wrap it explicitly as `model->reshape(ov::PartialShape{1, 128})`.
- **Zero-Copy Input Wrapping:** `ov::Tensor(ov::element::f32, {1, 128}, input_data.data())` wraps the `std::vector<float>` buffer directly without copying.
- **Direct Output Access:** `infer_request.get_output_tensor().data<const float>()` reads raw output logits directly from the pre-allocated output buffer.

### End-to-End CPU Latency Progression (`TinyMLP`, `[1, 128]`)

| Setup | Latency | Speedup vs. PyTorch |
| :--- | :--- | :--- |
| **PyTorch Eager (Python)** | `449.00 µs` (avg) | `1.0x` |
| **OpenVINO Runtime (Python)** | `254.60 µs` (avg) | `1.76x` |
| **OpenVINO Runtime (C++ `tiny_mlp_infer.exe`)** | **`83.05 µs`** (avg, 10k runs) | **`5.41x`** |
| **`benchmark_app` (C++ median)** | `41.10 µs` (median) | `~10.9x` |

- **Why C++ Beat Python OpenVINO by ~3x:** Removing the Python loop and Python $\leftrightarrow$ C++ binding overhead saved ~170 µs per inference—critical on a small model where the actual AVX2 math takes ~39 µs.
- **Average vs. Median:** `83.05 µs` is the arithmetic mean (which absorbs Windows OS scheduling spikes), whereas `benchmark_app`'s `41.10 µs` is the median.