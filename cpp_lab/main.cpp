#include <chrono>                // For high-precision timing (measuring latency in microseconds)
#include <iostream>              // For printing results and errors to the terminal
#include <string>                // For std::string (safe C++ text handling)
#include <vector>                // For std::vector (dynamic array to hold our input numbers)
#include <openvino/openvino.hpp> // Main OpenVINO C++ Runtime header

// argc = number of command-line arguments typed (including the program name itself)
// argv = array of C-style strings holding each argument (argv[0] is the .exe path)
int main(int argc, char *argv[])
{
    // Read optional CLI arguments: ./tiny_mlp_infer [model_path] [device]
    // If the user didn't pass an argument, fall back to the default value after ':'
    const std::string model_path = (argc > 1) ? argv[1] : "../tiny_mlp.xml";
    const std::string device = (argc > 2) ? argv[2] : "CPU";

    try
    {
        // ov::Core is the main entry point to OpenVINO. It discovers available
        // hardware plugins (CPU, GPU, etc.) and manages model loading/compilation.
        ov::Core core;

        // Load the OpenVINO Intermediate Representation (.xml + matching .bin weights)
        // into memory. 'model' is a smart pointer (std::shared_ptr<ov::Model>),
        // which is why we use '->' instead of '.' to call its methods.
        auto model = core.read_model(model_path);

        // Lock the input shape to a fixed size: batch size 1, 128 float features.
        // Fixing dynamic shapes upfront lets the hardware plugin pre-allocate memory
        // and apply stronger graph optimizations.
        model->reshape(ov::PartialShape{1, 128});

        // Compile the model for the chosen device ("CPU", "GPU", etc.).
        // PerformanceMode::LATENCY tells OpenVINO to optimize for running one
        // request as fast as possible rather than maximizing parallel throughput.
        auto compiled_model = core.compile_model(
            model,
            device,
            ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));

        // Create an InferRequest: a reusable workspace that holds the memory buffers
        // for inputs, intermediate layer outputs, and final results.
        ov::InferRequest infer_request = compiled_model.create_infer_request();

        // Allocate a dummy input of 128 floats, all initialized to 0.5f.
        std::vector<float> input_data(128, 0.5f);

        // Wrap our std::vector memory directly in an ov::Tensor (zero-copy).
        // Arguments: data type (32-bit float), shape {1, 128}, and raw memory pointer.
        // Note: input_data must stay alive for as long as infer_request uses it.
        ov::Tensor input_tensor(ov::element::f32, {1, 128}, input_data.data());

        // Bind our input tensor to the model's input slot inside the workspace.
        infer_request.set_input_tensor(input_tensor);

        // Run one un-timed warmup inference. The very first run usually triggers
        // thread-pool setup and CPU cache fills, which would skew the benchmark.
        infer_request.infer();

        // Benchmark 10,000 synchronous (blocking) inference runs.
        constexpr int N = 10000;
        const auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < N; ++i)
        {
            infer_request.infer();
        }
        const auto t1 = std::chrono::high_resolution_clock::now();

        // Convert total elapsed time to microseconds (std::micro) and divide by N
        // to get the average latency per inference.
        const double avg_us =
            std::chrono::duration<double, std::micro>(t1 - t0).count() / N;

        // Fetch the output tensor produced by the last infer() call.
        ov::Tensor output_tensor = infer_request.get_output_tensor();

        // Get a read-only raw pointer to the output float values and the total element count.
        const float *logits = output_tensor.data<const float>();
        const size_t out_size = output_tensor.get_size();

        // Print the device, average latency, and all output values separated by commas.
        std::cout << "Device: " << device << "\n";
        std::cout << "Avg latency (" << N << " runs): " << avg_us << " us\n";
        std::cout << "Output logits (" << out_size << "): ";
        for (size_t i = 0; i < out_size; ++i)
        {
            std::cout << logits[i] << (i + 1 < out_size ? ", " : "\n");
        }
    }
    catch (const std::exception &e)
    {
        // Catch any OpenVINO or standard C++ runtime errors (e.g., missing .xml file
        // or unavailable GPU plugin) and exit cleanly with a non-zero error code.
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}