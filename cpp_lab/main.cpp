#include <chrono>
#include <iostream>
#include <vector>
#include <openvino/openvino.hpp>

int main(int argc, char *argv[])
{
    std::string model_path = (argc > 1) ? argv[1] : "../tiny_mlp.xml";
    std::string device = (argc > 2) ? argv[2] : "CPU";

    try
    {
        // 1. Initialize Core & read model
        ov::Core core;      // core has the hardware info where the model is saved and to be read from.
        auto model = core.read_model(model_path);    // model is a pointer here that is why we are using '->'  below to invoke methods related to it.

        // Lock dynamic input shape [?,?] -> [1, 128]
        model->reshape(ov::PartialShape{1, 128});

        // 2. Compile for target device with LATENCY hint
        auto compiled_model = core.compile_model(    
            model,
            device,
            ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));

        // 3. Create InferRequest workspace
        
        // reserves the memory slots needed to hold your input numbers, temporary math results, and final output numbers.
        ov::InferRequest infer_request = compiled_model.create_infer_request();


        // 4. Wrap input buffer in zero-copy ov::Tensor
        std::vector<float> input_data(128, 0.5f);
        ov::Tensor input_tensor(ov::element::f32, {1, 128}, input_data.data());   // datatype , shape, address

        // Connects input_tensor to the input slot of your infer_request workspace.
        infer_request.set_input_tensor(input_tensor);

        // Warmup run (eliminates cold-start overhead)
        infer_request.infer();

        // float* data=input_data.data();  // address of input_data

        // 5. Benchmark 10,000 synchronous inferences
        constexpr int N = 10000;
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < N; ++i)
        {
            infer_request.infer();
        }
        auto t1 = std::chrono::high_resolution_clock::now();

        double avg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / N;

        // 6. Read output logits
        ov::Tensor output_tensor = infer_request.get_output_tensor();
        const float *logits = output_tensor.data<const float>();
        size_t out_size = output_tensor.get_size();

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
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}