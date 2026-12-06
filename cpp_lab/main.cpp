#include <chrono>
#include <iostream>
#include <string>
#include <vector>
#include <openvino/openvino.hpp>

int main(int argc, char* argv[]) {
    const std::string model_path = (argc > 1) ? argv[1] : "../tiny_mlp.xml";
    const std::string device = (argc > 2) ? argv[2] : "CPU";

    try {
        ov::Core core;
        auto model = core.read_model(model_path);

        // Lock dynamic shape so the plugin can pre-allocate static buffers
        model->reshape(ov::PartialShape{1, 128});

        auto compiled_model = core.compile_model(
            model,
            device,
            ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY)
        );

        ov::InferRequest infer_request = compiled_model.create_infer_request();

        // Zero-copy wrap around host buffer (input_data must outlive inference)
        std::vector<float> input_data(128, 0.5f);
        ov::Tensor input_tensor(ov::element::f32, {1, 128}, input_data.data());
        infer_request.set_input_tensor(input_tensor);

        // Warmup run to keep thread-pool init and cache-fill out of the timing
        infer_request.infer();

        constexpr int N = 10000;
        const auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < N; ++i) {
            infer_request.infer();
        }
        const auto t1 = std::chrono::high_resolution_clock::now();

        const double avg_us =
            std::chrono::duration<double, std::micro>(t1 - t0).count() / N;

        ov::Tensor output_tensor = infer_request.get_output_tensor();
        const float* logits = output_tensor.data<const float>();
        const size_t out_size = output_tensor.get_size();

        std::cout << "Device: " << device << "\n";
        std::cout << "Avg latency (" << N << " runs): " << avg_us << " us\n";
        std::cout << "Output logits (" << out_size << "): ";
        for (size_t i = 0; i < out_size; ++i) {
            std::cout << logits[i] << (i + 1 < out_size ? ", " : "\n");
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}