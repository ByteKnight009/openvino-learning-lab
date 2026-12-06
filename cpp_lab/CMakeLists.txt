cmake_minimum_required(VERSION 3.16)
project(tiny_mlp_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenVINO REQUIRED COMPONENTS Runtime)

add_executable(tiny_mlp_infer main.cpp)
target_link_libraries(tiny_mlp_infer PRIVATE openvino::runtime)


# find_package(OpenVINO ...) — "Go find OpenVINO on my computer."

# add_executable(tiny_mlp_infer main.cpp) — "Turn main.cpp into an .exe."

# target_link_libraries(tiny_mlp_infer ... openvino::runtime) — "Connect OpenVINO to my .exe."

# cmake -B build ... — Set up the project folder (you only run this once).

# cmake --build build --config Release — Build the .exe (run this whenever you edit main.cpp).