cmake_minimum_required(VERSION 3.18)
project(ft_gbsa_libtorch LANGUAGES CXX)

# Torch_DIR is supplied explicitly: no Python interpreter or torch import.
find_package(Torch REQUIRED CONFIG)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
add_executable(ft_gbsa_libtorch gbsa_libtorch.cpp)
target_compile_features(ft_gbsa_libtorch PRIVATE cxx_std_17)
target_link_libraries(ft_gbsa_libtorch PRIVATE "${TORCH_LIBRARIES}")
# Retain this installation as the search location. LD_LIBRARY_PATH can still
# override RUNPATH, so check ldd in the same environment as the MD job.
set_target_properties(ft_gbsa_libtorch PROPERTIES
    BUILD_RPATH "${TORCH_INSTALL_PREFIX}/lib"
    INSTALL_RPATH "${TORCH_INSTALL_PREFIX}/lib")
