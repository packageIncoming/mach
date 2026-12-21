cmake_minimum_required(VERSION 3.20)
project(mach LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()
add_compile_options(-Wall -Wextra -Werror)
add_executable(mach src/main.cpp src/loader.cpp src/shared.hpp src/tokenizer.h src/mach_tokenizer.cpp src/machine.cpp src/avx2.cpp)
set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")

set(MACH_SANITIZE "" CACHE STRING "whether to enable ASan and UBSan")

if(MACH_SANITIZE STREQUAL "address")
    message(STATUS "MACH_SANITIZE is 'address' mode")
    target_compile_options(mach PRIVATE -fsanitize=address,undefined -fno-sanitize-recover=all)
    target_link_options(mach PRIVATE -fsanitize=address,undefined)
elseif(NOT MACH_SANITIZE STREQUAL "")
    message(FATAL_ERROR "MACH_SANITIZE must be 'address' or empty, not  '${MACH_SANITIZE}'")
endif()


# Apply ASAN if requested as option (DMACH_ASAN=ON)
if (MACH_ASAN)
endif()

