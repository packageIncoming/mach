#include <span>
//  Performs dot product for CPUs that support AVX2 & FMA instructions
float dot_avx2(std::span<const float> a, std::span<const float> b);