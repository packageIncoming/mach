#include <span>
#include "shared.hpp"
//  Performs dot product for CPUs that support AVX2 & FMA instructions
float dot_avx2(std::span<const float> a, std::span<const float> b);
//  Q8_0 dot product of two block rows with AVX2 integer instructions, one whole block per step
float q8_dotprod_avx2(std::span<const Q8Block> a, std::span<const Q8Block> b);