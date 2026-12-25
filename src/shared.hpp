#pragma once
#include <algorithm>
#include <concepts>
#include <cstdint>
#include <limits>
#include <cmath>
#include <span>
#include <vector>
#include <bit>
#include <cmath>


//  aliases:
using u64 = uint64_t;
using u32 = uint32_t;
using u16 = uint16_t;
using u8 = uint8_t;

using i64 = int64_t;
using i32 = int32_t;
using i16 = int16_t;
using i8 = int8_t;

struct Q8Block
{
    u16 scale;
    i8 q[32];
};

static_assert(sizeof(Q8Block) == 34, "Q8Block struct must be 34 bytes");


//  utility functions

//  sign extend data  into new width of T, original of width data_width 
template<std::unsigned_integral T>
constexpr T sext(T data, unsigned  data_width)
{
    constexpr unsigned  new_width = static_cast<T>(std::numeric_limits<T>::digits);
    if (data_width >= new_width) return data;   //  cannot extend further
    return (
        data >> (data_width-1) & T{1} ?
            data | ~((T{1} << data_width) -1 ) :
            data
        );

}

// extract bits lo to hi, inclusive both ends, zero indexed
template<std::unsigned_integral T>
constexpr T bits(T data, unsigned lo, unsigned hi)
{
    constexpr unsigned  maxbits = static_cast<T>(std::numeric_limits<T>::digits)-1;
    if (hi<lo || hi > maxbits) return T{0};  //  invalid
    if (hi == maxbits && lo == 0) return data;
    return (data >> lo) & ((T{1} << (hi-lo+1)) - 1);
}

inline float silu(float z)
{
    return z / (1.0f + expf(-z));
}

//  softmax in place: every value becomes its share, all shares add up to 1
inline void apply_softmax(std::span<float> x)
{
    float max_val = *std::max_element(x.begin(), x.end());
    float sum = 0.0f;
    for (float& v : x)
    {
        v = std::exp(v - max_val);
        sum += v;
    }
    for (float& v : x) v /= sum;
}

//  softmax in place over the probability/logit half of each pair
inline void apply_softmax(std::vector<std::pair<float,int>>& pairs)
{
    float max_val = pairs[0].first;
    for (const auto& p : pairs) max_val = std::max(max_val, p.first);
    float sum = 0.0f;
    for (auto& p : pairs)
    {
        p.first = std::exp(p.first - max_val);
        sum += p.first;
    }
    for (auto& p : pairs) p.first /= sum;
}

//  From FP16, via llama.cpp:
inline u16 f32_to_f16(float f) {
    const float scale_to_inf = 0x1.0p+112f;
    const float scale_to_zero = 0x1.0p-110f;
    float base = (std::fabs(f) * scale_to_inf) * scale_to_zero;

    const u32 w = std::bit_cast<u32>(f);
    const u32 shl1_w = w + w;
    const u32 sign = w & 0x80000000u;
    u32 bias = shl1_w & 0xFF000000u;
    if (bias < 0x71000000u)
        bias = 0x71000000u;

    base = std::bit_cast<float>((bias >> 1) + 0x07800000u) + base;
    const u32 bits = std::bit_cast<u32>(base);
    const u32 exp_bits = (bits >> 13) & 0x00007C00u;
    const u32 mantissa_bits = bits & 0x00000FFFu;
    const u32 nonsign = exp_bits + mantissa_bits;
    return static_cast<u16>((sign >> 16) | (shl1_w > 0xFF000000u ? 0x7E00u : nonsign));
}
//  From FP16, via llama.cpp:
inline float f16_to_f32(u16 h) {
    const u32 w = static_cast<u32>(h) << 16;
    const u32 sign = w & 0x80000000u;
    const u32 two_w = w + w;

    const u32 exp_offset = 0xE0u << 23;
    const float exp_scale = 0x1.0p-112f;
    const float normalized = std::bit_cast<float>((two_w >> 4) + exp_offset) * exp_scale;

    const u32 magic_mask = 126u << 23;
    const float denormalized = std::bit_cast<float>((two_w >> 17) | magic_mask) - 0.5f;

    const u32 denormalized_cutoff = 1u << 27;
    const u32 result = sign | (two_w < denormalized_cutoff
        ? std::bit_cast<u32>(denormalized)
        : std::bit_cast<u32>(normalized));
    return std::bit_cast<float>(result);
}