#pragma once
#include <algorithm>
#include <concepts>
#include <cstdint>
#include <limits>
#include <cmath>
#include <span>
#include <vector>

//  aliases:
using u64 = uint64_t;
using u32 = uint32_t;
using u16 = uint16_t;
using u8 = uint8_t;

using i64 = int64_t;
using i32 = int32_t;
using i16 = int16_t;
using i8 = int8_t;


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