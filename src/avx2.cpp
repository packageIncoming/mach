#include <numeric>
#include <span>
#include <immintrin.h>
#include <stdexcept>
#include "avx2.hpp"

float dot_avx2(std::span<const float> a, std::span<const float> b)
{
    //  a and b should be the same size
    //  4 different targets to sum into since a single FMA takes 4 clock cycles
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    float out[32];
    float rem = 0.0f;
    size_t i;
    size_t N = a.size();

    for (i =0; i+32<=N;i+=32)
    {
        //  while we have enough for all four
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.data() + i), _mm256_loadu_ps(b.data() + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a.data() + i + 8), _mm256_loadu_ps(b.data() + i +8), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a.data() + i + 16), _mm256_loadu_ps(b.data() + i + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a.data() + i + 24) , _mm256_loadu_ps(b.data() + i + 24), acc3);
    }

    for(; i+8<=N; i+=8)
    {
        //  just add to acc0
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.data() + i), _mm256_loadu_ps(b.data() + i), acc0);
    }
    for(;i<N;++i)
    {
        //  just add into rem
        rem += a[i] * b[i];
    }
    //  out stores 32 floats, 8 per YMM register
    //  sum them up to get the result
    _mm256_storeu_ps(out,acc0);
    _mm256_storeu_ps(out+8,acc1);
    _mm256_storeu_ps(out+16,acc2);
    _mm256_storeu_ps(out+24,acc3);

    return std::accumulate(out,out+32,rem);

}

float q8_dotprod_avx2(std::span<const Q8Block> a, std::span<const Q8Block> b)
{
    if (a.size() != b.size())
    {
        throw std::runtime_error("cannot perform dot prod on mismatched vector sizes\n");
    }
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (size_t i = 0; i < a.size(); ++i)
    {
        //  32 int8 per block = exactly one YMM register
        const __m256i qa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[i].q));
        const __m256i qb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b[i].q));
        //  maddubs only does unsigned x signed, so move a's sign onto b: |a| * (b with a's sign) = a * b
        const __m256i abs_a = _mm256_sign_epi8(qa, qa);
        const __m256i b_signed = _mm256_sign_epi8(qb, qa);
        //  32 products -> 16 i16 pair sums -> 8 i32 sums of four
        const __m256i pairs = _mm256_maddubs_epi16(abs_a, b_signed);
        const __m256i quads = _mm256_madd_epi16(pairs, ones);
        //  scale the 8 int sums by d_a * d_b and add into the float accumulator
        const __m256 d = _mm256_set1_ps(_cvtsh_ss(a[i].scale) * _cvtsh_ss(b[i].scale));
        acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(quads), acc);
    }
    float out[8];
    _mm256_storeu_ps(out, acc);
    return std::accumulate(out, out + 8, 0.0f);
}