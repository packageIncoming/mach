
#include <numeric>
#include <span>
#include <immintrin.h>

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
