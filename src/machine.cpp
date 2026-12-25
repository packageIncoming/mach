#include "machine.hpp"
#include "loader.hpp"
#include "shared.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include "avx2.hpp"


std::span<const float> Machine::tensor_row_to_floats(const Tensor& tensor, int row)
{
    if (tensor.n_dimensions != 2) {
        throw MachineException(
            "unexpected dimension count, expected 2 got " + std::to_string(tensor.n_dimensions) + "\n"
        );
    }

    const int r_count = tensor.dims[1];
    const int c_count = tensor.dims[0];

    if (row < 0 || row >= r_count) {
        throw MachineException(
            "OOB row access " + std::to_string(row) + " not in [0, " + std::to_string(r_count) + ")\n"
        );
    }

    //  Q8_0: dequantize the row (scale x q) into dequant_row; only the embedding lookup lands here
    if (tensor.type == static_cast<u32>(TensorType::Q8_0))
    {
        const Q8Block* blocks = reinterpret_cast<const Q8Block*>(tensor.data.data()) + static_cast<size_t>(row) * (c_count / 32);
        dequant_row.resize(c_count);
        for (int j = 0; j < c_count; ++j)
        {
            dequant_row[j] = f16_to_f32(blocks[j / 32].scale) * blocks[j / 32].q[j % 32];
        }
        return dequant_row;
    }

    const size_t row_bytes = static_cast<size_t>(c_count) * sizeof(float);
    const size_t byte_offset = static_cast<size_t>(row) * row_bytes;

    if (byte_offset + row_bytes > tensor.data.size()) {
        throw MachineException("Tensor data buffer is smaller than expected row byte range\n");
    }

    const u8* raw_row_ptr = tensor.data.data() + byte_offset;

    if (reinterpret_cast<uintptr_t>(raw_row_ptr) % alignof(float) != 0) {
        throw MachineException("Tensor row pointer is not 4-byte aligned for float\n");
    }

    return std::span<const float>(
        reinterpret_cast<const float*>(raw_row_ptr),
        static_cast<size_t>(c_count)
    );
}

std::vector<std::span<const float>> Machine::tensor_to_2d_arr(const Tensor& tensor)
{
    std::vector<std::span<const float>> out;
    if (tensor.n_dimensions != 2) {
        throw MachineException(
            "unexpected dimension count, expected 2 got " + std::to_string(tensor.n_dimensions) + "\n"
        );
    }

    const int r_count = tensor.dims[1];

    for(int i=0; i < r_count; ++i)
    {
        out.push_back(tensor_row_to_floats(tensor,i));
    }
    return out;
}


std::span<const float> Machine::tensor_1d_to_floats(const Tensor& tensor) 
{
    if (tensor.n_dimensions != 1) {
        throw MachineException(
            "unexpected dimension count, expected 1 got " + std::to_string(tensor.n_dimensions) + "\n"
        );
    }

    const size_t count = static_cast<size_t>(tensor.dims[0]);
    const size_t expected_bytes = count * sizeof(float);

    if (expected_bytes > tensor.data.size()) {
        throw MachineException("Tensor data buffer is smaller than expected byte range\n");
    }

    const u8* raw_ptr = tensor.data.data();

    if (reinterpret_cast<uintptr_t>(raw_ptr) % alignof(float) != 0) {
        throw MachineException("Tensor pointer is not 4-byte aligned for float\n");
    }

    return std::span<const float>(
        reinterpret_cast<const float*>(raw_ptr),
        count
    );
}

float Machine::dot_prod(std::span<const float> a, std::span<const float> b)
{
    float prod = 0.0f;
    if (a.size() != b.size())
    {
        throw MachineException("cannot perform dot prod on mismatched vector sizes\n");
    }
    for(size_t i =0; i < a.size(); ++i)
    {
        prod += a[i] * b[i];
    }
    return prod;
}

std::vector<float> Machine::rms_norm(std::span<const float> vec, std::span<const float> weights, float eps)
{
    std::vector<float>out(vec.size(),0);

    //  calculate ms
    float ms = 0.0f;
    for(size_t i =0; i < vec.size(); ++i)
    {
        ms += (vec[i]*vec[i]);
    }
    ms /= vec.size();

    float denom = std::sqrt(ms + eps);

    //  calculate h_i for all i 0 thru E-1
    for(size_t i =0; i<vec.size(); ++i)
    {
        out[i] = (vec[i] /denom)* weights[i];
    }

    return out;
}


void Machine::tensor_2d_vec_mul(const Tensor& tensor, const std::span<float> vec, std::span<float> dest )
{
    //  Checks to make sure everything is sized right
    if (tensor.n_dimensions != 2)
    {
        throw MachineException("mach: cannot perform 2D tensor * 1D vector for non-2D tensor\n");
    }
    //  2D tensor has dimensions stored [C,R]
    if (tensor.dims[0] != vec.size())
    {
        throw MachineException("mach: cannot perform 2D tensor * 1D vector; [C,R] of tensor does not match cols of vector\n");
    }
    //  dest must be the same length as R to store all the results
    if (dest.size() != tensor.dims[1])
    {
        throw MachineException("mach: cannot perform 2D tensor * 1D vector; destination vector not same lengthas matrix rows\n");
    }

    //  check if tensor is Q8_0:
    bool is_q8_0 = tensor.type == static_cast<u32>(TensorType::Q8_0);
    size_t block_count = 0;
    const Q8Block* tensor_as_blocks = reinterpret_cast<const Q8Block*>(tensor.data.data());
    std::span<Q8Block> vec_as_blocks; 
    if (is_q8_0)
    {
        block_count = quantize(vec);
        vec_as_blocks = std::span<Q8Block>(quantized_buffer.begin(),quantized_buffer.begin()+block_count);
    }


    //  chunking the dot prods:
    const std::size_t rows = tensor.dims[1];
    const std::size_t n = threadpool.size();
    const std::size_t chunk = (rows + n - 1) / n;

    for (std::size_t t = 0; t < n; ++t) {
        const std::size_t begin = t * chunk;
        const std::size_t end = std::min(begin + chunk, rows);
        if (begin >= end) break;

        threadpool.schedule([&, begin, end] {
            for (std::size_t i = begin; i < end; ++i)
            {
                if (is_q8_0)
                {
                    std::span<const Q8Block> tensor_block_row(tensor_as_blocks+i*block_count,block_count);
                    
                    if (use_avx2)
                    {
                        dest[i] = q8_dotprod_avx2(vec_as_blocks,tensor_block_row);
                    }
                    else
                    {
                        dest[i] = q8_dotprod( vec_as_blocks,tensor_block_row);
                    }
                }
                else
                {
                    //  if we have avx2 enabled use it here
                    if (use_avx2)
                    {
                        dest[i] = dot_avx2(vec, tensor_row_to_floats(tensor, i));
                    }
                    else
                    {
                        dest[i] = dot_prod(vec, tensor_row_to_floats(tensor, i));
                    }
                }
            }
        });
    }
    threadpool.wait();

}

int Machine::choose_token(const std::vector<float>& logits)
{
    //  create pairs of <score,id> from logits
    std::vector<std::pair<float,int>> tokpairs;
    for(int tok_id = 0; tok_id< static_cast<int>(logits.size()); ++tok_id)
    {
        tokpairs.emplace_back(logits[tok_id],tok_id);
    }
    std::sort(
        tokpairs.begin(),tokpairs.end(),
        [](const std::pair<float,int>& a, const std::pair<float,int>&b){ return a.first == b.first? a.second<b.second:a.first>b.first;}
    );

    //  Greedy case of temp=0 
    if (temp == 0) return tokpairs[0].second;

    //  Apply top-k if top_k not 0 and its < num of tokens (so we HAVE to chop some off)
    if (top_k> 0 && top_k <static_cast<i32>(tokpairs.size()))
    {
        tokpairs.resize(top_k);
    }
    
    //  Apply top-p if top-p < 1:
    if (top_p < 1.0f)
    {
        //  Apply softmax to the pairs
        apply_softmax(tokpairs);

        //  Get the # of pairs needed to have at least top_p
        int count = 0;
        float cur_p = 0.0f;
        for(std::pair<float,int>& p: tokpairs)
        {
            if (cur_p >= top_p && count>0) break;
            cur_p += p.first;
            //  restore the logits for this since softmax is going to be applied again
            p.first = logits[p.second];
            count++;
        }
        tokpairs.resize(count);
    }

    //  apply temp:
    float max_val = tokpairs[0].first;
    if (temp > 0)
    {
        for(size_t i = 0; i < tokpairs.size(); ++i)
        {
            tokpairs[i].first = (tokpairs[i].first -max_val )/  temp;
        }
    }
    //  apply softmax to the pairs
    apply_softmax(tokpairs);

    //// Now perform the choosing after filtering the logits:
    //  pick an r
    double r = r_distrib(rng);
    double running_tot = 0.0;
    //  line up tokens, get the first one whose stretch is >=r
    for(size_t i = 0; i< tokpairs.size(); ++i)
    {
        running_tot += tokpairs[i].first;
        if (running_tot>r)
        {
            return tokpairs[i].second;
        }
    }
    return tokpairs[tokpairs.size()-1].second;
}

std::span<float> Machine::kv_row(std::vector<float>& cache, long layer, long pos)
{
    size_t layer_size = context_length * file.get_hkv() * file.get_d();
    size_t row_size = file.get_hkv()*file.get_d();
    return std::span<float>(cache.data()+layer_size*layer + pos*row_size,row_size);
}   

size_t Machine::quantize(std::span<const float> f32_vec)
{
    //  amax = largest absolute value in a block of 32 
    //  scale = amax/127
    //  then, divide all values in a block by scale
    //  then round that divided value to the nearest whole number (std::round)
    //  store in that new block
    size_t block_count = f32_vec.size()/32;

    for(size_t i =0; i < block_count; ++i)
    {
        Q8Block& block = quantized_buffer[i];
        //  find amax
        float amax = 0.0f;
        for(size_t j = i*32;j<i*32+32;++j)
        {
            amax = std::max(amax,std::fabs(f32_vec[j]));
        }
        float scale = amax / 127.0f;
        float inv = 1.0f / scale;
        block.scale = f32_to_f16(scale);
        //  quantize & store
        for(size_t j = i*32;j<i*32+32;++j)
        {
            if (scale == 0.0f)
            {
                block.q[j-i*32] = 0;
                continue;
            }
            else
            {
                block.q[j-i*32] = static_cast<i8>(std::round(f32_vec[j] * inv));
            }
        }
    }   
    return block_count;
}

float Machine::q8_dotprod(std::span<const Q8Block> a, std::span<const Q8Block> b)
{
    float prod = 0.0f;
    if (a.size() != b.size())
    {
        throw MachineException("cannot perform dot prod on mismatched vector sizes\n");
    }
    for(size_t i =0; i < a.size(); ++i)
    {
        float end_scale = f16_to_f32(a[i].scale) * f16_to_f32(b[i].scale);
        i32 int_prod_sum = 0;
        for(int j =0; j <32; ++j)
        {
            int_prod_sum += a[i].q[j] * b[i].q[j];
        }
        prod += end_scale * int_prod_sum;
    }
    return prod;
}

// generate n_toks tokens & returns the vector of generated tokens as strings
std::vector<std::string> Machine::generate(std::string prompt, int n_toks)
{
    long V = file.get_v();  //  vocab
    long E = file.get_e();  //  embd
    long N = file.get_n();
    long F = file.get_f();
    long H = file.get_h();  //  heads
    long Hkv = file.get_hkv();  //  kv heads
    long D = file.get_d();  //  dim
    float eps = file.get_rms_epsilon();
    //  context_length = context length for this machine; controls size of KV cache
    std::vector<std::string> out;

    //  clocks for the timing report: start of tokenizing, end of prefill, first token chosen
    using clk = std::chrono::steady_clock;
    using ms = std::chrono::duration<double, std::milli>;
    clk::time_point start = clk::now();
    clk::time_point prefill_end = start;
    clk::time_point first_tok = start;
    auto finish = [&]()
    {
        clk::time_point end = clk::now();
        timing.prompt_eval = ms(prefill_end - start).count();
        timing.eval = ms(end - prefill_end).count();
        timing.ttft = ms(first_tok - start).count();
    };

    //  tokenize the prompt
    std::vector<i32> tok_ids = encode(prompt);
    size_t toks_cached = 0;
    //  with -n 0 the prefill still runs once
    int passes = n_toks > 0 ? n_toks : 1;

    for (int tok_iter=0;tok_iter<passes;++tok_iter)
    {
        //  get token_embd.weight:
        const Tensor* token_embd_weight = get_tensor("token_embd.weight");
        size_t tok_count = tok_ids.size();
        for(size_t tok_num =toks_cached; tok_num < tok_count; ++tok_num)
        {
            i32 tok_id = tok_ids[tok_num];
            // get embedding of this token:
            std::span<const float> tok_embd = tensor_row_to_floats(*token_embd_weight, tok_id);
            //  copy the embedding into its own vector, res_stream, which will be modified in attention&feed-forward steps:
            //  res_stream = residual stream of the token
            std::vector<float> res_stream(tok_embd.begin(),tok_embd.end());
            //  for each layer perform the following:
            for(int layer_num =0; layer_num < N; ++layer_num)
            {
                std::string prefix = "blk." + std::to_string(layer_num) + ".";
                std::vector<float> h;
                std::vector<float> g;
                std::vector<float> u;
                std::vector<float> m;
                std::vector<float> m2;
                std::vector<float> q;
                std::span<float> k = k_row(layer_num,tok_num);
                std::span<float> v = v_row(layer_num,tok_num);
                std::vector<float> o;
                std::vector<float> o2;
                std::vector<float> scores(tok_num+1,0);
                // get llama.rope.freq_base
                float rope_freq_base = static_cast<float>(file.get_rope_freq_base());
                //  the first step: the attention layer
                h = rms_norm(res_stream,tensor_1d_to_floats(*get_tensor(prefix + "attn_norm.weight")),eps);

                const Tensor* attn_q_weight = get_tensor(prefix+"attn_q.weight");
                const Tensor* attn_k_weight = get_tensor(prefix+"attn_k.weight");
                const Tensor* attn_v_weight = get_tensor(prefix+"attn_v.weight");
                const Tensor* attn_output_weight = get_tensor(prefix+"attn_output.weight");
                
                // q=  attn_q_weight  h
                q.resize(H*D);
                tensor_2d_vec_mul(*attn_q_weight,h,q);
                // k = attn_k_weight  h
                tensor_2d_vec_mul(*attn_k_weight,h,k);
                // v = attn_v_weight h
                tensor_2d_vec_mul(*attn_v_weight,h,v);
                // rotate q and k by the position p (rope base; rope_freqs_weight if any) 
                const Tensor* rope_freqs_weight = try_get_tensor("rope_freqs.weight");
                std::span<const float> rfw_vec;
                if (rope_freqs_weight!= nullptr)
                {
                    rfw_vec = tensor_1d_to_floats(*rope_freqs_weight);
                }
                //  rotate q
                for(int head_num = 0; head_num < H; ++head_num)
                {
                    for (int i=0;i<D/2;++i)
                    {
                        float theta = tok_num * std::pow(rope_freq_base,-2.0f*i / D); 
                        if (rope_freqs_weight != nullptr) 
                        {
                            theta /= rfw_vec[i];
                        }
                        float a = q[head_num * D  + 2*i];
                        float b = q[head_num * D + 2*i + 1];
                        q[head_num * D + 2*i] = a * std::cos(theta) - (b*std::sin(theta));
                        q[head_num * D  + 2*i+1] = a * std::sin(theta) + (b*std::cos(theta));
        
                    }
                }
                //  rotate k
                for(int hkv_num = 0; hkv_num < Hkv; ++hkv_num)
                {

                    for (int i=0;i<D/2;++i)
                    {
                        float theta = tok_num * std::pow(rope_freq_base,-2.0f*i / D); 
                        if (rope_freqs_weight != nullptr) 
                        {
                            theta /= rfw_vec[i];
                        }
                        float a = k[hkv_num * D +2*i];
                        float b = k[hkv_num * D + 2*i + 1];
                        k[hkv_num * D +2*i] = a * std::cos(theta) - (b*std::sin(theta));
                        k[hkv_num * D +2*i+1] = a * std::sin(theta) + (b*std::cos(theta));
        
                    }
                }
                int r = H / Hkv;
                o.resize(H*D);
                //  for each head...
                for(int head_num =0; head_num< H;++head_num)
                {
                    //  get the score per word on this layer (relevance basically)
                    for(size_t word_idx=0; word_idx<= tok_num; ++word_idx)
                    {
                        scores[word_idx] = dot_prod(
                            std::span<const float>(q).subspan(head_num * D, D), //  q chunk
                            std::span<const float>(k_row(layer_num,word_idx)).subspan((head_num / r) * D, D) //  k chunk of other word
                        ) / std::sqrt(static_cast<float>(D));
                    }
                    //  apply softmax to scores
                    apply_softmax(scores);
                    //  update o's chunks with the scored v chunks
                    //  o chunk = sum over words of share * that word's v chunk
                    const size_t o_start = head_num * D;
                    const size_t v_start = (head_num / r) * D;
                    std::fill(o.begin() + o_start, o.begin() + o_start + D, 0.0f);
                    for(size_t word_idx = 0; word_idx <= tok_num; ++word_idx)
                    {
                        std::span<float> v_word = v_row(layer_num,word_idx);
                        for(long d = 0; d < D; ++d)
                        {
                            o[o_start + d] += scores[word_idx] * v_word[v_start + d];
                        }
                    }
                }
                o2.resize(E);
                tensor_2d_vec_mul(*attn_output_weight, o, o2);
                //  res_stream += attn_output.weight  times o
                for(int idx=0; idx < E; ++idx)
                {
                    res_stream[idx] += o2[idx];
                }

                //  the second step the feed-forward layer
                h = rms_norm(res_stream,tensor_1d_to_floats(*get_tensor(prefix + "ffn_norm.weight")),eps);
                //  g = ffn_gate.weight times h
                const Tensor* ffn_gate_weight = get_tensor(prefix + "ffn_gate.weight");
                g.resize(F);
                tensor_2d_vec_mul(*ffn_gate_weight,h,g);
                //  u = ffn_up.weight times h
                const Tensor* ffn_up_weight = get_tensor(prefix + "ffn_up.weight");
                u.resize(F);
                tensor_2d_vec_mul(*ffn_up_weight,h,u);
                //  calculate m where m_i = SiLU(g_i) * u_i fr tok_num from 0 to F-1
                m.resize(F);
                for(int k=0;k<F;++k)
                {
                    m[k] = silu(g[k]) * u[k];
                }
                //  then set m2 = m * ffn_down.weight (mat-vec mult)
                m2.resize(E);
                const Tensor* ffn_down_weight = get_tensor(prefix + "ffn_down.weight");
                tensor_2d_vec_mul(*ffn_down_weight, m, m2);
                //  now add to the residual stream
                for(int k =0; k< E;++k)
                {
                    res_stream[k] += m2[k];
                }
            }
            // for the last position only:
            if (tok_num == tok_ids.size()-1)
            {
                // h = rms_norm(x_p) * output_norm_weight
                std::vector<float> h = rms_norm(res_stream,tensor_1d_to_floats(*get_tensor("output_norm.weight")),eps);
                // logits = output_weight h [token_embd_weight when absent]
                std::vector<float> logits(V,0.0f);
                const Tensor* output_weight = try_get_tensor("output.weight");
                if (output_weight!= nullptr)
                {
                    //  output.weight exists use that
                    tensor_2d_vec_mul(*output_weight, h, logits);                
                }
                else
                {
                    //  default to token_embd.weight instead
                    tensor_2d_vec_mul(*token_embd_weight,h,logits);
                }
                if (tok_iter == 0)
                {
                    prefill_end = clk::now();
                }
                //  -n 0: prefill only, no token is chosen
                if (n_toks == 0)
                {
                    first_tok = prefill_end;
                    break;
                }
                // print the top one
                int next_tok = choose_token(logits);
                if (tok_iter == 0)
                {
                    first_tok = clk::now();
                }
                //  decode(v) and output to stdout
                std::cout <<  tokenizer.decode(next_tok);
                std::cout.flush();
                //  append that token and continue
                tok_ids.push_back(next_tok);
                //  if that was an end token then we end it here 
                if (is_end_of_generation_tok_id(next_tok))
                {
                    std::cout << std::endl;
                    finish();
                    return out;
                }
                out.emplace_back(tokenizer.decode(next_tok));
                //  if we have reached the context length end here
                if (static_cast<long>(tok_ids.size()) == context_length)
                {
                    std::cout << std::endl;
                    finish();
                    return out;
                }
            }
        }
        toks_cached = tok_count;
    }
    std::cout << std::endl;
    finish();
    return out;
}