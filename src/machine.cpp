#include "machine.hpp"
#include "loader.hpp"
#include <cmath>
#include <iostream>
#include <string>


std::span<const float> Machine::tensor_row_to_floats(const Tensor& tensor, int row) {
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

std::span<const float> Machine::tensor_1d_to_floats(const Tensor& tensor) {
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

void Machine::tensor_2d_vec_mul(const Tensor& tensor, const std::span<float> vec, std::vector<float>& dest )
{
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

    for(u64 i =0; i< tensor.dims[1]; ++i)
    {
        dest[i] = dot_prod(vec, tensor_row_to_floats(tensor, i));
    }
}

// generate n_toks tokens
std::vector<std::string> Machine::generate(std::string prompt, int n_toks)
{
    long V = file.get_v();
    long E = file.get_e();
    long N = file.get_n();
    long F = file.get_f();
    float eps = file.get_rms_epsilon();
    std::vector<std::string> out;

    //  tokenize the prompt
    std::vector<i32> tok_ids = encode(prompt);
    i32 last_tok = tok_ids[tok_ids.size()-1];
    //  get token_embd.weight:
    const Tensor* token_embd_weight = get_tensor("token_embd.weight");
    //  get the embedding of tok_p, x_p
    for(int i =0; i< tok_ids.size(); ++i)
    {
        i32 tok_id = tok_ids[i];
        // get embedding of this token:
        std::span<const float> x = tensor_row_to_floats(*token_embd_weight, tok_id);
        //  for each layer perform the following:
        for(int j =0; j < N; ++j)
        {
            std::string prefix = "blk." + std::to_string(j) + ".";
            //  the first step: the attention layer
            // q=  attn_q_weight  h
            // k = blkattn_k_weight  h
            // v = attn_v_weight h
            // rotate q and k by the position p (rope base; rope_freqs_weight if any)
            // o = attention of q over the keys and values of positions 0 .. p
            // x = x+ attn_output_weight o
            // h = rms_norm(x) * ffn_norm_weight
            // g = ffn_gate_weight h
            // u  = ffn_up_weight 
            // x = x + ffn_down_weight (SiLU(g) * u)

            //  the second step the feed-forward layer
            std::vector<float> h_ffn = rms_norm(x,tensor_1d_to_floats(*get_tensor(prefix + "ffn_norm.weight")),eps);
            //  g = ffn_gate.weight times h
            std::vector<float> g;
            const Tensor* ffn_gate_weight = get_tensor(prefix + "ffn_gate.weight");
            g.resize(ffn_gate_weight->dims[1]);
            tensor_2d_vec_mul(*ffn_gate_weight,h_ffn,g);
            //  u = ffn_up.weight times h
            std::vector<float> u;
            const Tensor* ffn_up_weight = get_tensor(prefix + "ffn_up.weight");
            u.resize(ffn_up_weight->dims[1]);
            tensor_2d_vec_mul(*ffn_up_weight,h_ffn,u);
            //  calculate m where m_i = SiLU(g_i) * u_i fr i from 0 to F-1


        }
        // for the last position only:
        if (i == tok_ids.size()-1)
        {
            // h = rms_norm(x) * outtput_norm_weight
            // logits = output_weight h [token_embd_weight when absent]
            // print the top one
        }
    }
    
    return out;
}

//  generate n_toks tokens
// std::vector<std::string> Machine::generate(std::string prompt, int n_toks)
// {
//     long V = file.get_vocab_size();
//     long E = file.get_embd();
//     std::vector<std::string> out;

//     //  tokenize the prompt
//     std::vector<i32> prompt_tokens = encode(prompt);
//     i32 last_tok = prompt_tokens[prompt_tokens.size()-1];
//     //  get token_embd.weight:
//     const Tensor* token_embd_weight = get_tensor("token_embd.weight");
//     //  get the embedding of the last token, x
//     std::span<const float> x = tensor_row_to_floats(*token_embd_weight, last_tok);

    
//     //  calculate h = RMSNorm(x) * output_norm.weight
//     const Tensor* output_norm_weight = get_tensor("output_norm.weight");
//     std::span<const float> norm_weight_vec = tensor_1d_to_floats(*output_norm_weight);
//     std::vector<float> h = rms_norm(x, norm_weight_vec, file.get_rms_epsilon());
//     //  calculate score for each token of the vocab s_v = (row v ) * h for v=0 to V-1
//     //  get next token, v, which is the token with the highest score
//     i32 next_tok = -1;
//     double best_score = 0;

//     //  if output.weight is present use it instead of token_embd.weight
//     const Tensor*  output_matrix = token_embd_weight;
//     if (try_get_tensor("output.weight") != nullptr)
//     {
//         //  exists; use it instead
//         output_matrix = get_tensor("output.weight");
//         //  make sure it is of shape [E,V]
//         if (output_matrix->n_dimensions != 2)
//         {
//             throw MachineException("mach: output.weight present but dimensions != 2\n");
//         }
//         if (output_matrix->dims[0] != static_cast<u64>(E) || output_matrix->dims[1] != static_cast<u64>(V))
//         {
//             throw MachineException("mach: output.weight present but wrong shape\n");
//         }
//     }

//     std::vector<float> scores_vec(file.get_vocab_size());
//     tensor_2d_vec_mul(*output_matrix,h,scores_vec);
//     for(long i = 0; i< file.get_vocab_size(); ++i)
//     {
//         double score = scores_vec[i];
//         if (next_tok == -1 || score > best_score)
//         {
//             next_tok = i;
//             best_score = score;
//         }
//     }
//     //  decode(v) and output to stdout
//     if (n_toks>0)
//     {
//         std::cout <<  tokenizer.decode(next_tok);
//     }
//     std::cout << std::endl;

//     return out;
// }