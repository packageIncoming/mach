#include "machine.hpp"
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

double Machine::dot_prod(std::span<const float> a, std::span<const float> b)
{
    double prod = 0;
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



//  generate n_toks tokens
std::vector<std::string> Machine::generate(std::string prompt, int n_toks)
{
    std::vector<std::string> out;

    //  tokenize the prompt
    std::vector<i32> prompt_tokens = encode(prompt);
    i32 last_tok = prompt_tokens[prompt_tokens.size()-1];
    //  get token_embd.weight:
    const Tensor* token_embd_weight = get_tensor("token_embd.weight");
    //  get the embedding of the last token, x
    std::span<const float> x = tensor_row_to_floats(*token_embd_weight, last_tok);

    
    //  calculate h = RMSNorm(x) * output_norm.weight
    std::span<const float> h = x; //  x for now  
    //  calculate score for each token of the vocab s_v = (row v ) * h for v=0 to V-1
    //  get next token, v, which is the token with the highest score
    i32 next_tok = -1;
    double best_score = 0;
    for(long i = 0; i< file.get_vocab_size(); ++i)
    {
        double score = dot_prod(h, tensor_row_to_floats(*token_embd_weight, i));
        if (next_tok == -1 || score > best_score)
        {
            next_tok = i;
            best_score = score;
        }
    }
    //  decode(v) and output to stdout
    std::cout << "'" << tokenizer.decode(next_tok) << "' " << std::to_string(next_tok) << " " << std::to_string(n_toks) <<  "\n";

    return out;
}