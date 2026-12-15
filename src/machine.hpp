#pragma once 

#include "loader.hpp"
#include "mach_tokenizer.hpp"
#include <cstdio>
#include <stdexcept>
#include <unordered_set>
#include "shared.hpp"

struct MachineException: std::runtime_error
{
    using std::runtime_error::runtime_error;
};

class Machine 
{
    private:
    GGUF_File file;
    MachTokenizer tokenizer;
    std::unordered_set<i32> end_of_generation_tok_ids;
    std::unordered_set<std::string_view> eog_toks = {"<|endoftext|>",
        "<|im_end|>","<|end_of_text|>","<|eot_id|>","<|eom_id|>"};
    long context_length;

    static GGUF_File& require_ready(GGUF_File& file)
    {
        if (!file.ready()) {
            file.perror();
            throw std::runtime_error("");
        }
        return file;
    }

    const Tensor* try_get_tensor(std::string tensor_key){return file.try_get_tensor(tensor_key);}
    const Tensor* get_tensor(std::string tensor_key)    //  get-or-except
    {
        const Tensor* t = file.try_get_tensor(tensor_key);
        if (t == nullptr)
        {
            throw MachineException("mach: expected " +tensor_key +" tensor, not found\n");
        }
        return t;
    }
    std::span<const float> tensor_row_to_floats(const Tensor& tensor, int row);
    std::span<const float> tensor_1d_to_floats(const Tensor& tensor);
    //  Turns a 2D Tensor into a 2D vector of spans for easier use
    std::vector<std::span<const float>> tensor_to_2d_arr(const Tensor& tensor);


    float dot_prod(std::span<const float> a, std::span<const float> b);
    std::vector<float> rms_norm(std::span<const float> vec, std::span<const float> weights, float eps);

    //  performs multiplication between a 2D tensor [r,c] and 1D vector [1,c];
    //   c of vector must match c of matrix throws MachineException if not;
    //  puts the results into dest
    void tensor_2d_vec_mul(const Tensor& tensor, const std::span<float> vec, std::vector<float>& dest ); 
    
    bool is_end_of_generation_tok_id(i32 tok_id)
    {
        return end_of_generation_tok_ids.contains(tok_id);
    }

    public:

    Machine(std::string file_path): file(file_path),tokenizer(require_ready(file)) {
        //  fill in end_of_generation_tok_ids 
        // <|endoftext|>   <|im_end|>   <|end_of_text|>   <|eot_id|>   <|eom_id|>
        //  get the end-of-sequence one if it exists and is valid
            //  the end-of-sequence id from the file, if it has one
        if (std::optional<long> eos = file.try_get_int("tokenizer.ggml.eos_token_id"); eos.has_value())
        {
            if (*eos < 0 || *eos >= file.get_v())
            {
                throw MachineException(
                    "mach: key 'tokenizer.ggml.eos_token_id' has invalid value " + std::to_string(*eos) + "\n"
                );
            }
            end_of_generation_tok_ids.insert(static_cast<i32>(*eos));
        }
        //  get all the tokens that are one of the above five EOG tokens 
        const std::vector<std::string_view>& token_strings = file.get_string_array("tokenizer.ggml.tokens");
        for(size_t tok_id=0; tok_id < token_strings.size(); ++tok_id)
        {
            if (eog_toks.find(token_strings[tok_id]) != eog_toks.end())
            {
                end_of_generation_tok_ids.insert(static_cast<i32>(tok_id));
            }
        }
        //  set context length
        context_length = file.get_context_length();
    }
    void print_weights(){file.print_weights();}
    std::vector<i32> encode(std::string_view text) const { return tokenizer.encode(text);};
    std::string_view decode(i32 id) const {return tokenizer.decode(id);};
    std::vector<std::string> generate(std::string prompt, int n_toks);
    long get_context_length(){return context_length;}
};