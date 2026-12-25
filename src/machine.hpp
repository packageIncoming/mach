#pragma once 

#include "loader.hpp"
#include "mach_tokenizer.hpp"
#include <cstdio>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include "shared.hpp"
#include "threadpool.hpp"

struct MachineException: std::runtime_error
{
    using std::runtime_error::runtime_error;
};

struct Q8Block
{
    u16 scale;
    i8 q[32];
};

static_assert(sizeof(Q8Block) == 34, "Q8Block struct must be 34 bytes");

class Machine 
{
    private:
    //////////////////////////////
    //////  ATTRIBUTES
    GGUF_File file;
    MachTokenizer tokenizer;
    std::unordered_set<i32> end_of_generation_tok_ids;
    std::unordered_set<std::string_view> eog_toks = {"<|endoftext|>",
        "<|im_end|>","<|end_of_text|>","<|eot_id|>","<|eom_id|>"};
    std::mt19937 rng;
    float temp;
    int top_k;
    float top_p;
    u32 seed;
    long context_length;
    std::uniform_real_distribution<double> r_distrib = std::uniform_real_distribution<double>(0, 1);
    //  KV Cache
    std::vector<float> k_cache;
    std::vector<float> v_cache;
    // AVX2 flag
    bool has_avx2 = false;  //  whether the CPU supports avx2
    bool use_avx2 = false;  //  CLI arg for whether to actually use avx2/fma
    //  number of threads for the weight multiplications (-t)
    int n_threads = 1;
    ThreadPool threadpool;
    //  Buffer for a quantized vector
    std::vector<Q8Block> quantized_buffer;
    //////////////////////////////
    ////// METHODS
    //////////////////////////////
    //  Used by constructor to require the GGUF file be ready to conitnue with constructor; throws an empty runtime error
    //      to short-circuit on not ready
    static GGUF_File& require_ready(GGUF_File& file)
    {
        if (!file.ready()) {
            file.perror();
            throw std::runtime_error("");
        }
        return file;
    }
    //  Attempts to get a tensor by key, returns nullptr if not found; use for when tensor is optional
    const Tensor* try_get_tensor(std::string tensor_key){return file.try_get_tensor(tensor_key);}
    //  Attempts to get a tensor by key, throws MachineException on fail; use for when the tensor is needed
    const Tensor* get_tensor(std::string tensor_key)    //  get-or-except
    {
        const Tensor* t = file.try_get_tensor(tensor_key);
        if (t == nullptr)
        {
            throw MachineException("mach: expected " +tensor_key +" tensor, not found\n");
        }
        return t;
    }
    //  Gets the [row]th row of floats from a tensor
    std::span<const float> tensor_row_to_floats(const Tensor& tensor, int row);
    //  Turns a 1-dimensional tensor into a span of floats
    std::span<const float> tensor_1d_to_floats(const Tensor& tensor);
    //  Turns a 2D Tensor into a 2D vector of spans for easier use
    std::vector<std::span<const float>> tensor_to_2d_arr(const Tensor& tensor);
    //  Get the dot product as a float between two float spans
    float dot_prod(std::span<const float> a, std::span<const float> b);
    //  RMSNorm of vec multiplied by weights 
    std::vector<float> rms_norm(std::span<const float> vec, std::span<const float> weights, float eps);
    //  performs multiplication between a 2D tensor [r,c] and 1D vector [1,c];
    //   c of vector must match c of matrix throws MachineException if not;
    //  puts the results into dest
    void tensor_2d_vec_mul(const Tensor& tensor, const std::span<float> vec, std::span<float> dest );
    //  Checks if a token ID is an EOG token
    bool is_end_of_generation_tok_id(i32 tok_id)
    {
        return end_of_generation_tok_ids.contains(tok_id);
    }
    //  Chooses a token ID from the logits vector; generates a random number and selects
    int choose_token(const std::vector<float>& logits);
    //  quantize (f32 to q8_0) a vector of float 32's, then store in machine.quantized_buffer
    //  returns the number of quantized blocks
    size_t quantize(std::span<const float> f32_vec); 
    //  dot product for two Q8 vectors
    float q8_dotprod(std::span<const Q8Block> a, std::span<const Q8Block> b);



    //  Get the nth row of the kth layer from either the k or v cache:
    std::span<float> kv_row(std::vector<float>& cache, long layer, long pos);
    std::span<float> k_row(long layer, long pos) {return kv_row(k_cache,layer,pos);}
    std::span<float> v_row(long layer, long pos) {return kv_row(v_cache,layer,pos);}


    public:
    //  Constructor, makes a Machine instance from a GGUF File
    //        Machine machine{args.machine,args.temp,args.top_k,args.top_p,args.seed}; 
    Machine(std::string file_path, float temp, int top_k, float top_p, u32 seed, std::optional<long> ctx, bool use_avx2, int n_threads):
        file(file_path),
        tokenizer(require_ready(file)),
        temp(temp),
        top_k(top_k),
        top_p(top_p),
        seed(seed),
        use_avx2(use_avx2),
        n_threads(n_threads),
        threadpool(n_threads)
        {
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
        //  every token whose text is one of the five EOG markers
        const std::vector<std::string_view>& token_strings = file.get_string_array("tokenizer.ggml.tokens");
        for(size_t tok_id=0; tok_id < token_strings.size(); ++tok_id)
        {
            if (eog_toks.find(token_strings[tok_id]) != eog_toks.end())
            {
                end_of_generation_tok_ids.insert(static_cast<i32>(tok_id));
            }
        }
        //  context length: -c if given, else the model's, at most 4096
        context_length = ctx.value_or(std::min(file.get_context_length(), 4096L));
        //  set RNG seed
        rng = std::mt19937(seed);
        //  Create the zeroed-out KV cache:
        size_t cache_size = file.get_n() * file.get_hkv()  * file.get_d() * context_length;
        k_cache.resize(cache_size);
        v_cache.resize(cache_size);
        has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
        if (use_avx2 && !has_avx2)
            throw MachineException("mach: --kernel avx2 needs a CPU with AVX2 and FMA\n");
        //  size the Q8 buffer based on the maximum possible number of blocks:
        //  (biggest input)  / 32
        quantized_buffer.resize(std::max(file.get_embd(),file.get_f()) / 32);
    }
    void print_weights(){file.print_weights();}
    //  Encode text into a vector of token IDs
    std::vector<i32> encode(std::string_view text) const { return tokenizer.encode(text);};
    //  Decode a single ID into a string
    std::string_view decode(i32 id) const {return tokenizer.decode(id);};
    //  Generates N tokens of output from an input prompt
    std::vector<std::string> generate(std::string prompt, int n_toks);

    //  Getters
    long get_context_length(){return context_length;}

    //  timings of the last generate() call in ms
    struct Timing
    {
        double prompt_eval = 0; //  start of tokenizing to end of prefill
        double eval = 0;        //  end of prefill to end of generation
        double ttft = 0;        //  start of tokenizing to first token chosen
    };
    Timing timing;
};