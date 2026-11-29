#include "mach_tokenizer.hpp"
#include "loader.hpp"
#include "tokenizer.h"
#include <iostream>
#include <optional>
#include <string_view>

MachTokenizer::MachTokenizer(GGUF_File& file)
{
    if (!file.ready()) throw TokenizerException("mach: cannot make tokenizer from GGUF_File not in VALID state\n");
    //  make the vocab
    //  get requisite info

    std::optional<std::string_view> ggml_model = file.try_get_string("tokenizer.ggml.model");
    if  (!ggml_model.has_value())
    {
        throw TokenizerException("mach: missing tokenizer.ggml.model\n");
    }
    if (ggml_model != "gpt2")
    {
        throw TokenizerException("mach: invalid tokenizer.ggml.model must be 'gpt2'");
    }
    vocab.model = ggml_model.value();

    std::optional<std::string_view> ggml_pre = file.try_get_string("tokenizer.ggml.pre");
    if  (!ggml_pre.has_value())
    {
       ggml_pre = "";   //  treated same as default
    }
    vocab.pre = ggml_pre.value();

    if (file.try_get_array_len("tokenizer.ggml.tokens") == std::nullopt)
    {
        throw TokenizerException("mach: missing tokenizer.ggml.tokens\n");
    }
    const std::vector<std::string_view>& tokens = file.get_string_array("tokenizer.ggml.tokens");
    if (static_cast<long>(tokens.size()) != file.get_vocab_size())
    {
        throw TokenizerException("mach: vocab is not expected size\n");
    }
    vocab.tokens = tokens;

    if (file.try_get_array_len("tokenizer.ggml.merges") == std::nullopt)
    {
        throw TokenizerException("mach: missing tokenizer.ggml.merges\n");
    }
    const std::vector<std::string_view>& merges = file.get_string_array("tokenizer.ggml.merges");
    if (static_cast<long>(merges.size()) == 0)
    {
        throw TokenizerException("mach: missing tokenizer.ggml.merges\n");
    }
    vocab.merges= merges;

    if (file.try_get_array_len("tokenizer.ggml.token_type") != std::nullopt)
    {
        const auto& token_types = file.get_i64_array("tokenizer.ggml.token_type");
        vocab.token_type.reserve(token_types.size());
        for (i64 v : token_types) {
            vocab.token_type.push_back(static_cast<std::int32_t>(v));
        }
    }
    
    //  check the metadata to see whether or not to use a BOS token
    //  if tokenizer.ggml.pre is llama-bpe then we also use BOS
    std::optional<bool> add_bos = file.try_get_bool("tokenizer.ggml.add_bos_token");
    if ((add_bos.has_value() && add_bos.value() == true)|| ggml_pre == "llama-bpe")
    {
        include_bos = true;
    }

    //  get the BOS token too
    std::optional<long> bos_token_id = file.try_get_int("tokenizer.ggml.bos_token_id");
    if (bos_token_id.has_value())
    {
        if (bos_token_id< 0 || bos_token_id > vocab.tokens.size())
        {
            throw TokenizerException("mach: BOS token out of bounds of vocab");
        }
    }
    bos_id = bos_token_id.value();
    

    //  make the tokenizer
    tokenizer = tokenizer::Tokenizer{vocab};    


    //  tokenizer is now ready
    ready = true;
}

std::vector<i32> MachTokenizer::encode(std::string_view text) const
{
    std::vector<i32> out = tokenizer->encode(text);

    if (include_bos)
    {
        out.insert(out.begin(),bos_id);
    }

    return out;
}
std::string_view MachTokenizer::decode(i32 id) const
{
    return tokenizer->decode(id);
}