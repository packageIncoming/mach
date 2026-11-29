#pragma once
#include "loader.hpp"
#include "tokenizer.h"

struct TokenizerException : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class MachTokenizer
{
    private:
    std::optional<tokenizer::Tokenizer> tokenizer;
    tokenizer::Vocab vocab;
    bool ready =false;
    bool include_bos = false;   //  "include beginning-of-sequence token", based on if the metadata sets it
    int bos_id = -1;


    public:
    MachTokenizer(GGUF_File& file);
    bool is_ready(){return ready ==true;}
    //  Main encode/decode below, copied from tokenizer.h
    // Text to token ids. Adds BOS if include_bos = true; special-token text is recognised.
    std::vector<i32> encode(std::string_view text) const;
    // The bytes of one token as llama-completion prints them (may be part of a UTF-8
    // character; empty for control tokens). Throws std::runtime_error for a bad id.
    std::string_view decode(i32 id) const;
};