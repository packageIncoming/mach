#pragma once
#include "loader.hpp"
#include "tokenizer.h"

struct TokenizerException
{
    std::string error_string;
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
};