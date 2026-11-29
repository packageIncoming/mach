#pragma once 

#include "loader.hpp"
#include "mach_tokenizer.hpp"
class Machine 
{
    private:
    GGUF_File file;
    MachTokenizer tokenizer;

    static GGUF_File& require_ready(GGUF_File& file)
    {
        if (!file.ready()) {
            file.perror();
            throw std::runtime_error("");
        }
        return file;
    }

    public:

    Machine(std::string file_path): file(file_path),tokenizer(require_ready(file)) {}
    void print_weights(){file.print_weights();}
    std::vector<i32> encode(std::string_view text) const { return tokenizer.encode(text);};
    std::string_view decode(i32 id) const {return tokenizer.decode(id);};
};