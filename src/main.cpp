#include "main.hpp"
#include "loader.hpp"
#include <iostream>
#include "mach_tokenizer.hpp"
void print_help(bool error) {
    std::ostream& out = error ? std::cerr : std::cout;

    out << "mach: LLM inference engine for CPU execution.\n"
        << "Options:\n"
        << "\t-m MODEL          : Path to the GGUF model file\n"
        << "\t-p TEXT           : Prompt text (optional)\n"
        << "\t-n N              : Number of tokens to generate (default: 128)\n"
        << "\t--help            : Print this help text\n"
        ;
}

int main(int argc, char *argv[]) {
    //  parse args
    Args args{};
    if (args.parse(argc,argv))
    {
        return 2;
    }
    if (args.print_help)
    {
        print_help(false);
        return 0;
    }

    //  load the file in
    GGUF_File file{args.machine};
    if (!file.ready())
    {
        //  something went wrong loading the file in; print the error and exit early
        file.perror();
        return 1;
    }
    //  File is clean and ready (in state VALID)
    file.print_weights();

    //  make the tokenizer
    MachTokenizer tokenizer{file};
    if (!tokenizer.is_ready())
    {
        return 1;
    }
    if (!args.prompt.has_value()) return 0;
    //  encode the prompt
    std::vector<i32> encoding = tokenizer.encode(args.prompt.value());
    if (encoding.size() == 0)
    {
        std::cerr <<"mach: the prompt has no tokens\n";
        return 2;
    }
    std::cerr << "mach: prompt: " << encoding.size() << " tokens\n";
    return 0;
}