#include "main.hpp"
#include <iostream>
#include "machine.hpp"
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

void generate(Machine& machine,  std::string prompt, int n_toks)
{
    //  generate the token:
    //  tokenize the prompt
    std::vector<i32> prompt_tokens = tokenizer.encode(prompt);
    //  get the embedding of the last token, x
    i32 last_tok = *prompt_tokens.end();
    
    //  calculate h = RMSNorm(x) * output_norm.weight
    //  calculate score for each token of the vocab s_v = (row v ) * h for v=0 to V-1
    //  get next token, v, which is the token with the highest score
    //  decode(v) and output to stdout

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

    try {
        Machine machine{args.machine};
        machine.print_weights();
        if (!args.prompt.has_value()) return 0;
        //  encode the prompt
        std::vector<i32> encoding = machine.encode(args.prompt.value());
        if (encoding.size() == 0)
        {
            std::cerr <<"mach: the prompt has no tokens\n";
            return 2;
        }
        std::cerr << "mach: prompt: " << encoding.size() << " tokens\n";
        generate(machine,args.prompt.value(),args.n_tokens);
    }
    catch (const std::exception& e) {
        if (*e.what() != '\0') {
            std::cerr << e.what();
        }
        return 1;
    }



    
    return 0;
}