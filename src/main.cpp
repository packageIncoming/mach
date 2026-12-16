#include "main.hpp"
#include <iostream>
#include "machine.hpp"


void print_help(bool error) {
    std::ostream& out = error ? std::cerr : std::cout;
    Args::print_usage(out);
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
        Machine machine{args.machine,args.temp,args.top_k,args.top_p,args.seed};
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

        if (static_cast<long>(encoding.size()) >= machine.get_context_length())
        {
            std::cerr << "mach: the prompt (" << encoding.size()
                      << " tokens) does not fit the context (" << machine.get_context_length() << " tokens)\n";
            return 2;
        }
        std::fprintf(stderr, "mach: run: temp %g, top-k %d, top-p %g, seed %u\n",
            args.temp, args.top_k, args.top_p, args.seed);
        machine.generate(args.prompt.value(), args.n_tokens);
    }
    catch (const std::exception& e) {
        if (*e.what() != '\0') {
            std::cerr << e.what();
        }
        return 1;
    }
    return 0;
}