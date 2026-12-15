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
        machine.generate(args.prompt.value(),args.n_tokens);
    }
    catch (const std::exception& e) {
        if (*e.what() != '\0') {
            std::cerr << e.what();
        }
        return 1;
    }



    
    return 0;
}