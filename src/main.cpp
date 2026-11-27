#include "main.hpp"
#include <iostream>

void print_help(bool error) {
    std::ostream& out = error ? std::cerr : std::cout;
    
    out << "mach: LLM inference engine for CPU execution.\n"
        << "Options:\n"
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


}