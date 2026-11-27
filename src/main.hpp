#include <iostream>
#include <string>
#include <string_view>

class Args
{
    private:
    static int usage_error(const std::string& msg)
    {
        std::cerr << "mach: " << msg << " (see mach --help)\n";
        return 2;
    }

    static bool is_option(std::string_view arg)
    {
        return arg.size() > 1 && arg[0] == '-';
    }

    public:

    bool print_help = false;
    std::string machine = "";

    Args() {};
    //  returns nonzero on fail to parse args
    int parse(int argc, char* argv[])
    {
        for (int i = 1; i < argc; ++i)
        {
            std::string arg = argv[i];

            if (arg == "--help")
            {
                print_help = true;
                return 0;
            }
            else if (arg == "-m")
            {
                if (i + 1 >= argc || is_option(argv[i + 1]))
                    return usage_error("option -m needs a value");
                machine = argv[++i];
            }
            else if (is_option(arg))
            {
                return usage_error("unknown option '" + arg + "'");
            }
            else
            {
                return usage_error("unexpected argument '" + arg + "'");
            }
        }

        if (machine.empty() && !print_help)
            return usage_error("missing -m MODEL");
        return 0;
    }
};