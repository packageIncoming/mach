#pragma once
#include <array>
#include <cstdint>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>

class Args
{
private:
    using ValueHandler = int (Args::*)(std::string_view);

    struct ValueOption
    {
        std::string_view flag;
        ValueHandler handler;
    };



    static int usage_error(const std::string& msg)
    {
        std::cerr << "mach: " << msg << " (see mach --help)\n";
        return 2;
    }

    static bool is_option(std::string_view arg)
    {
        return arg.size() > 1 && arg[0] == '-';
    }

    int set_model(std::string_view val)
    {
        machine = val;
        return 0;
    }

    int set_prompt(std::string_view val)
    {
        prompt = std::string(val);
        return 0;
    }

    int set_n_tokens(std::string_view val)
    {
        if (val.empty())
            return usage_error("invalid value '' for -n");

        uint64_t acc = 0;
        constexpr uint64_t MAX_N = 2147483647ULL;

        for (char c : val)
        {
            if (c < '0' || c > '9')
                return usage_error("invalid value '" + std::string(val) + "' for -n");

            acc = acc * 10 + static_cast<uint64_t>(c - '0');
            if (acc > MAX_N)
                return usage_error("invalid value '" + std::string(val) + "' for -n");
        }

        n_tokens = static_cast<int>(acc);
        return 0;
    }

public:
    bool print_help = false;
    std::string machine;
    std::optional<std::string> prompt = std::nullopt;
    int n_tokens = 128;

    Args() = default;

    // returns nonzero on fail to parse args
    int parse(int argc, char* argv[])
    {
        static constexpr std::array<ValueOption, 3> value_options = {{
            {"-m", &Args::set_model},
            {"-p", &Args::set_prompt},
            {"-n", &Args::set_n_tokens},
        }};
        for (int i = 1; i < argc; ++i)
        {
            std::string_view arg = argv[i];

            if (arg == "--help")
            {
                print_help = true;
                return 0;
            }

            bool matched = false;
            for (const auto& opt : value_options)
            {
                if (arg == opt.flag)
                {
                    if (i + 1 >= argc)
                        return usage_error("option " + std::string(opt.flag) + " needs a value");
                    if (int rc = (this->*opt.handler)(argv[++i]); rc != 0)
                        return rc;
                    matched = true;
                    break;
                }
            }
            if (matched)
                continue;

            if (is_option(arg))
                return usage_error("unknown option '" + std::string(arg) + "'");

            return usage_error("unexpected argument '" + std::string(arg) + "'");
        }

        if (machine.empty() && !print_help)
            return usage_error("missing -m MODEL");

        return 0;
    }
};