#pragma once
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>

class Args
{
private:
    using Handler = int (Args::*)(std::string_view val, std::string_view flag);

    struct Option
    {
        std::string_view flag;
        std::string_view value_name;
        std::string_view help;
        Handler handler;
    };

    //  the one table that drives both parsing and --help
    static const std::array<Option, 10>& options()
    {
        static constexpr std::array<Option, 10> table = {{
            {"-m",      "MODEL", "Path to the GGUF model file",                                   &Args::set_model},
            {"-p",      "TEXT",  "Prompt text (optional)",                                        &Args::set_prompt},
            {"-n",      "N",     "Number of tokens to generate (default: 128)",                   &Args::set_n_tokens},
            {"-c",      "N",     "Context length, sizes the KV cache (default: model's, at most 4096)", &Args::set_ctx},
            {"--temp",  "T",     "Temperature, 0 = greedy (default: 0)",                          &Args::set_temp},
            {"--top-k", "K",     "Keep the K most likely tokens, 0 = off (default: 0)",           &Args::set_top_k},
            {"--top-p", "P",     "Keep the smallest set reaching probability P, 1 = off (default: 1)", &Args::set_top_p},
            {"-s",      "SEED",  "Seed for the sampler (default: 0)",                             &Args::set_seed},
            {"--kernel","K",     "Kernel for weight multiplications: scalar or avx2 (default: avx2)", &Args::set_kernel},
            {"-t",      "N",     "Number of threads, 1 to 256 (default: 1)",                       &Args::set_threads},
        }};
        return table;
    }

    static int usage_error(const std::string& msg)
    {
        std::cerr << "mach: " << msg << " (see mach --help)\n";
        return 2;
    }

    static int invalid(std::string_view val, std::string_view flag)
    {
        return usage_error("invalid value '" + std::string(val) + "' for " + std::string(flag));
    }

    static bool is_option(std::string_view arg)
    {
        return arg.size() > 1 && arg[0] == '-';
    }

    static bool is_digit(char c) { return c >= '0' && c <= '9'; }

    //  decimal digits only, 0 to max
    static bool parse_uint(std::string_view val, uint64_t max, uint64_t& out)
    {
        if (val.empty()) return false;
        for (char c : val)
            if (!is_digit(c)) return false;

        const char* last = val.data() + val.size();
        auto [end, ec] = std::from_chars(val.data(), last, out);
        return ec == std::errc() && end == last && out <= max;
    }

    //  digits with at most one '.', optional exponent; finite and lo to hi
    static bool parse_decimal(std::string_view val, float lo, float hi, float& out)
    {
        //  starting on a digit or '.' rules out signs, spaces, nan and inf
        if (val.empty() || !(is_digit(val[0]) || val[0] == '.')) return false;

        const char* last = val.data() + val.size();
        auto [end, ec] = std::from_chars(val.data(), last, out);
        if (ec != std::errc() || end != last) return false;
        if (!std::isfinite(out) || out < lo || out > hi) return false;

        //  a nonzero number that rounded to 0 is too small for a float
        if (out == 0.0f)
            for (char c : val)
            {
                if (c == 'e' || c == 'E') break;
                if (c >= '1' && c <= '9') return false;
            }
        return true;
    }

    int set_model(std::string_view val, std::string_view)
    {
        machine = val;
        return 0;
    }

    int set_prompt(std::string_view val, std::string_view)
    {
        prompt = std::string(val);
        return 0;
    }

    int set_n_tokens(std::string_view val, std::string_view flag)
    {
        uint64_t v = 0;
        if (!parse_uint(val, 2147483647ULL, v)) return invalid(val, flag);
        n_tokens = static_cast<int>(v);
        return 0;
    }

    int set_ctx(std::string_view val, std::string_view flag)
    {
        uint64_t v = 0;
        if (!parse_uint(val, static_cast<uint64_t>(std::numeric_limits<long>::max()), v) || v == 0)
            return invalid(val, flag);
        ctx = static_cast<long>(v);
        return 0;
    }

    int set_top_k(std::string_view val, std::string_view flag)
    {
        uint64_t v = 0;
        if (!parse_uint(val, 2147483647ULL, v)) return invalid(val, flag);
        top_k = static_cast<int>(v);
        return 0;
    }

    int set_seed(std::string_view val, std::string_view flag)
    {
        uint64_t v = 0;
        if (!parse_uint(val, 4294967295ULL, v)) return invalid(val, flag);
        seed = static_cast<uint32_t>(v);
        return 0;
    }

    int set_temp(std::string_view val, std::string_view flag)
    {
        if (!parse_decimal(val, 0.0f, std::numeric_limits<float>::max(), temp)) return invalid(val, flag);
        return 0;
    }

    int set_top_p(std::string_view val, std::string_view flag)
    {
        if (!parse_decimal(val, 0.0f, 1.0f, top_p)) return invalid(val, flag);
        return 0;
    }

    int set_threads(std::string_view val, std::string_view flag)
    {
        uint64_t v = 0;
        if (!parse_uint(val, 256ULL, v) || v == 0) return invalid(val, flag);
        threads = static_cast<int>(v);
        return 0;
    }

    //  exact names only, so "AVX2" and "" are refused
    int set_kernel(std::string_view val, std::string_view flag)
    {
        if (val != "scalar" && val != "avx2") return invalid(val, flag);
        kernel = std::string(val);
        return 0;
    }

public:
    bool print_help = false;
    std::string machine;
    std::optional<std::string> prompt = std::nullopt;
    int n_tokens = 128;
    std::optional<long> ctx = std::nullopt;   //  unset = model's context length, at most 4096
    float temp = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    uint32_t seed = 0;
    std::string kernel = "avx2";
    int threads = 1;

    Args() = default;

    static void print_usage(std::ostream& out)
    {
        auto line = [&out](std::string left, std::string_view help)
        {
            if (left.size() < 18) left.resize(18, ' ');
            out << '\t' << left << ": " << help << '\n';
        };

        out << "mach: LLM inference engine for CPU execution.\n"
            << "Options:\n";
        for (const auto& opt : options())
            line(std::string(opt.flag) + " " + std::string(opt.value_name), opt.help);
        line("--help", "Print this help text");
    }

    // returns nonzero on fail to parse args
    int parse(int argc, char* argv[])
    {
        for (int i = 1; i < argc; ++i)
        {
            std::string_view arg = argv[i];

            if (arg == "--help")
            {
                print_help = true;
                return 0;
            }

            const Option* match = nullptr;
            for (const auto& opt : options())
                if (arg == opt.flag) match = &opt;

            if (match == nullptr)
            {
                if (is_option(arg))
                    return usage_error("unknown option '" + std::string(arg) + "'");
                return usage_error("unexpected argument '" + std::string(arg) + "'");
            }

            if (i + 1 >= argc)
                return usage_error("option " + std::string(match->flag) + " needs a value");
            if (int rc = (this->*match->handler)(argv[++i], match->flag); rc != 0)
                return rc;
        }

        if (machine.empty() && !print_help)
            return usage_error("missing -m MODEL");

        return 0;
    }
};