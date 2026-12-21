#include "main.hpp"
#include <chrono>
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

    using clk = std::chrono::steady_clock;
    using ms = std::chrono::duration<double, std::milli>;

    try {
        auto load_start = clk::now();
        Machine machine{args.machine,args.temp,args.top_k,args.top_p,args.seed,args.ctx,args.kernel == "avx2",args.threads};
        double load_ms = ms(clk::now() - load_start).count();
        machine.print_weights();
        if (!args.prompt.has_value())
        {
            std::fprintf(stderr, "mach: load: %.1f ms\n", load_ms);
            return 0;
        }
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
        std::fprintf(stderr, "mach: run: kernel %s, threads %d, ctx %ld, temp %g, top-k %d, top-p %g, seed %u\n",
            args.kernel.c_str(), args.threads, machine.get_context_length(), args.temp, args.top_k, args.top_p, args.seed);

        std::vector<std::string> generated = machine.generate(args.prompt.value(), args.n_tokens);

        //  tokens per second, 0.0 when there are no tokens or no time
        auto rate = [](size_t toks, double t_ms) { return (toks > 0 && t_ms > 0) ? toks / (t_ms / 1000.0) : 0.0; };
        const Machine::Timing& t = machine.timing;
        size_t p = encoding.size();
        size_t n = generated.size();
        std::fprintf(stderr, "mach: load: %.1f ms\n", load_ms);
        std::fprintf(stderr, "mach: prompt eval: %zu tokens, %.1f ms, %.1f tokens/s\n", p, t.prompt_eval, rate(p, t.prompt_eval));
        std::fprintf(stderr, "mach: eval: %zu tokens, %.1f ms, %.1f tokens/s\n", n, t.eval, rate(n, t.eval));
        std::fprintf(stderr, "mach: time to first token: %.1f ms\n", t.ttft);
    }
    catch (const std::exception& e) {
        if (*e.what() != '\0') {
            std::cerr << e.what();
        }
        return 1;
    }
    return 0;
}