<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/mach-logo-for-dark-bg.svg">
    <img src="assets/mach-logo-for-light-bg.svg" alt="Mach" width="280">
  </picture>
</p>

Mach is a CPU-only LLM inference engine written in C++20. It loads a GGUF model file, runs the transformer forward pass on the CPU, and streams generated text token by token. It has no dependencies outside the standard library and POSIX.

- It reads GGUF files directly through mmap, with weights in F32 or Q8_0.
- It runs Llama-architecture models and has been tested on SmolLM2-135M and Llama 3.2 1B.
- Attention uses grouped-query heads, RoPE, and a KV cache that is allocated once at startup.
- Sampling supports greedy decoding, temperature, top-k, top-p, and a fixed seed.
- Weight multiplications run on a scalar kernel or an AVX2/FMA kernel, chosen at runtime.
- A thread pool splits each weight multiplication across threads.
- Q8_0 models run on an int8 dot product kernel instead of being expanded back to floats.

## Building

Mach needs CMake 3.20 or newer and a compiler with C++20 support. The AVX2 kernel needs an x86-64 CPU with AVX2, FMA, and F16C.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

The build treats warnings as errors. Sanitizer builds are available for debugging.

```bash
cmake -S . -B build-asan -DMACH_SANITIZE=address   # ASan and UBSan
cmake -S . -B build-tsan -DMACH_SANITIZE=thread    # TSan
```

## Usage

```bash
./build/mach -m models/Llama-3.2-1B-Q8_0.gguf -p "In a quiet village at the edge of the forest, there lived an old" -n 64 -t 4
```

Generated text goes to stdout as it is produced. Load time, prompt eval speed, eval speed, and time to first token go to stderr. Running with only `-m` prints a summary of the model's weights without generating anything.

| Option | Meaning | Default |
|---|---|---|
| `-m MODEL` | Path to the GGUF model file | required |
| `-p TEXT` | Prompt text | none |
| `-n N` | Number of tokens to generate | 128 |
| `-c N` | Context length, which sizes the KV cache | the model's, at most 4096 |
| `--temp T` | Temperature, where 0 is greedy | 0 |
| `--top-k K` | Keep the K most likely tokens, 0 turns it off | 0 |
| `--top-p P` | Keep the smallest set of tokens reaching probability P, 1 turns it off | 1 |
| `-s SEED` | Seed for the sampler | 0 |
| `--kernel K` | `scalar` or `avx2` | avx2 |
| `-t N` | Number of threads, 1 to 256 | 1 |

A Q8_0 file can be made from an F32 file with llama.cpp's quantize tool.

```bash
llama-quantize --pure models/Llama-3.2-1B-F32.gguf models/Llama-3.2-1B-Q8_0.gguf Q8_0
```

## How it works

A run goes through four stages. The loader maps the file, the tokenizer turns the prompt into ids, the machine runs the forward pass for each token, and the sampler picks the next token from the logits.

### `main.cpp`, `main.hpp`

- `Args` parses the command line from a single table of flags, so each option has one entry with its name, help text, and setter.
- Bad values exit with code 2 and a message naming the flag.
- `main` builds the `Machine`, runs `generate`, and prints the timing report.

### `loader.cpp`, `loader.hpp`

- `GGUF_File` opens the model with mmap and parses the header (GGUF version 3), the metadata key/value pairs, and the tensor table.
- Each `Tensor` holds a span into the mapping, so no weights are copied into memory.
- The loader checks that the architecture is `llama`, that every tensor type is F32 or Q8_0, and that each tensor's byte range fits inside the file.
- Hyperparameters like layer count, head counts, head size, RoPE base, and the RMSNorm epsilon are read once and exposed through getters.

### `tokenizer.h`, `mach_tokenizer.cpp`

- The tokenizer is byte-pair encoding built from the vocabulary and merge list stored in the GGUF file.
- For the supported models it produces the same ids llama.cpp produces for the same text.

### `machine.cpp`, `machine.hpp`

This is the forward pass. For every token, the machine looks up its embedding and runs it through each layer.

- The input is normalized with RMSNorm and multiplied by the q, k, and v weights.
- RoPE rotates q and k by the token's position.
- The new k and v rows are written into the KV cache. The query heads then score against every cached key, softmax the scores, and blend the cached values. With grouped-query attention, several query heads share one kv head.
- The attention output is projected back and added to the residual stream.
- The result is normalized again and goes through the SwiGLU feed-forward block, which is added to the residual stream as well.
- After the last layer, a final norm and the output weights produce one logit per vocabulary entry.

The prompt is processed once up front. After that, each step only runs the newest token, since the keys and values of every earlier token are already in the cache.

The KV cache is one flat float array for keys and one for values. Each is sized layers × context × kv heads × head size and allocated when the machine is built, so generation never allocates for the cache. A row is found with plain offset math from the layer and position.

`choose_token` handles sampling. Temperature 0 takes the highest logit. Otherwise the logits are scaled by the temperature, filtered by top-k and top-p, and sampled with a seeded generator, so the same seed gives the same text.

### Weight multiplications

Nearly all of the runtime is spent multiplying weight matrices by a vector, so this is where most of the engineering went. `tensor_2d_vec_mul` splits the rows of a matrix into one chunk per thread, hands the chunks to the thread pool, and waits for all of them to finish. Each row is one dot product.

- The scalar kernel is a plain loop and serves as the reference.
- The AVX2 kernel in `avx2.cpp` handles 8 floats per instruction with fused multiply-add. It keeps 4 accumulators running at once so that one FMA does not have to wait on the result of the one before it, then sums them at the end. Leftover elements go 8 at a time and then one at a time.

### Q8_0

A Q8_0 weight row is stored as blocks of 32 int8 values, each block carrying one fp16 scale. That is 34 bytes for 32 weights instead of 128, so a matrix multiplication reads about 3.8 times fewer bytes from memory.

- Before each multiplication, the input vector is quantized into the same block format. Each block's scale is its largest absolute value divided by 127.
- The dot product of two blocks is an integer sum of 32 products, multiplied by both blocks' scales.
- The AVX2 version loads a whole block into one register. Since x86 only has an unsigned × signed byte multiply, it moves the signs of one side onto the other before multiplying, which leaves the products unchanged. It then adds the products down to 8 integers and scales them into a float accumulator.
- The embedding table can be Q8_0 too. Its rows are expanded back to floats one token at a time.

### `threadpool.cpp`, `threadpool.hpp`

- The pool starts a fixed number of worker threads up front, one for each `-t`.
- Tasks go into a queue guarded by a mutex. Workers sleep on a condition variable until work arrives.
- `wait` blocks until the queue is empty and no task is still running, using a second condition variable.

### `shared.hpp`

Fixed-width integer aliases, softmax, fp16 conversion, and the `Q8Block` layout shared by the machine and the kernels.

## Performance

Measured with `bench.sh`, which runs each configuration after a warm-up and compares against llama.cpp's `llama-bench` at the same thread count.

Llama 3.2 1B, Q8_0, 16 prompt tokens, 32 generated, 5 runs after a warm-up. CPU: Intel(R) Core(TM) i7-6700 CPU @ 3.40GHz.

| engine    | threads | prompt tokens/s | generation tokens/s |
|-----------|--------:|----------------:|--------------------:|
| scalar    |       1 |     2.79 ± 0.04 |         2.29 ± 0.02 |
| avx2      |       1 |     7.76 ± 0.67 |         6.19 ± 0.62 |
| threaded  |       4 |    12.74 ± 1.03 |         9.57 ± 0.69 |
| llama.cpp |       4 |    64.30 ± 7.50 |        14.73 ± 0.24 |

## Future work

- The thread pool puts every worker to sleep after each weight multiplication and wakes it again for the next one. On Llama 3.2 1B with 4 threads, that comes to about 17,600 context switches for a 16-token prompt plus 16 generated tokens, and the workers are busy only about 85% of the time during generation. Letting workers spin on an atomic for a short while before sleeping on the condition variable would remove most of those wakeups, since weight multiplications come back to back.

## Credits

The fp16 conversion functions come from the FP16 library by Marat Dukhan, by way of llama.cpp, both under the MIT license.