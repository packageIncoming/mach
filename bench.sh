#!/usr/bin/env bash
# Mach scalar, avx2 and threaded against llama.cpp on one model and prompt, as one table.
# Usage: ./bench.sh [-m MODEL] [-p PROMPT] [-n N] [-t THREADS] [-r RUNS]
set -uo pipefail
export LC_NUMERIC=C

usage() {
    echo "usage: ./bench.sh [-m MODEL] [-p PROMPT] [-n N] [-t THREADS] [-r RUNS]" >&2
    exit 2
}

dir=$(cd "$(dirname "$0")" && pwd)
mach="$dir/build/mach"
llama_bench="${LLAMA_BENCH:-$dir/third_party/llama.cpp/build/bin/llama-bench}"

model="$dir/models/Llama-3.2-1B-F32.gguf"
prompt="In a quiet village at the edge of the forest, there lived an old"
n=32
threads=4
runs=5

while [[ $# -gt 0 ]]; do
    case "$1" in
        -m|-p|-n|-t|-r)
            [[ $# -ge 2 ]] || usage
            case "$1" in
                -m) model="$2" ;;
                -p) prompt="$2" ;;
                -n) n="$2" ;;
                -t) threads="$2" ;;
                -r) runs="$2" ;;
            esac
            shift 2
            ;;
        *) usage ;;
    esac
done

for v in "$n" "$threads" "$runs"; do
    [[ "$v" =~ ^[1-9][0-9]*$ ]] || usage
done

[[ -x "$mach" ]] || { echo "bench.sh: $mach not found (build it first)" >&2; exit 1; }
[[ -x "$llama_bench" ]] || { echo "bench.sh: $llama_bench not found (build it first)" >&2; exit 1; }
[[ -f "$model" ]] || { echo "bench.sh: $model not found" >&2; exit 1; }

#   one mach run; sets run_p_toks run_p_rate run_g_toks run_g_rate
run_mach() {
    local kernel="$1" t="$2" err
    if ! err=$("$mach" -m "$model" -p "$prompt" -n "$n" -t "$t" --kernel "$kernel" 2>&1 >/dev/null); then
        echo "bench.sh: mach failed:" >&2
        echo "$err" >&2
        exit 1
    fi
    local p_line g_line
    p_line=$(grep -E '^mach: prompt eval: ' <<< "$err")
    g_line=$(grep -E '^mach: eval: ' <<< "$err")
    if [[ -z "$p_line" || -z "$g_line" ]]; then
        echo "bench.sh: mach failed:" >&2
        echo "$err" >&2
        exit 1
    fi
    read -r run_p_toks run_p_rate < <(awk '{ t = $4; ms = $6; printf "%d %.9f\n", t, (ms > 0 ? t * 1000 / ms : 0) }' <<< "$p_line")
    read -r run_g_toks run_g_rate < <(awk '{ t = $3; ms = $5; printf "%d %.9f\n", t, (ms > 0 ? t * 1000 / ms : 0) }' <<< "$g_line")
}

#   mean and sample standard deviation of the numbers on stdin, as one table cell
cell() {
    awk '{ x[NR] = $1; s += $1 }
         END {
             m = s / NR; v = 0
             if (NR > 1) { for (i = 1; i <= NR; ++i) v += (x[i] - m) ^ 2; v = sqrt(v / (NR - 1)) }
             printf "%9.2f ± %6.2f", m, v
         }'
}

#   warm-up once, then RUNS timed runs; sets row_p and row_g cells
bench_row() {
    local kernel="$1" t="$2" p_rates="" g_rates="" i
    run_mach "$kernel" "$t"
    prompt_toks=$run_p_toks
    gen_toks=$run_g_toks
    for ((i = 0; i < runs; ++i)); do
        run_mach "$kernel" "$t"
        p_rates+="$run_p_rate"$'\n'
        g_rates+="$run_g_rate"$'\n'
    done
    row_p=$(printf "%s" "$p_rates" | cell)
    row_g=$(printf "%s" "$g_rates" | cell)
}

bench_row scalar 1;          scalar_p=$row_p;   scalar_g=$row_g
bench_row avx2 1;            avx2_p=$row_p;     avx2_g=$row_g
bench_row avx2 "$threads";   thr_p=$row_p;      thr_g=$row_g

#   a field from llama-bench's jsonl line
field() {
    grep -oE "\"$1\": [^,}]*" <<< "$2" | head -n 1 | sed -E 's/^"[^"]*": //; s/^"//; s/"$//'
}

llama_cell() {
    local avg sd
    avg=$(field avg_ts "$1")
    sd=$(field stddev_ts "$1")
    [[ -n "$avg" && -n "$sd" ]] || { echo "bench.sh: llama-bench failed" >&2; exit 1; }
    printf "%9.2f ± %6.2f" "$avg" "$sd"
}

pp_json=$("$llama_bench" -m "$model" -t "$threads" -r "$runs" -fa off -o jsonl -p "$prompt_toks" -n 0 2>/dev/null) \
    || { echo "bench.sh: llama-bench failed" >&2; exit 1; }
tg_json=$("$llama_bench" -m "$model" -t "$threads" -r "$runs" -fa off -o jsonl -p 0 -n "$gen_toks" -d "$prompt_toks" 2>/dev/null) \
    || { echo "bench.sh: llama-bench failed" >&2; exit 1; }
llama_p=$(llama_cell "$pp_json") || exit 1
llama_g=$(llama_cell "$tg_json") || exit 1

commit=$(field build_commit "$pp_json")
number=$(field build_number "$pp_json")
kv=$(field type_k "$pp_json")

echo "model: $(basename "$model")"
echo "prompt: \"$prompt\""
echo "tokens: $prompt_toks in the prompt, $gen_toks generated"
echo "threads: $threads (scalar and avx2 rows: 1)"
echo "runs: $runs per row after one warm-up; tokens/s, mean ± standard deviation"
echo "llama.cpp: llama-bench build $commit ($number), ${kv^^} KV cache, flash attention off"
echo
echo "| engine    | threads |    prompt tokens/s | generation tokens/s |"
echo "|-----------|--------:|-------------------:|--------------------:|"
row() { printf "| %-9s | %7s | %s |  %s |\n" "$1" "$2" "$3" "$4"; }
row scalar 1 "$scalar_p" "$scalar_g"
row avx2 1 "$avx2_p" "$avx2_g"
row threaded "$threads" "$thr_p" "$thr_g"
row llama.cpp "$threads" "$llama_p" "$llama_g"