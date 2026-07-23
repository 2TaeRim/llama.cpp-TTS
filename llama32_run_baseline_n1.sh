#!/bin/sh
# run.sh - NPU inference with runtime DVFS controlled by llama-ignite-npu
# Run from: /data/local/tmp/llama.cpp
#
# Optional positional args:
#   $1: prefill CPU DVFS index
#   $2: prefill RAM DVFS index
#   $3: decode CPU DVFS index
#   $4: decode RAM DVFS index
#   $5: phase pause in ms
#   $6: token pause in ms
#   $7: layer pause in ms
#   $8: ignite verbose [on|off]
#   $9: prefill GPU DVFS index
#   $10: decode GPU DVFS index
#
# Runtime option env controls:
#   MODEL=/data/local/tmp/gguf/Llama-3.2-3B-Instruct-Q8_0.gguf
#   THREADS=6
#   THREADS_BATCH=6
#   JSON_PATH=data/llama32_prefill_256.json
#   MAX_QUERY_NUMBER=1
#   STRICT=on
#   STRICT_LIMIT=128
#   DEVICE=HTP0,GPUOpenCL
#   N_GPU_LAYERS=0
#   TENSOR_SPLIT=1,0
#   GPU_P=14
#   GPU_D=14
#
# Test-time scaling controls:
#   TTS_MODE=off|self-consistency|best-of-n
#   TTS_SAMPLES=3 (best-of-n default)
#   TTS_TEMP=0.7
#   TTS_TOP_K=40
#   TTS_TOP_P=0.95
#   TTS_MIN_P=0.05
#   TTS_BASE_SEED=20260717
#   TTS_OUTPUT_ROOT=output/tts_run_name
#   TTS_CONFIDENCE_SELECTOR=./scripts-termux/select_best_of_n_confidence.sh
#   TTS_ACCURACY=on|off
#   TTS_ACCURACY_SCRIPT=./scripts-termux/evaluate_gsm8k_accuracy.sh
#   TTS_GOLD_FILE=data/gsm8k_test_20_gold.jsonl
#
# Notes:
#   - The model is loaded once. Generation order is query-major:
#       Q1-C1, Q1-C2, ... Q1-CN, Q2-C1, ...
#   - Each candidate has an independent sampler/KV state and seed.
#   - self-consistency and best-of-n generate the same candidate set here.
#   - best-of-n automatically selects the highest mean raw-token logprob using
#     scripts-termux/select_best_of_n_confidence.sh.
#   - When TTS_ACCURACY=on, the selected answers are automatically compared
#     with TTS_GOLD_FILE after best-of-n selection finishes.
#   - self-consistency voting still requires a separate semantic answer selector.
#
# Backend policy env controls:
#   BACKEND_POLICY=on|off
#   BACKEND_POLICY_CONFIG=policy/llama32_matmul_base.json
#   BACKEND_POLICY_DEFAULT_CONFIG=policy/llama32_matmul_base_tr.json
#   BACKEND_POLICY_WEIGHTS=on|off
#   BACKEND_POLICY_OPS=on|off
#
# Stage backend switch controls:
#   STAGE_SWITCH=on|off
#
# Thermal backend switch controls:
#   THERMAL_SWITCH=on|off
#   THERMAL_STATE_FILE=/data/local/tmp/llama.cpp/thermal_state.txt
#   THERMAL_PRIME_CPU=6
#   THERMAL_TOLERANCE_KHZ=0
#   THERMAL_DEBOUNCE=1
#   여기서 CPU온리 할건데 DEVICE는 none으로 아마 DEVICE:- 이거 일듯. GPU_P랑 D는 -1로 고정 폴리시는 끄고 N_GPU_LAYER랑 그 밑에 텐서 스플릿은 어떻게 할지 코덱스한테. CPU온리는 제일 밑에 옵션으로 -nkvo 넣기

DEV="${DEV:-S25}"
MODEL="${MODEL:-/data/local/tmp/gguf/Llama-3.2-3B-Instruct-Q8_0.gguf}"
CPU_P="${1:-15}"
RAM_P="${2:-9}"
CPU_D="${3:-15}"
RAM_D="${4:-9}"
GPU_P="${GPU_P:-${9:-14}}"
GPU_D="${GPU_D:-${10:-14}}"
PHASE_PAUSE_MS="${5:-0}"
TOKEN_PAUSE_MS="${6:-0}"
LAYER_PAUSE_MS="${7:-0}"
IGNITE_VERBOSE="${8:-off}"
THREADS="${THREADS:-6}"
THREADS_BATCH="${THREADS_BATCH:-6}"
JSON_PATH="${JSON_PATH:-data/gsm8k_test_20_questions.json}"
MAX_QUERY_NUMBER="${MAX_QUERY_NUMBER:-1}"
STRICT="${STRICT:-on}"
STRICT_LIMIT="${STRICT_LIMIT:-512}"
DEVICE="${DEVICE:-HTP0,GPUOpenCL}"
N_GPU_LAYERS="${N_GPU_LAYERS:-0}"
TENSOR_SPLIT="${TENSOR_SPLIT:-}"
BACKEND_POLICY="${BACKEND_POLICY:-on}"
BACKEND_POLICY_DEFAULT_CONFIG="${BACKEND_POLICY_DEFAULT_CONFIG:-policy/llama32_matmul_base.json}"
BACKEND_POLICY_WEIGHTS="${BACKEND_POLICY_WEIGHTS:-on}"
BACKEND_POLICY_OPS="${BACKEND_POLICY_OPS:-on}"
STAGE_SWITCH="${STAGE_SWITCH:-off}"
STAGE_POLICY_CONFIG="${STAGE_POLICY_CONFIG:-policy/llama32_stage_switch.json}"
THERMAL_SWITCH="${THERMAL_SWITCH:-off}"
THERMAL_POLICY_CONFIG="${THERMAL_POLICY_CONFIG:-policy/qwen3_thermal_switch.json}"
THERMAL_STATE_FILE="${THERMAL_STATE_FILE:-/data/local/tmp/llama.cpp/thermal_state.txt}"
THERMAL_PRIME_CPU="${THERMAL_PRIME_CPU:-6}"
THERMAL_TOLERANCE_KHZ="${THERMAL_TOLERANCE_KHZ:-0}"
THERMAL_DEBOUNCE="${THERMAL_DEBOUNCE:-1}"
THERMAL_VERBOSE="${THERMAL_VERBOSE:-1}"
TTS_MODE="${TTS_MODE:-best-of-n}"
TTS_BASE_SEED="${TTS_BASE_SEED:-20260717}"
TTS_SELECTOR="${TTS_SELECTOR:-}"
TTS_CONFIDENCE_SELECTOR="${TTS_CONFIDENCE_SELECTOR:-./scripts-termux/select_best_of_n_confidence.sh}"
TTS_ACCURACY="${TTS_ACCURACY:-on}"
TTS_ACCURACY_SCRIPT="${TTS_ACCURACY_SCRIPT:-./scripts-termux/evaluate_gsm8k_accuracy.sh}"
TTS_GOLD_FILE="${TTS_GOLD_FILE:-data/gsm8k_test_20_gold.jsonl}"

case "$TTS_MODE" in
    off|OFF|none|NONE)
        TTS_MODE="off"
        TTS_SAMPLES=1
        TTS_TEMP="${TTS_TEMP:-0}"
        TTS_TOP_K="${TTS_TOP_K:-1}"
        TTS_TOP_P="${TTS_TOP_P:-1.0}"
        TTS_MIN_P="${TTS_MIN_P:-0.0}"
        ;;
    self-consistency|self_consistency|sc|SC)
        TTS_MODE="self-consistency"
        TTS_SAMPLES="${TTS_SAMPLES:-5}"
        TTS_TEMP="${TTS_TEMP:-0.7}"
        TTS_TOP_K="${TTS_TOP_K:-40}"
        TTS_TOP_P="${TTS_TOP_P:-0.95}"
        TTS_MIN_P="${TTS_MIN_P:-0.05}"
        ;;
    best-of-n|best_of_n|bon|BON)
        TTS_MODE="best-of-n"
        TTS_SAMPLES="${TTS_SAMPLES:-1}"
        TTS_TEMP="${TTS_TEMP:-0.7}"
        TTS_TOP_K="${TTS_TOP_K:-40}"
        TTS_TOP_P="${TTS_TOP_P:-0.95}"
        TTS_MIN_P="${TTS_MIN_P:-0.05}"
        ;;
    *)
        echo "[error] Invalid TTS_MODE: $TTS_MODE"
        echo "[error] Use off, self-consistency, or best-of-n."
        exit 2
        ;;
esac

if [ "$TTS_MODE" = "best-of-n" ] && [ -z "$TTS_SELECTOR" ]; then
    TTS_SELECTOR="$TTS_CONFIDENCE_SELECTOR"
fi

if [ "$TTS_MODE" = "best-of-n" ]; then
    TTS_CONFIDENCE=1
else
    TTS_CONFIDENCE=0
fi
TTS_QUERY_MAJOR_SAMPLES="$TTS_SAMPLES"
TTS_PARALLEL_DECODE="${TTS_PARALLEL_DECODE:-0}"
export TTS_CONFIDENCE TTS_QUERY_MAJOR_SAMPLES TTS_BASE_SEED TTS_PARALLEL_DECODE

case "$TTS_SAMPLES" in
    ''|*[!0-9]*|0)
        echo "[error] TTS_SAMPLES must be a positive integer: $TTS_SAMPLES"
        exit 2
        ;;
esac

case "$TTS_BASE_SEED" in
    ''|*[!0-9]*)
        echo "[error] TTS_BASE_SEED must be a non-negative integer: $TTS_BASE_SEED"
        exit 2
        ;;
esac

if [ "$TTS_MODE" = "off" ]; then
    TTS_OUTPUT_ROOT="${TTS_OUTPUT_ROOT:-output}"
else
    TTS_RUN_ID="${TTS_RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
    TTS_OUTPUT_ROOT="${TTS_OUTPUT_ROOT:-output/tts_${TTS_MODE}_${TTS_RUN_ID}}"
fi

case "$STAGE_SWITCH" in
    1|on|ON|true|TRUE|yes|YES)
        STAGE_SWITCH_ON=1
        ;;
    *)
        STAGE_SWITCH_ON=0
        ;;
esac

case "$THERMAL_SWITCH" in
    1|on|ON|true|TRUE|yes|YES)
        THERMAL_SWITCH_ON=1
        ;;
    *)
        THERMAL_SWITCH_ON=0
        ;;
esac

if [ -z "${BACKEND_POLICY_CONFIG+x}" ]; then
    if [ "$THERMAL_SWITCH_ON" = "1" ]; then
        BACKEND_POLICY_CONFIG="$THERMAL_POLICY_CONFIG"
    elif [ "$STAGE_SWITCH_ON" = "1" ]; then
        BACKEND_POLICY_CONFIG="$STAGE_POLICY_CONFIG"
    else
        BACKEND_POLICY_CONFIG="$BACKEND_POLICY_DEFAULT_CONFIG"
    fi
fi

if [ "$THERMAL_SWITCH_ON" = "1" ] && [ "$STAGE_SWITCH_ON" = "1" ]; then
    echo "[setup] Both THERMAL_SWITCH and STAGE_SWITCH are on; thermal policy config takes precedence."
    STAGE_SWITCH_ON=0
fi

case "$IGNITE_VERBOSE" in
    1|on|ON|true|TRUE|yes|YES)
        IGNITE_VERBOSE_ARG="--ignite-verbose"
        ;;
	    *)
	        IGNITE_VERBOSE_ARG=""
	        ;;
esac

case "$BACKEND_POLICY" in
    1|on|ON|true|TRUE|yes|YES)
        BACKEND_POLICY_ARGS="--backend-policy ${BACKEND_POLICY_CONFIG} --backend-policy-weights ${BACKEND_POLICY_WEIGHTS} --backend-policy-ops ${BACKEND_POLICY_OPS}"
        ;;
    *)
        BACKEND_POLICY_ARGS=""
        ;;
esac

OFFLOAD_ARGS=""
if [ -n "$N_GPU_LAYERS" ]; then
    OFFLOAD_ARGS="$OFFLOAD_ARGS -ngl $N_GPU_LAYERS"
fi
if [ -n "$TENSOR_SPLIT" ]; then
    OFFLOAD_ARGS="$OFFLOAD_ARGS --tensor-split $TENSOR_SPLIT"
fi

restore_system_state() {
    status=$?

    echo 1023 > /sys/class/backlight/panel0-backlight/brightness 2>/dev/null || true
    echo "[restore] screen on"

    echo walt > /sys/devices/system/cpu/cpufreq/policy0/scaling_governor 2>/dev/null || true
    echo walt > /sys/devices/system/cpu/cpufreq/policy6/scaling_governor 2>/dev/null || true
    echo "CPU Governor reset (policy0): $(cat /sys/devices/system/cpu/cpufreq/policy0/scaling_governor 2>/dev/null)"
    echo "CPU Governor reset (policy6): $(cat /sys/devices/system/cpu/cpufreq/policy6/scaling_governor 2>/dev/null)"

    echo "[inference] done."

    trap - EXIT INT TERM
    exit "$status"
}

trap restore_system_state EXIT INT TERM

# screen brightness control
echo 0 > /sys/class/backlight/panel0-backlight/brightness

# Keep governor setup in the script, but let ignite-npu control per-phase DVFS.
echo performance > /sys/devices/system/cpu/cpufreq/policy0/scaling_governor
echo performance > /sys/devices/system/cpu/cpufreq/policy6/scaling_governor
echo "CPU Governor (policy0): $(cat /sys/devices/system/cpu/cpufreq/policy0/scaling_governor)"
echo "CPU Governor (policy6): $(cat /sys/devices/system/cpu/cpufreq/policy6/scaling_governor)"
sleep 2

echo "[setup] DVFS device: $DEV"
echo "[setup] DVFS indices: prefill(cpu=$CPU_P, ram=$RAM_P, gpu=$GPU_P), decode(cpu=$CPU_D, ram=$RAM_D, gpu=$GPU_D)"
echo "[setup] Phase pause: ${PHASE_PAUSE_MS}ms"
echo "[setup] Token pause: ${TOKEN_PAUSE_MS}ms"
echo "[setup] Layer pause: ${LAYER_PAUSE_MS}ms"
echo "[setup] Ignite verbose: ${IGNITE_VERBOSE}"
echo "[setup] Runtime: threads=${THREADS}, threads_batch=${THREADS_BATCH}, json=${JSON_PATH}, max_query=${MAX_QUERY_NUMBER}, strict=${STRICT}, strict_limit=${STRICT_LIMIT}, device=${DEVICE}"
echo "[setup] Layer offload: n_gpu_layers=${N_GPU_LAYERS:-default}, tensor_split=${TENSOR_SPLIT:-default}"
echo "[setup] Backend policy: ${BACKEND_POLICY} (${BACKEND_POLICY_CONFIG}, weights=${BACKEND_POLICY_WEIGHTS}, ops=${BACKEND_POLICY_OPS})"
echo "[setup] TTS: mode=${TTS_MODE}, samples=${TTS_SAMPLES}, temp=${TTS_TEMP}, top_k=${TTS_TOP_K}, top_p=${TTS_TOP_P}, min_p=${TTS_MIN_P}, base_seed=${TTS_BASE_SEED}"
echo "[setup] Confidence scoring: ${TTS_CONFIDENCE}"
echo "[setup] TTS output root: ${TTS_OUTPUT_ROOT}"
echo "[setup] Automatic accuracy: ${TTS_ACCURACY} (gold=${TTS_GOLD_FILE})"
if [ "$STAGE_SWITCH_ON" = "1" ]; then
    echo "[setup] Stage switch: on"
fi
if [ "$THERMAL_SWITCH_ON" = "1" ]; then
    echo "[setup] Thermal switch: on (state=${THERMAL_STATE_FILE}, prime_cpu=${THERMAL_PRIME_CPU})"
fi

setenforce 0 || true

export LD_LIBRARY_PATH=/data/local/tmp/llama.cpp/lib
export ADSP_LIBRARY_PATH=/data/local/tmp/llama.cpp/lib
export GGML_HEXAGON_HOSTBUF=1
export IGNITE_CSV_OP_BREAKDOWN=0

export LLAMA_BACKEND_POLICY_RESIDENCY=1
export LLAMA_BACKEND_POLICY_STAGE_SWITCH=0
export LLAMA_BACKEND_POLICY_THERMAL_SWITCH=0
export IGNITE_THERMAL_SIGNAL=0

if [ "$STAGE_SWITCH_ON" = "1" ]; then
    export LLAMA_BACKEND_POLICY_RESIDENCY=1
    export LLAMA_BACKEND_POLICY_STAGE_SWITCH=1
fi

if [ "$THERMAL_SWITCH_ON" = "1" ]; then
    export LLAMA_BACKEND_POLICY_RESIDENCY=1
    export LLAMA_BACKEND_POLICY_THERMAL_SWITCH=1
    export LLAMA_BACKEND_POLICY_THERMAL_STATE_FILE="$THERMAL_STATE_FILE"

    export IGNITE_THERMAL_SIGNAL=1
    export IGNITE_THERMAL_SIGNAL_FILE="$THERMAL_STATE_FILE"
    export IGNITE_THERMAL_PRIME_CPU="$THERMAL_PRIME_CPU"
    export IGNITE_THERMAL_TOLERANCE_KHZ="$THERMAL_TOLERANCE_KHZ"
    export IGNITE_THERMAL_DEBOUNCE="$THERMAL_DEBOUNCE"
    export IGNITE_THERMAL_VERBOSE="$THERMAL_VERBOSE"

    mkdir -p "$(dirname "$THERMAL_STATE_FILE")" 2>/dev/null || true
    echo "cool" > "$THERMAL_STATE_FILE" 2>/dev/null || true

    echo "[thermal-switch] trigger: scaling_cur_freq drops by more than ${THERMAL_TOLERANCE_KHZ}kHz for ${THERMAL_DEBOUNCE} sample(s)"
fi

cd /data/local/tmp/llama.cpp || exit 1

mkdir -p "$TTS_OUTPUT_ROOT" || exit 1

if [ "$TTS_MODE" != "off" ]; then
    {
        echo "mode=$TTS_MODE"
        echo "samples=$TTS_SAMPLES"
        echo "temperature=$TTS_TEMP"
        echo "top_k=$TTS_TOP_K"
        echo "top_p=$TTS_TOP_P"
        echo "min_p=$TTS_MIN_P"
        echo "base_seed=$TTS_BASE_SEED"
        echo "model=$MODEL"
        echo "json_path=$JSON_PATH"
        echo "max_query_number=$MAX_QUERY_NUMBER"
        echo "generation_order=query-major"
        echo "model_load_count=1"
    } > "$TTS_OUTPUT_ROOT/tts_config.txt"
fi

if [ "$TTS_MODE" != "off" ]; then
    SAMPLE_INDEX=1
    while [ "$SAMPLE_INDEX" -le "$TTS_SAMPLES" ]; do
        SAMPLE_SEED=$((TTS_BASE_SEED + SAMPLE_INDEX - 1))
        SAMPLE_OUTPUT_DIR="$TTS_OUTPUT_ROOT/candidate_$(printf '%03d' "$SAMPLE_INDEX")_seed_${SAMPLE_SEED}"
        mkdir -p "$SAMPLE_OUTPUT_DIR" || exit 1
        SAMPLE_INDEX=$((SAMPLE_INDEX + 1))
    done
fi

echo "[tts] starting single-model query-major inference"
echo "[tts] order: Q1-C1..C${TTS_SAMPLES}, Q2-C1..C${TTS_SAMPLES}, ..."

taskset fe ./bin/llama-ignite-npu-baseline-n1 \
    -m "$MODEL" \
    -t "$THREADS" -tb "$THREADS_BATCH" -i -cnv -ub 512 -b 512 -fa off \
    --json-path "$JSON_PATH" \
    --max-query-number "$MAX_QUERY_NUMBER" \
    --strict "$STRICT" \
    --strict-limit "$STRICT_LIMIT" \
    --output-dir "$TTS_OUTPUT_ROOT" \
    --seed "$TTS_BASE_SEED" \
    --temp "$TTS_TEMP" \
    --top-k "$TTS_TOP_K" \
    --top-p "$TTS_TOP_P" \
    --min-p "$TTS_MIN_P" \
    -c 1024 \
    --device "$DEVICE" \
    --backend-compute-profile \
    --dvfs-device "$DEV" \
    --cpu-p "$CPU_P" \
    --ram-p "$RAM_P" \
    --gpu-p "$GPU_P" \
    --cpu-d "$CPU_D" \
    --ram-d "$RAM_D" \
    --gpu-d "$GPU_D" \
    --phase-pause "$PHASE_PAUSE_MS" \
    --token-pause "$TOKEN_PAUSE_MS" \
    --layer-pause "$LAYER_PAUSE_MS" \
    ${OFFLOAD_ARGS} \
    ${BACKEND_POLICY_ARGS} \
    ${IGNITE_VERBOSE_ARG}

run_status=$?
if [ "$run_status" -ne 0 ]; then
    echo "[error] Query-major inference failed with status $run_status."
    exit "$run_status"
fi
# Normalize standalone N=1 outputs for the existing selector and accuracy scripts.
if [ "$TTS_MODE" = "best-of-n" ] && [ "$TTS_SAMPLES" -eq 1 ]; then
    SINGLE_DIR="$TTS_OUTPUT_ROOT/candidate_001_seed_${TTS_BASE_SEED}"
    mkdir -p "$SINGLE_DIR" || exit 1
    for single_file in "$TTS_OUTPUT_ROOT"/answer_query_*.txt "$TTS_OUTPUT_ROOT"/confidence_query_*.json "$TTS_OUTPUT_ROOT"/confidence_query_*.score "$TTS_OUTPUT_ROOT"/confidence_answers.jsonl; do
        if [ -f "$single_file" ]; then
            mv "$single_file" "$SINGLE_DIR/"
        fi
    done
fi


if [ "$TTS_MODE" != "off" ]; then
    echo "[tts] Generated $TTS_SAMPLES candidates per query under: $TTS_OUTPUT_ROOT"
    if [ -n "$TTS_SELECTOR" ]; then
        if [ ! -x "$TTS_SELECTOR" ]; then
            echo "[error] TTS selector is missing or not executable: $TTS_SELECTOR"
            exit 3
        fi
        echo "[tts] Running selector: $TTS_SELECTOR"
        "$TTS_SELECTOR" "$TTS_OUTPUT_ROOT" "$TTS_MODE"
        selector_status=$?
        if [ "$selector_status" -ne 0 ]; then
            echo "[error] TTS selector failed with status $selector_status."
            exit "$selector_status"
        fi
    elif [ "$TTS_MODE" = "self-consistency" ]; then
        echo "[tts] Voting is not run automatically; attach a selector after confirming the output file format."
    else
        echo "[tts] Best-of-N scoring is not run automatically; attach a task-specific verifier with TTS_SELECTOR."
    fi
fi

case "$TTS_ACCURACY" in
    1|on|ON|true|TRUE|yes|YES)
        TTS_ACCURACY_ON=1
        ;;
    *)
        TTS_ACCURACY_ON=0
        ;;
esac

if [ "$TTS_MODE" = "best-of-n" ] && [ "$TTS_ACCURACY_ON" -eq 1 ]; then
    if [ ! -x "$TTS_ACCURACY_SCRIPT" ]; then
        echo "[error] Accuracy script is missing or not executable: $TTS_ACCURACY_SCRIPT"
        exit 4
    fi
    if [ ! -f "$TTS_GOLD_FILE" ]; then
        echo "[error] GSM8K gold file is missing: $TTS_GOLD_FILE"
        exit 4
    fi

    echo "[accuracy] Running automatically: $TTS_ACCURACY_SCRIPT"
    "$TTS_ACCURACY_SCRIPT" "$TTS_OUTPUT_ROOT" "$TTS_GOLD_FILE"
    accuracy_status=$?
    if [ "$accuracy_status" -ne 0 ]; then
        echo "[error] Accuracy evaluation failed with status $accuracy_status."
        exit "$accuracy_status"
    fi
fi
