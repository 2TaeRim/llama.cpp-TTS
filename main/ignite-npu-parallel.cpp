#include "arg.h"
#include "common.h"
#include "console.h"
#include "log.h"
#include "sampling.h"
#include "llama.h"
#include "chat.h"

#include "ggml-backend.h"

#include <cstdio>
#include <cstring>
#include <atomic>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <cstdint>
#include <cmath>
#include <time.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#include <thread>
#include <tuple>  // to accumulate json

#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
#include <signal.h>
#include <unistd.h>
#elif defined (_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <signal.h>
#endif

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#endif

#include "nlohmann/json.hpp"


// dvfs library
#include "hard/record.h"
#include "hard/dvfs.h"
#include "hard/utils.h"
#include "hard/affinity.h"

using ignite_json = nlohmann::json;

static llama_context           ** g_ctx;
static llama_model             ** g_model;
static common_sampler          ** g_smpl;
static common_params            * g_params;
static std::vector<llama_token> * g_input_tokens;
static std::ostringstream       * g_output_ss;
static std::vector<llama_token> * g_output_tokens;
static bool is_interacting  = false;
static bool need_insert_eot = false;
std::atomic_bool sigterm(false);

static bool env_flag_enabled(const char * name) {
    const char * env = std::getenv(name);
    if (env == nullptr) {
        return false;
    }

    return std::strcmp(env, "1") == 0 ||
        std::strcmp(env, "on") == 0 || std::strcmp(env, "ON") == 0 ||
        std::strcmp(env, "yes") == 0 || std::strcmp(env, "YES") == 0 ||
        std::strcmp(env, "true") == 0 || std::strcmp(env, "TRUE") == 0;
}

static size_t env_positive_size(const char * name, size_t fallback) {
    const char * env = std::getenv(name);
    if (env == nullptr || *env == '\0') {
        return fallback;
    }

    char * end = nullptr;
    const unsigned long long value = std::strtoull(env, &end, 10);
    if (end == env || *end != '\0' || value == 0 ||
            value > static_cast<unsigned long long>(std::numeric_limits<size_t>::max())) {
        LOG_WRN("[tts] ignoring invalid %s=%s; using %zu\n", name, env, fallback);
        return fallback;
    }

    return static_cast<size_t>(value);
}

static std::string candidate_output_dir(
        const std::string & root_dir,
        size_t candidate_id,
        uint32_t seed,
        size_t candidate_count) {
    if (candidate_count <= 1) {
        return root_dir;
    }

    char name[96];
    std::snprintf(name, sizeof(name), "candidate_%03zu_seed_%u", candidate_id, seed);
    return root_dir + "/" + name;
}

static void append_query_major_event(
        const std::string & event_path,
        const char * event,
        size_t run_id,
        size_t query_id,
        size_t candidate_id,
        uint32_t seed) {
    if (event_path.empty()) {
        return;
    }

    const auto now = std::chrono::system_clock::now();
    const auto unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()).count();

    std::ofstream file(event_path, std::ios::app);
    if (!file.is_open()) {
        LOG_WRN("[tts] failed to append event log: %s\n", event_path.c_str());
        return;
    }

    file << event << '\t'
         << run_id << '\t'
         << query_id << '\t'
         << candidate_id << '\t'
         << seed << '\t'
         << unix_ms << '\n';
}

// Computes the selected token's log-probability under the model's raw logits.
// This deliberately runs before sampler penalties, top-k/top-p filtering, and
// temperature so that every candidate is scored against the same distribution.
static double raw_token_logprob(
        llama_context * ctx,
        const llama_vocab * vocab,
        llama_token token,
        int32_t logits_index = -1) {
    const float * logits = llama_get_logits_ith(ctx, logits_index);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    if (logits == nullptr || token < 0 || token >= n_vocab || n_vocab <= 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    double max_logit = -std::numeric_limits<double>::infinity();
    for (int32_t i = 0; i < n_vocab; ++i) {
        const double value = static_cast<double>(logits[i]);
        if (std::isfinite(value) && value > max_logit) {
            max_logit = value;
        }
    }

    const double selected_logit = static_cast<double>(logits[token]);
    if (!std::isfinite(max_logit) || !std::isfinite(selected_logit)) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    double exp_sum = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const double value = static_cast<double>(logits[i]);
        if (std::isfinite(value)) {
            exp_sum += std::exp(value - max_logit);
        }
    }

    if (!(exp_sum > 0.0) || !std::isfinite(exp_sum)) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    return selected_logit - max_logit - std::log(exp_sum);
}

static std::string confidence_query_tag(size_t query_id) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%03zu", query_id);
    return std::string(buffer);
}

static bool write_confidence_query_result(
        const std::string & output_dir,
        size_t query_id,
        size_t candidate_id,
        uint32_t candidate_seed,
        const std::string & prompt,
        const std::string & answer,
        const std::vector<llama_token> & token_ids,
        const std::vector<ignite_json> & token_logprobs,
        double sum_logprob,
        bool score_valid,
        bool ended_with_eog) {
    const size_t token_count = token_ids.size();
    const bool valid = score_valid && token_count > 0 && token_logprobs.size() == token_count;
    const double avg_logprob = valid
        ? sum_logprob / static_cast<double>(token_count)
        : std::numeric_limits<double>::quiet_NaN();
    const double confidence = valid ? std::exp(avg_logprob) : 0.0;
    const double perplexity = valid ? std::exp(-avg_logprob) : 0.0;

    const std::string tag = confidence_query_tag(query_id);
    const std::string prefix = output_dir + "/confidence_query_" + tag;
    const std::string answer_path = output_dir + "/answer_query_" + tag + ".txt";

    std::ofstream answer_file(answer_path, std::ios::trunc);
    if (!answer_file.is_open()) {
        LOG_ERR("[confidence] failed to open answer file: %s\n", answer_path.c_str());
        return false;
    }
    answer_file << answer;
    answer_file.close();

    ignite_json result;
    result["query_id"] = query_id;
    result["candidate_id"] = candidate_id;
    result["seed"] = candidate_seed;
    result["scoring_method"] = "mean_raw_token_logprob";
    result["prompt"] = prompt;
    result["answer"] = answer;
    result["token_count"] = token_count;
    result["token_ids"] = token_ids;
    result["token_logprobs"] = token_logprobs;
    result["score_valid"] = valid;
    result["finish_reason"] = ended_with_eog ? "eog" : "limit_or_stop";

    if (valid) {
        result["sum_logprob"] = sum_logprob;
        result["avg_logprob"] = avg_logprob;
        result["confidence"] = confidence;
        result["perplexity"] = perplexity;
    } else {
        result["sum_logprob"] = nullptr;
        result["avg_logprob"] = nullptr;
        result["confidence"] = nullptr;
        result["perplexity"] = nullptr;
    }

    const std::string json_path = prefix + ".json";
    std::ofstream json_file(json_path, std::ios::trunc);
    if (!json_file.is_open()) {
        LOG_ERR("[confidence] failed to open result file: %s\n", json_path.c_str());
        return false;
    }
    json_file << result.dump(2) << '\n';
    json_file.close();

    const std::string jsonl_path = output_dir + "/confidence_answers.jsonl";
    std::ofstream jsonl_file(jsonl_path, std::ios::app);
    if (!jsonl_file.is_open()) {
        LOG_ERR("[confidence] failed to open JSONL file: %s\n", jsonl_path.c_str());
        return false;
    }
    jsonl_file << result.dump() << '\n';
    jsonl_file.close();

    if (valid) {
        const std::string score_path = prefix + ".score";
        std::ofstream score_file(score_path, std::ios::trunc);
        if (!score_file.is_open()) {
            LOG_ERR("[confidence] failed to open score file: %s\n", score_path.c_str());
            return false;
        }
        score_file << std::setprecision(17) << avg_logprob << '\n';
        score_file.close();

        LOG_INF(
            "[confidence] query=%zu tokens=%zu avg_logprob=%.8f confidence=%.8f perplexity=%.8f\n",
            query_id,
            token_count,
            avg_logprob,
            confidence,
            perplexity);
    } else {
        LOG_ERR("[confidence] query=%zu has an invalid score\n", query_id);
    }

    return valid;
}

struct parallel_candidate_state {
    size_t candidate_id = 0;
    size_t run_id = 0;
    llama_seq_id seq_id = -1;
    uint32_t seed = 0;
    common_sampler * sampler = nullptr;

    llama_token pending_token = LLAMA_TOKEN_NULL;
    int32_t n_past = 0;
    int32_t logits_index = -1;

    bool finished = false;
    bool ended_with_eog = false;
    bool score_valid = true;

    std::string answer;
    std::vector<llama_token> token_ids;
    std::vector<ignite_json> token_logprobs;
    double sum_logprob = 0.0;
};

static bool module_bench_done(
        const common_params & params,
        const std::vector<llama_token> & embd,
        int n_consumed,
        const std::vector<llama_token> & embd_inp) {
    if (params.module_bench_type == LLAMA_MODULE_BENCH_OFF) {
        return false;
    }

    const bool module_both_done =
        params.module_bench_phase == LLAMA_MODULE_BENCH_PHASE_BOTH;
    const bool module_prefill_done =
        params.module_bench_phase == LLAMA_MODULE_BENCH_PHASE_PREFILL && embd.size() > 1;
    const bool module_decode_done =
        params.module_bench_phase == LLAMA_MODULE_BENCH_PHASE_DECODE &&
        embd.size() == 1 &&
        n_consumed >= (int) embd_inp.size();

    return module_both_done || module_prefill_done || module_decode_done;
}

static bool should_write_backend_profile_csv(const llama_igparams * ig) {
    return ig != nullptr && ig->backend_compute_profile;
}

static bool should_write_op_breakdown_csv(const llama_igparams * ig) {
    return should_write_backend_profile_csv(ig) &&
        (ig->backend_op_breakdown || env_flag_enabled("IGNITE_CSV_OP_BREAKDOWN"));
}

static bool should_write_op_load_csv() {
    return env_flag_enabled("CSV_OP_LOAD");
}

static bool should_write_op_load_breakdown_csv() {
    return env_flag_enabled("CSV_OP_LOAD_BREAKDOWN");
}

static bool should_write_sched_trace_csv() {
    return env_flag_enabled("SCHED_TRACE") || env_flag_enabled("GGML_SCHED_TRACE");
}

// Appends per-op CSV headers for the optional op breakdown section.
// Each ggml op contributes six columns:
// prefill_cpu, decode_cpu, prefill_htp, decode_htp, prefill_gpu, decode_gpu.
// TODO: move to utils if this CSV formatting is reused outside ignite-npu.
static void append_profile_csv_op_headers(std::ostream & os) {
    for (int op = 0; op < GGML_OP_COUNT; ++op) {
        const char * op_name = ggml_op_name((ggml_op) op);
        if (op_name == nullptr || op_name[0] == '\0') {
            op_name = "unknown";
        }
        os << ",prefill_cpu_op_" << op_name
           << ",decode_cpu_op_" << op_name
           << ",prefill_htp_op_" << op_name
           << ",decode_htp_op_" << op_name
           << ",prefill_gpu_op_" << op_name
           << ",decode_gpu_op_" << op_name;
    }
}

// Appends per-op CSV values matching append_profile_csv_op_headers().
// TODO: move to utils if this CSV formatting is reused outside ignite-npu.
static void append_profile_csv_op_values(std::ostream & os, const ggml_backend_sched_profile_data & prof) {
    for (int op = 0; op < GGML_OP_COUNT; ++op) {
        os << "," << prof.prefill_cpu_ops_by_type[op]
           << "," << prof.decode_cpu_ops_by_type[op]
           << "," << prof.prefill_htp_ops_by_type[op]
           << "," << prof.decode_htp_ops_by_type[op]
           << "," << prof.prefill_gpu_ops_by_type[op]
           << "," << prof.decode_gpu_ops_by_type[op];
    }
}

static void append_op_load_csv_breakdown_headers(std::ostream & os) {
    for (int timer = 0; timer < GGML_BACKEND_OP_LOAD_PROFILE_TIMER_COUNT; ++timer) {
        const char * timer_name = ggml_backend_op_load_profile_timer_name((ggml_backend_op_load_profile_timer) timer);
        os << ",prefill_htp_" << timer_name << "_ms"
           << ",prefill_gpu_" << timer_name << "_ms"
           << ",decode_htp_" << timer_name << "_ms"
           << ",decode_gpu_" << timer_name << "_ms";
    }
}

static void append_op_load_csv_breakdown_values(std::ostream & os, const ggml_backend_op_load_profile_data & prof) {
    for (int timer = 0; timer < GGML_BACKEND_OP_LOAD_PROFILE_TIMER_COUNT; ++timer) {
        os << "," << prof.prefill_htp_timer_ms[timer]
           << "," << prof.prefill_gpu_timer_ms[timer]
           << "," << prof.decode_htp_timer_ms[timer]
           << "," << prof.decode_gpu_timer_ms[timer];
    }
}

static void append_op_load_csv_headers(std::ostream & os, const ggml_backend_op_load_profile_data & prof, bool include_ops, bool include_breakdown) {
    if (include_ops) {
        for (int op = 0; op < GGML_OP_COUNT; ++op) {
            if (!prof.ops_enabled[op]) {
                continue;
            }

            const char * op_name = ggml_op_name((ggml_op) op);
            if (op_name == nullptr || op_name[0] == '\0') {
                op_name = "unknown";
            }

            os << ",prefill_cpu_" << op_name << "_ms"
               << ",prefill_cpu_" << op_name << "_count"
               << ",prefill_htp_" << op_name << "_ms"
               << ",prefill_htp_" << op_name << "_count"
               << ",prefill_gpu_" << op_name << "_ms"
               << ",prefill_gpu_" << op_name << "_count"
               << ",decode_cpu_" << op_name << "_ms"
               << ",decode_cpu_" << op_name << "_count"
               << ",decode_htp_" << op_name << "_ms"
               << ",decode_htp_" << op_name << "_count"
               << ",decode_gpu_" << op_name << "_ms"
               << ",decode_gpu_" << op_name << "_count";
        }

        for (uint32_t i = 0; i < prof.n_name_groups; ++i) {
            const char * group = prof.name_groups[i];
            os << ",prefill_cpu_node_" << group << "_ms"
               << ",prefill_cpu_node_" << group << "_count"
               << ",prefill_htp_node_" << group << "_ms"
               << ",prefill_htp_node_" << group << "_count"
               << ",prefill_gpu_node_" << group << "_ms"
               << ",prefill_gpu_node_" << group << "_count"
               << ",decode_cpu_node_" << group << "_ms"
               << ",decode_cpu_node_" << group << "_count"
               << ",decode_htp_node_" << group << "_ms"
               << ",decode_htp_node_" << group << "_count"
               << ",decode_gpu_node_" << group << "_ms"
               << ",decode_gpu_node_" << group << "_count";
        }
    }

    if (include_breakdown) {
        append_op_load_csv_breakdown_headers(os);
    }
}

static void append_op_load_csv_values(std::ostream & os, const ggml_backend_op_load_profile_data & prof, bool include_ops, bool include_breakdown) {
    if (include_ops) {
        for (int op = 0; op < GGML_OP_COUNT; ++op) {
            if (!prof.ops_enabled[op]) {
                continue;
            }

            os << "," << prof.prefill_cpu_ms_by_type[op]
               << "," << prof.prefill_cpu_count_by_type[op]
               << "," << prof.prefill_htp_ms_by_type[op]
               << "," << prof.prefill_htp_count_by_type[op]
               << "," << prof.prefill_gpu_ms_by_type[op]
               << "," << prof.prefill_gpu_count_by_type[op]
               << "," << prof.decode_cpu_ms_by_type[op]
               << "," << prof.decode_cpu_count_by_type[op]
               << "," << prof.decode_htp_ms_by_type[op]
               << "," << prof.decode_htp_count_by_type[op]
               << "," << prof.decode_gpu_ms_by_type[op]
               << "," << prof.decode_gpu_count_by_type[op];
        }

        for (uint32_t i = 0; i < prof.n_name_groups; ++i) {
            os << "," << prof.prefill_cpu_ms_by_name[i]
               << "," << prof.prefill_cpu_count_by_name[i]
               << "," << prof.prefill_htp_ms_by_name[i]
               << "," << prof.prefill_htp_count_by_name[i]
               << "," << prof.prefill_gpu_ms_by_name[i]
               << "," << prof.prefill_gpu_count_by_name[i]
               << "," << prof.decode_cpu_ms_by_name[i]
               << "," << prof.decode_cpu_count_by_name[i]
               << "," << prof.decode_htp_ms_by_name[i]
               << "," << prof.decode_htp_count_by_name[i]
               << "," << prof.decode_gpu_ms_by_name[i]
               << "," << prof.decode_gpu_count_by_name[i];
        }
    }

    if (include_breakdown) {
        append_op_load_csv_breakdown_values(os, prof);
    }
}

static void llama_op_load_profile_print_custom(
        const std::string & output_filename,
        int query_id,
        std::chrono::time_point<std::chrono::system_clock> start_sys_time,
        bool include_ops,
        bool include_breakdown) {
    auto now_sys_time = std::chrono::system_clock::now();
    auto sys_time = std::chrono::duration_cast<std::chrono::milliseconds>(now_sys_time - start_sys_time).count();

    std::ofstream file(output_filename, std::ios::app);
    if (!file.is_open()) {
        return;
    }

    const auto prof = ggml_backend_op_load_profile_get();
    file << std::to_string(sys_time) << "," << query_id;
    append_op_load_csv_values(file, prof, include_ops, include_breakdown);
    file << "\n";
}

struct parallel_perf_metrics {
    size_t query_id = 0;
    size_t parallel_sequences = 0;
    size_t prompt_tokens = 0;
    size_t generated_tokens = 0;
    size_t decode_input_tokens = 0;
    size_t decode_steps = 0;
    size_t max_active_sequences = 0;

    double query_wall_ms = 0.0;
    double prefill_compute_ms = 0.0;
    double ttft_ms = 0.0;
    double all_first_tokens_ms = 0.0;
    double decode_compute_ms = 0.0;
    double decode_wall_ms = 0.0;
};

static double elapsed_ms(
        std::chrono::steady_clock::time_point begin,
        std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

// llama.cpp's stock profiler treats every decode call containing more than one
// token as prefill. A multi-sequence decode therefore lands in the wrong
// bucket. The parallel path snapshots the real prompt profile, resets the
// profiler, then folds both stock buckets from the generation phase into the
// decode side.
static ggml_backend_sched_profile_data normalize_parallel_sched_profile(
        const ggml_backend_sched_profile_data & prompt,
        const ggml_backend_sched_profile_data & generation) {
    ggml_backend_sched_profile_data out = prompt;

    out.decode_cpu_layers = std::max(generation.prefill_cpu_layers, generation.decode_cpu_layers);
    out.decode_htp_layers = std::max(generation.prefill_htp_layers, generation.decode_htp_layers);
    out.decode_gpu_layers = std::max(generation.prefill_gpu_layers, generation.decode_gpu_layers);

    out.decode_cpu_ms = generation.prefill_cpu_ms + generation.decode_cpu_ms;
    out.decode_htp_ms = generation.prefill_htp_ms + generation.decode_htp_ms;
    out.decode_gpu_ms = generation.prefill_gpu_ms + generation.decode_gpu_ms;

    out.total_ops = prompt.total_ops + generation.total_ops;
    out.decode_cpu_ops = generation.prefill_cpu_ops + generation.decode_cpu_ops;
    out.decode_htp_ops = generation.prefill_htp_ops + generation.decode_htp_ops;
    out.decode_gpu_ops = generation.prefill_gpu_ops + generation.decode_gpu_ops;

    for (int op = 0; op < GGML_OP_COUNT; ++op) {
        out.decode_cpu_ops_by_type[op] =
            generation.prefill_cpu_ops_by_type[op] + generation.decode_cpu_ops_by_type[op];
        out.decode_htp_ops_by_type[op] =
            generation.prefill_htp_ops_by_type[op] + generation.decode_htp_ops_by_type[op];
        out.decode_gpu_ops_by_type[op] =
            generation.prefill_gpu_ops_by_type[op] + generation.decode_gpu_ops_by_type[op];
    }

    out.decode_copy_ms = generation.prefill_copy_ms + generation.decode_copy_ms;
    out.decode_wait_ms = generation.prefill_wait_ms + generation.decode_wait_ms;
    out.decode_build_ms = generation.prefill_build_ms + generation.decode_build_ms;
    out.decode_sampling_ms = generation.prefill_sampling_ms + generation.decode_sampling_ms;
    return out;
}

static ggml_backend_op_load_profile_data normalize_parallel_op_load_profile(
        const ggml_backend_op_load_profile_data & prompt,
        const ggml_backend_op_load_profile_data & generation) {
    ggml_backend_op_load_profile_data out = prompt;
    out.breakdown_enabled = prompt.breakdown_enabled || generation.breakdown_enabled;
    out.n_name_groups = std::max(prompt.n_name_groups, generation.n_name_groups);

    for (int op = 0; op < GGML_OP_COUNT; ++op) {
        out.ops_enabled[op] = prompt.ops_enabled[op] || generation.ops_enabled[op];

        out.decode_cpu_ms_by_type[op] =
            generation.prefill_cpu_ms_by_type[op] + generation.decode_cpu_ms_by_type[op];
        out.decode_htp_ms_by_type[op] =
            generation.prefill_htp_ms_by_type[op] + generation.decode_htp_ms_by_type[op];
        out.decode_gpu_ms_by_type[op] =
            generation.prefill_gpu_ms_by_type[op] + generation.decode_gpu_ms_by_type[op];

        out.decode_cpu_count_by_type[op] =
            generation.prefill_cpu_count_by_type[op] + generation.decode_cpu_count_by_type[op];
        out.decode_htp_count_by_type[op] =
            generation.prefill_htp_count_by_type[op] + generation.decode_htp_count_by_type[op];
        out.decode_gpu_count_by_type[op] =
            generation.prefill_gpu_count_by_type[op] + generation.decode_gpu_count_by_type[op];
    }

    for (uint32_t i = 0; i < out.n_name_groups; ++i) {
        if (out.name_groups[i][0] == '\0' && generation.name_groups[i][0] != '\0') {
            std::memcpy(out.name_groups[i], generation.name_groups[i], GGML_BACKEND_OP_LOAD_PROFILE_NAME_LEN);
        }

        out.decode_cpu_ms_by_name[i] =
            generation.prefill_cpu_ms_by_name[i] + generation.decode_cpu_ms_by_name[i];
        out.decode_htp_ms_by_name[i] =
            generation.prefill_htp_ms_by_name[i] + generation.decode_htp_ms_by_name[i];
        out.decode_gpu_ms_by_name[i] =
            generation.prefill_gpu_ms_by_name[i] + generation.decode_gpu_ms_by_name[i];

        out.decode_cpu_count_by_name[i] =
            generation.prefill_cpu_count_by_name[i] + generation.decode_cpu_count_by_name[i];
        out.decode_htp_count_by_name[i] =
            generation.prefill_htp_count_by_name[i] + generation.decode_htp_count_by_name[i];
        out.decode_gpu_count_by_name[i] =
            generation.prefill_gpu_count_by_name[i] + generation.decode_gpu_count_by_name[i];
    }

    for (int timer = 0; timer < GGML_BACKEND_OP_LOAD_PROFILE_TIMER_COUNT; ++timer) {
        out.decode_htp_timer_ms[timer] =
            generation.prefill_htp_timer_ms[timer] + generation.decode_htp_timer_ms[timer];
        out.decode_gpu_timer_ms[timer] =
            generation.prefill_gpu_timer_ms[timer] + generation.decode_gpu_timer_ms[timer];
    }
    return out;
}

static void write_parallel_perf_csv(
        const std::string & output_filename,
        std::chrono::time_point<std::chrono::system_clock> start_sys_time,
        const parallel_perf_metrics & metrics,
        const llama_igparams * ig,
        const ggml_backend_sched_profile_data & profile) {
    const auto now_sys_time = std::chrono::system_clock::now();
    const auto sys_time_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        now_sys_time - start_sys_time).count();

    const double prefill_speed = metrics.prefill_compute_ms > 0.0
        ? 1e3 * static_cast<double>(metrics.prompt_tokens) / metrics.prefill_compute_ms
        : 0.0;
    const double decode_speed = metrics.decode_compute_ms > 0.0
        ? 1e3 * static_cast<double>(metrics.decode_input_tokens) / metrics.decode_compute_ms
        : 0.0;
    const double decode_wall_speed = metrics.decode_wall_ms > 0.0
        ? 1e3 * static_cast<double>(metrics.generated_tokens) / metrics.decode_wall_ms
        : 0.0;
    const double avg_active_sequences = metrics.decode_steps > 0
        ? static_cast<double>(metrics.decode_input_tokens) / static_cast<double>(metrics.decode_steps)
        : 0.0;

    std::ofstream file(output_filename, std::ios::app);
    if (!file.is_open()) {
        LOG_ERR("[tts-parallel-metrics] failed to open CSV: %s\n", output_filename.c_str());
        return;
    }

    file << std::setprecision(10)
         << sys_time_ms << "," << prefill_speed << "," << decode_speed << ","
         << metrics.prompt_tokens << "," << metrics.decode_input_tokens << "," << metrics.ttft_ms
         << "," << metrics.query_id
         << "," << metrics.parallel_sequences
         << "," << metrics.query_wall_ms
         << "," << metrics.prefill_compute_ms
         << "," << metrics.decode_compute_ms
         << "," << metrics.decode_wall_ms
         << "," << decode_wall_speed
         << "," << metrics.generated_tokens
         << "," << metrics.decode_steps
         << "," << metrics.max_active_sequences
         << "," << avg_active_sequences
         << "," << metrics.all_first_tokens_ms;

    if (should_write_backend_profile_csv(ig)) {
        file << "," << profile.prefill_cpu_layers
             << "," << profile.prefill_htp_layers
             << "," << profile.prefill_gpu_layers
             << "," << profile.prefill_cpu_ms
             << "," << profile.prefill_htp_ms
             << "," << profile.prefill_gpu_ms
             << "," << profile.decode_cpu_layers
             << "," << profile.decode_htp_layers
             << "," << profile.decode_gpu_layers
             << "," << profile.decode_cpu_ms
             << "," << profile.decode_htp_ms
             << "," << profile.decode_gpu_ms
             << "," << profile.total_ops
             << "," << profile.prefill_cpu_ops
             << "," << profile.decode_cpu_ops
             << "," << profile.prefill_htp_ops
             << "," << profile.decode_htp_ops
             << "," << profile.prefill_gpu_ops
             << "," << profile.decode_gpu_ops
             << "," << profile.prefill_copy_ms
             << "," << profile.prefill_wait_ms
             << "," << profile.prefill_build_ms
             << "," << profile.prefill_sampling_ms
             << "," << profile.decode_copy_ms
             << "," << profile.decode_wait_ms
             << "," << profile.decode_build_ms
             << "," << profile.decode_sampling_ms;
        if (should_write_op_breakdown_csv(ig)) {
            append_profile_csv_op_values(file, profile);
        }
    }
    file << "\n";
}

static void write_parallel_op_load_profile_csv(
        const std::string & output_filename,
        int query_id,
        std::chrono::time_point<std::chrono::system_clock> start_sys_time,
        bool include_ops,
        bool include_breakdown,
        const ggml_backend_op_load_profile_data & profile) {
    const auto now_sys_time = std::chrono::system_clock::now();
    const auto sys_time_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        now_sys_time - start_sys_time).count();

    std::ofstream file(output_filename, std::ios::app);
    if (!file.is_open()) {
        return;
    }

    file << sys_time_ms << "," << query_id;
    append_op_load_csv_values(file, profile, include_ops, include_breakdown);
    file << "\n";
}

void ctx_kv_cache_clear(struct llama_context * ctx) {
    //llama_kv_cache_clear(ctx); //deprecated
    auto* mem = llama_get_memory(ctx);
    llama_memory_clear(mem, true);
}

std::tuple<int, double, int, double> llama_perf_context_print_custom(const struct llama_context * ctx, const std::string & output_filename, std::chrono::time_point<std::chrono::system_clock> start_sys_time, const llama_igparams * ig) {
    const auto data = llama_perf_context(ctx);
    const double t_end_ms = 1e-3 * ggml_time_us();

    // ("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    // ("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
    //         __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    // LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
    //         __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    // LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));

    // Open the CSV file in append mode.
    // The fixed columns store aggregate throughput/timing counters. Backend
    // profiling columns are appended only when requested by the ignite options.

    // Convert time_point to time_t (seconds since epoch)
    auto now_sys_time = std::chrono::system_clock::now();
    auto sys_time = std::chrono::duration_cast<std::chrono::milliseconds>(now_sys_time-start_sys_time).count();
    const double prefill_speed = data.t_p_eval_ms > 0.0 && data.n_p_eval > 0 ? 1e3 / data.t_p_eval_ms * data.n_p_eval : 0.0;
    const double decode_speed  = data.t_eval_ms   > 0.0 && data.n_eval   > 0 ? 1e3 / data.t_eval_ms   * data.n_eval   : 0.0;

    // system time, prefill speed, decode speed, prefill tokens, decode tokens, ttft
    std::ofstream file(output_filename, std::ios::app);
    if (file.is_open()) {
        file << std::to_string(sys_time) << "," << prefill_speed << "," << decode_speed << ","
              << data.n_p_eval << ","<< data.n_eval << "," << (data.t_p_eval_ms);
        if (should_write_backend_profile_csv(ig)) {
            const auto prof = ggml_backend_sched_profile_get();
            file << "," << prof.prefill_cpu_layers
                 << "," << prof.prefill_htp_layers
                 << "," << prof.prefill_gpu_layers
                 << "," << prof.prefill_cpu_ms
                 << "," << prof.prefill_htp_ms
                 << "," << prof.prefill_gpu_ms
                 << "," << prof.decode_cpu_layers
                 << "," << prof.decode_htp_layers
                 << "," << prof.decode_gpu_layers
                 << "," << prof.decode_cpu_ms
                 << "," << prof.decode_htp_ms
                 << "," << prof.decode_gpu_ms
                 << "," << prof.total_ops
                 << "," << prof.prefill_cpu_ops
                 << "," << prof.decode_cpu_ops
                 << "," << prof.prefill_htp_ops
                 << "," << prof.decode_htp_ops
                 << "," << prof.prefill_gpu_ops
                 << "," << prof.decode_gpu_ops
                 << "," << prof.prefill_copy_ms
                 << "," << prof.prefill_wait_ms
                 << "," << prof.prefill_build_ms
                 << "," << prof.prefill_sampling_ms
                 << "," << prof.decode_copy_ms
                 << "," << prof.decode_wait_ms
                 << "," << prof.decode_build_ms
                 << "," << prof.decode_sampling_ms;
            if (should_write_op_breakdown_csv(ig)) {
                append_profile_csv_op_values(file, prof);
            }
        }
        file << "\n";
        file.close();
    } else {
        // LLAMA_LOG_INFO("Failed to open file: %s\n", output_filename.c_str());
    }

    return std::make_tuple(data.n_p_eval, prefill_speed, data.n_eval, decode_speed);
}

std::vector<std::string> loadQuestions(const std::string &filename) {
// A parsing function for "questions.json" with very simple way
// The following is JSON file type:
// {
//   "questions": [
//     "the first content of question",
//     "the second content of question",
//     "the third content of question"
//   ]
// }
    std::vector<std::string> questions;
    std::ifstream file(filename);
    
    if (!file) {
        std::cerr << "Failed to open " << filename << ". Exiting.\n";
        return questions;
    }

    try {
        ignite_json jsonData;
        file >> jsonData; // JSON parsing

        if (jsonData.contains("questions") && jsonData["questions"].is_array()) {
            for (const auto& item : jsonData["questions"]) {
                if (item.is_string()) {
                    questions.push_back(item.get<std::string>());
                }
            }
        } else {
            std::cerr << "Invalid JSON format: 'data' key missing or not an array\n";
        }
    } catch (const std::exception &e) {
        std::cerr << "JSON parsing error: " << e.what() << "\n";
    }

    return questions;
}

static void print_usage(int argc, char ** argv) {
    (void) argc;

    LOG("\nexample usage:\n");
    LOG("\n  text generation:     %s -m your_model.gguf -p \"I believe the meaning of life is\" -n 128 -no-cnv\n", argv[0]);
    LOG("\n  chat (conversation): %s -m your_model.gguf -sys \"You are a helpful assistant\"\n", argv[0]);
    LOG("\n");
}

static bool file_exists(const std::string & path) {
    std::ifstream f(path.c_str());
    return f.good();
}

static bool file_is_empty(const std::string & path) {
    std::ifstream f;
    f.exceptions(std::ifstream::failbit | std::ifstream::badbit);
    f.open(path.c_str(), std::ios::in | std::ios::binary | std::ios::ate);
    return f.tellg() == 0;
}

#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__)) || defined (_WIN32)
static void sigint_handler(int signo) {
    if (signo == SIGINT) {
        if (!is_interacting && g_params->interactive) {
            is_interacting  = true;
            need_insert_eot = true;
        } else {
            console::cleanup();
            LOG("\n");
            common_perf_print(*g_ctx, *g_smpl);

            // make sure all logs are flushed
            LOG("Interrupted by user\n");
            common_log_pause(common_log_main());

            _exit(130);
        }
    }
}
#endif

int main(int argc, char ** argv) {
    common_params params;
    g_params = &params;

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMPLETION, print_usage)) {
        return 1;
    }

    common_init();

    auto & sparams = params.sampling;
    const size_t query_major_samples = env_positive_size("TTS_QUERY_MAJOR_SAMPLES", 1);
    const char * parallel_decode_env = std::getenv("TTS_PARALLEL_DECODE");
    const bool parallel_decode_requested = query_major_samples > 1 &&
        (parallel_decode_env == nullptr || env_flag_enabled("TTS_PARALLEL_DECODE"));
    const int32_t parallel_ctx_per_sequence_requested = params.n_ctx;

    if (parallel_decode_env != nullptr && env_flag_enabled("TTS_PARALLEL_DECODE") && query_major_samples <= 1) {
        LOG_WRN("[tts-parallel] TTS_PARALLEL_DECODE is enabled but TTS_QUERY_MAJOR_SAMPLES=%zu; using the sequential path\n",
                query_major_samples);
    }

    // llama.cpp's n_ctx is the total KV-cache capacity shared by every
    // sequence. Preserve the caller's original per-candidate context budget by
    // scaling the total context before the context is created.
    if (parallel_decode_requested) {
        if (parallel_ctx_per_sequence_requested <= 0) {
            LOG_ERR("[tts-parallel] an explicit positive context size (-c/--ctx-size) is required\n");
            return 1;
        }
        if (query_major_samples > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
                parallel_ctx_per_sequence_requested >
                    std::numeric_limits<int32_t>::max() / static_cast<int32_t>(query_major_samples)) {
            LOG_ERR("[tts-parallel] total KV context size overflows int32: per_sequence=%d samples=%zu\n",
                    parallel_ctx_per_sequence_requested, query_major_samples);
            return 1;
        }

        params.n_ctx = parallel_ctx_per_sequence_requested * static_cast<int32_t>(query_major_samples);
        params.n_parallel = static_cast<int32_t>(query_major_samples);
        params.n_sequences = static_cast<int32_t>(query_major_samples);
        params.n_batch = std::max(params.n_batch, static_cast<int32_t>(query_major_samples));
        params.n_ubatch = std::max(params.n_ubatch, static_cast<int32_t>(query_major_samples));

        LOG_INF("[tts-parallel] enabled: samples=%zu per_sequence_ctx=%d total_kv_ctx=%d\n",
                query_major_samples, parallel_ctx_per_sequence_requested, params.n_ctx);
    }

    // save choice to use color for later
    // (note for later: this is a slightly awkward choice)
    console::init(params.simple_io, params.use_color);
    atexit([]() { console::cleanup(); });

    if (params.embedding) {
        LOG_ERR("************\n");
        LOG_ERR("%s: please use the 'embedding' tool for embedding calculations\n", __func__);
        LOG_ERR("************\n\n");

        return 0;
    }

    if (params.n_ctx != 0 && params.n_ctx < 8) {
        LOG_WRN("%s: warning: minimum context size is 8, using minimum size.\n", __func__);
        params.n_ctx = 8;
    }

    if (params.rope_freq_base != 0.0) {
        LOG_WRN("%s: warning: changing RoPE frequency base to %g.\n", __func__, params.rope_freq_base);
    }

    if (params.rope_freq_scale != 0.0) {
        LOG_WRN("%s: warning: scaling RoPE frequency by %g.\n", __func__, params.rope_freq_scale);
    }

    const bool csv_op_load = should_write_op_load_csv();
    const bool csv_op_load_breakdown = should_write_op_load_breakdown_csv();
    const bool csv_load = csv_op_load || csv_op_load_breakdown;
    const bool sched_trace = should_write_sched_trace_csv();
    ggml_backend_op_load_profile_set_enabled(csv_op_load);
    ggml_backend_op_load_profile_set_breakdown_enabled(csv_op_load_breakdown);
    ggml_backend_op_load_profile_set_ops_from_env(std::getenv("CSV_OP_LOAD_OPS"));
    ggml_backend_op_load_profile_set_patterns_from_env(std::getenv("CSV_OP_LOAD_PATTERNS"));
    if (const char * path = std::getenv("SCHED_TRACE_PATH")) {
        ggml_backend_sched_trace_set_path(path);
    } else if (const char * path = std::getenv("GGML_SCHED_TRACE_PATH")) {
        ggml_backend_sched_trace_set_path(path);
    }
    ggml_backend_sched_trace_set_enabled(sched_trace);

    LOG_INF("%s: llama backend init\n", __func__);

    llama_backend_init();
    llama_numa_init(params.numa);

    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    common_sampler * smpl = nullptr;

    g_model = &model;
    g_ctx = &ctx;
    g_smpl = &smpl;

    std::vector<common_chat_msg> chat_msgs;

    // load the model and apply lora adapter, if any
    LOG_INF("%s: load the model and apply lora adapter, if any\n", __func__);

    auto llama_init = common_init_from_params(params);

    ctx   = llama_init->context();
    model = llama_init->model();
    smpl  = llama_init->sampler(0);

    if (ctx == NULL) {
        LOG_ERR("%s: error: unable to create context\n", __func__);
        return 1;
    }

    // In query-major mode the model/context stay loaded once, while each
    // candidate owns an independent sampler initialized with a distinct seed.
    // Backend sampling binds samplers during context construction, so this
    // first implementation deliberately requires CPU-side sampling.
    const uint32_t query_major_base_seed = sparams.seed;
    std::vector<common_sampler_ptr> query_major_samplers;
    if (query_major_samples > 1) {
        if (sparams.backend_sampling) {
            LOG_ERR("[tts] single-model query-major mode does not support backend sampling yet\n");
            return 1;
        }
        if (query_major_samples - 1 >
                static_cast<size_t>(std::numeric_limits<uint32_t>::max() - query_major_base_seed)) {
            LOG_ERR("[tts] candidate seeds overflow uint32: base=%u samples=%zu\n",
                    query_major_base_seed, query_major_samples);
            return 1;
        }

        query_major_samplers.reserve(query_major_samples);
        for (size_t i = 0; i < query_major_samples; ++i) {
            common_params_sampling candidate_params = sparams;
            candidate_params.seed = query_major_base_seed + static_cast<uint32_t>(i);
            common_sampler * candidate_sampler = common_sampler_init(model, candidate_params);
            if (candidate_sampler == nullptr) {
                LOG_ERR("[tts] failed to initialize sampler for candidate %zu\n", i + 1);
                return 1;
            }
            query_major_samplers.emplace_back(candidate_sampler);
        }
        smpl = query_major_samplers.front().get();
    }

    auto * ig = get_ignite_params(ctx);
    if (ig == nullptr) {
        LOG_ERR("%s: failed to get ignite params\n", __func__);
        return 1;
    }
    if (env_flag_enabled("IGNITE_CSV_OP_BREAKDOWN")) {
        ig->backend_compute_profile = true;
        ig->backend_op_breakdown = true;
        ggml_backend_sched_profile_set_enabled(true);
    }

    llama_memory_t mem = llama_get_memory(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    // note: the time for chat template initialization is not negligible:
    auto chat_templates = common_chat_templates_init(model, params.chat_template);

    // start measuring performance timings from here
    llama_perf_context_reset(ctx);

    LOG_INF("%s: llama threadpool init, n_threads = %d\n", __func__, (int) params.cpuparams.n_threads);

    auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        LOG_ERR("%s: no CPU backend found\n", __func__);
        return 1;
    }
    auto * reg = ggml_backend_dev_backend_reg(cpu_dev);
    auto * ggml_threadpool_new_fn = (decltype(ggml_threadpool_new) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new");
    auto * ggml_threadpool_free_fn = (decltype(ggml_threadpool_free) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free");

    struct ggml_threadpool_params tpp_batch =
            ggml_threadpool_params_from_cpu_params(params.cpuparams_batch);
    struct ggml_threadpool_params tpp =
            ggml_threadpool_params_from_cpu_params(params.cpuparams);

    if (!set_process_priority(params.cpuparams.priority)) {
        LOG_ERR("%s: error: failed to set process priority\n", __func__);
        return 1;
    }

    struct ggml_threadpool * threadpool_batch = NULL;
    if (!ggml_threadpool_params_match(&tpp, &tpp_batch)) {
        threadpool_batch = ggml_threadpool_new_fn(&tpp_batch);
        if (!threadpool_batch) {
            LOG_ERR("%s: batch threadpool create failed : n_threads %d\n", __func__, tpp_batch.n_threads);
            return 1;
        }

        // start the non-batch threadpool in the paused state
        tpp.paused = true;
    }

    struct ggml_threadpool * threadpool = ggml_threadpool_new_fn(&tpp);
    if (!threadpool) {
        LOG_ERR("%s: threadpool create failed : n_threads %d\n", __func__, tpp.n_threads);
        return 1;
    }

    llama_attach_threadpool(ctx, threadpool, threadpool_batch);

    const int n_ctx_train = llama_model_n_ctx_train(model);
    const int n_ctx = llama_n_ctx(ctx);

    if (n_ctx > n_ctx_train) {
        LOG_WRN("%s: model was trained on only %d context tokens (%d specified)\n", __func__, n_ctx_train, n_ctx);
    }

    // auto enable conversation mode if chat template is available
    const bool has_chat_template = common_chat_templates_was_explicit(chat_templates.get());
    if (params.conversation_mode == COMMON_CONVERSATION_MODE_AUTO) {
        if (has_chat_template) {
            LOG_INF("%s: chat template is available, enabling conversation mode (disable it with -no-cnv)\n", __func__);
            params.conversation_mode = COMMON_CONVERSATION_MODE_ENABLED;
        } else {
            params.conversation_mode = COMMON_CONVERSATION_MODE_DISABLED;
        }
    }

    // in case user force-activate conversation mode (via -cnv) without proper chat template, we show a warning
    if (params.conversation_mode && !has_chat_template) {
        LOG_WRN("%s: chat template is not available or is not supported. This may cause the model to output suboptimal responses\n", __func__);
    }

    // print chat template example in conversation mode
    if (params.conversation_mode) {
        if (params.enable_chat_template) {
            if (!params.prompt.empty() && params.system_prompt.empty()) {
                LOG_WRN("*** User-specified prompt will pre-start conversation, did you mean to set --system-prompt (-sys) instead?\n");
            }

            LOG_INF("%s: chat template example:\n%s\n", __func__, common_chat_format_example(chat_templates.get(), params.use_jinja, params.default_template_kwargs).c_str());
        } else {
            LOG_INF("%s: in-suffix/prefix is specified, chat template will be disabled\n", __func__);
        }
    }

    // print system information
    {
        LOG_INF("\n");
        LOG_INF("%s\n", common_params_get_system_info(params).c_str());
        LOG_INF("\n");
    }

    std::string path_session = params.path_prompt_cache;
    std::vector<llama_token> session_tokens;

    if (!path_session.empty()) {
        LOG_INF("%s: attempting to load saved session from '%s'\n", __func__, path_session.c_str());
        if (!file_exists(path_session)) {
            LOG_INF("%s: session file does not exist, will create.\n", __func__);
        } else if (file_is_empty(path_session)) {
            LOG_INF("%s: The session file is empty. A new session will be initialized.\n", __func__);
        } else {
            // The file exists and is not empty
            session_tokens.resize(n_ctx);
            size_t n_token_count_out = 0;
            if (!llama_state_load_file(ctx, path_session.c_str(), session_tokens.data(), session_tokens.capacity(), &n_token_count_out)) {
                LOG_ERR("%s: failed to load session file '%s'\n", __func__, path_session.c_str());
                return 1;
            }
            session_tokens.resize(n_token_count_out);
            LOG_INF("%s: loaded a session with prompt size of %d tokens\n", __func__, (int)session_tokens.size());
        }
    }

    const bool add_bos = llama_vocab_get_add_bos(vocab) && !params.use_jinja;
    if (!llama_model_has_encoder(model)) {
        GGML_ASSERT(!llama_vocab_get_add_eos(vocab));
    }

    LOG_DBG("n_ctx: %d, add_bos: %d\n", n_ctx, add_bos);

    std::vector<llama_token> embd_inp;

    bool waiting_for_first_input = false;
    auto chat_add_and_format = [&chat_msgs, &chat_templates](const std::string & role, const std::string & content) {
        common_chat_msg new_msg;
        new_msg.role = role;
        new_msg.content = content;
        auto formatted = common_chat_format_single(chat_templates.get(), chat_msgs, new_msg, role == "user", g_params->use_jinja);
        chat_msgs.push_back(new_msg);
        LOG_DBG("formatted: '%s'\n", formatted.c_str());
        return formatted;
    };

    std::string prompt;
    {
        if (params.conversation_mode && params.enable_chat_template) {
            if (!params.system_prompt.empty()) {
                // format the system prompt (will use template default if empty)
                chat_add_and_format("system", params.system_prompt);
            }

            if (!params.prompt.empty()) {
                // format and append the user prompt
                chat_add_and_format("user", params.prompt);
            } else {
                waiting_for_first_input = true;
            }

            if (!params.system_prompt.empty() || !params.prompt.empty()) {
                common_chat_templates_inputs inputs;
                inputs.use_jinja = g_params->use_jinja;
                inputs.messages = chat_msgs;
                inputs.add_generation_prompt = !params.prompt.empty();

                prompt = common_chat_templates_apply(chat_templates.get(), inputs).prompt;
            }
        } else {
            // otherwise use the prompt as is
            prompt = params.prompt;
        }

        if (params.interactive_first || !prompt.empty() || session_tokens.empty()) {
            LOG_DBG("tokenize the prompt\n");
            embd_inp = common_tokenize(ctx, prompt, true, true);
        } else {
            LOG_DBG("use session tokens\n");
            embd_inp = session_tokens;
        }

        LOG_DBG("prompt: \"%s\"\n", prompt.c_str());
        LOG_DBG("tokens: %s\n", string_from(ctx, embd_inp).c_str());
    }

    // Should not run without any tokens
    if (!waiting_for_first_input && embd_inp.empty()) {
        if (add_bos) {
            embd_inp.push_back(llama_vocab_bos(vocab));
            LOG_WRN("embd_inp was considered empty and bos was added: %s\n", string_from(ctx, embd_inp).c_str());
        } else {
            LOG_ERR("input is empty\n");
            return -1;
        }
    }

    // Tokenize negative prompt
    if ((int) embd_inp.size() > n_ctx - 4) {
        LOG_ERR("%s: prompt is too long (%d tokens, max %d)\n", __func__, (int) embd_inp.size(), n_ctx - 4);
        return 1;
    }

    bool session_do_save = false;

    {
        size_t n_match = 0;

        if (!session_tokens.empty()) {
            for (llama_token id : session_tokens) {
                if (n_match >= embd_inp.size() || id != embd_inp[n_match]) {
                    break;
                }
                n_match++;
            }
            if (params.prompt.empty() && n_match == embd_inp.size()) {
                LOG_INF("%s: using full prompt from session file\n", __func__);
            } else if (n_match >= embd_inp.size()) {
                LOG_INF("%s: session file has exact match for prompt!\n", __func__);
            } else if (n_match < (embd_inp.size() / 2)) {
                LOG_WRN("%s: session file has low similarity to prompt (%zu / %zu tokens); will mostly be reevaluated\n",
                        __func__, n_match, embd_inp.size());
            } else {
                LOG_INF("%s: session file matches %zu / %zu tokens of prompt\n",
                        __func__, n_match, embd_inp.size());
            }

            if (session_tokens.size() == n_match) {
                // [TAG_CONTEXT_STATE_LOGITS]
                // in this case, we are going to reuse the logits from the session
                // if we ever decide to remove the logits from the session, we need to handle this somehow
                // ref: https://github.com/ggml-org/llama.cpp/pull/18862#issuecomment-3756330941
            }

            // remove any "future" tokens that we might have inherited from the previous session
            if (session_tokens.size() > n_match) {
                if (!llama_memory_seq_rm(mem, -1, n_match, -1)) {
                    LOG_WRN("%s: unable to resuse common prefix (for example, when the memory is recurrent)\n", __func__);
                    llama_memory_clear(mem, true);
                    session_tokens.clear();
                    n_match = 0;
                } else {
                    session_tokens.resize(n_match);
                }
            }
        }

        session_do_save = !path_session.empty() && n_match < embd_inp.size() && !params.prompt_cache_ro;
    }

    // number of tokens to keep when resetting context
    if (params.n_keep < 0 || params.n_keep > (int) embd_inp.size()) {
        params.n_keep = (int)embd_inp.size();
    } else {
        params.n_keep += add_bos; // always keep the BOS token
    }

    if (params.conversation_mode) {
        if (params.single_turn && !params.prompt.empty()) {
            params.interactive = false;
            params.interactive_first = false;
        } else {
            params.interactive_first = true;
        }
    }

    // enable interactive mode if interactive start is specified
    if (params.interactive_first) {
        params.interactive = true;
    }

    if (params.verbose_prompt) {
        LOG_INF("%s: prompt: '%s'\n", __func__, params.prompt.c_str());
        LOG_INF("%s: number of tokens in prompt = %zu\n", __func__, embd_inp.size());
        for (int i = 0; i < (int) embd_inp.size(); i++) {
            LOG_INF("%6d -> '%s'\n", embd_inp[i], common_token_to_piece(ctx, embd_inp[i]).c_str());
        }

        if (params.n_keep > add_bos) {
            LOG_INF("%s: static prompt based on n_keep: '", __func__);
            for (int i = 0; i < params.n_keep; i++) {
                LOG_CNT("%s", common_token_to_piece(ctx, embd_inp[i]).c_str());
            }
            LOG_CNT("'\n");
        }
        LOG_INF("\n");
    }

//------------------------------------------------
    // streaming initialization
    std::string json_path = params.json_path;
    std::cout << std::flush << "json_path: " << json_path << std::endl;
    std::string output_path_infer = params.output_dir + "/inference_stats.csv"; // deprecated in future. see L#982
    std::cout << std::flush << "output_path_infer: " << output_path_infer << std::endl;
    std::string output_path_load = params.output_dir + "/inference_load.csv";
    std::cout << std::flush << "output_path_load: " << output_path_load << std::endl;
    const bool confidence_scoring = env_flag_enabled("TTS_CONFIDENCE");
    const std::string confidence_output_dir = params.output_dir.empty() ? "." : params.output_dir;
    const bool candidate_capture = confidence_scoring || query_major_samples > 1;
    const std::string query_major_event_path = query_major_samples > 1
        ? confidence_output_dir + "/query_major_events.tsv"
        : "";
    std::cout << std::flush << "confidence_scoring: " << (confidence_scoring ? "on" : "off") << std::endl;
    std::cout << std::flush << "query_major_samples: " << query_major_samples << std::endl;
    std::cout << std::flush << "query_major_base_seed: " << query_major_base_seed << std::endl;

    // Start each candidate result stream fresh so reruns cannot select stale
    // answers. The shell script creates these directories before launching us.
    if (candidate_capture) {
        for (size_t candidate_id = 1; candidate_id <= query_major_samples; ++candidate_id) {
            const uint32_t seed = query_major_base_seed + static_cast<uint32_t>(candidate_id - 1);
            const std::string dir = candidate_output_dir(
                confidence_output_dir, candidate_id, seed, query_major_samples);
            const std::string jsonl_path = dir + "/confidence_answers.jsonl";
            std::cout << std::flush << "candidate_output_path: " << dir << std::endl;
            std::ofstream confidence_file(jsonl_path, std::ios::trunc);
            if (!confidence_file.is_open()) {
                LOG_ERR("[confidence] failed to initialize output file: %s\n", jsonl_path.c_str());
                return 1;
            }
        }
    }

    if (!query_major_event_path.empty()) {
        std::ofstream event_file(query_major_event_path, std::ios::trunc);
        if (!event_file.is_open()) {
            LOG_ERR("[tts] failed to initialize event log: %s\n", query_major_event_path.c_str());
            return 1;
        }
        event_file << "event\trun_id\tquery_id\tcandidate_id\tseed\tunix_time_ms\n";
    }

    auto start_sys_time = std::chrono::system_clock::now();
    std::ofstream file(output_path_infer, std::ios::app);
    if (file.is_open() && output_path_infer!="/inference_stats.csv") {
        file << "sys_time,prefill_speed,decode_speed,prefill_token,decode_token,ttft";
        if (parallel_decode_requested) {
            file << ",query_id,parallel_sequences,query_wall_ms,prefill_compute_ms";
            file << ",decode_compute_ms,decode_wall_ms,decode_wall_speed,generated_token";
            file << ",decode_step,max_active_sequences,avg_active_sequences,all_first_tokens_ms";
        }
        if (should_write_backend_profile_csv(ig)) {
            file << ",prefill_cpu_layers,prefill_htp_layers,prefill_gpu_layers";
            file << ",prefill_cpu_ms,prefill_htp_ms,prefill_gpu_ms";
            file << ",decode_cpu_layers,decode_htp_layers,decode_gpu_layers";
            file << ",decode_cpu_ms,decode_htp_ms,decode_gpu_ms";
            file << ",total_ops,prefill_cpu_ops,decode_cpu_ops,prefill_htp_ops,decode_htp_ops,prefill_gpu_ops,decode_gpu_ops";
            file << ",prefill_copy_ms,prefill_wait_ms,prefill_build_ms,prefill_sampling_ms";
            file << ",decode_copy_ms,decode_wait_ms,decode_build_ms,decode_sampling_ms";
            if (should_write_op_breakdown_csv(ig)) {
                append_profile_csv_op_headers(file);
            }
        }
        file << "\n";
        file.close();
    }
    if (csv_load && output_path_load != "/inference_load.csv") {
        std::ofstream load_file(output_path_load, std::ios::app);
        if (load_file.is_open()) {
            load_file << "sys_time,query_id";
            append_op_load_csv_headers(load_file, ggml_backend_op_load_profile_get(), csv_op_load, csv_op_load_breakdown);
            load_file << "\n";
            load_file.close();
        }
    }

    // dummy dvfs object
    const std::string device_name =
        std::strlen(ig->device_name) > 0 ? ig->device_name : "S25";

    DVFS dvfs(device_name);
    dvfs.control_start_point = start_sys_time;
    dvfs.output_filename = params.output_dir + "/hardware_stats.csv";

    const bool want_prefill_cpu_cluster_dvfs =
        params.cpu_gold_clk_idx_p >= 0 || params.cpu_prime_clk_idx_p >= 0;
    const bool want_decode_cpu_cluster_dvfs =
        params.cpu_gold_clk_idx_d >= 0 || params.cpu_prime_clk_idx_d >= 0;
    const bool want_cpu_dvfs =
        ig->cpu_clk_idx_p >= 0 || ig->cpu_clk_idx_d >= 0 ||
        want_prefill_cpu_cluster_dvfs || want_decode_cpu_cluster_dvfs;
    const bool want_ram_dvfs = ig->ram_clk_idx_p >= 0 || ig->ram_clk_idx_d >= 0;
    const bool want_gpu_dvfs = ig->gpu_clk_idx_p >= 0 || ig->gpu_clk_idx_d >= 0;
    const bool want_prefill_dvfs =
        ig->cpu_clk_idx_p >= 0 || want_prefill_cpu_cluster_dvfs ||
        ig->ram_clk_idx_p >= 0 || ig->gpu_clk_idx_p >= 0;
    const bool want_decode_dvfs =
        ig->cpu_clk_idx_d >= 0 || want_decode_cpu_cluster_dvfs ||
        ig->ram_clk_idx_d >= 0 || ig->gpu_clk_idx_d >= 0;
    bool runtime_dvfs_ready = false;

    if (want_prefill_dvfs || want_decode_dvfs) {
        runtime_dvfs_ready = (dvfs.init_fd_cache() == 0);
        if (!runtime_dvfs_ready) {
            LOG_WRN("%s: failed to init DVFS for %s, continuing without runtime DVFS\n",
                    __func__, device_name.c_str());
        }
    }

    auto apply_dvfs = [&](int cpu_idx, int cpu_gold_idx, int cpu_prime_idx, int ram_idx, int gpu_idx) {
        if (!runtime_dvfs_ready) {
            return;
        }

        if (cpu_gold_idx >= 0 || cpu_prime_idx >= 0) {
            if (device_name != "S25") {
                LOG_WRN("%s: separate Gold/Prime CPU DVFS indices are only supported for S25\n", __func__);
            } else if (cpu_gold_idx < 0 || cpu_prime_idx < 0) {
                LOG_WRN("%s: Gold and Prime CPU DVFS indices must both be set\n", __func__);
            } else if (dvfs.set_cpu_freq({cpu_gold_idx, cpu_prime_idx}) != 0) {
                LOG_WRN("%s: failed to set Gold/Prime CPU DVFS indices %d/%d\n",
                        __func__, cpu_gold_idx, cpu_prime_idx);
            }
        } else if (cpu_idx >= 0) {
            auto conf = dvfs.get_cpu_freqs_conf(cpu_idx);
            if (dvfs.set_cpu_freq(conf) != 0) {
                LOG_WRN("%s: failed to set CPU DVFS index %d\n", __func__, cpu_idx);
            }
        }

        if (ram_idx >= 0) {
            if (dvfs.set_ram_freq(ram_idx) != 0) {
                LOG_WRN("%s: failed to set RAM DVFS index %d\n", __func__, ram_idx);
            }
        }

        if (gpu_idx >= 0) {
            if (dvfs.set_gpu_freq(gpu_idx) != 0) {
                LOG_WRN("%s: failed to set GPU DVFS index %d\n", __func__, gpu_idx);
            }
        }
    };

    auto reset_dvfs = [&]() {
        if (!runtime_dvfs_ready) {
            return;
        }
        if (want_cpu_dvfs) {
            dvfs.unset_cpu_freq();
        }
        if (want_ram_dvfs) {
            dvfs.unset_ram_freq();
        }
        if (want_gpu_dvfs) {
            dvfs.unset_gpu_freq();
        }
    };

    if (ig->is_ignite_active && want_prefill_dvfs) {
        apply_dvfs(
            ig->cpu_clk_idx_p,
            params.cpu_gold_clk_idx_p,
            params.cpu_prime_clk_idx_p,
            ig->ram_clk_idx_p,
            ig->gpu_clk_idx_p);
    }

    #if IGNITE_USE_SYSTEM_DVFS
    std::thread record_thread;
    if (params.hardware_stats) {
        sigterm = false;
        record_thread = std::thread(
            record_hard,
            std::ref(sigterm),
            std::cref(dvfs),
            params.hardware_stats_core);
    }
    #endif

    // Input json file instead of cli input
    std::vector<std::string> json_questions;
    size_t current_question_index = 0;
    size_t current_candidate_index = 0;
    size_t current_run_id = 0;
    uint32_t current_candidate_seed = query_major_base_seed;
    if (params.interactive) {
        json_questions = loadQuestions(json_path);
        // if (json_questions.empty()) {
        //     LOG_ERR("No questions loaded from %s. Exiting interactive mode.\n", json_path.c_str());
        //     return 1;
        // }
    }
    bool custom_max_query = params.max_query_number == -1 ? false : true;
    size_t max_query_num = custom_max_query ? (size_t) params.max_query_number : json_questions.size();
    if (max_query_num > json_questions.size()) {
        LOG_WRN("[tts] max query count %zu exceeds dataset size %zu; clamping\n",
                max_query_num, json_questions.size());
        max_query_num = json_questions.size();
    }
    // JSON questions load done
//------------------------------------------------

    // ctrl+C handling
    {
#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
        struct sigaction sigint_action;
        sigint_action.sa_handler = sigint_handler;
        sigemptyset (&sigint_action.sa_mask);
        sigint_action.sa_flags = 0;
        sigaction(SIGINT, &sigint_action, NULL);
#elif defined (_WIN32)
        auto console_ctrl_handler = +[](DWORD ctrl_type) -> BOOL {
            return (ctrl_type == CTRL_C_EVENT) ? (sigint_handler(SIGINT), true) : false;
        };
        SetConsoleCtrlHandler(reinterpret_cast<PHANDLER_ROUTINE>(console_ctrl_handler), true);
#endif
    }

// ------------------------------------------------
    // timer variables
    std::chrono::steady_clock::time_point inference_start_time;
    bool inference_started = false;
    // prefill/decode detector variables
    bool generation_started = false;
    bool prefill_active = false;
    bool decode_active = false;
// ------------------------------------------------

    if (params.interactive) {
        LOG_INF("%s: interactive mode on.\n", __func__);

        if (!params.antiprompt.empty()) {
            for (const auto & antiprompt : params.antiprompt) {
                LOG_INF("Reverse prompt: '%s'\n", antiprompt.c_str());
                if (params.verbose_prompt) {
                    auto tmp = common_tokenize(ctx, antiprompt, false, true);
                    for (int i = 0; i < (int) tmp.size(); i++) {
                        LOG_INF("%6d -> '%s'\n", tmp[i], common_token_to_piece(ctx, tmp[i]).c_str());
                    }
                }
            }
        }

        if (params.input_prefix_bos) {
            LOG_INF("Input prefix with BOS\n");
        }

        if (!params.input_prefix.empty()) {
            LOG_INF("Input prefix: '%s'\n", params.input_prefix.c_str());
            if (params.verbose_prompt) {
                auto tmp = common_tokenize(ctx, params.input_prefix, true, true);
                for (int i = 0; i < (int) tmp.size(); i++) {
                    LOG_INF("%6d -> '%s'\n", tmp[i], common_token_to_piece(ctx, tmp[i]).c_str());
                }
            }
        }

        if (!params.input_suffix.empty()) {
            LOG_INF("Input suffix: '%s'\n", params.input_suffix.c_str());
            if (params.verbose_prompt) {
                auto tmp = common_tokenize(ctx, params.input_suffix, false, true);
                for (int i = 0; i < (int) tmp.size(); i++) {
                    LOG_INF("%6d -> '%s'\n", tmp[i], common_token_to_piece(ctx, tmp[i]).c_str());
                }
            }
        }
    }

    LOG_INF("sampler seed: %u\n",     common_sampler_get_seed(smpl));
    LOG_INF("sampler params: \n%s\n", sparams.print().c_str());
    LOG_INF("sampler chain: %s\n",    common_sampler_print(smpl).c_str());

    LOG_INF("generate: n_ctx = %d, n_batch = %d, n_predict = %d, n_keep = %d\n", n_ctx, params.n_batch, params.n_predict, params.n_keep);

    if (parallel_decode_requested) {
        int parallel_rc = 0;
        const int32_t actual_ctx_per_sequence = n_ctx / static_cast<int32_t>(query_major_samples);
        const int32_t batch_capacity = std::max(params.n_batch, static_cast<int32_t>(query_major_samples));
        llama_batch parallel_batch = llama_batch_init(batch_capacity, 0, 1);

        LOG_INF("[tts-parallel] starting multi-sequence query-major inference: queries=%zu candidates=%zu actual_ctx_per_sequence=%d\n",
                max_query_num, query_major_samples, actual_ctx_per_sequence);

        if (!params.interactive || json_questions.empty()) {
            LOG_ERR("[tts-parallel] JSON interactive mode with at least one question is required\n");
            parallel_rc = 1;
        } else if (llama_model_has_encoder(model)) {
            LOG_ERR("[tts-parallel] encoder-decoder models are not supported by this experimental path\n");
            parallel_rc = 1;
        } else if (actual_ctx_per_sequence <= 0) {
            LOG_ERR("[tts-parallel] the allocated KV cache cannot provide a context slot for every candidate\n");
            parallel_rc = 1;
        }

        for (size_t question_index = 1; parallel_rc == 0 && question_index <= max_query_num; ++question_index) {
            const std::string & question = json_questions[question_index - 1];

            ctx_kv_cache_clear(ctx);
            llama_perf_context_reset(ctx);
            if (ig->backend_compute_profile) {
                ggml_backend_sched_profile_reset();
            }
            if (sched_trace) {
                ggml_backend_sched_trace_reset();
                ggml_backend_sched_trace_set_query_id(static_cast<int>(question_index));
            }
            if (csv_load) {
                ggml_backend_op_load_profile_reset();
            }

            chat_msgs.clear();
            if (params.conversation_mode && params.enable_chat_template && !params.system_prompt.empty()) {
                chat_add_and_format("system", params.system_prompt);
            }

            // Keep the parallel prompt identical to the standalone Llama N=1 path.
            std::string buffer = question;
            if (params.escape) {
                string_process_escapes(buffer);
            }

            const bool format_chat = params.conversation_mode && params.enable_chat_template;
            std::string user_input = format_chat
                ? chat_add_and_format("user", buffer)
                : buffer;

            std::vector<llama_token> prompt_tokens;
            if (params.input_prefix_bos) {
                const llama_token bos = llama_vocab_bos(vocab);
                if (bos != LLAMA_TOKEN_NULL) {
                    prompt_tokens.push_back(bos);
                }
            }
            const auto line_pfx = common_tokenize(ctx, params.input_prefix, false, true);
            const auto line_inp = common_tokenize(ctx, user_input, false, format_chat);
            const auto line_sfx = common_tokenize(ctx, params.input_suffix, false, true);
            prompt_tokens.insert(prompt_tokens.end(), line_pfx.begin(), line_pfx.end());
            prompt_tokens.insert(prompt_tokens.end(), line_inp.begin(), line_inp.end());
            prompt_tokens.insert(prompt_tokens.end(), line_sfx.begin(), line_sfx.end());

            // The normal llama.cpp prompt path adds the model BOS token when required.
            // The parallel path builds the prompt from prefix/input/suffix pieces, so it
            // must preserve that behavior explicitly. Avoid a duplicate when an input
            // prefix or chat template has already emitted BOS.
            if (add_bos) {
                const llama_token bos = llama_vocab_bos(vocab);
                if (bos != LLAMA_TOKEN_NULL &&
                    (prompt_tokens.empty() || prompt_tokens.front() != bos)) {
                    prompt_tokens.insert(prompt_tokens.begin(), bos);
                }
            }
            if (prompt_tokens.empty()) {
                LOG_ERR("[tts-parallel] query=%zu produced an empty prompt\n", question_index);
                parallel_rc = 1;
                break;
            }
            if (static_cast<int32_t>(prompt_tokens.size()) >= actual_ctx_per_sequence) {
                LOG_ERR("[tts-parallel] query=%zu prompt has %zu tokens but per-sequence context is %d\n",
                        question_index, prompt_tokens.size(), actual_ctx_per_sequence);
                parallel_rc = 1;
                break;
            }

            size_t max_output_tokens = static_cast<size_t>(
                actual_ctx_per_sequence - static_cast<int32_t>(prompt_tokens.size()));
            if (params.strict_limit && params.strict_limit_length >= 0) {
                max_output_tokens = std::min(
                    max_output_tokens, static_cast<size_t>(params.strict_limit_length));
            } else if (params.n_predict >= 0) {
                max_output_tokens = std::min(max_output_tokens, static_cast<size_t>(params.n_predict));
            }
            if (max_output_tokens == 0) {
                LOG_ERR("[tts-parallel] query=%zu has no room for generated tokens\n", question_index);
                parallel_rc = 1;
                break;
            }

            std::vector<parallel_candidate_state> candidates(query_major_samples);
            for (size_t i = 0; i < query_major_samples; ++i) {
                auto & candidate = candidates[i];
                candidate.candidate_id = i + 1;
                candidate.run_id = (question_index - 1) * query_major_samples + i + 1;
                candidate.seq_id = static_cast<llama_seq_id>(i);
                candidate.seed = query_major_base_seed + static_cast<uint32_t>(i);
                candidate.sampler = query_major_samplers[i].get();
                candidate.n_past = static_cast<int32_t>(prompt_tokens.size());
                common_sampler_reset(candidate.sampler);
                for (llama_token token : prompt_tokens) {
                    common_sampler_accept(candidate.sampler, token, /* accept_grammar= */ false);
                }
                append_query_major_event(
                    query_major_event_path,
                    "start",
                    candidate.run_id,
                    question_index,
                    candidate.candidate_id,
                    candidate.seed);
            }

            LOG_INF("[tts-parallel] query=%zu/%zu prompt_tokens=%zu max_output_tokens=%zu\n",
                    question_index, max_query_num, prompt_tokens.size(), max_output_tokens);
            LOG("%s\n", question.c_str());

            parallel_perf_metrics perf_metrics;
            perf_metrics.query_id = question_index;
            perf_metrics.parallel_sequences = query_major_samples;
            perf_metrics.prompt_tokens = prompt_tokens.size();

            if (ig->is_ignite_active && want_prefill_dvfs) {
                apply_dvfs(
                    ig->cpu_clk_idx_p,
                    params.cpu_gold_clk_idx_p,
                    params.cpu_prime_clk_idx_p,
                    ig->ram_clk_idx_p,
                    ig->gpu_clk_idx_p);
            }

            const auto query_wall_start = std::chrono::steady_clock::now();
            double prefill_compute_ms = 0.0;
            int32_t prompt_logits_index = -1;
            for (size_t offset = 0; offset < prompt_tokens.size();) {
                common_batch_clear(parallel_batch);
                const size_t chunk = std::min(
                    static_cast<size_t>(params.n_batch), prompt_tokens.size() - offset);
                for (size_t j = 0; j < chunk; ++j) {
                    const size_t token_index = offset + j;
                    const bool request_logits = token_index + 1 == prompt_tokens.size();
                    common_batch_add(
                        parallel_batch,
                        prompt_tokens[token_index],
                        static_cast<llama_pos>(token_index),
                        { 0 },
                        request_logits);
                }

                const auto decode_begin = std::chrono::steady_clock::now();
                const int decode_status = llama_decode(ctx, parallel_batch);
                if (decode_status == 0) {
                    llama_synchronize(ctx);
                }
                const auto decode_end = std::chrono::steady_clock::now();
                prefill_compute_ms += elapsed_ms(decode_begin, decode_end);
                if (decode_status != 0) {
                    LOG_ERR("[tts-parallel] prompt decode failed for query=%zu status=%d chunk_tokens=%d\n",
                            question_index, decode_status, parallel_batch.n_tokens);
                    parallel_rc = 1;
                    break;
                }
                if (offset + chunk == prompt_tokens.size()) {
                    prompt_logits_index = parallel_batch.n_tokens - 1;
                }
                offset += chunk;
            }
            if (parallel_rc != 0) {
                break;
            }

            // The prompt was evaluated only once under sequence 0. Attach that
            // same KV prefix to the remaining candidate sequences before any
            // generated token is decoded.
            for (size_t i = 1; i < query_major_samples; ++i) {
                llama_memory_seq_cp(mem, 0, static_cast<llama_seq_id>(i), -1, -1);
            }

            const auto prefill_end = std::chrono::steady_clock::now();
            perf_metrics.prefill_compute_ms = prefill_compute_ms;

            const auto prompt_sched_profile = ggml_backend_sched_profile_get();
            ggml_backend_sched_profile_reset();
            const auto prompt_op_load_profile = ggml_backend_op_load_profile_get();
            if (csv_load) {
                ggml_backend_op_load_profile_reset();
            }

            if (ig->is_ignite_active && want_decode_dvfs) {
                apply_dvfs(
                    ig->cpu_clk_idx_d,
                    params.cpu_gold_clk_idx_d,
                    params.cpu_prime_clk_idx_d,
                    ig->ram_clk_idx_d,
                    ig->gpu_clk_idx_d);
            }

            auto finish_candidate = [&](parallel_candidate_state & candidate) {
                const bool result_valid = write_confidence_query_result(
                        candidate_output_dir(
                            confidence_output_dir,
                            candidate.candidate_id,
                            candidate.seed,
                            query_major_samples),
                        question_index,
                        candidate.candidate_id,
                        candidate.seed,
                        question,
                        candidate.answer,
                        candidate.token_ids,
                        candidate.token_logprobs,
                        candidate.sum_logprob,
                        candidate.score_valid,
                        candidate.ended_with_eog);
                if (!result_valid) {
                    LOG_WRN("[tts-parallel] query=%zu candidate=%zu produced an invalid or unwritable confidence result\n",
                            question_index, candidate.candidate_id);
                }
                append_query_major_event(
                    query_major_event_path,
                    "end",
                    candidate.run_id,
                    question_index,
                    candidate.candidate_id,
                    candidate.seed);
                LOG_INF("[tts-parallel] query=%zu candidate=%zu seed=%u tokens=%zu finish=%s\n",
                        question_index,
                        candidate.candidate_id,
                        candidate.seed,
                        candidate.token_ids.size(),
                        candidate.ended_with_eog ? "eog" : "limit");
                LOG("[candidate %zu]\n%s\n", candidate.candidate_id, candidate.answer.c_str());
            };

            auto sample_candidate = [&](parallel_candidate_state & candidate, int32_t logits_index) {
                const llama_token id = common_sampler_sample(candidate.sampler, ctx, logits_index);
                if (!llama_vocab_is_eog(vocab, id)) {
                    const double token_logprob = raw_token_logprob(ctx, vocab, id, logits_index);
                    candidate.token_ids.push_back(id);
                    if (std::isfinite(token_logprob)) {
                        candidate.token_logprobs.emplace_back(token_logprob);
                        candidate.sum_logprob += token_logprob;
                    } else {
                        candidate.token_logprobs.emplace_back(nullptr);
                        candidate.score_valid = false;
                    }
                    candidate.answer += common_token_to_piece(ctx, id, false);
                }

                common_sampler_accept(candidate.sampler, id, /* accept_grammar= */ true);
                candidate.pending_token = id;
                candidate.ended_with_eog = llama_vocab_is_eog(vocab, id);
                candidate.finished = candidate.ended_with_eog ||
                    candidate.token_ids.size() >= max_output_tokens;
                if (candidate.finished) {
                    finish_candidate(candidate);
                }
            };

            // All candidates sample their first token from the exact same
            // prompt logits, but each sampler owns an independent RNG seed.
            bool first_token_recorded = false;
            auto first_token_ready = prefill_end;
            for (auto & candidate : candidates) {
                sample_candidate(candidate, prompt_logits_index);
                if (!first_token_recorded) {
                    first_token_ready = std::chrono::steady_clock::now();
                    first_token_recorded = true;
                }
            }
            const auto all_first_tokens_ready = std::chrono::steady_clock::now();
            perf_metrics.ttft_ms = elapsed_ms(query_wall_start, first_token_ready);
            perf_metrics.all_first_tokens_ms = elapsed_ms(query_wall_start, all_first_tokens_ready);

            size_t decode_input_tokens = 0;
            size_t decode_steps = 0;
            size_t max_active_sequences = 0;
            double decode_compute_ms = 0.0;

            while (parallel_rc == 0) {
                common_batch_clear(parallel_batch);
                size_t active_count = 0;
                for (auto & candidate : candidates) {
                    if (candidate.finished) {
                        continue;
                    }
                    if (candidate.n_past >= actual_ctx_per_sequence) {
                        candidate.finished = true;
                        finish_candidate(candidate);
                        continue;
                    }

                    candidate.logits_index = parallel_batch.n_tokens;
                    common_batch_add(
                        parallel_batch,
                        candidate.pending_token,
                        candidate.n_past++,
                        { candidate.seq_id },
                        true);
                    ++active_count;
                }

                if (parallel_rc != 0 || active_count == 0) {
                    break;
                }

                decode_input_tokens += active_count;
                ++decode_steps;
                max_active_sequences = std::max(max_active_sequences, active_count);

                const auto decode_begin = std::chrono::steady_clock::now();
                const int decode_status = llama_decode(ctx, parallel_batch);
                if (decode_status == 0) {
                    llama_synchronize(ctx);
                }
                const auto decode_end = std::chrono::steady_clock::now();
                decode_compute_ms += elapsed_ms(decode_begin, decode_end);
                if (decode_status != 0) {
                    LOG_ERR("[tts-parallel] batched decode failed for query=%zu status=%d active_sequences=%zu\n",
                            question_index, decode_status, active_count);
                    parallel_rc = 1;
                    break;
                }

                for (auto & candidate : candidates) {
                    if (!candidate.finished && candidate.logits_index >= 0) {
                        const int32_t logits_index = candidate.logits_index;
                        candidate.logits_index = -1;
                        sample_candidate(candidate, logits_index);
                    }
                }
            }

            if (parallel_rc != 0) {
                break;
            }

            const auto query_wall_end = std::chrono::steady_clock::now();
            perf_metrics.decode_input_tokens = decode_input_tokens;
            perf_metrics.decode_steps = decode_steps;
            perf_metrics.max_active_sequences = max_active_sequences;
            perf_metrics.decode_compute_ms = decode_compute_ms;
            perf_metrics.decode_wall_ms = elapsed_ms(all_first_tokens_ready, query_wall_end);
            perf_metrics.query_wall_ms = elapsed_ms(query_wall_start, query_wall_end);
            for (const auto & candidate : candidates) {
                perf_metrics.generated_tokens += candidate.token_ids.size();
            }

            const auto generation_sched_profile = ggml_backend_sched_profile_get();
            const auto normalized_sched_profile = normalize_parallel_sched_profile(
                prompt_sched_profile, generation_sched_profile);

            if (output_path_infer != "/inference_stats.csv") {
                write_parallel_perf_csv(
                    output_path_infer,
                    start_sys_time,
                    perf_metrics,
                    ig,
                    normalized_sched_profile);
            }
            if (csv_load && output_path_load != "/inference_load.csv") {
                const auto generation_op_load_profile = ggml_backend_op_load_profile_get();
                const auto normalized_op_load_profile = normalize_parallel_op_load_profile(
                    prompt_op_load_profile, generation_op_load_profile);
                write_parallel_op_load_profile_csv(
                    output_path_load,
                    question_index,
                    start_sys_time,
                    csv_op_load,
                    csv_op_load_breakdown,
                    normalized_op_load_profile);
            }
            LOG_INF(
                "[tts-parallel-metrics] query=%zu prompt=%zu generated=%zu decode_input=%zu "
                "steps=%zu prefill_ms=%.3f ttft_ms=%.3f decode_compute_ms=%.3f "
                "decode_wall_ms=%.3f query_wall_ms=%.3f\n",
                question_index,
                perf_metrics.prompt_tokens,
                perf_metrics.generated_tokens,
                perf_metrics.decode_input_tokens,
                perf_metrics.decode_steps,
                perf_metrics.prefill_compute_ms,
                perf_metrics.ttft_ms,
                perf_metrics.decode_compute_ms,
                perf_metrics.decode_wall_ms,
                perf_metrics.query_wall_ms);
            if (sched_trace) {
                ggml_backend_sched_trace_flush();
            }
        }

        llama_batch_free(parallel_batch);

        #if IGNITE_USE_SYSTEM_DVFS
        if (record_thread.joinable()) {
            sigterm = true;
            record_thread.join();
        }
        #endif

        reset_dvfs();
        LOG_INF("[tts-parallel] completed with status=%d\n", parallel_rc);
        LOG("\n\n");
        if (sched_trace) {
            ggml_backend_sched_trace_flush();
        }

        llama_backend_free();
        ggml_threadpool_free_fn(threadpool);
        ggml_threadpool_free_fn(threadpool_batch);
        return parallel_rc;
    }

    // group-attention state
    // number of grouped KV tokens so far (used only if params.grp_attn_n > 1)
    int ga_i = 0;

    const int ga_n = params.grp_attn_n;
    const int ga_w = params.grp_attn_w;

    if (ga_n != 1) {
        GGML_ASSERT(ga_n > 0                    && "grp_attn_n must be positive");                     // NOLINT
        GGML_ASSERT(ga_w % ga_n == 0            && "grp_attn_w must be a multiple of grp_attn_n");     // NOLINT
      //GGML_ASSERT(n_ctx_train % ga_w == 0     && "n_ctx_train must be a multiple of grp_attn_w");    // NOLINT
      //GGML_ASSERT(n_ctx >= n_ctx_train * ga_n && "n_ctx must be at least n_ctx_train * grp_attn_n"); // NOLINT
        LOG_INF("self-extend: n_ctx_train = %d, grp_attn_n = %d, grp_attn_w = %d\n", n_ctx_train, ga_n, ga_w);
    }
    LOG_INF("\n");

    if (params.interactive) {
        const char * control_message;
        if (params.multiline_input) {
            control_message = " - To return control to the AI, end your input with '\\'.\n"
                              " - To return control without starting a new line, end your input with '/'.\n";
        } else {
            control_message = " - Press Return to return control to the AI.\n"
                              " - To return control without starting a new line, end your input with '/'.\n"
                              " - If you want to submit another line, end your input with '\\'.\n";
        }
        LOG_INF("== Running in interactive mode. ==\n");
#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__)) || defined (_WIN32)
        LOG_INF(       " - Press Ctrl+C to interject at any time.\n");
#endif
        LOG_INF(       "%s", control_message);
        if (params.conversation_mode && params.enable_chat_template && params.system_prompt.empty()) {
            LOG_INF(   " - Not using system message. To change it, set a different value via -sys PROMPT\n");
        }
        LOG_INF("\n");

        is_interacting = params.interactive_first;
    }

    bool is_antiprompt = false;
    bool input_echo    = true;
    bool display       = true;

    int n_past             = 0;
    int n_remain           = params.n_predict;
    int n_consumed         = 0;
    int n_session_consumed = 0;

    std::vector<int>   input_tokens;  g_input_tokens  = &input_tokens;
    std::vector<int>   output_tokens; g_output_tokens = &output_tokens;
    std::ostringstream output_ss;     g_output_ss     = &output_ss;
    std::ostringstream assistant_ss; // for storing current assistant message, used in conversation mode

    std::string confidence_prompt;
    std::string confidence_answer;
    std::vector<llama_token> confidence_token_ids;
    std::vector<ignite_json> confidence_token_logprobs;
    double confidence_sum_logprob = 0.0;
    bool confidence_score_valid = true;
    bool confidence_query_active = false;
    std::string confidence_current_output_dir = confidence_output_dir;

    // the first thing we will do is to output the prompt, so set color accordingly
    console::set_display(DISPLAY_TYPE_PROMPT);
    display = params.display_prompt;

    std::vector<llama_token> embd;

    // single-token antiprompts
    std::vector<llama_token> antiprompt_token;

    for (const std::string & antiprompt : params.antiprompt) {
        auto ids = ::common_tokenize(ctx, antiprompt, false, true);
        if (ids.size() == 1) {
            antiprompt_token.push_back(ids[0]);
        }
    }

    if (llama_model_has_encoder(model)) {
        int enc_input_size = embd_inp.size();
        llama_token * enc_input_buf = embd_inp.data();

        if (llama_encode(ctx, llama_batch_get_one(enc_input_buf, enc_input_size))) {
            LOG_ERR("%s : failed to eval\n", __func__);
            return 1;
        }

        llama_token decoder_start_token_id = llama_model_decoder_start_token(model);
        if (decoder_start_token_id == LLAMA_TOKEN_NULL) {
            decoder_start_token_id = llama_vocab_bos(vocab);
        }

        embd_inp.clear();
        embd_inp.push_back(decoder_start_token_id);
    }

    while ((n_remain != 0 && !is_antiprompt) || params.interactive) {
        // predict
        if (!embd.empty()) {
            // Note: (n_ctx - 4) here is to match the logic for commandline prompt handling via
            // --prompt or --file which uses the same value.
            int max_embd_size = n_ctx - 4;

            // Ensure the input doesn't exceed the context size by truncating embd if necessary.
            if ((int) embd.size() > max_embd_size) {
                const int skipped_tokens = (int) embd.size() - max_embd_size;
                embd.resize(max_embd_size);

                console::set_display(DISPLAY_TYPE_ERROR);
                LOG_WRN("<<input too long: skipped %d token%s>>", skipped_tokens, skipped_tokens != 1 ? "s" : "");
                console::set_display(DISPLAY_TYPE_RESET);
            }

            if (ga_n == 1) {
                // infinite text generation via context shifting
                // if we run out of context:
                // - take the n_keep first tokens from the original prompt (via n_past)
                // - take half of the last (n_ctx - n_keep) tokens and recompute the logits in batches

                if (n_past + (int) embd.size() >= n_ctx) {
                    if (!params.ctx_shift){
                        LOG_WRN("\n\n%s: context full and context shift is disabled => stopping\n", __func__);
                        break;
                    }

                    if (params.n_predict == -2) {
                        LOG_WRN("\n\n%s: context full and n_predict == %d => stopping\n", __func__, params.n_predict);
                        break;
                    }

                    const int n_left    = n_past - params.n_keep;
                    const int n_discard = n_left/2;

                    LOG_DBG("context full, swapping: n_past = %d, n_left = %d, n_ctx = %d, n_keep = %d, n_discard = %d\n",
                            n_past, n_left, n_ctx, params.n_keep, n_discard);

                    llama_memory_seq_rm (mem, 0, params.n_keep            , params.n_keep + n_discard);
                    llama_memory_seq_add(mem, 0, params.n_keep + n_discard, n_past, -n_discard);

                    n_past -= n_discard;

                    LOG_DBG("after swap: n_past = %d\n", n_past);

                    LOG_DBG("embd: %s\n", string_from(ctx, embd).c_str());

                    LOG_DBG("clear session path\n");
                    path_session.clear();
                }
            } else {
                // context extension via Self-Extend
                while (n_past >= ga_i + ga_w) {
                    const int ib = (ga_n*ga_i)/ga_w;
                    const int bd = (ga_w/ga_n)*(ga_n - 1);
                    const int dd = (ga_w/ga_n) - ib*bd - ga_w;

                    LOG_DBG("\n");
                    LOG_DBG("shift: [%6d, %6d] + %6d -> [%6d, %6d]\n", ga_i, n_past, ib*bd, ga_i + ib*bd, n_past + ib*bd);
                    LOG_DBG("div:   [%6d, %6d] / %6d -> [%6d, %6d]\n", ga_i + ib*bd, ga_i + ib*bd + ga_w, ga_n, (ga_i + ib*bd)/ga_n, (ga_i + ib*bd + ga_w)/ga_n);
                    LOG_DBG("shift: [%6d, %6d] + %6d -> [%6d, %6d]\n", ga_i + ib*bd + ga_w, n_past + ib*bd, dd, ga_i + ib*bd + ga_w + dd, n_past + ib*bd + dd);

                    llama_memory_seq_add(mem, 0, ga_i,                n_past,              ib*bd);
                    llama_memory_seq_div(mem, 0, ga_i + ib*bd,        ga_i + ib*bd + ga_w, ga_n);
                    llama_memory_seq_add(mem, 0, ga_i + ib*bd + ga_w, n_past + ib*bd,      dd);

                    n_past -= bd;

                    ga_i += ga_w/ga_n;

                    LOG_DBG("\nn_past_old = %d, n_past = %d, ga_i = %d\n\n", n_past + bd, n_past, ga_i);
                }
            }

            // try to reuse a matching prefix from the loaded session instead of re-eval (via n_past)
            if (n_session_consumed < (int) session_tokens.size()) {
                size_t i = 0;
                for ( ; i < embd.size(); i++) {
                    if (embd[i] != session_tokens[n_session_consumed]) {
                        session_tokens.resize(n_session_consumed);
                        break;
                    }

                    n_past++;
                    n_session_consumed++;

                    if (n_session_consumed >= (int) session_tokens.size()) {
                        ++i;
                        break;
                    }
                }
                if (i > 0) {
                    embd.erase(embd.begin(), embd.begin() + i);
                }
            }

            if (!embd.empty()) {
                // prefill/decode detector
                if (!generation_started) {
                    // prefill phase
                    if (!prefill_active && ig->is_ignite_active) {
                        apply_dvfs(
                            ig->cpu_clk_idx_p,
                            params.cpu_gold_clk_idx_p,
                            params.cpu_prime_clk_idx_p,
                            ig->ram_clk_idx_p,
                            ig->gpu_clk_idx_p);
                    }
                    if (!prefill_active) {
                        prefill_active = true;
                        decode_active = false;
                    }
                } else {
                    // decode phase
                    if (!decode_active && ig->is_ignite_active) {
                        apply_dvfs(
                            ig->cpu_clk_idx_d,
                            params.cpu_gold_clk_idx_d,
                            params.cpu_prime_clk_idx_d,
                            ig->ram_clk_idx_d,
                            ig->gpu_clk_idx_d);
                    }
                    if (!decode_active) {
                        prefill_active = false;
                        decode_active = true;
                    }
                }
                int n_eval = (int) embd.size();

                LOG_DBG("eval: %s\n", string_from(ctx, embd).c_str());

                GGML_ASSERT(n_eval <= params.n_batch);

                if (llama_decode(ctx, llama_batch_get_one(embd.data(), n_eval))) {
                    LOG_ERR("%s : failed to eval\n", __func__);
                    return 1;
                }

                n_past += n_eval;

                LOG_DBG("n_past = %d\n", n_past);
                // Display total tokens alongside total time
                if (params.n_print > 0 && n_past % params.n_print == 0) {
                    LOG_DBG("\n\033[31mTokens consumed so far = %d / %d \033[0m\n", n_past, n_ctx);
                }
                if (module_bench_done(params, embd, n_consumed, embd_inp)) {
                    if (output_path_infer != "/inference_stats.csv") {
                        llama_perf_context_print_custom(ctx, output_path_infer, start_sys_time, ig);
                    }
                    if (csv_load && output_path_load != "/inference_load.csv") {
                        llama_op_load_profile_print_custom(output_path_load, current_run_id, start_sys_time, csv_op_load, csv_op_load_breakdown);
                    }
                    if (sched_trace) {
                        ggml_backend_sched_trace_flush();
                    }
                    inference_started = false;
                    LOG_INF("module-bench complete; exiting after isolated module graph\n");
                    break;
                }
            }

            if (!embd.empty() && !path_session.empty()) {
                session_tokens.insert(session_tokens.end(), embd.begin(), embd.end());
                n_session_consumed = session_tokens.size();
            }
        }

        embd.clear();

        if ((int) embd_inp.size() <= n_consumed && !is_interacting) {
            if (!generation_started) {
                if (ig->phase_pause > 0) {
                    std::this_thread::sleep_for(
                        std::chrono::milliseconds(ig->phase_pause));
                }
            }

// ------------------------------------------------
            // now, generation starts
            generation_started = true;
// ------------------------------------------------

            // optionally save the session on first sample (for faster prompt loading next time)
            if (session_do_save) {
                session_do_save = false;
                llama_state_save_file(ctx, path_session.c_str(), session_tokens.data(), session_tokens.size());

                LOG_DBG("saved session to %s\n", path_session.c_str());
            }

            const int64_t t_sample_us = ig->backend_compute_profile ? ggml_time_us() : 0;
            const llama_token id = common_sampler_sample(smpl, ctx, -1);

            if (confidence_query_active && !llama_vocab_is_eog(vocab, id)) {
                const double token_logprob = raw_token_logprob(ctx, vocab, id);
                confidence_token_ids.push_back(id);

                if (std::isfinite(token_logprob)) {
                    confidence_token_logprobs.emplace_back(token_logprob);
                    confidence_sum_logprob += token_logprob;
                } else {
                    confidence_token_logprobs.emplace_back(nullptr);
                    confidence_score_valid = false;
                }

                confidence_answer += common_token_to_piece(ctx, id, false);
            }

            common_sampler_accept(smpl, id, /* accept_grammar= */ true);
            if (ig->backend_compute_profile) {
                ggml_backend_sched_profile_add_sampling_ms((ggml_time_us() - t_sample_us) / 1000.0);
            }

            // LOG_DBG("last: %s\n", string_from(ctx, smpl->prev.to_vector()).c_str());

            embd.push_back(id);

            if (params.conversation_mode && !waiting_for_first_input && !llama_vocab_is_eog(vocab, id)) {
                assistant_ss << common_token_to_piece(ctx, id, false);
            }

            // echo this to console
            input_echo = true;

            // decrement remaining sampling budget
            --n_remain;

            LOG_DBG("n_remain: %d\n", n_remain);
        } else {
            // some user input remains from prompt or interaction, forward it to processing
            LOG_DBG("embd_inp.size(): %d, n_consumed: %d\n", (int) embd_inp.size(), n_consumed);
            while ((int) embd_inp.size() > n_consumed) {
                embd.push_back(embd_inp[n_consumed]);

                // push the prompt in the sampling context in order to apply repetition penalties later
                // for the prompt, we don't apply grammar rules
                common_sampler_accept(smpl, embd_inp[n_consumed], /* accept_grammar= */ false);

                ++n_consumed;
                if ((int) embd.size() == params.n_batch) {
                    break;
                }
            }
        }

        // display text
        if (input_echo && display) {
            for (auto id : embd) {
                const std::string token_str = common_token_to_piece(ctx, id, params.special);

                // Console/Stream Output
                LOG("%s", token_str.c_str());

                // Record Displayed Tokens To Log
                // Note: Generated tokens are created one by one hence this check
                if (embd.size() > 1) {
                    // Incoming Requested Tokens
                    input_tokens.push_back(id);
                } else {
                    // Outgoing Generated Tokens
                    output_tokens.push_back(id);
                    output_ss << token_str;
                }
            }
        }

        // reset color to default if there is no pending user input
        if (input_echo && (int) embd_inp.size() == n_consumed) {
            console::set_display(DISPLAY_TYPE_RESET);
            display = true;
        }

        // if not currently processing queued inputs;
        if ((int) embd_inp.size() <= n_consumed) {
            // check for reverse prompt in the last n_prev tokens
            if (!params.antiprompt.empty()) {
                const int n_prev = 32;
                const std::string last_output = common_sampler_prev_str(smpl, ctx, n_prev);

                is_antiprompt = false;
                // Check if each of the reverse prompts appears at the end of the output.
                // If we're not running interactively, the reverse prompt might be tokenized with some following characters
                // so we'll compensate for that by widening the search window a bit.
                for (std::string & antiprompt : params.antiprompt) {
                    size_t extra_padding = params.interactive ? 0 : 2;
                    size_t search_start_pos = last_output.length() > static_cast<size_t>(antiprompt.length() + extra_padding)
                        ? last_output.length() - static_cast<size_t>(antiprompt.length() + extra_padding)
                        : 0;

                    if (last_output.find(antiprompt, search_start_pos) != std::string::npos) {
                        if (params.interactive) {
                            is_interacting = true;
                        }
                        is_antiprompt = true;
                        break;
                    }
                }

                // check for reverse prompt using special tokens
                // avoid calling common_sampler_last() if last_output is empty
                if (!last_output.empty()) {
                    llama_token last_token = common_sampler_last(smpl);
                    for (auto token : antiprompt_token) {
                        if (token == last_token) {
                            if (params.interactive) {
                                is_interacting = true;
                            }
                            is_antiprompt = true;
                            break;
                        }
                    }
                }

                if (is_antiprompt) {
                    LOG_DBG("found antiprompt: %s\n", last_output.c_str());
                }
            }

            // deal with end of generation tokens in interactive mode
            if (!waiting_for_first_input && llama_vocab_is_eog(vocab, common_sampler_last(smpl))) {
                LOG_DBG("found an EOG token\n");

                if (params.interactive) {
                    if (!params.antiprompt.empty()) {
                        // tokenize and inject first reverse prompt
                        const auto first_antiprompt = common_tokenize(ctx, params.antiprompt.front(), false, true);
                        embd_inp.insert(embd_inp.end(), first_antiprompt.begin(), first_antiprompt.end());
                        is_antiprompt = true;
                    }

                    if (params.enable_chat_template) {
                        chat_add_and_format("assistant", assistant_ss.str());
                    }
                    is_interacting = true;
                    LOG("\n");
                }
            }

            // in strict mode, n_decode controls the number of tokens generated per user input
            if (params.strict_limit_length < n_past - embd_inp.size() && generation_started && params.strict_limit) {
                LOG_DBG("reached generation limit of %d tokens\n", params.strict_limit_length);
                is_interacting = true;
            }

            if (params.conversation_mode && !waiting_for_first_input) {
                if (!prompt.empty()) {
                    prompt.clear();
                    is_interacting = false;
                }
            }

            if ((n_past > 0 || waiting_for_first_input) && is_interacting) {
// -------------------------------
                // Print inference time for previous question
                if (inference_started) {
                    auto inference_end_time = std::chrono::steady_clock::now();
                    auto inference_duration = std::chrono::duration_cast<std::chrono::milliseconds>(inference_end_time - inference_start_time).count();
                    // LOG_INF("Inference time for previous question: %lld ms\n", inference_duration);
                    common_perf_print(ctx, smpl);
                    if(output_path_infer!="/inference_stats.csv"){ // deprecated in future
                        llama_perf_context_print_custom(ctx, output_path_infer, start_sys_time, ig);
                    }
                    if (csv_load && output_path_load != "/inference_load.csv") {
                        llama_op_load_profile_print_custom(output_path_load, current_run_id, start_sys_time, csv_op_load, csv_op_load_breakdown);
                    }
                    if (sched_trace) {
                        ggml_backend_sched_trace_flush();
                    }

                    if (confidence_query_active) {
                        const bool ended_with_eog = !confidence_token_ids.empty() &&
                            llama_vocab_is_eog(vocab, common_sampler_last(smpl));
                        write_confidence_query_result(
                            confidence_current_output_dir,
                            current_question_index,
                            current_candidate_index,
                            current_candidate_seed,
                            confidence_prompt,
                            confidence_answer,
                            confidence_token_ids,
                            confidence_token_logprobs,
                            confidence_sum_logprob,
                            confidence_score_valid,
                            ended_with_eog);
                        confidence_query_active = false;
                    }

                    append_query_major_event(
                        query_major_event_path,
                        "end",
                        current_run_id,
                        current_question_index,
                        current_candidate_index,
                        current_candidate_seed);

                    //check_hardware(device_name);
                    // common_sampler_free(smpl);
                    inference_started = false;
                }
// -------------------------------
                LOG_DBG("waiting for user input\n");

                if (params.conversation_mode) {
                    LOG("\n> ");
                }

                if (params.input_prefix_bos) {
                    LOG_DBG("adding input prefix BOS token\n");
                    embd_inp.push_back(llama_vocab_bos(vocab));
                }

                std::string buffer;
                if (!params.input_prefix.empty() && !params.conversation_mode) {
                    LOG_DBG("appending input prefix: '%s'\n", params.input_prefix.c_str());
                    LOG("%s", params.input_prefix.c_str());
                }

                // color user input only
                console::set_display(DISPLAY_TYPE_USER_INPUT);
                display = params.display_prompt;

// ------------------------------------------------
                // seamless user-input/json-query mode 
                if (json_questions.size() == 0){
                    // 1. user-input mode
                    // !! not supported !!
                    std::string line;
                    bool another_line = true;
                    do {
                        another_line = console::readline(line, params.multiline_input);
                        buffer += line;
                    } while (another_line);
                } else {
                    const bool has_next_candidate =
                        current_question_index > 0 && current_candidate_index < query_major_samples;
                    const bool has_next_question = current_question_index < max_query_num;

                    if (!has_next_candidate && !has_next_question) {
                        LOG_INF("Completed %zu queries x %zu candidates from %s. Exiting interactive mode.\n",
                                max_query_num, query_major_samples, json_path.c_str());
                        break;
                    }

                    // Query-major order:
                    // Q1-C1, Q1-C2, ... Q1-CN, Q2-C1, ...
                    if (current_question_index == 0 || current_candidate_index >= query_major_samples) {
                        current_question_index += 1;
                        current_candidate_index = 1;
                    } else {
                        current_candidate_index += 1;
                    }

                    current_run_id =
                        (current_question_index - 1) * query_major_samples + current_candidate_index;
                    current_candidate_seed = query_major_base_seed +
                        static_cast<uint32_t>(current_candidate_index - 1);

                    if (query_major_samples > 1) {
                        smpl = query_major_samplers[current_candidate_index - 1].get();
                    } else {
                        smpl = llama_init->sampler(0);
                    }
                    confidence_current_output_dir = candidate_output_dir(
                        confidence_output_dir,
                        current_candidate_index,
                        current_candidate_seed,
                        query_major_samples);

                    // 2. json-query mode
                    // Use the current question until all of its candidates are done.
                    // TODO: apply seamless think mode only Qwen3.
                    auto tmp = json_questions[current_question_index-1]; // only json requires -1
                    buffer = tmp;

                    confidence_prompt = tmp;
                    confidence_answer.clear();
                    confidence_token_ids.clear();
                    confidence_token_logprobs.clear();
                    confidence_sum_logprob = 0.0;
                    confidence_score_valid = true;
                    confidence_query_active = candidate_capture;

                    // Isolate candidates while retaining the loaded model weights.
                    ctx_kv_cache_clear(ctx);
                    embd_inp.clear();
                    llama_perf_context_reset(ctx);
                    if (ig->backend_compute_profile) {
                        ggml_backend_sched_profile_reset();
                    }
                    if (sched_trace) {
                        ggml_backend_sched_trace_reset();
                        ggml_backend_sched_trace_set_query_id((int) current_run_id);
                    }
                    if (csv_load) {
                        ggml_backend_op_load_profile_reset();
                    }
                    n_past = 0; n_consumed = 0; waiting_for_first_input = true;
                    common_sampler_reset(smpl);
                    n_session_consumed = 0;

                    // Do not let a previous query/candidate enter the next chat
                    // template after its KV cache has been cleared.
                    if (params.conversation_mode && params.enable_chat_template) {
                        chat_msgs.clear();
                        if (!params.system_prompt.empty()) {
                            chat_add_and_format("system", params.system_prompt);
                        }
                    }
                    prompt.clear();
                    assistant_ss.str("");
                    assistant_ss.clear();
                    input_tokens.clear();
                    output_tokens.clear();
                    output_ss.str("");
                    output_ss.clear();
                    need_insert_eot = false;

                    // reset dvfs will be not called after query finished
                    prefill_active = false;
                    decode_active = false;
                    generation_started = false;

                    n_remain = params.n_predict;
                    ga_i = 0;
                    is_antiprompt = false;

                    // logger info
                    LOG_INF("[query %zu/%zu, candidate %zu/%zu, seed %u] ",
                            current_question_index,
                            max_query_num,
                            current_candidate_index,
                            query_major_samples,
                            current_candidate_seed);
                    // LOG_INF("Using question from file: %s\n", buffer.c_str());
                    LOG("%s\n", tmp.c_str());

                    // Record the begining time of inference for a new question
                    inference_start_time = std::chrono::steady_clock::now();
                    inference_started = true;
                    append_query_major_event(
                        query_major_event_path,
                        "start",
                        current_run_id,
                        current_question_index,
                        current_candidate_index,
                        current_candidate_seed);
                }
// ------------------------------------------------

                // done taking input, reset color
                console::set_display(DISPLAY_TYPE_RESET);
                display = true;

                if (buffer.empty()) { // Ctrl+D on empty line exits
                    LOG("EOF by user\n");
                    break;
                }

                if (buffer.back() == '\n') {
                    // Implement #587:
                    // If the user wants the text to end in a newline,
                    // this should be accomplished by explicitly adding a newline by using \ followed by return,
                    // then returning control by pressing return again.
                    buffer.pop_back();
                }

                if (buffer.empty()) { // Enter key on empty line lets the user pass control back
                    LOG_DBG("empty line, passing control back\n");
                } else { // Add tokens to embd only if the input buffer is non-empty
                    // append input suffix if any
                    if (!params.input_suffix.empty() && !params.conversation_mode) {
                        LOG_DBG("appending input suffix: '%s'\n", params.input_suffix.c_str());
                        LOG("%s", params.input_suffix.c_str());
                    }

                    LOG_DBG("buffer: '%s'\n", buffer.c_str());

                    const size_t original_size = embd_inp.size();

                    if (params.escape) {
                        string_process_escapes(buffer);
                    }

                    bool format_chat = params.conversation_mode && params.enable_chat_template;
                    std::string user_inp = format_chat
                        ? chat_add_and_format("user", std::move(buffer))
                        : std::move(buffer);
                    // TODO: one inconvenient of current chat template implementation is that we can't distinguish between user input and special tokens (prefix/postfix)
                    const auto line_pfx = common_tokenize(ctx, params.input_prefix, false, true);
                    const auto line_inp = common_tokenize(ctx, user_inp,            false, format_chat);
                    const auto line_sfx = common_tokenize(ctx, params.input_suffix, false, true);

                    LOG_DBG("input tokens: %s\n", string_from(ctx, line_inp).c_str());

                    // if user stop generation mid-way, we must add EOT to finish model's last response
                    if (need_insert_eot && format_chat) {
                        llama_token eot = llama_vocab_eot(vocab);
                        embd_inp.push_back(eot == LLAMA_TOKEN_NULL ? llama_vocab_eos(vocab) : eot);
                        need_insert_eot = false;
                    }

                    embd_inp.insert(embd_inp.end(), line_pfx.begin(), line_pfx.end());
                    embd_inp.insert(embd_inp.end(), line_inp.begin(), line_inp.end());
                    embd_inp.insert(embd_inp.end(), line_sfx.begin(), line_sfx.end());

                    if (params.verbose_prompt) {
                        LOG_INF("%s: number of tokens in prompt = %zu\n", __func__, embd_inp.size() - original_size);
                    }

                    for (size_t i = original_size; i < embd_inp.size(); ++i) {
                        const llama_token token = embd_inp[i];
                        const std::string token_str = common_token_to_piece(ctx, token);
                        output_tokens.push_back(token);
                        output_ss << token_str;

                        if (params.verbose_prompt) {
                            LOG_INF("%6d -> '%s'\n", token, token_str.c_str());
                        }
                    }

                    // reset assistant message
                    assistant_ss.str("");

                    n_remain -= line_inp.size();
                    LOG_DBG("n_remain: %d\n", n_remain);
                }

                input_echo = false; // do not echo this again
            }

            if (n_past > 0 || waiting_for_first_input) {
                if (is_interacting) {
                    common_sampler_reset(smpl);
                }
                is_interacting = false;

                if (waiting_for_first_input && params.single_turn) {
                    params.interactive = false;
                    params.interactive_first = false;
                }
                waiting_for_first_input = false;
            }
        }

        // end of generation
        if (!embd.empty() && llama_vocab_is_eog(vocab, embd.back()) && !(params.interactive)) {
            LOG(" [end of text]\n");
            break;
        }

        // In interactive mode, respect the maximum number of tokens and drop back to user input when reached.
        // We skip this logic when n_predict == -1 (infinite) or -2 (stop at context size).
        if (params.interactive && n_remain <= 0 && params.n_predict >= 0) {
            n_remain = params.n_predict;
            is_interacting = true;
        }
    }
    
    #if IGNITE_USE_SYSTEM_DVFS
    if (record_thread.joinable()) {
        sigterm = true;
        record_thread.join();
    }
    #endif

    reset_dvfs();

    if (!path_session.empty() && params.prompt_cache_all && !params.prompt_cache_ro) {
        LOG("\n%s: saving final output to session file '%s'\n", __func__, path_session.c_str());
        llama_state_save_file(ctx, path_session.c_str(), session_tokens.data(), session_tokens.size());
    }

    LOG("\n\n");
    common_perf_print(ctx, smpl);
    if (sched_trace) {
        ggml_backend_sched_trace_flush();
    }

    llama_backend_free();

    ggml_threadpool_free_fn(threadpool);
    ggml_threadpool_free_fn(threadpool_batch);

    return 0;
}
