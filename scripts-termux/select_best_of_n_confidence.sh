#!/bin/sh
set -eu

ROOT_DIR="${1:-}"
MODE="${2:-best-of-n}"

if [ -z "$ROOT_DIR" ] || [ ! -d "$ROOT_DIR" ]; then
    echo "[selector-error] Candidate root directory not found: $ROOT_DIR" >&2
    exit 2
fi

case "$MODE" in
    best-of-n|best_of_n|bon|BON)
        ;;
    *)
        echo "[selector-error] Confidence selector only supports best-of-n mode: $MODE" >&2
        exit 2
        ;;
esac

QUERY_SOURCE=""
for candidate_dir in "$ROOT_DIR"/candidate_*; do
    if [ -d "$candidate_dir" ]; then
        QUERY_SOURCE="$candidate_dir"
        break
    fi
done

if [ -z "$QUERY_SOURCE" ]; then
    echo "[selector-error] No candidate directories found under: $ROOT_DIR" >&2
    exit 3
fi

SUMMARY_PATH="$ROOT_DIR/best_of_n_results.tsv"
printf 'query_id\tselected_candidate\tavg_logprob\tconfidence\tanswer_file\n' > "$SUMMARY_PATH"

FOUND_QUERY=0
for source_score in "$QUERY_SOURCE"/confidence_query_*.score; do
    if [ ! -f "$source_score" ]; then
        continue
    fi

    FOUND_QUERY=1
    score_name=$(basename "$source_score")
    query_tag=${score_name#confidence_query_}
    query_tag=${query_tag%.score}

    best_score=""
    best_candidate=""

    for candidate_dir in "$ROOT_DIR"/candidate_*; do
        if [ ! -d "$candidate_dir" ]; then
            continue
        fi

        score_path="$candidate_dir/confidence_query_${query_tag}.score"
        answer_path="$candidate_dir/answer_query_${query_tag}.txt"

        if [ ! -f "$score_path" ] || [ ! -f "$answer_path" ]; then
            echo "[selector-warning] Missing score or answer for $(basename "$candidate_dir"), query $query_tag" >&2
            continue
        fi

        score=$(tr -d ' \t\r\n' < "$score_path")
        if [ -z "$score" ]; then
            echo "[selector-warning] Empty score: $score_path" >&2
            continue
        fi

        if [ -z "$best_score" ] || awk -v current="$score" -v best="$best_score" 'BEGIN { exit !(current > best) }'; then
            best_score="$score"
            best_candidate="$candidate_dir"
        fi
    done

    if [ -z "$best_candidate" ]; then
        echo "[selector-error] No valid candidate score for query $query_tag" >&2
        exit 4
    fi

    selected_answer="$ROOT_DIR/selected_answer_query_${query_tag}.txt"
    selected_metadata="$ROOT_DIR/selected_confidence_query_${query_tag}.json"
    cp "$best_candidate/answer_query_${query_tag}.txt" "$selected_answer"
    cp "$best_candidate/confidence_query_${query_tag}.json" "$selected_metadata"

    selected_name=$(basename "$best_candidate")
    confidence=$(awk -v score="$best_score" 'BEGIN { printf "%.12g", exp(score) }')

    printf '%s\t%s\t%s\t%s\t%s\n' \
        "$query_tag" \
        "$selected_name" \
        "$best_score" \
        "$confidence" \
        "$selected_answer" >> "$SUMMARY_PATH"

    echo "[selector] query=$query_tag selected=$selected_name avg_logprob=$best_score confidence=$confidence"
done

if [ "$FOUND_QUERY" -eq 0 ]; then
    echo "[selector-error] No confidence_query_*.score files found under: $ROOT_DIR" >&2
    exit 5
fi

echo "[selector] Summary: $SUMMARY_PATH"
