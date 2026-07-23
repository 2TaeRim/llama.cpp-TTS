#!/bin/sh
set -eu

ROOT_DIR="${1:-}"
GOLD_FILE="${2:-data/gsm8k_test_20_gold.jsonl}"

if [ -z "$ROOT_DIR" ] || [ ! -d "$ROOT_DIR" ]; then
    echo "[accuracy-error] Result directory not found: $ROOT_DIR" >&2
    echo "usage: $0 RESULT_DIR [GOLD_JSONL]" >&2
    exit 2
fi

if [ ! -f "$GOLD_FILE" ]; then
    echo "[accuracy-error] Gold file not found: $GOLD_FILE" >&2
    exit 2
fi

# Read the last numeric value appearing after the final #### marker.
# Examples handled:
#   #### 18
#   #### $18
#   #### <final numeric answer: 18>
#   #### 1,234.5
extract_final_number() {
    awk '
    {
        marker = index($0, "####")
        if (marker > 0) {
            text = substr($0, marker + 4)
            number = ""

            while (match(text, /-?[0-9][0-9,]*(\.[0-9]+)?/)) {
                number = substr(text, RSTART, RLENGTH)
                text = substr(text, RSTART + RLENGTH)
            }

            if (number != "") {
                result = number
            }
        }
    }
    END {
        gsub(/,/, "", result)
        if (result != "") {
            print result
        }
    }
    ' "$1"
}

extract_gold_answer() {
    awk -v wanted="$1" '
    {
        line = $0
        if (!match(line, /"query_id"[[:space:]]*:[[:space:]]*[0-9]+/)) {
            next
        }

        query_field = substr(line, RSTART, RLENGTH)
        sub(/^.*:/, "", query_field)
        gsub(/[[:space:]]/, "", query_field)

        if ((query_field + 0) != (wanted + 0)) {
            next
        }

        if (match(line, /"gold_answer"[[:space:]]*:[[:space:]]*"[^"]*"/)) {
            gold_field = substr(line, RSTART, RLENGTH)
            sub(/^[^:]*:[[:space:]]*"/, "", gold_field)
            sub(/"$/, "", gold_field)
            gsub(/,/, "", gold_field)
            gsub(/^[[:space:]]+|[[:space:]]+$/, "", gold_field)
            print gold_field
            exit
        }
    }
    ' "$GOLD_FILE"
}

numbers_equal() {
    awk -v predicted="$1" -v gold="$2" 'BEGIN { exit !((predicted + 0) == (gold + 0)) }'
}

ratio() {
    awk -v numerator="$1" -v denominator="$2" '
        BEGIN {
            if (denominator == 0) {
                print "0.000000"
            } else {
                printf "%.6f", numerator / denominator
            }
        }
    '
}

percent() {
    awk -v value="$1" 'BEGIN { printf "%.2f", value * 100 }'
}

DETAIL_PATH="$ROOT_DIR/accuracy_results.tsv"
CANDIDATE_DETAIL_PATH="$ROOT_DIR/candidate_accuracy_results.tsv"
SUMMARY_PATH="$ROOT_DIR/accuracy_summary.txt"

printf 'query_id\tgold_answer\tcandidate1_answer\tcandidate1_correct\tselected_candidate\tselected_answer\tselected_correct\toracle_correct\tcorrect_candidate_count\n' > "$DETAIL_PATH"
printf 'query_id\tcandidate_id\tcandidate_name\tseed\tpredicted_answer\tgold_answer\tcorrect\tselected\tavg_logprob\tconfidence\tanswer_file\n' > "$CANDIDATE_DETAIL_PATH"

TOTAL=0
SELECTED_CORRECT=0
CANDIDATE1_CORRECT=0
ORACLE_CORRECT=0
FOUND=0
NUM_CANDIDATES=0

for candidate_dir in "$ROOT_DIR"/candidate_*; do
    if [ -d "$candidate_dir" ]; then
        NUM_CANDIDATES=$((NUM_CANDIDATES + 1))
    fi
done

if [ "$NUM_CANDIDATES" -eq 0 ]; then
    echo "[accuracy-error] No candidate directories found under: $ROOT_DIR" >&2
    exit 3
fi

for answer_path in "$ROOT_DIR"/selected_answer_query_*.txt; do
    if [ ! -f "$answer_path" ]; then
        continue
    fi

    FOUND=1
    answer_name=$(basename "$answer_path")
    query_tag=${answer_name#selected_answer_query_}
    query_tag=${query_tag%.txt}
    query_id=$(awk -v value="$query_tag" 'BEGIN { printf "%d", value + 0 }')

    selected_answer=$(extract_final_number "$answer_path")
    gold=$(extract_gold_answer "$query_id")

    selected_candidate=""
    if [ -f "$ROOT_DIR/best_of_n_results.tsv" ]; then
        selected_candidate=$(awk -F '\t' -v query="$query_tag" 'NR > 1 && $1 == query { print $2; exit }' "$ROOT_DIR/best_of_n_results.tsv")
    fi

    selected_is_correct=0
    if [ -n "$selected_answer" ] && [ -n "$gold" ]; then
        if numbers_equal "$selected_answer" "$gold"; then
            selected_is_correct=1
        fi
    fi

    candidate1_answer=""
    candidate1_is_correct=0
    oracle_is_correct=0
    correct_candidate_count=0

    for candidate_dir in "$ROOT_DIR"/candidate_*; do
        if [ ! -d "$candidate_dir" ]; then
            continue
        fi

        candidate_name=$(basename "$candidate_dir")
        candidate_id=${candidate_name#candidate_}
        candidate_id=${candidate_id%%_seed_*}
        seed=${candidate_name##*_seed_}
        candidate_answer_path="$candidate_dir/answer_query_${query_tag}.txt"
        score_path="$candidate_dir/confidence_query_${query_tag}.score"

        candidate_answer=""
        if [ -f "$candidate_answer_path" ]; then
            candidate_answer=$(extract_final_number "$candidate_answer_path")
        fi

        candidate_is_correct=0
        if [ -n "$candidate_answer" ] && [ -n "$gold" ]; then
            if numbers_equal "$candidate_answer" "$gold"; then
                candidate_is_correct=1
            fi
        fi

        candidate_selected=0
        if [ "$candidate_name" = "$selected_candidate" ]; then
            candidate_selected=1
        fi

        avg_logprob=""
        confidence=""
        if [ -f "$score_path" ]; then
            avg_logprob=$(tr -d ' \t\r\n' < "$score_path")
            if [ -n "$avg_logprob" ]; then
                confidence=$(awk -v score="$avg_logprob" 'BEGIN { printf "%.12g", exp(score) }')
            fi
        fi

        if [ "$candidate_id" = "001" ]; then
            candidate1_answer="$candidate_answer"
            candidate1_is_correct="$candidate_is_correct"
        fi

        if [ "$candidate_is_correct" -eq 1 ]; then
            oracle_is_correct=1
            correct_candidate_count=$((correct_candidate_count + 1))
        fi

        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
            "$query_tag" \
            "$candidate_id" \
            "$candidate_name" \
            "$seed" \
            "${candidate_answer:-MISSING}" \
            "${gold:-MISSING}" \
            "$candidate_is_correct" \
            "$candidate_selected" \
            "${avg_logprob:-MISSING}" \
            "${confidence:-MISSING}" \
            "$candidate_answer_path" >> "$CANDIDATE_DETAIL_PATH"
    done

    TOTAL=$((TOTAL + 1))
    SELECTED_CORRECT=$((SELECTED_CORRECT + selected_is_correct))
    CANDIDATE1_CORRECT=$((CANDIDATE1_CORRECT + candidate1_is_correct))
    ORACLE_CORRECT=$((ORACLE_CORRECT + oracle_is_correct))

    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$query_tag" \
        "${gold:-MISSING}" \
        "${candidate1_answer:-MISSING}" \
        "$candidate1_is_correct" \
        "$selected_candidate" \
        "${selected_answer:-MISSING}" \
        "$selected_is_correct" \
        "$oracle_is_correct" \
        "$correct_candidate_count" >> "$DETAIL_PATH"

    echo "[accuracy] query=$query_tag candidate1=${candidate1_answer:-MISSING}/$candidate1_is_correct selected=${selected_answer:-MISSING}/$selected_is_correct gold=${gold:-MISSING} oracle=$oracle_is_correct"
done

if [ "$FOUND" -eq 0 ]; then
    echo "[accuracy-error] No selected_answer_query_*.txt files found under: $ROOT_DIR" >&2
    exit 3
fi

CANDIDATE1_ACCURACY=$(ratio "$CANDIDATE1_CORRECT" "$TOTAL")
SELECTED_ACCURACY=$(ratio "$SELECTED_CORRECT" "$TOTAL")
ORACLE_ACCURACY=$(ratio "$ORACLE_CORRECT" "$TOTAL")
SELECTION_SUCCESS_RATE=$(ratio "$SELECTED_CORRECT" "$ORACLE_CORRECT")
ORACLE_GAP=$(awk -v oracle="$ORACLE_ACCURACY" -v selected="$SELECTED_ACCURACY" 'BEGIN { printf "%.6f", oracle - selected }')

CANDIDATE1_ACCURACY_PERCENT=$(percent "$CANDIDATE1_ACCURACY")
SELECTED_ACCURACY_PERCENT=$(percent "$SELECTED_ACCURACY")
ORACLE_ACCURACY_PERCENT=$(percent "$ORACLE_ACCURACY")
SELECTION_SUCCESS_RATE_PERCENT=$(percent "$SELECTION_SUCCESS_RATE")
ORACLE_GAP_PERCENTAGE_POINTS=$(percent "$ORACLE_GAP")

{
    # Backward-compatible aliases: accuracy means Selected Accuracy.
    echo "total=$TOTAL"
    echo "correct=$SELECTED_CORRECT"
    echo "accuracy=$SELECTED_ACCURACY"
    echo "accuracy_percent=$SELECTED_ACCURACY_PERCENT"
    echo "total_queries=$TOTAL"
    echo "num_candidates=$NUM_CANDIDATES"
    echo "candidate1_correct=$CANDIDATE1_CORRECT"
    echo "candidate1_accuracy=$CANDIDATE1_ACCURACY"
    echo "candidate1_accuracy_percent=$CANDIDATE1_ACCURACY_PERCENT"
    echo "selected_correct=$SELECTED_CORRECT"
    echo "selected_accuracy=$SELECTED_ACCURACY"
    echo "selected_accuracy_percent=$SELECTED_ACCURACY_PERCENT"
    echo "oracle_correct=$ORACLE_CORRECT"
    echo "oracle_accuracy_at_n=$ORACLE_ACCURACY"
    echo "oracle_accuracy_at_n_percent=$ORACLE_ACCURACY_PERCENT"
    echo "selection_success_numerator=$SELECTED_CORRECT"
    echo "selection_success_denominator=$ORACLE_CORRECT"
    echo "selection_success_rate=$SELECTION_SUCCESS_RATE"
    echo "selection_success_rate_percent=$SELECTION_SUCCESS_RATE_PERCENT"
    echo "oracle_gap=$ORACLE_GAP"
    echo "oracle_gap_percentage_points=$ORACLE_GAP_PERCENTAGE_POINTS"

    for candidate_dir in "$ROOT_DIR"/candidate_*; do
        if [ ! -d "$candidate_dir" ]; then
            continue
        fi
        candidate_name=$(basename "$candidate_dir")
        candidate_id=${candidate_name#candidate_}
        candidate_id=${candidate_id%%_seed_*}
        candidate_correct=$(awk -F '\t' -v name="$candidate_name" 'NR > 1 && $3 == name { correct += $7 } END { print correct + 0 }' "$CANDIDATE_DETAIL_PATH")
        candidate_accuracy=$(ratio "$candidate_correct" "$TOTAL")
        candidate_accuracy_percent=$(percent "$candidate_accuracy")
        echo "candidate_${candidate_id}_correct=$candidate_correct"
        echo "candidate_${candidate_id}_accuracy=$candidate_accuracy"
        echo "candidate_${candidate_id}_accuracy_percent=$candidate_accuracy_percent"
    done

    echo "details=$DETAIL_PATH"
    echo "candidate_details=$CANDIDATE_DETAIL_PATH"
} > "$SUMMARY_PATH"

echo "[accuracy] summary: candidate1=${CANDIDATE1_ACCURACY_PERCENT}% selected=${SELECTED_ACCURACY_PERCENT}% oracle@${NUM_CANDIDATES}=${ORACLE_ACCURACY_PERCENT}% selection_success=${SELECTION_SUCCESS_RATE_PERCENT}% oracle_gap=${ORACLE_GAP_PERCENTAGE_POINTS}pp"
echo "[accuracy] details: $DETAIL_PATH"
echo "[accuracy] candidate_details: $CANDIDATE_DETAIL_PATH"
echo "[accuracy] summary_file: $SUMMARY_PATH"
