#!/usr/bin/env bash
# GenAI disclosure: Claude (Anthropic) generated this file. Brian Onieal reviewed it.
#
# Runs one piece of the experiment plan on a Linux GPU machine.
# Every piece can be rerun: training resumes from its last checkpoint,
# evaluation skips checkpoints that already have results, and a benchmark
# whose samples were saved completely is not sampled again.
#
#   bash scripts/run_plan.sh prepare         copy the saved probes and download the model
#   bash scripts/run_plan.sh timing          one step with thinking on, one with it off
#   bash scripts/run_plan.sh base            evaluate the untrained base model
#   bash scripts/run_plan.sh sdpo            Experiment 1 and the SDPO row of Experiment 2
#   bash scripts/run_plan.sh sdpo_kl         Experiment 2: KL penalty baseline
#   bash scripts/run_plan.sh sdpo_gram 1.0   Experiment 2: Gram anchoring at weight 1.0
#   bash scripts/run_plan.sh sdpo_gram 1.0 14
#                                            the same, anchoring hidden state 14 only
#                                            (run "sdpo_gram_w1.0_l14", loss.gram_layers=[14])
#   bash scripts/run_plan.sh inspect         raw vs input_norm features of the base model at
#                                            a few layers; run after base has written the
#                                            probes, on any free GPU, ~7 GB. Output also goes
#                                            to ${RUNS}/inspect_layers<suffix>.txt
#   bash scripts/run_plan.sh report          one table for every run
#
# Thinking-on runs: export THINKING=true ENGINE=vllm DIVERGENCE=jsd first.
# Run "base" first and alone: it samples and saves ${RUNS}/probes_think.json,
# which every later evaluation reuses. Then start the other pieces in
# parallel, one process per GPU, each with its own CUDA_VISIBLE_DEVICES=0..3.
# Afterwards, python -m gram_sdpo.analysis.budget_curve --run <run folder>
# --checkpoint base shows Acc@k at shorter response limits.
#
# Settings come from environment variables:
#   RUNS=runs            where runs are written
#   SEED=0               training and sampling seed. Any other value adds
#                        "_s<SEED>" to the run folder names, so a new seed
#                        never overwrites an earlier run.
#   DIVERGENCE=kl        divergence in the SDPO loss, kl or jsd. jsd adds
#                        "_jsd" to the run folder names.
#   THINKING=false       Qwen3 thinking mode for the real runs, true or false.
#                        true adds "_think" to the run folder names.
#   ENGINE=hf            what samples responses: hf (Hugging Face generate)
#                        or vllm. Use vllm with thinking on.
#   TRAIN_TOKENS         response tokens the loss sees (config value if unset)
#   ROLLOUT_BATCH=8      prompts per sampling call during training (hf only)
#   EVAL_BATCH=2         prompts per sampling call during evaluation (hf only)
#   SDPO_CHECKPOINTS     which checkpoints the sdpo piece evaluates
# Training only:
#   ROLLOUT_TOKENS       response limit while training. 16384 when
#                        THINKING=true, otherwise the config value. Training
#                        only. Use 20480 to match Kim et al. Run folder names
#                        don't include the cap, so train --resume refuses a
#                        run folder saved with another cap (--force
#                        overrides), and a timing test at another cap needs a
#                        fresh RUNS folder.
#   VLLM_MEM=0.5         share of GPU memory vLLM takes while training samples.
#                        We use 0.8 on the 48 GB cards with thinking on.
# Evaluation only (never passed to training):
#   EVAL_TOKENS          response limit while evaluating. 32768 when
#                        THINKING=true, otherwise the config value. An
#                        existing result made with another limit stops the
#                        evaluation with an error.
#   EVAL_VLLM_MEM=0.85   share of GPU memory vLLM takes while evaluating
#   EVAL_K               samples per problem (config value if unset)
# Inspect only:
#   INSPECT_PROBES=8     how many probes inspect_layers.py reads
#
# Gram distance is measured on fixed probe responses from the base model.
# Thinking-off runs use ${RUNS}/probes.json, copied from results/probes.json
# so they match the runs already in results/. Those probes were sampled with
# thinking off, so thinking-on runs use ${RUNS}/probes_think.json instead,
# which the first thinking-on evaluation samples and saves.
set -euo pipefail
# Overrides are passed as unquoted, word-split strings, and some contain
# brackets (loss.gram_layers=[14]). Turn off pathname expansion so a file
# whose name matches never replaces them.
set -f

RUNS="${RUNS:-runs}"
SEED="${SEED:-0}"
DIVERGENCE="${DIVERGENCE:-kl}"
THINKING="${THINKING:-false}"
ENGINE="${ENGINE:-hf}"
if [ "${THINKING}" != "true" ] && [ "${THINKING}" != "false" ]; then
    echo "THINKING must be exactly true or false, not '${THINKING}'." >&2
    exit 1
fi
if [ "${DIVERGENCE}" != "kl" ] && [ "${DIVERGENCE}" != "jsd" ]; then
    echo "DIVERGENCE must be kl or jsd, not '${DIVERGENCE}'." >&2
    exit 1
fi
SUFFIX=""
PROBES="${RUNS}/probes.json"
if [ "${THINKING}" = "true" ]; then
    SUFFIX="_think"
    PROBES="${RUNS}/probes_think.json"
fi
if [ "${DIVERGENCE}" != "kl" ]; then
    SUFFIX="${SUFFIX}_${DIVERGENCE}"
fi
if [ "${SEED}" != "0" ]; then
    SUFFIX="${SUFFIX}_s${SEED}"
fi
SHARED="rollout.batch_size=${ROLLOUT_BATCH:-8} eval.batch_size=${EVAL_BATCH:-2} \
train.save_every=5 train.seed=${SEED} eval.probe_file=${PROBES} \
model.enable_thinking=${THINKING} loss.divergence=${DIVERGENCE} \
inference.engine=${ENGINE}"
# TRAIN_TOKENS stays shared: evaluation uses it for the probes.
if [ -n "${TRAIN_TOKENS:-}" ]; then SHARED="${SHARED} loss.train_max_tokens=${TRAIN_TOKENS}"; fi
# Training gets its own rollout limit (16384 with thinking on) and a smaller
# vLLM share, because the training model shares the GPU with vLLM.
if [ "${THINKING}" = "true" ]; then ROLLOUT_TOKENS="${ROLLOUT_TOKENS:-16384}"; fi
TRAIN_ONLY="inference.gpu_memory_utilization=${VLLM_MEM:-0.5}"
if [ -n "${ROLLOUT_TOKENS:-}" ]; then TRAIN_ONLY="${TRAIN_ONLY} rollout.max_new_tokens=${ROLLOUT_TOKENS}"; fi
# Evaluation gets a longer response limit and most of the GPU for vLLM.
if [ "${THINKING}" = "true" ]; then EVAL_TOKENS="${EVAL_TOKENS:-32768}"; fi
EVAL_ONLY="inference.gpu_memory_utilization=${EVAL_VLLM_MEM:-0.85}"
if [ -n "${EVAL_TOKENS:-}" ]; then EVAL_ONLY="${EVAL_ONLY} eval.max_new_tokens=${EVAL_TOKENS}"; fi
if [ -n "${EVAL_K:-}" ]; then EVAL_ONLY="${EVAL_ONLY} eval.samples_per_problem=${EVAL_K}"; fi

ensure_probes() {
    # Reuse the saved probes so every run is measured on the same text. The
    # copy goes to a temporary name first, so jobs started together never
    # read a half-written file. When two jobs race, the loser's "mv -n" is
    # refused, which newer coreutils report as a failure, so that is allowed.
    mkdir -p "${RUNS}"
    if [ "${THINKING}" = "true" ]; then
        return 0
    fi
    if [ ! -f "${RUNS}/probes.json" ] && [ -f results/probes.json ]; then
        cp results/probes.json "${RUNS}/probes.json.tmp.$$"
        mv -n "${RUNS}/probes.json.tmp.$$" "${RUNS}/probes.json" 2>/dev/null || true
        rm -f "${RUNS}/probes.json.tmp.$$"
    fi
}

train_and_eval() {
    # $1 config, $2 run name, $3 checkpoints to evaluate, $4 extra overrides
    ensure_probes
    local settings="--override ${SHARED} train.output_dir=${RUNS}/$2${SUFFIX} ${4:-}"
    python -m gram_sdpo.training.train --config "$1" --resume ${settings} ${TRAIN_ONLY}
    python -m gram_sdpo.evaluation.evaluate --config "$1" --checkpoints $3 ${settings} ${EVAL_ONLY}
}

case "${1:-}" in
    prepare)
        ensure_probes
        python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-1.7B')"
        echo "Probes: ${PROBES}. Model downloaded."
        ;;
    base)
        # The base model for this seed, saved in the sdpo run folder.
        ensure_probes
        python -m gram_sdpo.evaluation.evaluate --config configs/sdpo.yaml --checkpoints base \
            --override ${SHARED} ${EVAL_ONLY} "train.output_dir=${RUNS}/sdpo${SUFFIX}"
        ;;
    timing)
        for mode in true false; do
            name="timing_${ENGINE}_thinking_$([ "${mode}" = true ] && echo on || echo off)"
            python -m gram_sdpo.training.train --config configs/colab_timing.yaml --override \
                ${SHARED} ${TRAIN_ONLY} "model.enable_thinking=${mode}" "train.output_dir=${RUNS}/${name}"
        done
        python -m gram_sdpo.analysis.timing --runs "${RUNS}" --plan configs/sdpo.yaml
        ;;
    sdpo)
        # Checkpoints are saved every 5 steps so a dropped run loses little.
        # Only these are evaluated, because each evaluation takes hours.
        train_and_eval configs/sdpo.yaml sdpo \
            "${SDPO_CHECKPOINTS:-base step-00020 step-00040 step-00060 step-00080 step-00100}"
        ;;
    sdpo_kl)
        train_and_eval configs/sdpo_kl.yaml sdpo_kl final
        ;;
    sdpo_gram)
        weight="${2:?give the Gram weight, for example: sdpo_gram 1.0}"
        if [ -z "${3:-}" ]; then
            train_and_eval configs/sdpo_gram.yaml "sdpo_gram_w${weight}" final "loss.gram_weight=${weight}"
        else
            layer="$3"
            if ! [[ "${layer}" =~ ^-?[0-9]+$ ]]; then
                echo "The Gram layer must be an integer hidden-state index, not '${layer}'." >&2
                exit 1
            fi
            train_and_eval configs/sdpo_gram.yaml "sdpo_gram_w${weight}_l${layer}" final \
                "loss.gram_weight=${weight} loss.gram_layers=[${layer}]"
        fi
        ;;
    inspect)
        ensure_probes
        if [ ! -f "${PROBES}" ]; then
            echo "No probe file at ${PROBES}. Start \"base\" first: it writes the probes" \
                "within minutes of starting, before any benchmark." >&2
            exit 1
        fi
        python scripts/inspect_layers.py --config configs/sdpo.yaml --probe-file "${PROBES}" \
            --probes "${INSPECT_PROBES:-8}" --layers 3 7 14 21 27 28 \
            --override "model.enable_thinking=${THINKING}" \
            | tee "${RUNS}/inspect_layers${SUFFIX}.txt"
        ;;
    report)
        python -m gram_sdpo.analysis.report --runs "${RUNS}"
        cat "${RUNS}/results.md"
        ;;
    *)
        sed -n '4,70p' "$0"
        exit 1
        ;;
esac
