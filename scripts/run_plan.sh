#!/usr/bin/env bash
# GenAI disclosure: Claude (Anthropic) generated this file. Brian Onieal reviewed it.
#
# Runs one piece of the experiment plan on a single-GPU Linux machine.
# Every piece can be rerun: training resumes from its last checkpoint and
# evaluation skips checkpoints that already have results.
#
#   bash scripts/run_plan.sh prepare         copy the saved probes and download the model
#   bash scripts/run_plan.sh timing          one step with thinking on, one with it off
#   bash scripts/run_plan.sh base            evaluate the untrained base model
#   bash scripts/run_plan.sh sdpo            Experiment 1 and the SDPO row of Experiment 2
#   bash scripts/run_plan.sh sdpo_kl         Experiment 2: KL penalty baseline
#   bash scripts/run_plan.sh sdpo_gram 1.0   Experiment 2: Gram anchoring at weight 1.0
#   bash scripts/run_plan.sh report          one table for every run
#
# Settings come from environment variables:
#   RUNS=runs            where runs are written
#   SEED=0               training and sampling seed. Any other value adds
#                        "_s<SEED>" to the run folder names, so a new seed
#                        never overwrites an earlier run.
#   DIVERGENCE=kl        divergence in the SDPO loss, kl or jsd. jsd adds
#                        "_jsd" to the run folder names.
#   THINKING=false       Qwen3 thinking mode for the real runs
#   ROLLOUT_BATCH=8      prompts per sampling call during training
#   EVAL_BATCH=2         prompts per sampling call during evaluation
#   SDPO_CHECKPOINTS     which checkpoints the sdpo piece evaluates
#
# Gram distance is measured on the probes in ${RUNS}/probes.json. Every piece
# copies results/probes.json there first if the file is missing, so new runs
# are measured on the same probes as the runs already in results/.
set -euo pipefail

RUNS="${RUNS:-runs}"
SEED="${SEED:-0}"
DIVERGENCE="${DIVERGENCE:-kl}"
THINKING="${THINKING:-false}"
SUFFIX=""
if [ "${DIVERGENCE}" != "kl" ]; then
    SUFFIX="${SUFFIX}_${DIVERGENCE}"
fi
if [ "${SEED}" != "0" ]; then
    SUFFIX="${SUFFIX}_s${SEED}"
fi
SHARED="rollout.batch_size=${ROLLOUT_BATCH:-8} eval.batch_size=${EVAL_BATCH:-2} \
train.save_every=5 train.seed=${SEED} eval.probe_file=${RUNS}/probes.json \
model.enable_thinking=${THINKING} loss.divergence=${DIVERGENCE}"

ensure_probes() {
    # Reuse the saved probes so every run is measured on the same text. The
    # copy goes to a temporary name first, so jobs started together never
    # read a half-written file. When two jobs race, the loser's "mv -n" is
    # refused, which newer coreutils report as a failure, so that is allowed.
    mkdir -p "${RUNS}"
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
    python -m gram_sdpo.training.train --config "$1" --resume ${settings}
    python -m gram_sdpo.evaluation.evaluate --config "$1" --checkpoints $3 ${settings}
}

case "${1:-}" in
    prepare)
        ensure_probes
        python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-1.7B')"
        echo "Probes: ${RUNS}/probes.json. Model downloaded."
        ;;
    base)
        # The base model for this seed, saved in the sdpo run folder.
        ensure_probes
        python -m gram_sdpo.evaluation.evaluate --config configs/sdpo.yaml --checkpoints base \
            --override ${SHARED} "train.output_dir=${RUNS}/sdpo${SUFFIX}"
        ;;
    timing)
        for mode in true false; do
            name="timing_thinking_$([ "${mode}" = true ] && echo on || echo off)"
            python -m gram_sdpo.training.train --config configs/colab_timing.yaml --override \
                "rollout.batch_size=${ROLLOUT_BATCH:-8}" "model.enable_thinking=${mode}" \
                "train.output_dir=${RUNS}/${name}"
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
        train_and_eval configs/sdpo_gram.yaml "sdpo_gram_w${weight}" final "loss.gram_weight=${weight}"
        ;;
    report)
        python -m gram_sdpo.analysis.report --runs "${RUNS}"
        cat "${RUNS}/results.md"
        ;;
    *)
        sed -n '4,29p' "$0"
        exit 1
        ;;
esac
