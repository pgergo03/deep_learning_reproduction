#!/usr/bin/env bash
# Reproduces Table 1 (EfficientNet-B0, CIFAR-10). Run from Standard/. Logs go to logs/.
set -e
SEED=${1:?Usage: $0 <seed>}
if ! [[ "$SEED" =~ ^[0-9]{1,10}$ ]] || (( 10#$SEED > 4294967295 )); then
  echo "Seed must be an integer between 0 and 4294967295" >&2
  exit 1
fi

cd "$(dirname "$0")"
P="../.venv/bin/python"
[ -x "$P" ] || { echo "Python virtual environment not found: $P" >&2; exit 1; }
P="$P -u"
J=${JOBS:-3}
if ! [[ "$J" =~ ^[1-9][0-9]*$ ]]; then
  echo "JOBS must be a positive integer" >&2
  exit 1
fi

export PYTHONHASHSEED="$SEED"
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
mkdir -p Models Results mult_adv CW_adv logs

# name | train flags | eval flags (bil_m = bil used in the model file name)
VARIANTS=(
  "std|--preproc 0|--preproc 0 --bil_m 10 --time std"
  "bil|--preproc 1 --bil 10 --noise 0|--preproc 1 --bil 10 --noise 0 --bil_m 10 --time bil"
  "noise|--preproc 1 --bil 0 --noise 0.032|--preproc 1 --bil 0 --noise 0.032 --bil_m 0 --time noise"
  "nb|--preproc 1|--preproc 1 --bil_m 10 --time nb"
  "bn|--preproc 1 --noise_first 0|--preproc 1 --noise_first 0 --bil_m 10 --time bn"
)

train=(); evals=()
for v in "${VARIANTS[@]}"; do
  IFS='|' read -r name tflags eflags <<< "$v"
  run_tag="${name}_seed_${SEED}"
  eflags="${eflags/--time $name/--time $run_tag}"
  ls Models/model_*_"$run_tag" >/dev/null 2>&1 || train+=("$P train.py $tflags --tag $run_tag --seed $SEED > logs/train_$run_tag.log 2>&1")
  evals+=("$P mult_adv.py $eflags --eps 0 0.03 --seed $SEED --run_tag $name > logs/mult_$run_tag.log 2>&1")
  evals+=("$P CW_adv.py $eflags --seed $SEED --run_tag $name > logs/cw_$run_tag.log 2>&1")
done

if (( ${#train[@]} )); then
  printf '%s\n' "${train[@]}" | xargs -P "$J" -I{} bash -c {}
fi
printf '%s\n' "${evals[@]}" | xargs -P "$J" -I{} bash -c {}
$P summarize_table1.py --seed "$SEED"
