#!/bin/bash
# ============================================================================
# TCP 多变量时间序列预测 (多站对版本)
# 任务: 使用 TimeFilter 同时预测 3 组地面站对的 rtt, cwnd, rate
#
# 变量 (9 通道):
#   1170to1252_rtt/cwnd/rate, 1173to1241_rtt/cwnd/rate, 1174to1229_rtt/cwnd/rate
#
# 维度约束:
#   - seq_len 必须是 patch_len 的倍数
#   - seq_len * c_out 必须是 patch_len 的倍数
#   - c_out=9, patch_len=16 → seq_len ∈ {16,32,48,64,80,96,112,128,...}
# ============================================================================

set -e

export CUDA_VISIBLE_DEVICES=0

model_name=TimeFilter

common_args=(
  --task_name       long_term_forecast
  --is_training     1
  --root_path       ./data/
  --data_path       tcp_merged.csv
  --model           ${model_name}
  --data            custom
  --features        M
  --target          1170to1252_rtt
  --freq            s
  --enc_in          9
  --dec_in          9
  --c_out           9
  --e_layers        2
  --d_layers        1
  --d_model         128
  --d_ff            256
  --n_heads         4
  --dropout         0.1
  --patch_len       16
  --alpha           0.1
  --top_p           0.5
  --pos             1
  --embed           fixed
  --use_norm        1
  --learning_rate   0.0001
  --batch_size      16
  --train_epochs    10
  --patience        3
  --loss            MSE
  --lradj           cosine
  --itr             1
  --des             TCP_Experiment
)

# ====================================================================
# 实验 1: seq_len=96, 多组 pred_len
# ====================================================================
seq_len=96
label_len=48

echo "========================================="
echo "  实验 1: seq_len=$seq_len, label_len=$label_len"
echo "========================================="

for pred_len in 16 32 48 96; do
  echo ""
  echo ">>> pred_len=$pred_len"
  python -u run.py \
    "${common_args[@]}" \
    --model_id  "TCP_3pairs_${seq_len}_${pred_len}" \
    --seq_len   $seq_len \
    --label_len $label_len \
    --pred_len  $pred_len
done

# ====================================================================
# 实验 2: seq_len=192
# ====================================================================
seq_len=192
label_len=96

echo ""
echo "========================================="
echo "  实验 2: seq_len=$seq_len"
echo "========================================="

for pred_len in 32 48 96; do
  echo ""
  echo ">>> pred_len=$pred_len"
  python -u run.py \
    "${common_args[@]}" \
    --model_id  "TCP_3pairs_${seq_len}_${pred_len}" \
    --seq_len   $seq_len \
    --label_len $label_len \
    --pred_len  $pred_len
done

echo ""
echo "全部实验完成!"
