#!/bin/sh

#SBATCH -J bert_split
#SBATCH -o output_split.txt
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-gpu=40GB
#SBATCH --time=72:00:00

129,804,033

nvidia-smi --query-gpu=index,memory.total,memory.used,memory.free --format=csv,noheader,nounits

eval "$(conda shell.bash hook)"
conda activate /data2/inseclab/HuuNhien/vul-LMGGNN/venv

echo "GPU Slurm cấp cho job này là (theo Slurm mapping): $CUDA_VISIBLE_DEVICES"
echo "Thông tin tiến trình GPU hiện tại:"
nvidia-smi

nohup python -u run.py -t -m -p "data/model/collab-old.pt" --seed 42 > collab-old.log 2>&1 &
nohup python -u run.py -t --use_vulatlm -bf -p data/model/vulatlm.pt > vulatlm-fine-tuned.log 2>&1 &
nohup python -u run.py --export_features -m -p "data/model/collab-not-fine-tune2.pt" --seed 42 > collab-export-not-ft.log 2>&1 &
nohup python -u fine_tune.py > gcp-fine-tune-seed-42.log 2>&1 &

ps -ef | grep run.py
