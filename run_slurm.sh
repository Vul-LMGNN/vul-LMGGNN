#!/bin/sh

#SBATCH -J bert_split
#SBATCH -o output_split.txt
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-gpu=40GB
#SBATCH --time=72:00:00

nvidia-smi --query-gpu=index,memory.total,memory.used,memory.free --format=csv,noheader,nounits

eval "$(conda shell.bash hook)"

# Kích hoạt môi trường
conda activate /data2/inseclab/HuuNhien/vul-LMGGNN/venv

echo "GPU Slurm cấp cho job này là (theo Slurm mapping): $CUDA_VISIBLE_DEVICES"
echo "Thông tin tiến trình GPU hiện tại:"
nvidia-smi

# Lệnh chạy chính không cần mở terminal
nohup python -u run.py -t -m -p "data/model/lm-scratch.pt" > test-lm-scratch.txt 2>&1 &
nohup python -u run.py -t --use_vulat --model_type codebert -p data/model/vulat-cb.pt > test-vulat-cb.log 2>&1 &
nohup python -u run.py --export_features --use_vulsat -p "data/model/vulsat.pt" > export-vulsat.log 2>&1 &
nohup python -u fine_tune.py --model_type graphcodebert > test-graphcodebert.log 2>&1 &
nohup python -u download.py > download.txt 2>&1 &

# Kiểm tra tiến trình chạy
ps -ef | grep run.py