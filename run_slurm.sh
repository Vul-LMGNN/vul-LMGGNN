# Kích hoạt môi trường
conda activate /data2/inseclab/HuuNhien/vul-LMGGNN/venv

# Lệnh chạy chính không cần mở terminal
# Training
nohup python -u run.py \
 -t \
 -p "data/model/devign1.pt" \
 --model_train devign1 \
> devign1.log 2>&1 &

# Fine-tuning
nohup python -u fine_tune.py \
 --model_type graphcodebert \
 --input_name input-reveal \
> test-graphcodebert.log 2>&1 &

# Export features
nohup python -u run.py \
 --export_features \
 -p data/model/devign1.pt \
 -fo workspace/devign1.jsonlines \
> export-devign1.log 2>&1 &

# Kiểm tra tiến trình chạy
ps -ef | grep run.py