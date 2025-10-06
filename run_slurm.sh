# Kích hoạt môi trường
conda activate /data2/inseclab/HuuNhien/vul-LMGGNN/venv

# Lệnh chạy chính không cần mở terminal
nohup python -u run.py -t -m -p "data/model/lm-scratch.pt" > test-lm-scratch.txt 2>&1 &
nohup python -u run.py -t --use_vulat --model_type graphcodebert -p data/model/vulat-graphcodebert-sap-1.pt > vulat-graphcodebert-sap-1.log 2>&1 &
nohup python -u run.py --export_features --use_vulsat -p "data/model/vulsat.pt" > export-vulsat.log 2>&1 &
nohup python -u fine_tune.py --model_type graphcodebert > test-graphcodebert.log 2>&1 &
nohup python -u download.py > download.txt 2>&1 &

# Kiểm tra tiến trình chạy
ps -ef | grep run.py