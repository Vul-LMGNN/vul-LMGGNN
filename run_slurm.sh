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

nohup python -u run.py -t -m -bf -p "data/model/collab.pt" > output.log 2>&1 &
nohup python -u run.py -t --use_vulatlm -bf -p data/model/vulat.pt > vulat.log 2>&1 &
nohup python -u run.py --export_features -m -p "data/model/collab-not-fine-tune2.pt" > collab-export-not-ft.log 2>&1 &
nohup python -u fine_tune.py > gcp-test.log 2>&1 &

ps -ef | grep run.py



Training Epoch 1:   0%|          | 0/492 [00:00<?, ?it/s]gnn_enhanced_attn: mean = 0.0026630971115082502 std = 0.26415881514549255
gnn_q: mean = -0.002837756648659706 std = 0.1332198977470398
bert_enhanced_attn: mean = -0.013686412014067173 std = 0.3227494955062866
bert_q: mean = 0.0013146408600732684 std = 0.3333682119846344

Training Epoch 1:   0%|          | 0/492 [00:01<?, ?it/s, loss=0.729217]
Training Epoch 1:   0%|          | 1/492 [00:01<12:17,  1.50s/it, loss=0.729217]gnn_enhanced_attn: mean = -0.009866182692348957 std = 0.2846510410308838
gnn_q: mean = -0.0033443535212427378 std = 0.09996812045574188
bert_enhanced_attn: mean = -0.007210227660834789 std = 0.34089285135269165
bert_q: mean = 0.006073822733014822 std = 0.33587467670440674

Training Epoch 1:   0%|          | 1/492 [00:02<12:17,  1.50s/it, loss=1.562214]
Training Epoch 1:   0%|          | 2/492 [00:02<10:38,  1.30s/it, loss=1.562214]gnn_enhanced_attn: mean = -0.013061913661658764 std = 0.3264692723751068
gnn_q: mean = -0.0025334004312753677 std = 0.07360226660966873
bert_enhanced_attn: mean = -0.005116296000778675 std = 0.33954885601997375
bert_q: mean = 0.007242804393172264 std = 0.33851850032806396

Training Epoch 1:   0%|          | 2/492 [00:04<10:38,  1.30s/it, loss=2.390356]
Training Epoch 1:   1%|          | 3/492 [00:04<11:36,  1.42s/it, loss=2.390356]gnn_enhanced_attn: mean = -0.017740458250045776 std = 0.3626035749912262
gnn_q: mean = -0.0021285901311784983 std = 0.10410039871931076
bert_enhanced_attn: mean = -0.009352718479931355 std = 0.34902364015579224
bert_q: mean = 0.007133914157748222 std = 0.3482327461242676

Training Epoch 1:   1%|          | 3/492 [00:04<11:36,  1.42s/it, loss=3.380588]
Training Epoch 1:   1%|          | 4/492 [00:04<08:15,  1.02s/it, loss=3.380588]gnn_enhanced_attn: mean = -0.020762445405125618 std = 0.38103407621383667
gnn_q: mean = -0.004980362020432949 std = 0.17891915142536163
bert_enhanced_attn: mean = -0.008578769862651825 std = 0.3535260260105133
bert_q: mean = 0.00854034535586834 std = 0.3522154688835144

Training Epoch 1:   1%|          | 4/492 [00:05<08:15,  1.02s/it, loss=4.528949]
Training Epoch 1:   1%|          | 5/492 [00:05<06:23,  1.27it/s, loss=4.528949]gnn_enhanced_attn: mean = -0.021954113617539406 std = 0.41120490431785583
gnn_q: mean = -0.0034432995598763227 std = 0.11007455736398697
bert_enhanced_attn: mean = -0.009470283053815365 std = 0.3715915083885193
bert_q: mean = 0.010283914394676685 std = 0.3503947854042053

Training Epoch 1:   1%|          | 5/492 [00:05<06:23,  1.27it/s, loss=5.330470]
Training Epoch 1:   1%|          | 6/492 [00:05<05:42,  1.42it/s, loss=5.330470]gnn_enhanced_attn: mean = -0.023545878008008003 std = 0.44527846574783325
gnn_q: mean = -0.0029924465343356133 std = 0.1264110803604126
bert_enhanced_attn: mean = -0.00922263041138649 std = 0.39008840918540955
bert_q: mean = 0.010395212098956108 std = 0.3561202883720398

Training Epoch 1:   1%|          | 6/492 [00:06<05:42,  1.42it/s, loss=5.993654]
Training Epoch 1:   1%|▏         | 7/492 [00:06<05:14,  1.54it/s, loss=5.993654]gnn_enhanced_attn: mean = -0.02460172213613987 std = 0.47914254665374756
gnn_q: mean = -0.00439246091991663 std = 0.1553468108177185
bert_enhanced_attn: mean = -0.007603275123983622 std = 0.40474990010261536
bert_q: mean = 0.010736209340393543 std = 0.35699349641799927

Training Epoch 1:   1%|▏         | 7/492 [00:06<05:14,  1.54it/s, loss=6.722662]
Training Epoch 1:   2%|▏         | 8/492 [00:06<04:22,  1.84it/s, loss=6.722662]gnn_enhanced_attn: mean = -0.026251444593071938 std = 0.5086472034454346
gnn_q: mean = -0.005493324715644121 std = 0.16399914026260376
bert_enhanced_attn: mean = -0.00879194401204586 std = 0.40705037117004395
bert_q: mean = 0.01126655749976635 std = 0.3608555197715759

Training Epoch 1:   2%|▏         | 8/492 [00:08<04:22,  1.84it/s, loss=7.264096]
Training Epoch 1:   2%|▏         | 9/492 [00:08<09:02,  1.12s/it, loss=7.264096]gnn_enhanced_attn: mean = -0.02771255187690258 std = 0.5211537480354309
gnn_q: mean = -0.007274419069290161 std = 0.1789150983095169
bert_enhanced_attn: mean = -0.004849896766245365 std = 0.4186449944972992
bert_q: mean = 0.01052483357489109 std = 0.3623344302177429

Training Epoch 1:   2%|▏         | 9/492 [00:09<09:02,  1.12s/it, loss=8.032736]
Training Epoch 1:   2%|▏         | 10/492 [00:09<07:45,  1.03it/s, loss=8.032736]gnn_enhanced_attn: mean = -0.026464849710464478 std = 0.5306931138038635
gnn_q: mean = -0.004745117854326963 std = 0.12287149578332901
bert_enhanced_attn: mean = -0.00554053345695138 std = 0.43237048387527466
bert_q: mean = 0.011136905290186405 std = 0.3640355169773102

Training Epoch 1:   2%|▏         | 10/492 [00:10<07:45,  1.03it/s, loss=8.832473]
Training Epoch 1:   2%|▏         | 11/492 [00:10<07:09,  1.12it/s, loss=8.832473]gnn_enhanced_attn: mean = -0.028683753684163094 std = 0.5411595106124878
gnn_q: mean = -0.005154514219611883 std = 0.15268585085868835
bert_enhanced_attn: mean = -0.007831552065908909 std = 0.4317485988140106
bert_q: mean = 0.010330382734537125 std = 0.3633085787296295

Training Epoch 1:   2%|▏         | 11/492 [00:10<07:09,  1.12it/s, loss=9.623292]
Training Epoch 1:   2%|▏         | 12/492 [00:10<06:02,  1.33it/s, loss=9.623292]gnn_enhanced_attn: mean = -0.026757817715406418 std = 0.5531987547874451
gnn_q: mean = -0.005503728985786438 std = 0.15816301107406616