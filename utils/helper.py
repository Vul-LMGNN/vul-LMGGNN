import subprocess


def get_best_gpu():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.total,memory.used,memory.free",
         "--format=csv,noheader,nounits"],
        stdout=subprocess.PIPE, text=True
    )
    gpus = []
    for line in result.stdout.strip().split("\n"):
        parts = line.split(",")
        idx, total, used, free = [int(p.strip()) for p in parts]
        print(f"GPU {idx}: total={total} MB, used={used} MB, free={free} MB")
        gpus.append({"id": idx, "total": total, "used": used, "free": free})
    best_gpu = max(gpus, key=lambda x: x["free"])
    print(f"Chọn GPU có nhiều VRAM trống nhất: {best_gpu['id']}")
    return best_gpu["id"]