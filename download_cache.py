from transformers import AutoModel, AutoTokenizer
import os

# Danh sách các model bạn muốn sử dụng trong dự án
MODELS_TO_DOWNLOAD = {
    # "codet5p-220m": "Salesforce/codet5p-220m",
    # "codet5p-770m": "Salesforce/codet5p-770m",
    # "graphcodebert": "microsoft/graphcodebert-base"
    "codebert": "microsoft/codebert-base",
}

# Thư mục gốc để lưu tất cả các model
SAVE_DIRECTORY_ROOT = "./models_cache"

for model_key, model_hub_id in MODELS_TO_DOWNLOAD.items():
    print(f"--- Downloading {model_hub_id} ---")
    
    # Tạo đường dẫn lưu trữ cụ thể cho model này
    save_path = os.path.join(SAVE_DIRECTORY_ROOT, model_key)
    os.makedirs(save_path, exist_ok=True)
    
    # Tải model và tokenizer từ Hub
    model = AutoModel.from_pretrained(model_hub_id)
    tokenizer = AutoTokenizer.from_pretrained(model_hub_id)
    
    # Lưu chúng vào thư mục cục bộ
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    
    print(f"✅ Saved {model_hub_id} to {save_path}")