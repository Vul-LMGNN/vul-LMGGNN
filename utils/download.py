from transformers import AutoTokenizer, AutoModel
import os

def download_model(model_name="microsoft/graphcodebert-base", save_dir="./models_cache/graphcodebert-base"):
    """
    Download a Hugging Face model (e.g. GraphCodeBERT) and save it locally.
    This script does NOT train or run inference.
    """
    os.makedirs(save_dir, exist_ok=True)

    print(f"🚀 Downloading model: {model_name}")
    print(f"📂 Saving to: {save_dir}")

    # Download tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.save_pretrained(save_dir)

    # Download model weights
    model = AutoModel.from_pretrained(model_name)
    model.save_pretrained(save_dir)

    print("✅ Download complete! Model cached locally.")
    print(f"Files saved under: {os.path.abspath(save_dir)}")

if __name__ == "__main__":
    # You can change to any HuggingFace model name if needed
    download_model("microsoft/graphcodebert-base", "./models_cache/graphcodebert")
