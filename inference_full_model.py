import os
import torch
from pathlib import Path
from chatterbox.tts_turbo import ChatterboxTurboTTS
from safetensors.torch import save_file, load_file


def convert_full_checkpoint_to_safetensors(checkpoint_path, output_dir, device="cuda"):
    """
    Convert full fine-tuned checkpoint sang safetensors để load nhanh hơn
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Load base model structure
    print("📦 Loading base model...")
    model = ChatterboxTurboTTS.from_pretrained(device=device)
    
    # 2. Load checkpoint
    print(f"📂 Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    
    # 3. Load full model weights
    model.t3.load_state_dict(ckpt["model_state_dict"])
    print("✅ Loaded full fine-tuned weights")
    
    # 4. Save dạng safetensors
    print(f"💾 Saving to: {output_dir}")
    t3_state_dict = {k: v.cpu().contiguous() for k, v in model.t3.state_dict().items()}
    save_file(t3_state_dict, output_dir / "t3_finetuned.safetensors")
    print("✅ Saved t3_finetuned.safetensors")
    
    return model


def load_finetuned_model_from_checkpoint(checkpoint_path, device="cuda"):
    """
    Load model trực tiếp từ .pt checkpoint để inference
    """
    # 1. Load base model
    print("📦 Loading base model...")
    model = ChatterboxTurboTTS.from_pretrained(device=device)
    
    # 2. Load fine-tuned weights
    print(f"📂 Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.t3.load_state_dict(ckpt["model_state_dict"])
    
    print("✅ Loaded fine-tuned model")
    model.t3.eval()
    return model


def load_finetuned_model_from_safetensors(merged_dir, device="cuda"):
    """
    Load model từ safetensors (nhanh hơn)
    """
    merged_dir = Path(merged_dir)
    
    # 1. Load base model
    model = ChatterboxTurboTTS.from_pretrained(device=device)
    
    # 2. Load fine-tuned weights
    t3_state_dict = load_file(merged_dir / "t3_finetuned.safetensors", device=device)
    model.t3.load_state_dict(t3_state_dict)
    
    print(f"✅ Loaded fine-tuned model from {merged_dir}")
    model.t3.eval()
    return model


# ====== USAGE ======

if __name__ == "__main__":
    import torchaudio as ta
    
    # ====== CÁCH 1: Load trực tiếp từ .pt (đơn giản nhất) ======
    model = load_finetuned_model_from_checkpoint(
        checkpoint_path="/raid/voicebot/finetune_chatterbox/checkpoints_turbo_fullfinetune/best_checkpoint.pt",
        device="cuda"
    )
    
    # Test inference
    text = "Tin thứ nhất ra mắt mi sa a va, Trợ lý số Toàn năng giải quyết mọi công việc cho ban lãnh đạo và nhân viên trong doanh nghiệp."
    wav = model.generate(text, audio_prompt_path="/raid/voicebot/8.1.wav")
    ta.save("test-full-finetuned.wav", wav, model.sr)
    print("✅ Saved test-full-finetuned.wav")
    
    
    # ====== CÁCH 2: Convert sang safetensors (chạy 1 lần) ======
    # model = convert_full_checkpoint_to_safetensors(
    #     checkpoint_path="/raid/voicebot/finetune_chatterbox/checkpoints_full/final_checkpoint.pt",
    #     output_dir="/raid/voicebot/finetune_chatterbox/finetuned_model",
    #     device="cuda"
    # )
    
    # ====== Lần sau chỉ cần load từ safetensors ======
    # model = load_finetuned_model_from_safetensors(
    #     "/raid/voicebot/finetune_chatterbox/finetuned_model",
    #     device="cuda"
    # )
