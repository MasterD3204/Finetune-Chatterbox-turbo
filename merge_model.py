import os
import torch
import torch.nn as nn
import types
import numpy as np
from pathlib import Path
from transformers.pytorch_utils import Conv1D
from chatterbox.tts_turbo import ChatterboxTurboTTS
from safetensors.torch import save_file, load_file


class LoRALayer(nn.Module):
    def __init__(self, in_features, out_features, rank=16, alpha=32, dropout=0.1):
        super().__init__()
        self.rank = rank
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.randn(rank, in_features) / np.sqrt(rank))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        return (self.dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.scaling


def merge_lora_and_save_safetensors(checkpoint_path, output_dir, device="cuda"):
    """
    Merge LoRA weights vào base model và save thành safetensors
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Load model gốc
    print("📦 Loading base model...")
    model = ChatterboxTurboTTS.from_pretrained(device=device)
    
    # 2. Load checkpoint
    print(f"📂 Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    
    # 3. Update text_emb và text_head
    # model.t3.text_emb.weight.data.copy_(ckpt["text_emb"].to(device))
    # model.t3.text_head.weight.data.copy_(ckpt["text_head"].to(device))
    # print(f"✅ Updated text_emb: {model.t3.text_emb.weight.shape}")
    # print(f"✅ Updated text_head: {model.t3.text_head.weight.shape}")
    
    # 4. Merge LoRA vào base weights
    print("🔀 Merging LoRA into base weights...")
    
    lora_info = ckpt["lora"]
    merged_count = 0
    
    for name, module in model.t3.tfmr.named_modules():
        if name not in lora_info:
            continue
            
        lora_data = lora_info[name]
        lora_A = lora_data["lora_A"].to(device)
        lora_B = lora_data["lora_B"].to(device)
        scaling = lora_data["scaling"]
        
        delta_weight = (lora_B @ lora_A) * scaling
        
        is_conv1d = isinstance(module, Conv1D)
        
        if is_conv1d:
            module.weight.data += delta_weight.T
            print(f"  ✅ Merged {name} (Conv1D): {module.weight.shape}")
        elif isinstance(module, nn.Linear):
            module.weight.data += delta_weight
            print(f"  ✅ Merged {name} (Linear): {module.weight.shape}")
        
        merged_count += 1
    
    print(f"✅ Merged {merged_count} LoRA layers")
    
    # 5. Save merged model dạng safetensors
    print(f"💾 Saving merged model to: {output_dir}")
    
    # Convert state dict sang CPU và đổi key thành string hợp lệ
    t3_state_dict = {k: v.cpu().contiguous() for k, v in model.t3.state_dict().items()}
    
    save_file(t3_state_dict, output_dir / "t3_merged_emotion.safetensors")
    print(f"  ✅ Saved t3_merged_emotion.safetensors")
    
    print("✅ Done!")
    return model


def load_merged_model_safetensors(merged_dir, device="cuda"):
    """
    Load model đã merge từ safetensors
    """
    merged_dir = Path(merged_dir)
    
    # 1. Load base model
    model = ChatterboxTurboTTS.from_pretrained(device=device)
    
    # 2. Load merged T3 weights từ safetensors
    t3_state_dict = load_file(merged_dir / "t3_merged_emotion.safetensors", device=device)
    model.t3.load_state_dict(t3_state_dict)
    
    print(f"✅ Loaded merged model from {merged_dir}")
    model.t3.eval()
    return model


# ====== USAGE ======

if __name__ == "__main__":
    # 1. Merge và save (chạy 1 lần)
    # print("đang merge checkpoint")
    # merged_model = merge_lora_and_save_safetensors(
    #     checkpoint_path="/raid/voicebot/finetune_chatterbox/checkpoints_turbo_lora_emotion/final_checkpoint.pt",
    #     output_dir="/raid/voicebot/finetune_chatterbox/merged_model_emotion",
    #     device="cuda"
    # )
    # print("đã tạo xong checkpoint")
    # # 2. Test inference
    # import torchaudio as ta
    
    # text = "Em xin lỗi vì sự bất tiện này, chị có muốn thử lại không?"
    # wav = merged_model.generate(text, audio_prompt_path="/raid/voicebot/8.1.wav")
    # ta.save("test-merged-safetensors.wav", wav, merged_model.sr)
    # print("✅ Saved test-merged-safetensors.wav")
    
    # # ====== LẦN SAU CHỈ CẦN ======
    model = load_merged_model_safetensors("/raid/voicebot/finetune_chatterbox/merged_model_emotion")
    import torchaudio as ta
    
    text = "Sao mày có thể cẩu thả và vô trách nhiệm đến như vậy cơ chứ, tao rất thất vọng về mày!"
    wav = model.generate(text, audio_prompt_path="/raid/voicebot/Algieba_0.wav")
    ta.save("test-emotion-normal.wav", wav, model.sr)
    print("✅ Saved")