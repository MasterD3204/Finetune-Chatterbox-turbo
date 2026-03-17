import os
import random
import time
import threading
import types
import warnings
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict
from collections import deque
import glob
from datasets import load_dataset, concatenate_datasets, DatasetDict, Audio, VerificationMode
from tokenizers import Tokenizer
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import librosa
import numpy as np
from tqdm import tqdm
from safetensors.torch import load_file
from transformers import AutoTokenizer
from transformers.pytorch_utils import Conv1D  # Quan trọng cho GPT-2 LoRA

# Matplotlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# --- CHATTERBOX IMPORTS ---
# Giả sử bạn đã cài đặt chatterbox hoặc đặt code trong folder chatterbox
from chatterbox.tts_turbo import ChatterboxTurboTTS
from chatterbox.models.t3 import T3
from chatterbox.models.t3.modules.t3_config import T3Config
from chatterbox.models.t3.modules.cond_enc import T3Cond
from chatterbox.models.s3gen import S3GEN_SR, S3Gen
from chatterbox.models.s3tokenizer import S3_SR
from chatterbox.models.voice_encoder import VoiceEncoder
import torchaudio as ta
from chatterbox.tts import ChatterboxTTS
from chatterbox.tts_turbo import ChatterboxTurboTTS
from transformers.pytorch_utils import Conv1D  # Quan trọng cho GPT-2 LoRA
# model1 = ChatterboxTTS.from_pretrained(device="cuda")
# # In kiến trúc các module chính
# print("Kiến trúc model Chatterbox-base")
# print("=" * 50)
# print("VE (Voice Encoder):")
# print(model1.ve)

# print("=" * 50)
# print("T3 (Text-to-Token):")
# print(model1.t3)

# print("=" * 50)
# print("S3Gen (Token-to-Speech):")
# print(model1.s3gen)

# print("Kiến trúc model Chatterbox-turbo")
# model2 = ChatterboxTurboTTS.from_pretrained(device="cuda")
# print("load thành công")
# print("Kiến trúc model Chatterbox-base")
# print("=" * 50)
# print("VE (Voice Encoder):")
# print(model2.ve)

# print("=" * 50)
# print("T3 (Text-to-Token):")
# print(model2.t3)

# print("=" * 50)
# print("S3Gen (Token-to-Speech):")
# print(model2.s3gen)

import torchaudio as ta
import torch
from chatterbox.tts_turbo import ChatterboxTurboTTS
class LoRALayer(nn.Module):
    def __init__(self, in_features, out_features, rank=16, alpha=32, dropout=0.1):
        super().__init__()
        self.rank = rank
        self.scaling = alpha / rank
        # Init weights similar to standard LoRA
        self.lora_A = nn.Parameter(torch.randn(rank, in_features) / np.sqrt(rank))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # x shape: (Batch, Seq, In_Dim)
        # lora_A shape: (Rank, In_Dim)
        # lora_B shape: (Out_Dim, Rank)
        # Result: (Batch, Seq, Out_Dim)
        return (self.dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.scaling
def inject_lora_turbo(model, target_modules, rank, alpha, dropout):
    lora_layers = {}
    device = next(model.parameters()).device
    
    for name, module in model.named_modules():
        if any(t in name for t in target_modules):
            is_conv1d = isinstance(module, Conv1D)
            
            if is_conv1d:
                in_features = module.nx
                out_features = module.nf
            elif isinstance(module, nn.Linear):
                in_features = module.in_features
                out_features = module.out_features
            else:
                continue

            if in_features < rank or out_features < rank: 
                continue
            
            lora = LoRALayer(in_features, out_features, rank, alpha, dropout).to(device)
            module.add_module("lora_adapter", lora)
            lora_layers[name] = lora
            
            original_forward = module.forward
            
            # Forward khác nhau cho Conv1D vs Linear
            if is_conv1d:
                def new_forward(self, x, orig=original_forward):
                    # Conv1D: x @ weight + bias, weight shape (nx, nf)
                    return orig(x) + self.lora_adapter(x)
            else:
                def new_forward(self, x, orig=original_forward):
                    return orig(x) + self.lora_adapter(x)
            
            module.forward = types.MethodType(new_forward, module)
            
    return lora_layers


def load_and_merge_checkpoint(checkpoint_path, device="cuda"):
    """
    Load model gốc và merge với checkpoint đã train
    """
    # 1. Load model gốc
    model = ChatterboxTurboTTS.from_pretrained(device=device)
    
    # 2. Load checkpoint
    ckpt = torch.load(checkpoint_path, map_location=device)
    
    # # 3. Load text_emb và text_head
    # model.t3.text_emb.weight.data.copy_(ckpt["text_emb"].to(device))
    # model.t3.text_head.weight.data.copy_(ckpt["text_head"].to(device))
    # print(f"✅ Loaded text_emb: {model.t3.text_emb.weight.shape}")
    # print(f"✅ Loaded text_head: {model.t3.text_head.weight.shape}")
    
    # 4. Inject LoRA và load weights
    target_modules = ["c_attn", "c_proj", "c_fc"]
    lora_layers = inject_lora_turbo(
        model.t3.tfmr, 
        target_modules, 
        rank=ckpt["lora"][list(ckpt["lora"].keys())[0]]["rank"],  # Lấy rank từ checkpoint
        alpha=ckpt["lora"][list(ckpt["lora"].keys())[0]]["rank"] * 2,  # alpha = rank * 2
        dropout=0.0  # Inference không cần dropout
    )
    
    # 5. Load LoRA weights
    for name, layer in lora_layers.items():
        if name in ckpt["lora"]:
            layer.lora_A.data.copy_(ckpt["lora"][name]["lora_A"].to(device))
            layer.lora_B.data.copy_(ckpt["lora"][name]["lora_B"].to(device))
    print(f"✅ Loaded {len(lora_layers)} LoRA layers")
    
    model.t3.eval()
    return model, lora_layers
# Load the Turbo model
model, lora_layers = load_and_merge_checkpoint("/raid/voicebot/finetune_chatterbox/checkpoints_turbo_lora_emotion/final_emotion_checkpoint.pt")
# model = ChatterboxTurboTTS.from_pretrained(device="cuda")

# Generate with Paralinguistic Tags
# text = "[angry] Tôi đã cố gắng kiềm chế và giải thích cho anh hết lần này đến lần khác, nói rõ từng chi tiết để anh hiểu vấn đề nghiêm trọng đến mức nào, vậy mà anh vẫn thản nhiên bỏ ngoài tai, hành động như thể mọi chuyện chẳng liên quan gì đến mình."
# text = "[happy] Tôi cảm thấy thật hạnh phúc và biết ơn, như thể mọi nỗ lực trước đây cuối cùng cũng đã được đền đáp."
# Thêm sau dòng định nghĩa text, trước model.generate()
text = "[angry] Đây là lần thứ ba tôi phải gọi điện về vấn đề này, tại sao vẫn chưa được giải quyết?"
# # ====== CẮT AUDIO PROMPT CÒN 5S ======
# import tempfile

# audio_prompt_path = "/raid/voicebot/Autonoe.wav"
# ref_duration = 5.0  # 5 giây

# # Load audio
# ref_audio, ref_sr = ta.load(audio_prompt_path)

# # Tính số samples cần lấy
# ref_samples = int(ref_duration * ref_sr)

# # Cắt còn 5s (lấy từ đầu)
# if ref_audio.shape[1] > ref_samples:
#     ref_audio = ref_audio[:, :ref_samples]

# # Save ra file tạm
# with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
#     ta.save(tmp.name, ref_audio, ref_sr)
#     trimmed_audio_path = tmp.name
# # =====================================

# Generate với audio đã cắt
wav = model.generate(text, audio_prompt_path="/raid/voicebot/Autonoe.wav")

ta.save("test-angry3.wav", wav, model.sr)

# # Xóa file tạm (optional)
# os.remove(trimmed_audio_path)
