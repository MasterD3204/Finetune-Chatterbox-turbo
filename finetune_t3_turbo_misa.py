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

# --- CONFIGURATION ---

CHECKPOINT_SOURCE = "/raid/voicebot/finetune_chatterbox/chatterbox-turbo" # Đường dẫn chứa model gốc (đã resize vocab hoặc gốc)
CHECKPOINT_DIR = "checkpoints_turbo_lora_misa"

# Training Hyperparams
BATCH_SIZE = 16
EPOCHS = 5
LEARNING_RATE = 1e-5 # Turbo (GPT2) thường chịu được LR cao hơn Llama một chút
LORA_RANK = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05
GRADIENT_ACCUMULATION_STEPS = 1
SAVE_EVERY_N_STEPS = 500
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --- CONFIGURATION (thêm) ---
PARQUET_DIR = "/raid/voicebot/misa_dataset/data"  # Thay bằng đường dẫn thực
TEXT_COLUMN = "text"  # Tên cột text trong parquet
AUDIO_COLUMN = "audio"  # Tên cột audio trong parquet


# --- CONFIGURATION ---
# SPEAKER_COLUMN_MAPPING = {
#     'data': {'audio': 'audio', 'speaker_id': 'speaker', 'text': 'text'},
#     'dataset_batch': {'audio': 'audio', 'speaker_id': 'speaker', 'text': 'text'},
#     'dolly': {'audio': 'audio', 'speaker_id': 'channel', 'text': 'text'}, 
#     'phoaudio': {'audio': 'audio', 'speaker_id': 'speaker', 'text': 'text'},
#     'train': {'audio': 'audio', 'speaker_id': 'voice_id', 'text': 'text'},
# }
SPEAKER_COLUMN_MAPPING = { 'batch': {'audio':'audio', 'speaker_id':'speaker', 'text':'text'}}

REF_AUDIO_DURATION = 5.0  # 5s cho ref audio
REF_SAMPLES_16K = int(REF_AUDIO_DURATION * S3_SR)  # 80000 samples


def get_dataset_prefix(filename: str) -> str:
    """Lấy prefix của file để map với column mapping"""
    basename = os.path.basename(filename)
    for prefix in SPEAKER_COLUMN_MAPPING.keys():
        if basename.startswith(prefix):
            return prefix
    return None


def load_parquet_datasets(parquet_dir: str, text_col: str, audio_col: str, cache_dir: str = None):
    """Load và merge tất cả parquet files từ thư mục dataset với speaker_id."""
    
    parquet_files = sorted(glob.glob(f"{parquet_dir}/*.parquet"))
    if not parquet_files:
        raise ValueError(f"No parquet files found in {parquet_dir}")
    
    print(f"📂 Found {len(parquet_files)} parquet files")
    
    datasets_list = []
    for f in tqdm(parquet_files, desc="Loading parquet files"):
        try:
            ds = load_dataset(
                "parquet", 
                data_files=f, 
                split="train",
                cache_dir="/raid/voicebot/cache/datasets",
            )
            
            # Xác định prefix và column mapping
            prefix = get_dataset_prefix(f)
            if prefix is None:
                print(f"⚠️ Skip {f}: unknown prefix, cannot map columns")
                continue
            
            col_map = SPEAKER_COLUMN_MAPPING[prefix]
            original_speaker_col = col_map['speaker_id']
            original_audio_col = col_map.get('audio', audio_col)
            original_text_col = col_map.get('text', text_col)
            
            # Check required columns
            required = [original_text_col, original_audio_col, original_speaker_col]
            missing = [c for c in required if c not in ds.column_names]
            if missing:
                print(f"⚠️ Skip {f}: missing columns {missing}")
                continue
            
            # Select và rename columns
            ds = ds.select_columns(required)
            
            # Rename columns về chuẩn
            if original_audio_col != audio_col:
                ds = ds.rename_column(original_audio_col, audio_col)
            if original_text_col != text_col:
                ds = ds.rename_column(original_text_col, text_col)
            if original_speaker_col != 'speaker_id':
                ds = ds.rename_column(original_speaker_col, 'speaker_id')
            
            # Thêm prefix vào speaker_id để tránh trùng giữa các dataset
            def add_prefix_to_speaker(example):
                example['speaker_id'] = f"{prefix}_{example['speaker_id']}"
                return example
            
            ds = ds.map(add_prefix_to_speaker, num_proc=4)
            
            # Cast audio về cùng format
            ds = ds.cast_column(audio_col, Audio(sampling_rate=24000, decode=False))
            
            datasets_list.append(ds)
            print(f"✅ Loaded {f}: {len(ds)} samples, speaker_col: {original_speaker_col} -> speaker_id")
            
        except Exception as e:
            print(f"⚠️ Error loading {f}: {e}")
    
    if not datasets_list:
        raise ValueError("No valid parquet files loaded!")
    
    train_ds = concatenate_datasets(datasets_list)
    print(f"✅ Total merged: {len(train_ds)} examples")
    
    # Print speaker stats
    unique_speakers = set(train_ds['speaker_id'])
    print(f"📊 Unique speakers: {len(unique_speakers)}")
    
    return train_ds


class ChatterboxParquetDataset(Dataset):
    """Dataset wrapper cho HuggingFace dataset từ parquet với speaker_id."""
    
    def __init__(self, hf_dataset, text_col: str, audio_col: str, min_ref_duration: float = 5.0):
        self.dataset = hf_dataset
        self.text_col = text_col
        self.audio_col = audio_col
        self.min_ref_duration = min_ref_duration
        
        # Build speaker -> indices mapping
        # Và speaker -> ref_indices (chỉ audio >= 5s)
        print("🔍 Building speaker index...")
        self.speaker_to_indices = {}
        self.speaker_to_ref_indices = {}  # Chỉ chứa indices của audio >= 5s
        
        for idx in tqdm(range(len(hf_dataset)), desc="Indexing speakers"):
            item = hf_dataset[idx]
            speaker = item.get('speaker_id', 'unknown')
            
            if speaker not in self.speaker_to_indices:
                self.speaker_to_indices[speaker] = []
                self.speaker_to_ref_indices[speaker] = []
            
            self.speaker_to_indices[speaker].append(idx)
            
            # Check duration để thêm vào ref pool
            audio_data = item[self.audio_col]
            duration = self._get_audio_duration(audio_data)
            
            if duration >= min_ref_duration:
                self.speaker_to_ref_indices[speaker].append(idx)
        
        # Stats
        total_ref_samples = sum(len(v) for v in self.speaker_to_ref_indices.values())
        speakers_with_ref = sum(1 for v in self.speaker_to_ref_indices.values() if len(v) > 0)
        print(f"📊 Total samples: {len(hf_dataset)}")
        print(f"📊 Unique speakers: {len(self.speaker_to_indices)}")
        print(f"📊 Ref pool (>= {min_ref_duration}s): {total_ref_samples} samples from {speakers_with_ref} speakers")
    
    def _get_audio_duration(self, audio_data) -> float:
        """Lấy duration của audio mà không cần decode toàn bộ"""
        try:
            if isinstance(audio_data, dict):
                if 'bytes' in audio_data:
                    import io
                    import soundfile as sf
                    with io.BytesIO(audio_data['bytes']) as f:
                        info = sf.info(f)
                        return info.duration
                elif 'array' in audio_data:
                    sr = audio_data.get('sampling_rate', 24000)
                    return len(audio_data['array']) / sr
                elif 'path' in audio_data and audio_data['path']:
                    import soundfile as sf
                    info = sf.info(audio_data['path'])
                    return info.duration
            return 0.0
        except:
            return 0.0
    
    def _load_audio(self, audio_data):
        """Load và process audio"""
        if isinstance(audio_data, dict):
            if 'array' in audio_data:
                audio = np.array(audio_data['array'], dtype=np.float32)
                sr = audio_data.get('sampling_rate', 24000)
            elif 'bytes' in audio_data:
                import io
                import soundfile as sf
                audio, sr = sf.read(io.BytesIO(audio_data['bytes']))
                audio = audio.astype(np.float32)
            elif 'path' in audio_data and audio_data['path']:
                audio, sr = librosa.load(audio_data['path'], sr=None)
            else:
                return None, None
        else:
            audio, sr = librosa.load(audio_data, sr=None)
        
        return audio, sr

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        max_retries = 50
        original_idx = idx
        
        for attempt in range(max_retries):
            try:
                item = self.dataset[idx]
                audio_data = item[self.audio_col]
                speaker_id = item.get('speaker_id', 'unknown')
                
                # Load target audio
                audio, sr = self._load_audio(audio_data)
                if audio is None:
                    idx = (idx + 1) % len(self)
                    continue
                
                if sr != S3GEN_SR:
                    audio = librosa.resample(audio, orig_sr=sr, target_sr=S3GEN_SR)
                
                audio, _ = librosa.effects.trim(audio, top_db=20)
                audio_16k = librosa.resample(audio, orig_sr=S3GEN_SR, target_sr=S3_SR)
                
                # Lấy ref audio từ sample khác cùng speaker (>= 5s)
                ref_indices = self.speaker_to_ref_indices.get(speaker_id, [])
                # Loại bỏ current idx
                ref_indices = [i for i in ref_indices if i != idx]
                
                if len(ref_indices) > 0:
                    # Random chọn 1 ref audio khác
                    ref_idx = random.choice(ref_indices)
                    ref_item = self.dataset[ref_idx]
                    ref_audio_data = ref_item[self.audio_col]
                    ref_audio, ref_sr = self._load_audio(ref_audio_data)
                    
                    if ref_audio is not None:
                        if ref_sr != S3_SR:
                            ref_audio_16k = librosa.resample(ref_audio, orig_sr=ref_sr, target_sr=S3_SR)
                        else:
                            ref_audio_16k = ref_audio
                        # Lấy 5s đầu
                        ref_audio_16k = ref_audio_16k[:REF_SAMPLES_16K]
                    else:
                        # Fallback: dùng chính audio này
                        ref_audio_16k = audio_16k[:REF_SAMPLES_16K]
                else:
                    # Fallback: dùng chính audio này (nếu đủ dài)
                    ref_audio_16k = audio_16k[:REF_SAMPLES_16K]
                
                # Pad ref nếu cần
                if len(ref_audio_16k) < REF_SAMPLES_16K:
                    ref_audio_16k = np.pad(ref_audio_16k, (0, REF_SAMPLES_16K - len(ref_audio_16k)))
                
                text = str(item[self.text_col]).strip()
                if len(text) > 0:
                    text = text[0].upper() + text[1:]
                
                return {
                    "audio_24k": torch.FloatTensor(audio),
                    "audio_16k": torch.FloatTensor(audio_16k),
                    "ref_audio_16k": torch.FloatTensor(ref_audio_16k),  # ← THÊM ref audio
                    "text": text,
                    "speaker_id": speaker_id
                }
                
            except Exception as e:
                print(f"Error idx {idx}: {e}")
                idx = (idx + 1) % len(self)
                continue
        
        # Fallback dummy
        print(f"Failed {max_retries} attempts from {original_idx}")
        return {
            "audio_24k": torch.zeros(int(8.0 * S3GEN_SR)),
            "audio_16k": torch.zeros(int(8.0 * S3_SR)),
            "ref_audio_16k": torch.zeros(REF_SAMPLES_16K),
            "text": "dummy",
            "speaker_id": "unknown"
        }

# # Tắt cảnh báo
warnings.filterwarnings('ignore')


# --- LORA UTILS (UPDATED FOR GPT-2 / Conv1D) ---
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

def save_checkpoint(lora_layers, model_t3, path):
    state_dict = {
        # LoRA weights
        "lora": {
            name: {
                "lora_A": layer.lora_A.data.cpu(),
                "lora_B": layer.lora_B.data.cpu(),
                "rank": layer.rank,
                "scaling": layer.scaling
            } for name, layer in lora_layers.items()
        },
        # Text embedding và head (đã train)
        "text_emb": model_t3.text_emb.weight.data.cpu(),
        "text_head": model_t3.text_head.weight.data.cpu(),
    }
    torch.save(state_dict, path)

def collate_fn(batch):
    max_len_24k = max(b["audio_24k"].size(0) for b in batch)
    max_len_16k = max(b["audio_16k"].size(0) for b in batch)
    
    audio_24k_padded = []
    audio_16k_padded = []
    ref_audio_16k_list = []
    audio_lengths = []
    
    for b in batch:
        audio_lengths.append(b["audio_16k"].size(0))
        
        pad_24k = max_len_24k - b["audio_24k"].size(0)
        audio_24k_padded.append(F.pad(b["audio_24k"], (0, pad_24k)))
        
        pad_16k = max_len_16k - b["audio_16k"].size(0)
        audio_16k_padded.append(F.pad(b["audio_16k"], (0, pad_16k)))
        
        ref_audio_16k_list.append(b["ref_audio_16k"])  # Đã cố định 5s
    
    return {
        "audio_24k": audio_24k_padded,
        "audio_16k": audio_16k_padded,
        "ref_audio_16k": ref_audio_16k_list,  # ← THÊM
        "text": [b["text"] for b in batch],
        "audio_lengths": audio_lengths,
        "speaker_ids": [b["speaker_id"] for b in batch]
    }

# --- TRAINING FUNCTIONS ---
def prepare_training_batch(model: ChatterboxTurboTTS, batch):
    device = model.device
    B = len(batch["text"])
    
    plen = int(REF_AUDIO_DURATION * 25)  # 125 tokens cho 5s ref
    ref_samples_16k = int(REF_AUDIO_DURATION * S3_SR)  # 80000 samples

    sos_speech = model.t3.hp.start_speech_token
    eos_speech = model.t3.hp.stop_speech_token
    
    ve_embeds = []
    t3_prompts = []
    speech_tokens_list = []
    
    for i in range(B):
        # ====== TARGET AUDIO (toàn bộ) ======
        wav_16k = batch["audio_16k"][i].numpy()
        original_len = batch["audio_lengths"][i]
        wav_16k_real = wav_16k[:original_len]  # Cắt bỏ padding
        
        # Tokenize TOÀN BỘ target audio
        full_tokens, _ = model.s3gen.tokenizer.forward([wav_16k_real])
        if not isinstance(full_tokens, torch.Tensor):
            full_tokens = torch.from_numpy(full_tokens)
        full_tokens = full_tokens.squeeze()
        
        # Target = TOÀN BỘ audio (không cắt plen)
        speech_tokens_list.append(full_tokens)
        
        # ====== REF AUDIO (từ sample khác cùng speaker, đã lấy sẵn trong Dataset) ======
        ref_16k = batch["ref_audio_16k"][i].numpy()  # Đã cố định 5s (80000 samples)
        
        # Tokenize ref audio
        ref_tokens, _ = model.s3gen.tokenizer.forward([ref_16k], max_len=plen)
        if not isinstance(ref_tokens, torch.Tensor):
            ref_tokens = torch.from_numpy(ref_tokens)
        ref_tokens = ref_tokens.squeeze()
        
        # ====== FIX: Đảm bảo ref_tokens luôn đúng plen ======
        if ref_tokens.dim() == 0:
            # Edge case: scalar tensor
            ref_tokens = ref_tokens.unsqueeze(0)
        
        if len(ref_tokens) > plen:
            ref_tokens = ref_tokens[:plen]
        elif len(ref_tokens) < plen:
            pad_len = plen - len(ref_tokens)
            pad_token = model.t3.hp.stop_speech_token
            ref_tokens = torch.cat([
                ref_tokens, 
                torch.full((pad_len,), pad_token, dtype=ref_tokens.dtype, device=ref_tokens.device)
            ])
        
        # Voice encoder từ ref audio
        ve_emb = model.ve.embeds_from_wavs([ref_16k], sample_rate=S3_SR, as_spk=True)
        ve_embeds.append(torch.from_numpy(ve_emb))
        
        if ref_tokens.dim() == 1:
            ref_tokens = ref_tokens.unsqueeze(0)
        t3_prompts.append(ref_tokens)

    ve_embeds = torch.stack(ve_embeds, dim=0).squeeze(1).to(device).unsqueeze(1)
    t3_prompts = torch.cat(t3_prompts, dim=0).to(device)
    t3_cond = T3Cond(speaker_emb=ve_embeds, cond_prompt_speech_tokens=t3_prompts)
    
    # 2. Tạo combined sequence (giữ nguyên logic)
    combined_tokens_list = []
    combined_mask_list = []
    target_tokens_list = []
    text_lens_list = []
    
    for i in range(B):
        text = batch["text"][i]
        text_enc = model.tokenizer(text, return_tensors="pt", padding=False, truncation=True, max_length=512)
        text_ids = text_enc.input_ids.squeeze(0)
        
        text_lens_list.append(len(text_ids))
        
        # Speech tokens (toàn bộ audio)
        speech_tokens = speech_tokens_list[i]
        speech_tokens = torch.cat([
            torch.tensor([sos_speech], device=speech_tokens.device),
            speech_tokens,
            torch.tensor([eos_speech], device=speech_tokens.device)
        ])
        
        combined = torch.cat([text_ids.to(speech_tokens.device), speech_tokens])
        combined_tokens_list.append(combined)
        combined_mask_list.append(torch.ones(len(combined), dtype=torch.long))
        
        target = torch.full((len(combined),), -100, dtype=torch.long)
        text_len = len(text_ids)
        target[text_len:] = speech_tokens
        target_tokens_list.append(target)

    text_lens = torch.tensor(text_lens_list, device=device)
    
    # 3. Pad (giữ nguyên)
    max_len = max(len(t) for t in combined_tokens_list)
    pad_id = model.tokenizer.pad_token_id
    
    combined_tokens = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
    combined_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
    target_tokens = torch.full((B, max_len), -100, dtype=torch.long, device=device)
    
    for i in range(B):
        seq_len = len(combined_tokens_list[i])
        combined_tokens[i, :seq_len] = combined_tokens_list[i].to(device)
        combined_mask[i, :seq_len] = combined_mask_list[i].to(device)
        target_tokens[i, :seq_len] = target_tokens_list[i].to(device)
    
    return t3_cond, combined_tokens, target_tokens, combined_mask, text_lens


def compute_loss(model, t3_cond, combined_tokens, target_tokens, combined_mask, text_lens):
    """
    combined_tokens: [B, seq_len] - đã nối text + speech
    target_tokens: [B, seq_len] - target đã shift, -100 cho text positions
    combined_mask: [B, seq_len] - attention mask
    """
    device = combined_tokens.device
    B = combined_tokens.size(0)
    
    # 1. Tạo input tokens (shift right, thêm padding đầu)
    pad_id = model.tokenizer.pad_token_id
    input_tokens = combined_tokens[:, :-1].clone()
    target = target_tokens[:, 1:].clone()
    input_mask = combined_mask[:, :-1].clone()
    
    # Tạo embedding cho từng sample
    cond_emb = model.t3.prepare_conditioning(t3_cond)
    len_cond = cond_emb.size(1)
    
    all_embeds = []
    for i in range(B):
        tokens = input_tokens[i]
        text_end = text_lens[i].item()
        
        # Text embedding
        text_part = tokens[:text_end]
        text_emb = model.t3.text_emb(text_part.unsqueeze(0))
        
        # Speech embedding
        speech_part = tokens[text_end:]
        speech_part = speech_part.clone()
        
        # ====== FIX: Safe speech token handling ======
        speech_vocab_size = model.t3.speech_emb.num_embeddings
        speech_part[speech_part == pad_id] = model.t3.hp.stop_speech_token
        speech_part = torch.clamp(speech_part, min=0, max=speech_vocab_size - 1)

        # =============================================
        
        speech_emb = model.t3.speech_emb(speech_part.unsqueeze(0))
        
        sample_emb = torch.cat([text_emb, speech_emb], dim=1)
        all_embeds.append(sample_emb)
    # Pad embeddings về cùng length
    max_seq_len = input_tokens.size(1)
    dim = all_embeds[0].size(-1)
    
    padded_embeds = torch.zeros(B, max_seq_len, dim, device=device)
    for i, emb in enumerate(all_embeds):
        padded_embeds[i, :emb.size(1)] = emb.squeeze(0)
    
    # 3. Nối conditioning + sequence embeddings
    if cond_emb.size(0) != B:
        cond_emb = cond_emb.expand(B, -1, -1)
    
    full_embeds = torch.cat([cond_emb, padded_embeds], dim=1)
    
    # 4. Tạo full attention mask
    cond_mask = torch.ones(B, len_cond, device=device)
    full_mask = torch.cat([cond_mask, input_mask.float()], dim=1)
    
    # 5. Forward qua GPT-2
    with torch.cuda.amp.autocast(enabled=(DEVICE == 'cuda')):
        outputs = model.t3.tfmr(
            inputs_embeds=full_embeds,
            attention_mask=full_mask,
            use_cache=False
        )
    
    # 6. Lấy hidden states cho phần speech (sau conditioning)
    hidden = outputs.last_hidden_state[:, len_cond:]  # (B, seq_len, dim)
    
    # 7. Tính logits cho speech tokens
    logits = model.t3.speech_head(hidden)  # (B, seq_len, vocab)
    
    # 8. Tính loss (chỉ cho speech positions, ignore text positions với -100)
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        target.reshape(-1),
        ignore_index=-100
    )
    
    return loss


# --- MAIN ---
def main():
    print(f"🚀 Starting Chatterbox Turbo LoRA Fine-tuning on {DEVICE}")
    Path(CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)
    # 1. Load Data từ Parquet
    print(f"📂 Loading dataset from: {PARQUET_DIR}")
    hf_dataset = load_parquet_datasets(PARQUET_DIR, TEXT_COLUMN, AUDIO_COLUMN)

    # 2. Load Model (Custom)
    model =  ChatterboxTurboTTS.from_pretrained(device="cuda")

    # Freeze Base
    model.ve.requires_grad_(False)
    model.s3gen.requires_grad_(False)
    model.t3.requires_grad_(False)

    # Unfreeze text_emb và text_head để train tokens mới
    # model.t3.text_emb.requires_grad_(True)
    # model.t3.text_head.requires_grad_(True)

    print(f"✅ Unfroze text_emb: {model.t3.text_emb.weight.shape}")
    print(f"✅ Unfroze text_head: {model.t3.text_head.weight.shape}")

    print(f"hp.stop_text_token: {model.t3.hp.stop_text_token}")
    print(f"hp.start_text_token: {model.t3.hp.start_text_token}")

    # 3. Inject LoRA (GPT2 Targets)
    print("💉 Injecting LoRA for GPT-2 (Conv1D)...")
    # c_attn: QKV projection, c_proj: Output projection, c_fc: MLP projection
    target_modules = ["c_attn", "c_proj", "c_fc"] 
    lora_layers = inject_lora_turbo(model.t3.tfmr, target_modules, LORA_RANK, LORA_ALPHA, LORA_DROPOUT)
    
    trainable_params = sum(p.numel() for p in model.t3.parameters() if p.requires_grad)
    print(f"🔥 Trainable Parameters: {trainable_params:,}")

    # 4. Training Setup
    dataset = ChatterboxParquetDataset(
        hf_dataset, 
        TEXT_COLUMN, 
        AUDIO_COLUMN,
        min_ref_duration=REF_AUDIO_DURATION  # 5.0s
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn, drop_last=True)
    
    optimizer = AdamW([p for p in model.t3.parameters() if p.requires_grad], lr=LEARNING_RATE)
    from transformers import get_cosine_schedule_with_warmup

    # Tính total steps
    total_steps = (len(loader) // GRADIENT_ACCUMULATION_STEPS) * EPOCHS
    warmup_steps = int(0.05 * total_steps)  # 10% warmup

    # Thay CosineAnnealingLR bằng:
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    scaler = torch.cuda.amp.GradScaler()

    # 5. Training Loop
    global_step = 0
    model.t3.train()
    
    try:
        for epoch in range(EPOCHS):
            epoch_loss = 0
            pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
            
            for step, batch in enumerate(pbar):
                t3_cond, combined_tokens, target_tokens, combined_mask, text_lens = prepare_training_batch(model, batch)
                loss = compute_loss(model, t3_cond, combined_tokens, target_tokens, combined_mask, text_lens) / GRADIENT_ACCUMULATION_STEPS

                scaler.scale(loss).backward()
                
                if (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
                    scaler.unscale_(optimizer)  # ← THÊM
                    torch.nn.utils.clip_grad_norm_(model.t3.parameters(), max_norm=1.0)  # ← THÊM
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                    scheduler.step()
                    global_step += 1
                    
                    current_loss = loss.item() * GRADIENT_ACCUMULATION_STEPS
                    epoch_loss += current_loss
                    pbar.set_postfix({"loss": f"{current_loss:.4f}"})
                    
                    if global_step % SAVE_EVERY_N_STEPS == 0:
                        save_checkpoint(lora_layers, model.t3, Path(CHECKPOINT_DIR) / f"checkpoint_step_{global_step}.pt")
                        
            print(f"Epoch {epoch+1} Avg Loss: {epoch_loss / len(loader):.4f}")
            
    except KeyboardInterrupt:
        print("\nTraining interrupted. Saving current state...")
    except Exception as e:
        import traceback
        traceback.print_exc()

    # 6. Save Final
    print("💾 Saving Final Model...")
    save_checkpoint(lora_layers, model.t3, Path(CHECKPOINT_DIR) / "final_checkpoint.pt")
    print("Done!")

if __name__ == "__main__":
    main()