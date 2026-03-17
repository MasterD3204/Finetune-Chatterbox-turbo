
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
from transformers.pytorch_utils import Conv1D

# Matplotlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# --- CHATTERBOX IMPORTS ---
from chatterbox.tts_turbo import ChatterboxTurboTTS
from chatterbox.models.t3 import T3
from chatterbox.models.t3.modules.t3_config import T3Config
from chatterbox.models.t3.modules.cond_enc import T3Cond
from chatterbox.models.s3gen import S3GEN_SR, S3Gen
from chatterbox.models.s3tokenizer import S3_SR
from chatterbox.models.voice_encoder import VoiceEncoder

# --- CONFIGURATION ---

CHECKPOINT_SOURCE = "/raid/voicebot/finetune_chatterbox/chatterbox-turbo"
CHECKPOINT_DIR = "checkpoints_turbo_full_finetune"  # ← Đổi tên folder

# Training Hyperparams
BATCH_SIZE = 16  # ← Giảm batch size vì full fine-tune tốn VRAM hơn
EPOCHS = 1
LEARNING_RATE = 1e-5  # ← Giảm LR cho full fine-tune (quan trọng!)
GRADIENT_ACCUMULATION_STEPS = 1  # ← Tăng accumulation để bù batch size
SAVE_EVERY_N_STEPS = 500
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Full Fine-tune specific configs
FREEZE_VOICE_ENCODER = True  # Có freeze voice encoder không
FREEZE_S3GEN = True  # Có freeze S3Gen (vocoder) không - thường nên freeze
TRAIN_T3_BACKBONE = True  # Train toàn bộ T3 transformer
WEIGHT_DECAY = 0.05  # Weight decay cho AdamW

# --- CONFIGURATION (thêm) ---
PARQUET_DIR = "/raid/voicebot/datasets/final_dataset"
TEXT_COLUMN = "text"
AUDIO_COLUMN = "audio"

# --- CONFIGURATION ---
SPEAKER_COLUMN_MAPPING = {
    'data': {'audio': 'audio', 'speaker_id': 'speaker', 'text': 'text'},
    'dataset_batch': {'audio': 'audio', 'speaker_id': 'speaker', 'text': 'text'},
    'dolly': {'audio': 'audio', 'speaker_id': 'channel', 'text': 'text'}, 
    'phoaudio': {'audio': 'audio', 'speaker_id': 'speaker', 'text': 'text'},
    'train': {'audio': 'audio', 'speaker_id': 'voice_id', 'text': 'text'},
}

REF_AUDIO_DURATION = 5.0
REF_SAMPLES_16K = int(REF_AUDIO_DURATION * S3_SR)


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
            
            prefix = get_dataset_prefix(f)
            if prefix is None:
                print(f"⚠️ Skip {f}: unknown prefix, cannot map columns")
                continue
            
            col_map = SPEAKER_COLUMN_MAPPING[prefix]
            original_speaker_col = col_map['speaker_id']
            original_audio_col = col_map.get('audio', audio_col)
            original_text_col = col_map.get('text', text_col)
            
            required = [original_text_col, original_audio_col, original_speaker_col]
            missing = [c for c in required if c not in ds.column_names]
            if missing:
                print(f"⚠️ Skip {f}: missing columns {missing}")
                continue
            
            ds = ds.select_columns(required)
            
            if original_audio_col != audio_col:
                ds = ds.rename_column(original_audio_col, audio_col)
            if original_text_col != text_col:
                ds = ds.rename_column(original_text_col, text_col)
            if original_speaker_col != 'speaker_id':
                ds = ds.rename_column(original_speaker_col, 'speaker_id')
            
            def add_prefix_to_speaker(example):
                example['speaker_id'] = f"{prefix}_{example['speaker_id']}"
                return example
            
            ds = ds.map(add_prefix_to_speaker, num_proc=4)
            ds = ds.cast_column(audio_col, Audio(sampling_rate=24000, decode=False))
            
            datasets_list.append(ds)
            print(f"✅ Loaded {f}: {len(ds)} samples, speaker_col: {original_speaker_col} -&gt; speaker_id")
            
        except Exception as e:
            print(f"⚠️ Error loading {f}: {e}")
    
    if not datasets_list:
        raise ValueError("No valid parquet files loaded!")
    
    train_ds = concatenate_datasets(datasets_list)
    print(f"✅ Total merged: {len(train_ds)} examples")
    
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
        
        print("🔍 Building speaker index...")
        self.speaker_to_indices = {}
        self.speaker_to_ref_indices = {}
        
        for idx in tqdm(range(len(hf_dataset)), desc="Indexing speakers"):
            item = hf_dataset[idx]
            speaker = item.get('speaker_id', 'unknown')
            
            if speaker not in self.speaker_to_indices:
                self.speaker_to_indices[speaker] = []
                self.speaker_to_ref_indices[speaker] = []
            
            self.speaker_to_indices[speaker].append(idx)
            
            audio_data = item[self.audio_col]
            duration = self._get_audio_duration(audio_data)
            
            if duration >= min_ref_duration:
                self.speaker_to_ref_indices[speaker].append(idx)
        
        total_ref_samples = sum(len(v) for v in self.speaker_to_ref_indices.values())
        speakers_with_ref = sum(1 for v in self.speaker_to_ref_indices.values() if len(v) > 0)
        print(f"📊 Total samples: {len(hf_dataset)}")
        print(f"📊 Unique speakers: {len(self.speaker_to_indices)}")
        print(f"📊 Ref pool (&gt;= {min_ref_duration}s): {total_ref_samples} samples from {speakers_with_ref} speakers")
    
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
                
                audio, sr = self._load_audio(audio_data)
                if audio is None:
                    idx = (idx + 1) % len(self)
                    continue
                
                if sr != S3GEN_SR:
                    audio = librosa.resample(audio, orig_sr=sr, target_sr=S3GEN_SR)
                
                audio, _ = librosa.effects.trim(audio, top_db=20)
                audio_16k = librosa.resample(audio, orig_sr=S3GEN_SR, target_sr=S3_SR)
                
                ref_indices = self.speaker_to_ref_indices.get(speaker_id, [])
                ref_indices = [i for i in ref_indices if i != idx]
                
                if len(ref_indices) > 0:
                    ref_idx = random.choice(ref_indices)
                    ref_item = self.dataset[ref_idx]
                    ref_audio_data = ref_item[self.audio_col]
                    ref_audio, ref_sr = self._load_audio(ref_audio_data)
                    
                    if ref_audio is not None:
                        if ref_sr != S3_SR:
                            ref_audio_16k = librosa.resample(ref_audio, orig_sr=ref_sr, target_sr=S3_SR)
                        else:
                            ref_audio_16k = ref_audio
                        ref_audio_16k = ref_audio_16k[:REF_SAMPLES_16K]
                    else:
                        ref_audio_16k = audio_16k[:REF_SAMPLES_16K]
                else:
                    ref_audio_16k = audio_16k[:REF_SAMPLES_16K]
                
                if len(ref_audio_16k) < REF_SAMPLES_16K:
                    ref_audio_16k = np.pad(ref_audio_16k, (0, REF_SAMPLES_16K - len(ref_audio_16k)))
                
                text = str(item[self.text_col]).strip()
                if len(text) > 0:
                    text = text[0].upper() + text[1:]
                
                return {
                    "audio_24k": torch.FloatTensor(audio),
                    "audio_16k": torch.FloatTensor(audio_16k),
                    "ref_audio_16k": torch.FloatTensor(ref_audio_16k),
                    "text": text,
                    "speaker_id": speaker_id
                }
                
            except Exception as e:
                print(f"Error idx {idx}: {e}")
                idx = (idx + 1) % len(self)
                continue
        
        print(f"Failed {max_retries} attempts from {original_idx}")
        return {
            "audio_24k": torch.zeros(int(8.0 * S3GEN_SR)),
            "audio_16k": torch.zeros(int(8.0 * S3_SR)),
            "ref_audio_16k": torch.zeros(REF_SAMPLES_16K),
            "text": "dummy",
            "speaker_id": "unknown"
        }


warnings.filterwarnings('ignore')


# ============================================================
# XÓA BỎ TOÀN BỘ LORA CODE - KHÔNG CẦN CHO FULL FINE-TUNE
# ============================================================


def save_checkpoint_full(model_t3, optimizer, scheduler, epoch, global_step, path):
    """
    Save full model checkpoint (không phải LoRA)
    """
    state_dict = {
        # Toàn bộ T3 model weights
        "model_state_dict": model_t3.state_dict(),
        # Optimizer state (để resume training)
        "optimizer_state_dict": optimizer.state_dict(),
        # Scheduler state
        "scheduler_state_dict": scheduler.state_dict(),
        # Training metadata
        "epoch": epoch,
        "global_step": global_step,
    }
    torch.save(state_dict, path)
    print(f"💾 Saved full checkpoint to {path}")


def load_checkpoint_full(model_t3, optimizer, scheduler, path):
    """
    Load full model checkpoint để resume training
    """
    if not os.path.exists(path):
        print(f"⚠️ Checkpoint not found: {path}")
        return 0, 0
    
    checkpoint = torch.load(path, map_location=DEVICE)
    model_t3.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    
    epoch = checkpoint.get("epoch", 0)
    global_step = checkpoint.get("global_step", 0)
    
    print(f"✅ Loaded checkpoint from {path} (epoch={epoch}, step={global_step})")
    return epoch, global_step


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
        
        ref_audio_16k_list.append(b["ref_audio_16k"])
    
    return {
        "audio_24k": audio_24k_padded,
        "audio_16k": audio_16k_padded,
        "ref_audio_16k": ref_audio_16k_list,
        "text": [b["text"] for b in batch],
        "audio_lengths": audio_lengths,
        "speaker_ids": [b["speaker_id"] for b in batch]
    }


def prepare_training_batch(model: ChatterboxTurboTTS, batch):
    device = model.device
    B = len(batch["text"])
    
    plen = int(REF_AUDIO_DURATION * 25)
    ref_samples_16k = int(REF_AUDIO_DURATION * S3_SR)

    sos_speech = model.t3.hp.start_speech_token
    eos_speech = model.t3.hp.stop_speech_token
    
    ve_embeds = []
    t3_prompts = []
    speech_tokens_list = []
    
    for i in range(B):
        wav_16k = batch["audio_16k"][i].numpy()
        original_len = batch["audio_lengths"][i]
        wav_16k_real = wav_16k[:original_len]
        
        full_tokens, _ = model.s3gen.tokenizer.forward([wav_16k_real])
        if not isinstance(full_tokens, torch.Tensor):
            full_tokens = torch.from_numpy(full_tokens)
        full_tokens = full_tokens.squeeze()
        
        speech_tokens_list.append(full_tokens)
        
        ref_16k = batch["ref_audio_16k"][i].numpy()
        
        ref_tokens, _ = model.s3gen.tokenizer.forward([ref_16k], max_len=plen)
        if not isinstance(ref_tokens, torch.Tensor):
            ref_tokens = torch.from_numpy(ref_tokens)
        ref_tokens = ref_tokens.squeeze()
        
        if ref_tokens.dim() == 0:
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
        
        ve_emb = model.ve.embeds_from_wavs([ref_16k], sample_rate=S3_SR, as_spk=True)
        ve_embeds.append(torch.from_numpy(ve_emb))
        
        if ref_tokens.dim() == 1:
            ref_tokens = ref_tokens.unsqueeze(0)
        t3_prompts.append(ref_tokens)

    ve_embeds = torch.stack(ve_embeds, dim=0).squeeze(1).to(device).unsqueeze(1)
    t3_prompts = torch.cat(t3_prompts, dim=0).to(device)
    t3_cond = T3Cond(speaker_emb=ve_embeds, cond_prompt_speech_tokens=t3_prompts)
    
    combined_tokens_list = []
    combined_mask_list = []
    target_tokens_list = []
    text_lens_list = []
    
    for i in range(B):
        text = batch["text"][i]
        text_enc = model.tokenizer(text, return_tensors="pt", padding=False, truncation=True, max_length=512)
        text_ids = text_enc.input_ids.squeeze(0)
        
        text_lens_list.append(len(text_ids))
        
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
    Compute loss - giữ nguyên logic, không thay đổi
    """
    device = combined_tokens.device
    B = combined_tokens.size(0)
    
    pad_id = model.tokenizer.pad_token_id
    input_tokens = combined_tokens[:, :-1].clone()
    target = target_tokens[:, 1:].clone()
    input_mask = combined_mask[:, :-1].clone()
    
    cond_emb = model.t3.prepare_conditioning(t3_cond)
    len_cond = cond_emb.size(1)
    
    all_embeds = []
    for i in range(B):
        tokens = input_tokens[i]
        text_end = text_lens[i].item()
        
        text_part = tokens[:text_end]
        text_emb = model.t3.text_emb(text_part.unsqueeze(0))
        
        speech_part = tokens[text_end:]
        speech_part = speech_part.clone()
        
        speech_vocab_size = model.t3.speech_emb.num_embeddings
        speech_part[speech_part == pad_id] = model.t3.hp.stop_speech_token
        speech_part = torch.clamp(speech_part, min=0, max=speech_vocab_size - 1)
        
        speech_emb = model.t3.speech_emb(speech_part.unsqueeze(0))
        
        sample_emb = torch.cat([text_emb, speech_emb], dim=1)
        all_embeds.append(sample_emb)
    
    max_seq_len = input_tokens.size(1)
    dim = all_embeds[0].size(-1)
    
    padded_embeds = torch.zeros(B, max_seq_len, dim, device=device)
    for i, emb in enumerate(all_embeds):
        padded_embeds[i, :emb.size(1)] = emb.squeeze(0)
    
    if cond_emb.size(0) != B:
        cond_emb = cond_emb.expand(B, -1, -1)
    
    full_embeds = torch.cat([cond_emb, padded_embeds], dim=1)
    
    cond_mask = torch.ones(B, len_cond, device=device)
    full_mask = torch.cat([cond_mask, input_mask.float()], dim=1)
    
    with torch.cuda.amp.autocast(enabled=(DEVICE == 'cuda')):
        outputs = model.t3.tfmr(
            inputs_embeds=full_embeds,
            attention_mask=full_mask,
            use_cache=False
        )
    
    hidden = outputs.last_hidden_state[:, len_cond:]
    logits = model.t3.speech_head(hidden)
    
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        target.reshape(-1),
        ignore_index=-100
    )
    
    return loss


def get_parameter_groups(model, weight_decay=0.01):
    """
    Tạo parameter groups với weight decay khác nhau
    - Không áp dụng weight decay cho bias và LayerNorm
    """
    decay_params = []
    no_decay_params = []
    
    for name, param in model.t3.named_parameters():
        if not param.requires_grad:
            continue
        
        # Không decay cho bias và layer norm
        if 'bias' in name or 'ln' in name or 'LayerNorm' in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    
    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0}
    ]
    
    return param_groups


# --- MAIN ---
def main():
    print(f"🚀 Starting Chatterbox Turbo FULL Fine-tuning on {DEVICE}")
    print("=" * 60)
    print("⚠️  FULL FINE-TUNE MODE - Training ALL T3 parameters")
    print("=" * 60)
    
    Path(CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)
    
    # 1. Load Data từ Parquet
    print(f"📂 Loading dataset from: {PARQUET_DIR}")
    hf_dataset = load_parquet_datasets(PARQUET_DIR, TEXT_COLUMN, AUDIO_COLUMN)

    # 2. Load Model
    model = ChatterboxTurboTTS.from_pretrained(device="cuda")

    # ============================================================
    # FULL FINE-TUNE: Cấu hình freeze/unfreeze
    # ============================================================
    
    # Voice Encoder - thường nên freeze
    if FREEZE_VOICE_ENCODER:
        model.ve.requires_grad_(False)
        print("❄️  Voice Encoder: FROZEN")
    else:
        model.ve.requires_grad_(True)
        print("🔥 Voice Encoder: TRAINABLE")
    
    # S3Gen (Vocoder) - thường nên freeze
    if FREEZE_S3GEN:
        model.s3gen.requires_grad_(False)
        print("❄️  S3Gen (Vocoder): FROZEN")
    else:
        model.s3gen.requires_grad_(True)
        print("🔥 S3Gen (Vocoder): TRAINABLE")
    
    # T3 Model - FULL FINE-TUNE
    if TRAIN_T3_BACKBONE:
        model.t3.requires_grad_(True)
        print("🔥 T3 Model: FULLY TRAINABLE (all layers)")
    else:
        model.t3.requires_grad_(False)
        # Chỉ train embeddings và heads
        model.t3.text_emb.requires_grad_(True)
        model.t3.text_head.requires_grad_(True)
        model.t3.speech_emb.requires_grad_(True)
        model.t3.speech_head.requires_grad_(True)
        print("🔥 T3 Model: Only embeddings and heads trainable")

    # ============================================================
    # Thống kê parameters
    # ============================================================
    total_params = sum(p.numel() for p in model.t3.parameters())
    trainable_params = sum(p.numel() for p in model.t3.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    
    print("\n" + "=" * 60)
    print(f"📊 Parameter Statistics:")
    print(f"   Total T3 params:     {total_params:,}")
    print(f"   Trainable params:    {trainable_params:,} ({100*trainable_params/total_params:.1f}%)")
    print(f"   Frozen params:       {frozen_params:,} ({100*frozen_params/total_params:.1f}%)")
    print("=" * 60 + "\n")

    # 3. Dataset &amp; DataLoader
    dataset = ChatterboxParquetDataset(
        hf_dataset, 
        TEXT_COLUMN, 
        AUDIO_COLUMN,
        min_ref_duration=REF_AUDIO_DURATION
    )
    loader = DataLoader(
        dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        collate_fn=collate_fn, 
        drop_last=True,
        num_workers=0,  # Thêm workers để load data nhanh hơn
        pin_memory=True
    )
    
    # 4. Optimizer với
        # 4. Optimizer với parameter groups (weight decay riêng)
    param_groups = get_parameter_groups(model, weight_decay=WEIGHT_DECAY)
    optimizer = AdamW(param_groups, lr=LEARNING_RATE, betas=(0.9, 0.999), eps=1e-8)
    
    # 5. Learning Rate Scheduler với Warmup
    from transformers import get_cosine_schedule_with_warmup
    
    total_steps = (len(loader) // GRADIENT_ACCUMULATION_STEPS) * EPOCHS
    warmup_steps = int(0.05 * total_steps)  # 5% warmup
    
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    
    print(f"📈 Training Schedule:")
    print(f"   Total steps:    {total_steps:,}")
    print(f"   Warmup steps:   {warmup_steps:,}")
    print(f"   Learning rate:  {LEARNING_RATE}")
    print(f"   Weight decay:   {WEIGHT_DECAY}")
    
    # 6. Mixed Precision Scaler
    scaler = torch.cuda.amp.GradScaler()

    # 7. Optional: Resume from checkpoint
    RESUME_CHECKPOINT = None  # Đặt path nếu muốn resume, ví dụ: "checkpoints_turbo_full_finetune/checkpoint_step_1000.pt"
    start_epoch = 0
    global_step = 0
    
    if RESUME_CHECKPOINT and os.path.exists(RESUME_CHECKPOINT):
        start_epoch, global_step = load_checkpoint_full(model.t3, optimizer, scheduler, RESUME_CHECKPOINT)
        print(f"📂 Resumed from epoch {start_epoch}, step {global_step}")

    # 8. Training Loop
    model.t3.train()
    
    # Tracking metrics
    loss_history = []
    best_loss = float('inf')
    
    try:
        for epoch in range(start_epoch, EPOCHS):
            epoch_loss = 0
            epoch_steps = 0
            pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
            
            for step, batch in enumerate(pbar):
                # Prepare batch
                t3_cond, combined_tokens, target_tokens, combined_mask, text_lens = prepare_training_batch(model, batch)
                
                # Forward + Loss
                loss = compute_loss(model, t3_cond, combined_tokens, target_tokens, combined_mask, text_lens)
                loss = loss / GRADIENT_ACCUMULATION_STEPS

                # Backward
                scaler.scale(loss).backward()
                
                # Gradient accumulation step
                if (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
                    # Unscale gradients
                    scaler.unscale_(optimizer)                                        # Gradient clipping (quan trọng cho full fine-tune)
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        model.t3.parameters(), 
                        max_norm=1.0
                    )                                        # Optimizer step
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                    scheduler.step()                                       
                    global_step += 1                                        # Logging
                    current_loss = loss.item() * GRADIENT_ACCUMULATION_STEPS
                    epoch_loss += current_loss
                    epoch_steps += 1
                    loss_history.append(current_loss)                                        
                    current_lr = scheduler.get_last_lr()[0]
                    pbar.set_postfix({
                        "loss": f"{current_loss:.4f}",
                        "lr": f"{current_lr:.2e}",
                        "grad": f"{grad_norm:.2f}"
                    })                                        # Save checkpoint periodically
                    if global_step % SAVE_EVERY_N_STEPS == 0:
                        ckpt_path = Path(CHECKPOINT_DIR) / f"checkpoint_step_{global_step}.pt"
                        save_checkpoint_full(model.t3, optimizer, scheduler, epoch, global_step, ckpt_path)                                        # Save best model
                        avg_recent_loss = np.mean(loss_history[-100:]) if len(loss_history) >= 100 else np.mean(loss_history)
                        if avg_recent_loss < best_loss:
                            best_loss = avg_recent_loss
                            best_path = Path(CHECKPOINT_DIR) / "best_checkpoint.pt"
                            save_checkpoint_full(model.t3, optimizer, scheduler, epoch, global_step, best_path)
                            print(f"🏆 New best model! Loss: {best_loss:.4f}")
            
            # End of epoch
            avg_epoch_loss = epoch_loss / max(epoch_steps, 1)
            print(f"\n📊 Epoch {epoch+1} Summary:")
            print(f"   Average Loss: {avg_epoch_loss:.4f}")
            print(f"   Global Step:  {global_step}")
            
            # Save epoch checkpoint
            epoch_ckpt_path = Path(CHECKPOINT_DIR) / f"checkpoint_epoch_{epoch+1}.pt"
            save_checkpoint_full(model.t3, optimizer, scheduler, epoch + 1, global_step, epoch_ckpt_path)
            
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user. Saving current state...")
        interrupt_path = Path(CHECKPOINT_DIR) / f"checkpoint_interrupted_step_{global_step}.pt"
        save_checkpoint_full(model.t3, optimizer, scheduler, epoch, global_step, interrupt_path)
        
    except Exception as e:
        import traceback
        print(f"\n❌ Error during training: {e}")
        traceback.print_exc()
        
        # Save emergency checkpoint
        emergency_path = Path(CHECKPOINT_DIR) / f"checkpoint_emergency_step_{global_step}.pt"
        try:
            save_checkpoint_full(model.t3, optimizer, scheduler, epoch, global_step, emergency_path)
        except:
            pass

    # 9. Save Final Model
    print("\n" + "=" * 60)
    print("💾 Saving Final Model...")
    final_path = Path(CHECKPOINT_DIR) / "final_checkpoint.pt"
    save_checkpoint_full(model.t3, optimizer, scheduler, EPOCHS, global_step, final_path)
    
    # Save loss history
    loss_history_path = Path(CHECKPOINT_DIR) / "loss_history.npy"
    np.save(loss_history_path, np.array(loss_history))
    
    # Plot loss curve
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(loss_history)
    plt.xlabel('Step')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    window = min(100, len(loss_history))
    smoothed = np.convolve(loss_history, np.ones(window)/window, mode='valid')
    plt.plot(smoothed)
    plt.xlabel('Step')
    plt.ylabel('Smoothed Loss')
    plt.title(f'Training Loss (smoothed, window={window})')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(Path(CHECKPOINT_DIR) / "loss_curve.png", dpi=150)
    plt.close()
    
    print("=" * 60)
    print("✅ Training Complete!")
    print(f"   Final checkpoint: {final_path}")
    print(f"   Best checkpoint:  {Path(CHECKPOINT_DIR) / 'best_checkpoint.pt'}")
    print(f"   Loss history:     {loss_history_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
