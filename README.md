# 🎙️ Finetune Chatterbox TTS

Fine-tuning framework cho mô hình **Chatterbox TTS Turbo** (ResembleAI) — hỗ trợ tổng hợp giọng nói đa ngôn ngữ, đa cảm xúc với khả năng nhân bản giọng nói (voice cloning).

---

## 📋 Mục lục

- [Giới thiệu](#giới-thiệu)
- [Kiến trúc mô hình](#kiến-trúc-mô-hình)
- [Yêu cầu hệ thống](#yêu-cầu-hệ-thống)
- [Cài đặt](#cài-đặt)
- [Chuẩn bị dữ liệu](#chuẩn-bị-dữ-liệu)
- [Inference](#inference)
- [Fine-tuning với LoRA](#fine-tuning-với-lora)
- [Full Fine-tuning](#full-fine-tuning)
- [Merge LoRA vào model gốc](#merge-lora-vào-model-gốc)
- [Mở rộng Tokenizer](#mở-rộng-tokenizer)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)

---

## Giới thiệu

Dự án này cung cấp các công cụ để fine-tune mô hình **Chatterbox TTS Turbo** cho các tác vụ:

- 🗣️ **TTS đa người nói** — nhân bản giọng nói từ audio tham chiếu ngắn (~5 giây)
- 🎭 **TTS có cảm xúc** — điều khiển cảm xúc qua các emotion tag: `[happy]`, `[angry]`, `[sniff]` (buồn), `[narration]` (bình thường)
- 🌍 **Đa ngôn ngữ** — hỗ trợ tiếng Việt và các ngôn ngữ khác
- ⚡ **LoRA fine-tuning** — tiết kiệm VRAM, huấn luyện nhanh
- 🔥 **Full fine-tuning** — độ chính xác cao nhất, cần nhiều VRAM hơn

---

## Kiến trúc mô hình

Pipeline gồm **3 giai đoạn**:

```
Văn bản → [T3 Transformer] → Speech Tokens → [S3Gen] → Waveform
                ↑
          [Voice Encoder]
          (từ audio tham chiếu)
```

| Component | Kích thước | Chức năng |
|-----------|-----------|-----------|
| **T3** | ~1.8 GB | Llama-based transformer, chuyển text → speech tokens |
| **S3Gen** | ~1.0 GB | Matcha-TTS, tổng hợp waveform từ tokens |
| **VE** | ~5.5 MB | Voice Encoder, trích xuất đặc trưng giọng nói |

> Khi fine-tune, chỉ có **T3** được huấn luyện. VE và S3Gen được giữ nguyên (frozen).

---

## Yêu cầu hệ thống

| Thành phần | Yêu cầu |
|-----------|---------|
| GPU | NVIDIA GPU với VRAM ≥ 16GB (LoRA) hoặc ≥ 24GB (Full fine-tune) |
| CUDA | 11.8+ |
| RAM | ≥ 32GB |
| Storage | ≥ 20GB trống |

---

## Cài đặt

```bash
# Clone repository
git clone <repo_url>
cd finetune_chatterbox

# Cài đặt dependencies
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install transformers datasets librosa pyloudnorm safetensors tokenizers
pip install peft  # nếu dùng PEFT cho LoRA
```

---

## Chuẩn bị dữ liệu

### Định dạng dataset

Dataset cần ở dạng **Parquet** với các cột:

| Cột | Kiểu | Mô tả |
|-----|------|-------|
| `text` | string | Văn bản tương ứng với audio |
| `audio` | dict | Audio bytes/array (format HuggingFace) |
| `speaker_id` | string | ID người nói (cho multi-speaker) |
| `emotion` | string | Cảm xúc: `happy`, `sad`, `angry`, `normal` (tùy chọn) |

### Kiểm tra dataset

```bash
python check_dataset.py
```

Script này sẽ tự động phát hiện loại dataset, in ra schema và các cột có sẵn.

### Tạo corpus văn bản (để mở rộng tokenizer)

```bash
# Chỉnh đường dẫn dataset trong create_textdata.py trước khi chạy
python create_textdata.py
# Output: corpus.txt
```

---

## Inference

### 1. Inference với model gốc (Chatterbox TTS Turbo)

```python
from chatterbox.tts_turbo import ChatterboxTurboTTS
import torchaudio

# Load model
model = ChatterboxTurboTTS.from_pretrained(device="cuda")

# Tổng hợp giọng nói
text = "Xin chào, đây là giọng nói tổng hợp."
wav = model.generate(text, audio_prompt_path="ref_audio.wav")

torchaudio.save("output.wav", wav, model.sr)
```

### 2. Inference với model đã full fine-tune

```python
from inference_full_model import load_finetuned_model_from_checkpoint
import torchaudio

# Load từ checkpoint .pt
model = load_finetuned_model_from_checkpoint(
    checkpoint_path="checkpoints_turbo_full_finetune/best_checkpoint.pt",
    device="cuda"
)

text = "Xin chào, đây là giọng nói tổng hợp."
wav = model.generate(text, audio_prompt_path="ref_audio.wav")
torchaudio.save("output.wav", wav, model.sr)
```

### 3. Inference với model safetensors (sau khi merge LoRA)

```python
from inference_full_model import load_finetuned_model_from_safetensors
import torchaudio

# Load từ safetensors (nhanh hơn .pt)
model = load_finetuned_model_from_safetensors(
    safetensors_dir="merged_model_emotion",
    device="cuda"
)

text = "[angry] Đây là câu nói với cảm xúc tức giận."
wav = model.generate(text, audio_prompt_path="ref_audio.wav")
torchaudio.save("output.wav", wav, model.sr)
```

### 4. Các emotion tag được hỗ trợ

| Tag | Cảm xúc |
|-----|---------|
| `[happy]` | Vui vẻ |
| `[angry]` | Tức giận |
| `[sniff]` | Buồn / sắp khóc |
| `[narration]` | Bình thường / kể chuyện |

**Ví dụ:**
```python
texts = [
    "[happy] Hôm nay thật là một ngày tuyệt vời!",
    "[angry] Tại sao anh lại làm vậy?",
    "[sniff] Tôi rất nhớ anh ấy...",
    "[narration] Ngày xửa ngày xưa, có một cô bé...",
]
```

### 5. Convert checkpoint sang safetensors

```python
from inference_full_model import convert_full_checkpoint_to_safetensors

convert_full_checkpoint_to_safetensors(
    checkpoint_path="checkpoints_turbo_full_finetune/best_checkpoint.pt",
    output_dir="exported_model"
)
```

---

## Fine-tuning với LoRA

LoRA (Low-Rank Adaptation) giúp fine-tune hiệu quả với ít VRAM hơn bằng cách chỉ huấn luyện các ma trận rank thấp thêm vào các lớp attention và MLP.

### Các tầng được áp dụng LoRA

| Tầng | Mô tả |
|------|-------|
| `c_attn` | Query, Key, Value projections |
| `c_proj` | Output projection của attention |
| `c_fc` | Feed-forward network (MLP) |

---

### 1. LoRA fine-tune cơ bản (đa người nói)

Chỉnh các tham số trong `finetune_t3_turbo.py`:

```python
# Đường dẫn
CHECKPOINT_DIR = "checkpoints_turbo_lora"      # Thư mục lưu checkpoint
DATASET_PATH   = "/path/to/your/dataset"        # Đường dẫn dataset parquet

# Hyperparameters
BATCH_SIZE                  = 32
EPOCHS                      = 1
LEARNING_RATE               = 5e-5
GRADIENT_ACCUMULATION_STEPS = 1
SAVE_EVERY_N_STEPS          = 1000

# LoRA config
LORA_RANK    = 64      # Rank càng cao → nhiều tham số hơn, chất lượng tốt hơn
LORA_ALPHA   = 128     # Scaling factor (thường = 2 × LORA_RANK)
LORA_DROPOUT = 0.05

# Audio
REF_AUDIO_DURATION = 5.0   # Độ dài audio tham chiếu (giây)
```

**Chạy fine-tune:**
```bash
python finetune_t3_turbo.py
```

---

### 2. LoRA fine-tune có cảm xúc

Dùng cho dataset có nhãn cảm xúc. Chỉnh tham số trong `finetune_t3_turbo_emotion.py`:

```python
# Đường dẫn
CHECKPOINT_DIR = "checkpoints_turbo_lora_emotion"
DATASET_PATH   = "/path/to/emotion_dataset"

# Hyperparameters
BATCH_SIZE     = 16
EPOCHS         = 3
LEARNING_RATE  = 1e-5

# LoRA config
LORA_RANK          = 32
LORA_ALPHA         = 64
LORA_DROPOUT       = 0.05
SAVE_EVERY_N_STEPS = 200

# Mapping cảm xúc (có thể tùy chỉnh)
EMOTION_MAP = {
    "happy":  "[happy]",
    "sad":    "[sniff]",
    "angry":  "[angry]",
    "normal": "[narration]"
}
```

**Chạy fine-tune:**
```bash
python finetune_t3_turbo_emotion.py
```

---

### 3. LoRA fine-tune cho dataset tùy chỉnh

Dùng khi dataset có cấu trúc cột khác với mặc định. Chỉnh `finetune_t3_turbo_misa.py`:

```python
CHECKPOINT_DIR = "checkpoints_turbo_lora_misa"
DATASET_PATH   = "/path/to/custom_dataset"

BATCH_SIZE     = 16
EPOCHS         = 5
LEARNING_RATE  = 1e-5
LORA_RANK      = 32
LORA_ALPHA     = 64

# Mapping cột dataset — điều chỉnh theo cấu trúc dữ liệu của bạn
COLUMN_MAPPING = {
    'batch': {
        'audio':      'audio',
        'speaker_id': 'speaker',   # tên cột speaker trong dataset
        'text':       'text'
    }
}
```

**Chạy fine-tune:**
```bash
python finetune_t3_turbo_misa.py
```

---

### Theo dõi quá trình LoRA training

```
Epoch 1/3 | Step 200/5000 | Loss: 2.3451 | LR: 9.87e-06
Checkpoint saved: checkpoints_turbo_lora_emotion/checkpoint_step_200.pt
```

Checkpoint được lưu định kỳ theo `SAVE_EVERY_N_STEPS` và sau mỗi epoch.

---

## Full Fine-tuning

Full fine-tune huấn luyện **toàn bộ tham số T3** (không dùng LoRA). Cho chất lượng cao hơn nhưng cần nhiều VRAM hơn (~24GB+).

Chỉnh tham số trong `fullfinetune_t3_turbo.py`:

```python
# Đường dẫn
CHECKPOINT_DIR = "checkpoints_turbo_full_finetune"
DATASET_PATH   = "/path/to/your/dataset"

# Hyperparameters
BATCH_SIZE                  = 16      # Nhỏ hơn LoRA do dùng nhiều VRAM hơn
EPOCHS                      = 1
LEARNING_RATE               = 1e-5   # LR nhỏ hơn để ổn định
GRADIENT_ACCUMULATION_STEPS = 1
SAVE_EVERY_N_STEPS          = 500
WEIGHT_DECAY                = 0.05

# Freeze config
FREEZE_VOICE_ENCODER = True   # VE luôn frozen
FREEZE_S3GEN         = True   # S3Gen luôn frozen
TRAIN_T3_BACKBONE    = True   # Toàn bộ T3 được huấn luyện
```

**Chạy full fine-tune:**
```bash
python fullfinetune_t3_turbo.py
```

### Tính năng nâng cao của Full Fine-tuning

| Tính năng | Mô tả |
|-----------|-------|
| **Resume từ checkpoint** | Tự động tiếp tục nếu quá trình bị gián đoạn |
| **Best model saving** | Lưu model tốt nhất dựa trên running average loss |
| **Gradient clipping** | `max_norm=1.0` để tránh gradient explosion |
| **Cosine annealing LR** | Với 5% warmup steps |
| **Loss curve** | Vẽ đồ thị loss sau khi train xong |

**3 loại checkpoint được lưu:**
- `checkpoint_step_{N}.pt` — lưu định kỳ theo `SAVE_EVERY_N_STEPS`
- `best_checkpoint.pt` — model có loss tốt nhất
- `epoch_{N}_checkpoint.pt` — cuối mỗi epoch

---

### So sánh LoRA vs Full Fine-tuning

| Tiêu chí | LoRA | Full Fine-tuning |
|----------|------|-----------------|
| VRAM tối thiểu | ~16 GB | ~24 GB |
| Tốc độ train | Nhanh hơn | Chậm hơn |
| Chất lượng output | Tốt | Tốt hơn |
| Tham số được train | ~1–5% | 100% |
| Kích thước checkpoint | Nhỏ (~MB) | Lớn (~GB) |
| Phù hợp với | Dataset nhỏ–vừa | Dataset lớn |

---

## Merge LoRA vào model gốc

Sau khi LoRA training xong, merge adapter vào model gốc để tạo model hoàn chỉnh, không cần load LoRA riêng khi inference.

```python
from merge_model import merge_lora_and_save_safetensors, load_merged_model_safetensors

# Merge và lưu ra safetensors
merge_lora_and_save_safetensors(
    checkpoint_path="checkpoints_turbo_lora_emotion/final_checkpoint.pt",
    output_dir="merged_model_emotion",
    device="cuda"
)

# Load model đã merge để inference
model = load_merged_model_safetensors("merged_model_emotion")
```

**Hoặc chạy trực tiếp:**
```bash
python merge_model.py
```

**Công thức merge:**
```
W_merged = W_base + (B × A) × (alpha / rank)
```

---

## Mở rộng Tokenizer

Nếu fine-tune cho ngôn ngữ mới (ví dụ: tiếng Việt), tokenizer gốc có thể chưa có đủ từ vựng.

### Bước 1: Tạo corpus văn bản

```bash
python create_textdata.py
# Output: corpus.txt
```

### Bước 2: Train và merge tokenizer mới

Chỉnh tham số trong `create_tokenize.py`:

```python
ORIGINAL_TOKENIZER_FILE = "./chatterbox-turbo"   # Tokenizer gốc
VIETNAMESE_CORPUS_FILE  = "corpus.txt"            # Corpus vừa tạo
NEW_VOCAB_SIZE          = 5000                    # Số token mới thêm vào
OUTPUT_DIR              = "merged_tokenizer"       # Thư mục output
```

```bash
python create_tokenize.py
# Output: merged_tokenizer/tokenizer.json
```

---

## Cấu trúc thư mục

```
finetune_chatterbox/
├── chatterbox/                         # Package chính
│   ├── tts.py                          # ChatterboxTTS base class
│   ├── tts_turbo.py                    # ChatterboxTurboTTS
│   ├── mtl_tts.py                      # Multilingual TTS
│   ├── vc.py                           # Voice conversion
│   └── models/
│       ├── t3/                         # T3 Transformer (text → tokens)
│       │   ├── t3.py
│       │   ├── llama_configs.py
│       │   └── modules/
│       ├── s3gen/                      # S3Gen (tokens → audio)
│       │   ├── decoder.py
│       │   └── matcha/
│       ├── s3tokenizer/                # Speech tokenizer
│       └── voice_encoder/             # Voice encoder
│
├── chatterbox-turbo/                   # Pre-trained weights (~7.1GB)
│   ├── t3_turbo_v1.safetensors        # T3 model (1.8GB)
│   ├── s3gen.safetensors              # S3Gen model (1.0GB)
│   ├── s3gen_meanflow.safetensors
│   └── ve.safetensors                 # Voice encoder (5.5MB)
│
├── merged_tokenizer/                   # Extended tokenizer
│
├── finetune_t3_turbo.py               # LoRA fine-tune (base)
├── finetune_t3_turbo_emotion.py       # LoRA fine-tune (emotion)
├── finetune_t3_turbo_misa.py          # LoRA fine-tune (custom dataset)
├── fullfinetune_t3_turbo.py           # Full fine-tune
├── inference_full_model.py            # Inference utilities
├── merge_model.py                     # Merge LoRA → safetensors
├── check_dataset.py                   # Kiểm tra dataset
├── check_model.py                     # Kiểm tra model
├── create_textdata.py                 # Tạo corpus văn bản
└── create_tokenize.py                 # Mở rộng tokenizer
```

---

## 📝 Ghi chú

- Audio tham chiếu nên có **độ dài ≥ 5 giây**, rõ ràng, không có tạp âm
- Trong quá trình fine-tune, audio được chuẩn hóa về **-23 LUFS** và resample về **16kHz** cho T3
- Chỉ **T3** được fine-tune; VE và S3Gen luôn được giữ nguyên (frozen)
- Nên dùng **mixed precision (AMP)** để tiết kiệm VRAM và tăng tốc độ train
- Với LoRA, `LORA_ALPHA` nên đặt bằng `2 × LORA_RANK` để đảm bảo scaling ổn định
