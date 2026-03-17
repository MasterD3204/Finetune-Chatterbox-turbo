import json
import os
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, processors
from transformers import LlamaTokenizerFast, AutoTokenizer # Hoặc class tokenizer tương ứng của bạn

# CẤU HÌNH
ORIGINAL_TOKENIZER_FILE = "/raid/voicebot/finetune_chatterbox/chatterbox-turbo" # File tokenizer gốc của bạn (chứa vocab.json bên trong hoặc load từ thư mục)
VIETNAMESE_CORPUS_FILE = "/raid/voicebot/finetune_chatterbox/corpus.txt" # File chứa toàn bộ text tiếng Việt của bạn (mỗi câu 1 dòng)
NEW_VOCAB_SIZE = 5000 # Số lượng token tiếng Việt muốn thêm vào (đừng thêm quá nhiều, tầm 3k-5k là đẹp)
OUTPUT_DIR = "merged_tokenizer"

def train_new_tokenizer(corpus_file, vocab_size):
    """Train một tokenizer BPE tạm thời trên dữ liệu tiếng Việt"""
    # Khởi tạo BPE tokenizer giống cấu trúc GPT-2/RoBERTa (dựa trên vocab mẫu bạn đưa)
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, 
        min_frequency=2, 
        # special_tokens=["<|endoftext|>", "[PAD]", "[START]", "[STOP]", "[laugh]", "[breath]"] # Đảm bảo tránh conflict
    )
    
    tokenizer.train([corpus_file], trainer)
    return tokenizer

def extend_tokenizer():
    # 1. Load Tokenizer gốc
    # Lưu ý: Nếu bạn chỉ có vocab.json, bạn cần load nó vào cấu trúc Tokenizer của HuggingFace
    # Ở đây giả sử bạn load từ file tokenizer.json có sẵn hoặc thư mục
    try:
        base_tokenizer =  AutoTokenizer.from_pretrained(ORIGINAL_TOKENIZER_FILE)
    except:
        print("Không load được file tokenizer.json, hãy đảm bảo đường dẫn đúng.")
        return

    base_vocab = base_tokenizer.get_vocab()
    print(f"Kích thước Vocab gốc: {len(base_vocab)}")

    # 2. Train Tokenizer tiếng Việt
    print("Đang train tokenizer tiếng Việt nháp...")
    vn_tokenizer = train_new_tokenizer(VIETNAMESE_CORPUS_FILE, NEW_VOCAB_SIZE)
    vn_vocab = vn_tokenizer.get_vocab()
    print(f"Kích thước Vocab tiếng Việt nháp: {len(vn_vocab)}")

    # 3. Lọc và thêm token mới
    new_tokens = []
    for token, _ in vn_vocab.items():
        if token not in base_vocab:
            new_tokens.append(token)
    
    print(f"Tìm thấy {len(new_tokens)} token tiếng Việt mới.")

    # Thêm vào tokenizer gốc
    # Cách này an toàn nhất để giữ index cũ
    base_tokenizer.add_tokens(new_tokens)
    
    final_vocab_size = len(base_tokenizer)

    print(f"Kích thước Vocab sau khi mở rộng: {final_vocab_size}")

    # 4. Lưu Tokenizer mới
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    
    base_tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Đã lưu tokenizer mới vào thư mục {OUTPUT_DIR}")

if __name__ == "__main__":
    # Tạo file dữ liệu giả lập nếu chưa có để test code
    if not os.path.exists(VIETNAMESE_CORPUS_FILE):
        with open(VIETNAMESE_CORPUS_FILE, "w", encoding="utf-8") as f:
            f.write("Xin chào, tôi là mô hình trí tuệ nhân tạo.\nTôi yêu Việt Nam.\n")
    
    extend_tokenizer()