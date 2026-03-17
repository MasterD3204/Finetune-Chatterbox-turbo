import glob
import logging
from dataclasses import dataclass
from typing import Optional

from datasets import load_dataset, concatenate_datasets, DatasetDict, Audio, VerificationMode

# Setup logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class DataArguments:
    dataset_name: str = "./data"
    text_column_name: str = "text"
    audio_column_name: str = "audio"


@dataclass
class ModelArguments:
    cache_dir: Optional[str] = None


def load_parquet_datasets(data_args: DataArguments, model_args: ModelArguments, verification_mode=VerificationMode.NO_CHECKS) -> DatasetDict:
    """Load và merge tất cả parquet files từ thư mục dataset."""
    
    parquet_files = sorted(glob.glob(f"{data_args.dataset_name}/*.parquet"))
    if not parquet_files:
        raise ValueError(f"No parquet files found in {data_args.dataset_name}")
    
    logger.info(f"Found {len(parquet_files)} parquet files")
    
    datasets_list = []
    for f in parquet_files:
        try:
            ds = load_dataset(
                "parquet", 
                data_files=f, 
                split="train",
                verification_mode=verification_mode,
                cache_dir=model_args.cache_dir,
            )
            # Chỉ giữ cột cần thiết
            required = [data_args.text_column_name, data_args.audio_column_name]
            missing = [c for c in required if c not in ds.column_names]
            if missing:
                logger.warning(f"Skip {f}: missing columns {missing}")
                continue
            
            # Chỉ select 2 cột cần thiết
            ds = ds.select_columns(required)
            ds = ds.cast_column(data_args.audio_column_name, Audio(sampling_rate=24000, decode=False))
            datasets_list.append(ds)
            logger.info(f"Loaded {f}: {len(ds)} examples")
        except Exception as e:
            logger.warning(f"Error loading {f}: {e}")
    
    if not datasets_list:
        raise ValueError("No valid parquet files loaded!")
    
    train_ds = concatenate_datasets(datasets_list)
    logger.info(f"Total merged: {len(train_ds)} examples")
    raw = DatasetDict({"train": train_ds})
    
    return raw

def save_texts_to_file_fast(raw_datasets: DatasetDict, output_file: str = "corpus.txt", text_column: str = "text", batch_size: int = 10000):
    """Version nhanh hơn cho dataset lớn."""
    
    with open(output_file, "w", encoding="utf-8") as f:
        for i in range(0, len(raw_datasets["train"]), batch_size):
            batch = raw_datasets["train"][i:i+batch_size][text_column]
            for text in batch:
                text = text.strip()
                if text:
                    f.write(text + "\n")
            logger.info(f"Processed {min(i+batch_size, len(raw_datasets['train']))} / {len(raw_datasets['train'])}")
    
    logger.info(f"Done! Saved to {output_file}")


if __name__ == "__main__":
    # Khởi tạo arguments
    data_args = DataArguments(
        dataset_name="/raid/voicebot/datasets/final_dataset",  # Thay đổi path tới thư mục chứa parquet files
        text_column_name="text",
        audio_column_name="audio",
    )
    model_args = ModelArguments(cache_dir="/raid/voicebot/cache/datasets")
    
    # Load datasets
    raw_datasets = load_parquet_datasets(data_args, model_args)
    
    print(f"Dataset loaded successfully!")
    print(f"Train examples: {len(raw_datasets['train'])}")
    print(f"Columns: {raw_datasets['train'].column_names}")

    save_texts_to_file_fast(
        raw_datasets, 
        output_file="corpus.txt",  # Đổi tên file nếu cần
        text_column=data_args.text_column_name
    )