import re
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import glob
import logging
from dataclasses import dataclass
from typing import Optional
import os
from datasets import load_dataset, concatenate_datasets, DatasetDict, Audio, VerificationMode
def identify_dataset_type(filename: str) -> str:
    """Phân loại file parquet theo pattern tên."""
    basename = os.path.basename(filename)
    
    # Pattern matching cho từng loại dataset
    patterns = {
        'data': r'^data-\d+-of-\d+\.parquet$',
        'dataset_batch': r'^dataset_batch_\d+\.parquet$',
        'dolly': r'^dolly_\d+\.parquet$',
        'phoaudio': r'^phoaudio_\d+\.parquet$',
        'train': r'^train-\d+-of-\d+\.parquet$',
    }
    
    for dataset_type, pattern in patterns.items():
        if re.match(pattern, basename):
            return dataset_type
    
    return 'unknown'


def get_all_schemas(parquet_dir: str) -> dict:
    """Lấy schema (danh sách cột) của từng loại dataset."""
    
    parquet_files = sorted(glob.glob(f"{parquet_dir}/*.parquet"))
    if not parquet_files:
        raise ValueError(f"No parquet files found in {parquet_dir}")
    
    print(f"📂 Found {len(parquet_files)} parquet files")
    
    # Group files theo dataset type
    grouped_files = defaultdict(list)
    for f in parquet_files:
        dtype = identify_dataset_type(f)
        grouped_files[dtype].append(f)
    
    # Lấy schema từ file đầu tiên của mỗi group
    schemas = {}
    for dtype, files in grouped_files.items():
        try:
            # Chỉ cần đọc 1 file để lấy schema
            ds = load_dataset(
                "parquet",
                data_files=files[0],
                split="train",
            )
            schemas[dtype] = {
                'columns': ds.column_names,
                'features': ds.features,
                'file_count': len(files),
                'sample_file': os.path.basename(files[0])
            }
            print(f"\n📊 Dataset: {dtype}")
            print(f"   Files: {len(files)}")
            print(f"   Columns: {ds.column_names}")
        except Exception as e:
            print(f"⚠️ Error reading schema for {dtype}: {e}")
    
    return schemas


def load_parquet_datasets_v2(
    parquet_dir: str, 
    column_mapping: dict = None,  # {'data': {'text': 'transcript', 'audio': 'audio_path'}, ...}
    cache_dir: str = None
):
    """Load và merge parquet files với column mapping theo từng dataset type."""
    
    parquet_files = sorted(glob.glob(f"{parquet_dir}/*.parquet"))
    if not parquet_files:
        raise ValueError(f"No parquet files found in {parquet_dir}")
    
    print(f"📂 Found {len(parquet_files)} parquet files")
    
    # Group files
    grouped_files = defaultdict(list)
    for f in parquet_files:
        dtype = identify_dataset_type(f)
        grouped_files[dtype].append(f)
    
    datasets_list = []
    
    for dtype, files in grouped_files.items():
        print(f"\n🔄 Processing {dtype}: {len(files)} files")
        
        # Lấy column mapping cho dataset type này
        if column_mapping and dtype in column_mapping:
            text_col = column_mapping[dtype].get('text')
            audio_col = column_mapping[dtype].get('audio')
        else:
            print(f"⚠️ No column mapping for {dtype}, skipping...")
            continue
        
        for f in tqdm(files, desc=f"Loading {dtype}"):
            try:
                ds = load_dataset(
                    "parquet",
                    data_files=f,
                    split="train",
                    cache_dir=cache_dir or "/raid/voicebot/cache/datasets",
                )
                
                required = [text_col, audio_col]
                missing = [c for c in required if c not in ds.column_names]
                if missing:
                    print(f"⚠️ Skip {f}: missing {missing}")
                    continue
                
                # Rename về cột chuẩn
                ds = ds.select_columns(required)
                if text_col != 'text':
                    ds = ds.rename_column(text_col, 'text')
                if audio_col != 'audio':
                    ds = ds.rename_column(audio_col, 'audio')
                
                ds = ds.cast_column('audio', Audio(sampling_rate=24000, decode=False))
                datasets_list.append(ds)
                
            except Exception as e:
                print(f"⚠️ Error loading {f}: {e}")
    
    if not datasets_list:
        raise ValueError("No valid parquet files loaded!")
    
    train_ds = concatenate_datasets(datasets_list)
    print(f"\n✅ Total merged: {len(train_ds)} examples")
    
    return train_ds

schemas = get_all_schemas("/raid/voicebot/datasets/final_dataset")