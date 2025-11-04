from datasets import load_dataset
import json
from tqdm import tqdm
import os

# 加载数据集
ds = load_dataset("swulling/gsm8k_chinese")

# 输出目录
output_dir = "/home/feng/codes/llm_related/grpo_from_scratch/datasets"
os.makedirs(output_dir, exist_ok=True)

for split, datas in ds.items():
    the_datasets = []

    for data in tqdm(datas, desc=f"Processing {split}"):
        # 提取所有键值
        cur_data = {k: data[k] for k in data.keys()}
        the_datasets.append(cur_data)
    
    # 保存路径
    datasets_tag = "gsm8k_chinese"
    save_dir = os.path.join(output_dir, datasets_tag)
    os.makedirs(save_dir, exist_ok=True)
    
    output_json_path = os.path.join(save_dir, f"{split}.json")

    # ✅ 正确保存 JSON（注意这里原来用了 json.dumps 而不是 dump）
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(the_datasets, f, ensure_ascii=False, indent=2)

    print(f"✅ Saved {split} dataset to: {output_json_path}")
