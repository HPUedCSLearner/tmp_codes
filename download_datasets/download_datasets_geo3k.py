from datasets import load_dataset
import json
from tqdm import tqdm
import os

# 加载数据集
ds = load_dataset("hiyouga/geometry3k")

# 输出目录
output_dir = "/home/feng/codes/llm_related/grpo_from_scratch/datasets/geometry3k"
os.makedirs(output_dir, exist_ok=True)

for split, datas in ds.items():
    the_datasets = []

    for i, data in tqdm(enumerate(datas), desc=f"Processing {split}"):
        # 提取所有键值
        # import pdb; pdb.set_trace()

        png_name = f"{split}_{i}.png"
        png_path = os.path.join(output_dir, "images", png_name)
        image_paths = []

        for img in data['images']:
            os.makedirs(os.path.dirname(png_path), exist_ok=True)

            img.save(png_path, format="png")
            image_paths.append(png_path)
        


        # 复制数据
        cur_data = {k: data[k] for k in data.keys()}
        # 覆盖关键数据
        cur_data['images'] = image_paths

        the_datasets.append(cur_data)
    
    # 保存路径
    output_json_path = os.path.join(output_dir, f"{split}.json")

    # ✅ 正确保存 JSON（注意这里原来用了 json.dumps 而不是 dump）
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(the_datasets, f, ensure_ascii=False, indent=2)

    print(f"✅ Saved {split} dataset to: {output_json_path}")
