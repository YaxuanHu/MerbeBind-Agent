import os
import sys

import torch
from torch.utils.data import DataLoader
import pandas as pd
from tqdm import tqdm

# 将当前文件所在目录加入 sys.path，以便同目录 import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict_dataset import mgppi_with_uncertain_predict
from TransformerClassifier import TransformerClassifier

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# 项目根目录 —— 不再 chdir，避免路径歧义
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 定义数据集和数据加载器
rbd_embedding_dir = os.path.join(PROJECT_ROOT, 'all_embedding')
train_csv_file = os.path.join(PROJECT_ROOT, 'data', 'split', 'overall_train.csv')

val_dataset = mgppi_with_uncertain_predict(
    rbd_embedding_dir=rbd_embedding_dir,
    train_csv_file=train_csv_file,
)
val_dataloader = DataLoader(val_dataset, batch_size=32)
print("Init DATA success!")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

checkpoint_path = os.environ.get(
    'MERBECO_CHECKPOINT',
    os.path.join(PROJECT_ROOT, 'weight', 'best_aff.ckpt'),
)

print(f"Evaluating checkpoint: {checkpoint_path}")

# 创建模型实例
model = TransformerClassifier(
    model_name='rbd_only',
)

model.load_state_dict(torch.load(checkpoint_path)['state_dict'])

# 将模型转移到GPU并行
if torch.cuda.device_count() > 1:
    model = torch.nn.DataParallel(model)
model = model.cuda()

# 设置模型为评估模式
model.eval()

results = []

with torch.no_grad():
    for batch in tqdm(val_dataloader, desc="Processing:"):
        rbd_id = batch["rbd_id"]
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                batch[key] = value.to(device)
        outputs = model(batch)
        logits = outputs['prediction']
        logits = torch.nanmean(outputs["prediction"], dim=0)
        affs = outputs['regression']
        affs = torch.nanmean(outputs["regression"], dim=0).squeeze()

        # 收集结果
        for rbd, logit, aff in zip(rbd_id, logits, affs):
            probs = torch.softmax(logit, dim=-1).cpu()
            predict_label = torch.argmax(probs).item()
            # 后纠正：预测值应在 0-1，大于1则取1，小于0则取0
            aff_value = min(max(aff.item(), 0.0), 1.0)
            results.append({
                'RBD_id': rbd,
                'predict_label': predict_label,
                'logits': probs[predict_label].item(),
                'aff': aff_value,
            })


# 创建 DataFrame 并保存为 CSV 文件
results_df = pd.DataFrame(results)
output_filename = os.path.join(PROJECT_ROOT, 'data', 'predict_train.csv')
os.makedirs(os.path.dirname(output_filename), exist_ok=True)
results_df.to_csv(output_filename, index=False)
print(f"Results saved to {output_filename}")
