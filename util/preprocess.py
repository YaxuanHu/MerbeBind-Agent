import pandas as pd
import re
import os

# filetype = "train"  # 可选 "train" 或 "test"
filetype = "test"  # 可选 "train" 或 "test"
# 输入文件路径
input_path = f"data/minimax.csv"
output_path = f"data/minimax_processed.csv"
# input_path = f"20250929/org_data/Merbecovirus_{filetype}.csv"
# output_path = f"20250929/org_data/Merbecovirus_{filetype}_processed.csv"

# 读取CSV
df = pd.read_csv(input_path)

# 标准化id：所有非字母数字字符替换为 "_"
def normalize_id(s):
    return re.sub(r'[^A-Za-z0-9]+', '_', str(s))

df['id'] = df['id'].apply(normalize_id)

# 生成label
def make_label(aff):
    try:
        aff_float = float(aff)
    except:
        return None
    return "1" if aff_float > 0.005 else "0"

df['label'] = df['aff'].apply(make_label)

# 保存结果
os.makedirs(os.path.dirname(output_path), exist_ok=True)
df.to_csv(output_path, index=False)

print("处理完成，生成文件:", output_path)
print(df.head())
