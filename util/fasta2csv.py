from Bio import SeqIO
import pandas as pd

# 输入和输出文件名
# fasta_file = 'data/ACE-AA.fasta'  # 替换为你的FASTA文件名
# csv_file = 'data/ACEseq.csv'      # 输出CSV文件名
# fasta_file = 'data/RBD_AA.fasta'  # 替换为你的FASTA文件名
# csv_file = 'data/RBDseq.csv'      # 输出CSV文件名
fasta_file = 'data/combined_sequences.fasta'  # 替换为你的FASTA文件名
csv_file = 'data/add_seq.csv'      # 输出CSV文件名

# 存储ID和序列的列表
data = []

# 读取FASTA文件
for record in SeqIO.parse(fasta_file, "fasta"):
    # 提取ID并获取第一项
    record_id = record.id
    # record_id = record.id.split(' ')[0]   #RBD
    # record_id = record.id.split('-')[0]  #ACE
    sequence = str(record.seq).replace('-', '')
    data.append([record_id, sequence])

# 创建DataFrame并保存为CSV
df = pd.DataFrame(data, columns=['id', 'seq'])
df.to_csv(csv_file, index=False)

print(f"转换完成，已保存为 {csv_file}")
