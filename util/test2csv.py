import csv
import re

def normalize_id(id_str: str) -> str:
    """
    将id中的特殊符号替换为下划线，仅保留字母数字下划线
    """
    # 替换非字母数字符号为下划线
    return re.sub(r'[^A-Za-z0-9_]+', '_', id_str)


def parse_fasta_to_csv(input_path: str, output_path: str):
    sequences = {}
    current_id = None
    current_seq = []

    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            # FASTA ID 行
            if line.startswith(">"):
                # 如果存在上一个序列，保存
                if current_id is not None:
                    sequences[current_id] = "".join(current_seq)

                raw_id = line[1:]  # 去掉 '>'
                norm_id = normalize_id(raw_id)
                current_id = norm_id
                current_seq = []
            else:
                current_seq.append(line)

        # 文件末尾最后一个序列写入
        if current_id is not None:
            sequences[current_id] = "".join(current_seq)

    # 写出CSV
    with open(output_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["id", "sequence"])
        for seq_id, seq in sequences.items():
            writer.writerow([seq_id, seq])


if __name__ == "__main__":
    input_path = "data/combined_sequences.fasta"
    output_path = "data/combined_sequences.csv"

    parse_fasta_to_csv(input_path, output_path)
    print(f"数据已成功写入: {output_path}")
