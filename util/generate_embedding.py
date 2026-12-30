import torch
import os
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForMaskedLM
# from esm.pretrained import ESM3_sm_open_v0
import pytorch_lightning as pl
from pytorch_lightning.strategies import DDPStrategy

# Set the environment variable for CUDA devices
os.environ['CUDA_VISIBLE_DEVICES'] = "0,1,2,3"
# os.environ['CUDA_VISIBLE_DEVICES'] = "4,5,6,7"


# ESM-2 model name or local directory (override via ESM2_WEIGHTS env var)
ESM2_MODEL_PATH = os.environ.get("ESM2_WEIGHTS", "facebook/esm2_t33_650M_UR50D")

# Custom dataset class for loading sequences from CSV
class SequenceDataset(Dataset):
    def __init__(self, csv_file, max_length=1024):
        self.data = pd.read_csv(csv_file)
        self.tokenizer = AutoTokenizer.from_pretrained(ESM2_MODEL_PATH)
        self.max_length = max_length
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sequence = self.data.iloc[idx]['seq']
        seq_id = self.data.iloc[idx]['id']
        encoded_sequence = self.tokenizer(sequence, truncation=True, return_tensors='pt')
        return seq_id, encoded_sequence
    
    # Custom collate function
    def collate_fn(self, batch):
        seq_id, encoded_sequence = zip(*batch)
        sequence_tokens = {key: torch.cat([item[key] for item in encoded_sequence]) for key in encoded_sequence[0]}

        inputs = {
            "seq_id": seq_id,
            "sequence_tokens": sequence_tokens
        }
        return inputs
    

    
# Custom PyTorch Lightning Module for ESM3
class EmbeddingGenerator(pl.LightningModule):
    def __init__(self, output_dir, use_pooling=False):
        super().__init__()
        self.model = AutoModelForMaskedLM.from_pretrained(ESM2_MODEL_PATH, output_hidden_states=True)
        self.output_dir = output_dir
        self.use_pooling = use_pooling  # Hyperparameter for pooling
        os.makedirs(output_dir, exist_ok=True)

    def forward(self, sequence_tokens):
        with torch.no_grad():
            model_embedding = self.model(sequence_tokens['input_ids'])
        return model_embedding

    def predict_step(self, batch, batch_idx):
        sequence_tokens = batch['sequence_tokens']
        seq_ids = batch['seq_id']
        # 先判断文件是否存在
        for i, seq_id in enumerate(seq_ids):
            output_path = os.path.join(self.output_dir, f"{seq_id}.npy")
            if os.path.exists(output_path):
                # 如果已存在则跳过
                continue

            embeddings = self.forward(sequence_tokens)["hidden_states"][-1]
            self.save_embeddings([seq_id], embeddings[i:i+1])  # 单个序列传入保存

    def save_embeddings(self, seq_ids, embeddings):
        # for i, seq_id in enumerate(seq_ids):
        embedding = embeddings[0][1:-1]  # Assuming this is of shape [sequence_length, embedding_dim]

        # Apply pooling if enabled
        if self.use_pooling:
            pooled_embedding = embedding.mean(dim=0).cpu().numpy()  # Mean pooling
        else:
            pooled_embedding = embedding.cpu().numpy()  # No pooling

        # Define the output path
        output_path = os.path.join(self.output_dir, f"{seq_ids[0]}.npy")

        # Save the embedding as a .npy file
        np.save(output_path, pooled_embedding)


# Function to process a specific CSV file and save embeddings
def process_single_csv_file(csv_file, ebd_directory):
    # Create output subdirectory named after the CSV file (without extension)
    csv_filename = os.path.basename(csv_file)
    # subfolder_name = os.path.splitext(csv_filename)[0]
    # subfolder_path = os.path.join(ebd_directory, subfolder_name)
    os.makedirs(ebd_directory, exist_ok=True)

    # Load dataset and dataloader
    dataset = SequenceDataset(csv_file)
    dataloader = DataLoader(dataset, batch_size=1, collate_fn=dataset.collate_fn)

    # Initialize model and trainer
    model = EmbeddingGenerator(output_dir=ebd_directory)
    trainer = pl.Trainer(
        strategy=DDPStrategy(find_unused_parameters=False),
        devices=4,  # Assuming 4 GPUs
        accelerator="gpu",
        precision=16
    )

    # Predict and save embeddings for the current CSV file
    print(f"Processing file: {csv_filename}")
    trainer.predict(model, dataloader)
    print(f"Embeddings saved in: {ebd_directory}")


if __name__ == "__main__":
    csv_file = 'data/combined_sequences.csv'
    ebd_directory = 'all_embedding'
    process_single_csv_file(csv_file, ebd_directory)
