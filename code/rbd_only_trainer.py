import os
import sys
import logging

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.strategies import DDPStrategy

# 将当前文件所在目录加入 sys.path，以便同目录 import
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset import dataset
from TransformerClassifier import TransformerClassifier

# os.environ["CUDA_VISIBLE_DEVICES"] = "4,5"
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"

# 项目根目录 —— 不要再 chdir，避免 DDP 子进程找不到脚本
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

log_filepath = os.path.join(PROJECT_ROOT, "log")
os.makedirs(log_filepath, exist_ok=True)
log_filename = os.path.join(log_filepath, 'rbd_only_trainer.log')

# 如果日志文件存在，则删除
if os.path.exists(log_filename):
    os.remove(log_filename)

# Setup logger
logging.basicConfig(filename=log_filename, level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')

# 也可以将日志输出到控制台
console = logging.StreamHandler()
console.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
console.setFormatter(formatter)
logging.getLogger().addHandler(console)

logging.info("Logging has started.")

num_files = 1

# 五折交叉验证
for fold in range(num_files):
    logging.info(f"Fold {fold + 1}")

    # 训练集和验证集文件路径（使用绝对路径，避免依赖工作目录）
    train_file = os.path.join(PROJECT_ROOT, 'data', 'split', 'overall_train.csv')
    val_file = os.path.join(PROJECT_ROOT, 'data', 'split', 'overall_train.csv')

    # 加载训练集和验证集
    rbd_embedding_dir = os.path.join(PROJECT_ROOT, 'all_embedding')
    train_dataset = dataset(csv_file=train_file, rbd_embedding_dir=rbd_embedding_dir)
    val_dataset = dataset(csv_file=val_file, rbd_embedding_dir=rbd_embedding_dir)

    train_dataloader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=16)

    checkpoint_callbacks = []

    # 准确率最佳的 10 个（越大越好）
    acc_checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(PROJECT_ROOT, 'weight', 'checkpoints'),
        filename=f'fold{fold}-best_acc-{{epoch:02d}}-{{acc:.4f}}',
        monitor='acc',
        mode='max',
        save_top_k=10,
    )
    checkpoint_callbacks.append(acc_checkpoint_callback)

    # 亲和力最佳的 10 个（val_loss 为亲和力 MSE，越小越好）
    aff_checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(PROJECT_ROOT, 'weight', 'checkpoints'),
        filename=f'fold{fold}-best_aff-{{epoch:02d}}-{{val_loss:.4f}}',
        monitor='val_loss',
        mode='min',
        save_top_k=10,
    )
    checkpoint_callbacks.append(aff_checkpoint_callback)

    model = TransformerClassifier(
        model_name='rbd_only',
    )

    # 创建训练器并训练模型
    trainer = pl.Trainer(
        max_epochs=25,
        accelerator='gpu',
        devices=2,
        strategy=DDPStrategy(find_unused_parameters=True),
        callbacks=checkpoint_callbacks
    )
    trainer.fit(model,
                train_dataloader,
                val_dataloader)
