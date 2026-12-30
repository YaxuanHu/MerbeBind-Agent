import os
import sys
import logging

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.functional import cross_entropy
from sklearn.metrics import accuracy_score, roc_auc_score, recall_score, f1_score, average_precision_score, matthews_corrcoef

# 将当前文件所在目录加入 sys.path，以便同目录 import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rbd_only_model import mgppiconv_rbd_only


class TransformerClassifier(pl.LightningModule):
    def __init__(self, model_name='rbd_only'):
        super(TransformerClassifier, self).__init__()
        self.model_name = model_name

        if model_name == 'rbd_only':
            self.model = mgppiconv_rbd_only()
        else:
            raise ValueError(f"Unsupported model_name: {model_name}")

        self.probabilities = []
        self.predictions = []
        self.ground_truths = []
        self.training_losses = []

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        labels = batch["label"]
        aff = batch["affinity"]
        logits = self.model(batch)
        loss_dict = self.model.compute_loss(logits, labels, aff, return_components=True)
        loss = loss_dict["total_loss"]

        self.log('train_loss', loss)
        self.log('train_prediction_loss', loss_dict["prediction_loss"])
        self.log('train_regression_loss', loss_dict["regression_loss"])
        self.log('train_threshold_loss', loss_dict["threshold_loss"])
        logging.info(
            f"train_loss: {loss}, prediction_loss: {loss_dict['prediction_loss']}, "
            f"regression_loss: {loss_dict['regression_loss']}, "
            f"threshold_loss: {loss_dict['threshold_loss']}"
        )
        self.training_losses.append(loss.detach())
        return loss


    def on_train_epoch_end(self):
        if self.training_losses:
            avg_loss = torch.stack(self.training_losses).mean()
            self.log('avg_train_loss', avg_loss, prog_bar=True, on_epoch=True)
            logging.info(f"[on_train_epoch_end] avg_train_loss: {avg_loss:.4f}")
        self.training_losses.clear()

    def validation_step(self, batch, batch_idx):
        labels = batch["label"]
        affs = batch["affinity"]
        logits = self.model(batch)["prediction"]
        logits = torch.nanmean(logits, dim=0)
        predict_affs = self.model(batch)["regression"]
        predict_affs = torch.nanmean(predict_affs, dim=0)
        loss = F.mse_loss(predict_affs.squeeze(), affs) * 50

        self.log('val_loss', loss, on_step=False, on_epoch=True)
        self.predictions.append(torch.argmax(logits, dim=1).detach().cpu())
        probabilities = torch.softmax(logits, dim=1)[:, 1].detach().cpu()
        self.probabilities.append(probabilities)
        self.ground_truths.append(labels.detach().cpu())

    def on_validation_epoch_end(self):
        all_predictions = torch.cat(self.predictions).numpy()
        all_ground_truths = torch.cat(self.ground_truths).numpy()
        all_probabilities = torch.cat(self.probabilities).numpy()

        # 计算平均 accuracy
        acc = self.acc_func(all_predictions, all_ground_truths)
        self.log('acc', acc, on_epoch=True, prog_bar=True)

        # 计算全局 recall
        recall = self.recall_func(all_predictions, all_ground_truths)
        self.log('recall', recall, on_epoch=True, prog_bar=True)

        # 计算 F1-Score
        f1 = self.f1_func(all_predictions, all_ground_truths)
        self.log('f1', f1, on_epoch=True, prog_bar=True)

        # 计算 AUC
        auc = self.auc_func(all_probabilities, all_ground_truths)
        self.log('auc', auc, on_epoch=True, prog_bar=True)

        # 计算 AUPRC
        auprc = self.auprc_func(all_probabilities, all_ground_truths)
        self.log('auprc', auprc, on_epoch=True, prog_bar=True)

        # 计算 MCC
        mcc = self.mcc_func(all_predictions, all_ground_truths)
        self.log('mcc', mcc, on_epoch=True, prog_bar=True)

        # 清空存储
        self.probabilities.clear()
        self.predictions.clear()
        self.ground_truths.clear()

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=1e-4)

    def criterion(self, logits, labels):
        loss = cross_entropy(logits, labels)
        return loss

    def acc_func(self, predictions, labels):
        try:
            acc = accuracy_score(labels, predictions)
        except ValueError:
            acc = 0.0
        return acc

    def auc_func(self, probabilities, labels):
        try:
            auc = roc_auc_score(labels, probabilities)
        except ValueError:
            auc = 0.0
        return auc

    def recall_func(self, predictions, labels):
        try:
            recall = recall_score(labels, predictions, average='binary')
        except ValueError:
            recall = 0.0
        return recall

    def f1_func(self, predictions, labels):
        try:
            f1 = f1_score(labels, predictions, average='binary')
        except ValueError:
            f1 = 0.0
        return f1

    def auprc_func(self, probabilities, labels):
        try:
            auprc = average_precision_score(labels, probabilities)
        except ValueError:
            auprc = 0.0
        return auprc

    def mcc_func(self, predictions, labels):
        try:
            mcc = matthews_corrcoef(labels, predictions)
        except ValueError:
            mcc = 0.0
        return mcc
