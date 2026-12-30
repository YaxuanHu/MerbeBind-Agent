import torch
import torch.nn as nn
import torch.nn.functional as F

import sys, os

target = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, target)


class mgppiconv_rbd_only(nn.Module):
    def __init__(self, topk=3):
        super(mgppiconv_rbd_only, self).__init__()

        dim = 256
        self.embedding_input_dim = 1280
        self.topk = topk
        self.long_dim = dim
        self.short_dim = dim
        self.cat_dim = dim
        self.latent_dim = 128
        self.initial_rho = 1.0

        # Function to create multi-head attention layers
        def create_attention_layers(embed_dim, num_heads, num_layers=2):
            return nn.ModuleList([nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads) for _ in range(num_layers)])

        # Define multi-head attention layers
        self.rbd_diff_attention = create_attention_layers(self.short_dim, 8)
        self.rbd_weighted_attention = create_attention_layers(self.short_dim, 8)
        self.multihead_attention = create_attention_layers(self.cat_dim, 8)

        # Create the branches (prediction, regression, latent confounder)
        def create_branch(input_dim, output_dim, hidden_dim=None):
            hidden_dim = hidden_dim or input_dim
            return nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, output_dim)
            )

        # Prediction, regression, and latent confounder branches
        self.prediction_branch = create_branch(self.cat_dim, 2, self.latent_dim)  # Classification
        self.regression_branch = create_branch(self.cat_dim, 1, self.latent_dim)  # Regression
        self.latent_confounder_branch = create_branch(self.short_dim, 3, self.latent_dim)  # 3-class task

        # Convolution layers for RBD attention
        def create_conv_branch(input_dim, hidden_dim=512, output_dim=dim):
            return nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, output_dim),
                nn.ReLU()
            )

        self.rbd_attention_conv = create_conv_branch(self.embedding_input_dim)
        self.rbd_diff_conv = create_conv_branch(self.embedding_input_dim)

        # Learnable rho parameter
        self.rho = nn.Parameter(torch.tensor(self.initial_rho, dtype=torch.float), requires_grad=True)

    def forward(self, batch):
        # Extract the data from the batch
        rbd_embedding = batch["rbd_embedding"]
        rbd_key_padding_mask = batch["rbd_key_padding_mask"]
        rbd_topk_embedding = batch["rbd_topk_embedding"]

        # ------------------- 病毒部分 -------------------
        rbd_topk_embedding = rbd_topk_embedding.unsqueeze(-1).expand(-1, -1, self.embedding_input_dim)
        rbd_attention_output = 0.5 * rbd_embedding + 0.5 * rbd_topk_embedding
        rbd_attention_output = self.rbd_attention_conv(rbd_attention_output)
        rbd_attention_output = rbd_attention_output.transpose(0, 1)

        rbd_diff_attention_output = rbd_embedding - rbd_topk_embedding
        rbd_diff_attention_output = self.rbd_diff_conv(rbd_diff_attention_output)
        rbd_diff_attention_output = rbd_diff_attention_output.transpose(0, 1)

        for attn_layer in self.rbd_weighted_attention:
            rbd_attention_output, _ = attn_layer(
                rbd_attention_output, rbd_attention_output, rbd_attention_output,
                key_padding_mask=rbd_key_padding_mask
            )
        for attn_layer in self.rbd_diff_attention:
            rbd_diff_attention_output, _ = attn_layer(
                rbd_diff_attention_output, rbd_diff_attention_output, rbd_diff_attention_output,
                key_padding_mask=rbd_key_padding_mask
            )

        # ------------------- 多头注意力融合 -------------------
        fused_output = torch.cat([rbd_attention_output, rbd_diff_attention_output], dim=0)

        for attn_layer in self.multihead_attention:
            fused_output, _ = attn_layer(
                fused_output, fused_output, fused_output,
            )

        # 分类分支
        logits_prediction = self.prediction_branch(fused_output)

        # 回归分支
        regression_output = self.regression_branch(fused_output)

        return {
            "prediction": logits_prediction,
            "regression": regression_output,
        }

    def compute_loss(self, outputs: dict, labels: torch.Tensor, regression_labels: torch.Tensor,
                     alpha: float = 50.0, beta: float = 50.0,
                     threshold: float = 0.5, margin: float = 0.02,
                     return_components: bool = False):
        """
        计算联合损失
        :param outputs: 模型的输出字典
        :param labels: 分类任务的真实标签
        :param regression_labels: 回归任务的真实标签（亲和力）
        :param alpha: 回归损失的权重
        :param beta: 阈值跨越惩罚的权重
        :param threshold: 用于判定正负的亲和力阈值
        :param margin: 阈值两侧的安全距离，要求预测离阈值有一定间隔
        :param return_components: 是否同时返回各项损失明细，便于日志监控
        :return: 联合损失值（或附带各项明细的字典）
        """

        # 分类损失 (Cross-Entropy Loss)
        prediction_loss = F.cross_entropy(torch.nanmean(outputs["prediction"], dim=0), labels)

        # 回归预测值
        pred_aff = torch.nanmean(outputs["regression"], dim=0).squeeze()

        # 回归损失 (Mean Squared Error Loss)
        regression_loss = F.mse_loss(pred_aff, regression_labels)

        # 阈值跨越惩罚 (Threshold-crossing Penalty)
        # 真实值应在阈值之上但预测偏低，或真实值应在阈值之下但预测偏高，则重罚。
        # 使用 relu 实现 hinge：只有越过到错误一侧（或不满足 margin 安全距离）才产生损失。
        true_above = regression_labels >= threshold
        penalty = torch.where(
            true_above,
            F.relu(threshold + margin - pred_aff),
            F.relu(pred_aff - (threshold - margin)),
        )
        # 平方放大：跨得越远，罚得越狠
        threshold_loss = (penalty ** 2).mean()

        # 总损失
        total_loss = prediction_loss + alpha * regression_loss + beta * threshold_loss

        if return_components:
            return {
                "total_loss": total_loss,
                "prediction_loss": prediction_loss.detach(),
                "regression_loss": regression_loss.detach(),
                "threshold_loss": threshold_loss.detach(),
            }

        return total_loss


