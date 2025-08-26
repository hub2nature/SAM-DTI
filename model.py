import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import codecs
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import copy
import math
import time
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, roc_curve, average_precision_score, confusion_matrix, recall_score, precision_score, f1_score
from torch.autograd import Variable
import sys
import os
import random
from subword_nmt.apply_bpe import BPE
from data_processing import Embeddings


# Set up for reproducibility and output redirection
seeds = [42]
if os.path.exists("output_biosnap_fulldata.txt"):
    os.remove("output_biosnap_fulldata.txt")
sys.stdout = open('output_biosnap_fulldata.txt', 'w')

torch.autograd.set_detect_anomaly(True)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, emb_size, num_heads):
        super(MultiHeadSelfAttention, self).__init__()
        self.num_heads = num_heads
        self.emb_size = emb_size

        self.query = nn.Linear(emb_size, emb_size)
        self.key = nn.Linear(emb_size, emb_size)
        self.value = nn.Linear(emb_size, emb_size)

        self.fc_out = nn.Linear(emb_size, emb_size)

    def forward(self, x):
        batch_size, seq_length, emb_size = x.shape
        assert emb_size == self.emb_size

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # Split embedding into self.num_heads different pieces
        q = q.view(batch_size, seq_length, self.num_heads, self.emb_size // self.num_heads)
        k = k.view(batch_size, seq_length, self.num_heads, self.emb_size // self.num_heads)
        v = v.view(batch_size, seq_length, self.num_heads, self.emb_size // self.num_heads)

        # Transpose to get dimensions [batch_size, num_heads, seq_length, emb_size // num_heads]
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)

        energy = torch.matmul(q, k.permute(0, 1, 3, 2)) / (self.emb_size ** (1 / 2))
        attention = torch.softmax(energy, dim=-1)

        out = torch.matmul(attention, v)

        # Reshape back to [batch_size, seq_length, emb_size]
        out = out.permute(0, 2, 1, 3).contiguous()
        out = out.view(batch_size, seq_length, emb_size)

        out = self.fc_out(out)
        return out

class ResidualBlock(nn.Module):
    def __init__(self, emb_size):
        super(ResidualBlock, self).__init__()
        self.multi_head_attention = MultiHeadSelfAttention(emb_size, num_heads=8)
        self.layer_norm = nn.LayerNorm(emb_size)
        self.fc = nn.Sequential(
            nn.Linear(emb_size, emb_size * 4),
            nn.ReLU(),
            nn.Linear(emb_size * 4, emb_size)
        )
        self.dropout = nn.Dropout(0.37)

    def forward(self, x):
        # Apply multi-head self-attention and add the residual
        attention = self.multi_head_attention(x)
        x = self.layer_norm(attention + x)

        # Apply feed-forward network and add the residual
        fc_out = self.fc(x)
        x = self.layer_norm(fc_out + x)

        return x

class SpatialAttention(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(SpatialAttention, self).__init__()
        self.query_conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.key_conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.value_conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.gamma = nn.Parameter(torch.zeros(1)*0.5)
        self.layer_norm = nn.LayerNorm([128, 50, 100])  # or use out.size()[1:] if known


    def forward(self, x):
        batch_size, C, H, W = x.size()

        # Apply convolutions to get the query, key, and value tensors
        query = self.query_conv(x).view(batch_size, -1, W * H)  # B x C' x (H * W)
        key = self.key_conv(x).view(batch_size, -1, W * H)  # B x C' x (H * W)
        value = self.value_conv(x).view(batch_size, -1, W * H)  # B x C' x (H * W)

        # Transpose key tensor for matrix multiplication
        key = key.permute(0, 2, 1)  # B x (H * W) x C'

        # Compute the attention map
        attention = torch.bmm(query, key)  # B x C' x C'
        attention = F.relu(attention) 
        attention = F.softmax(attention, dim=-1)
        # attention = torch.sigmoid(attention)


        # Apply the attention map to the value tensor
        out = torch.bmm(attention, value)  # B x C' x (H * W)

        # Reshape the output tensor back to the original spatial dimensions
        out = out.view(batch_size, C, H, W)  # B x C' x H x W

        # Combine the attention output with the original input (skip connection)
        out = self.gamma * out + x

        out = F.relu(out)
        # out = nn.LayerNorm(out.size()[1:])(out)
        out = F.layer_norm(out, out.size()[1:])


        return out

class BIN_Interaction_With_SpatialAttention(nn.Module):
    def __init__(self, **config):
        super(BIN_Interaction_With_SpatialAttention, self).__init__()
        self.max_d = config['max_drug_seq']
        self.max_p = config['max_protein_seq']
        self.emb_size = config['emb_size']
        self.dropout_rate = config['dropout_rate']
        self.num_heads = config['num_attention_heads']

        self.demb = Embeddings(config['input_dim_drug'], self.emb_size, self.max_d, self.dropout_rate)
        self.pemb = Embeddings(config['input_dim_target'], self.emb_size, self.max_p, self.dropout_rate)

        self.residual_block_drug = ResidualBlock(self.emb_size)
        self.residual_block_protein = ResidualBlock(self.emb_size)

        self.spatial_attention = SpatialAttention(in_channels=128, out_channels=128)

        self.cnn_layer = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1)

        
        self.decoder = nn.Sequential(
            nn.Linear(128*50*100, 512),
            nn.ReLU(True),
            nn.BatchNorm1d(512),
            nn.Dropout(self.dropout_rate),
            nn.Linear(512, 1)
            # nn.ReLU(True),
            # nn.BatchNorm1d(64),
            # nn.Linear(64, 1)
            # nn.ReLU(True),
            # nn.Linear(32, 1)
        )

        # # Linear decoder instead of MLP
        # self.decoder = nn.Sequential(
        #     nn.Linear(128 * 50 * 100, 1)
        # )


    def forward(self, d, p, d_mask, p_mask):
        batch_size = d.size(0)

        d_emb = self.demb(d)
        p_emb = self.pemb(p)

        # Apply residual blocks
        d_emb = self.residual_block_drug(d_emb)
        p_emb = self.residual_block_protein(p_emb)

        d_emb = d_emb.transpose(0, 1)
        p_emb = p_emb.transpose(0, 1)

        d_aug = d_emb.unsqueeze(1).expand(-1, self.max_p, -1, -1)
        p_aug = p_emb.unsqueeze(0).expand(self.max_d, -1, -1, -1)

        pair_act = d_aug * p_aug

        # Transpose to get channels as the second dimension
        pair_act = pair_act.permute(2, 3, 0, 1)  # New shape should be [batch_size, channels, H, W]

        i_v = self.spatial_attention(pair_act)
        # i_v = self.cnn_layer(pair_act)

        i_v = self.spatial_attention(i_v)


        f = i_v.view(batch_size, -1)

        # f = i_v.reshape(batch_size, -1)

        score = self.decoder(f)
        
        return score
