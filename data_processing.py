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

# Set up for reproducibility and output redirection
seeds = [42]
if os.path.exists("output_biosnap_fulldata.txt"):
    os.remove("output_biosnap_fulldata.txt")
sys.stdout = open('output_biosnap_fulldata.txt', 'w')

torch.autograd.set_detect_anomaly(True)


# Initialize BPE for drug and protein sequences
vocab_path_protein = '/mnt/research/Datta_Aniruddha/Students/Mondal_Madhurima/SAM-DTI/MolTrans/ESPF/protein_codes_uniprot.txt'
bpe_codes_protein = codecs.open(vocab_path_protein)
pbpe = BPE(bpe_codes_protein, merges=-1, separator='')

sub_csv_protein = pd.read_csv('/mnt/research/Datta_Aniruddha/Students/Mondal_Madhurima/SAM-DTI/MolTrans/ESPF/subword_units_map_uniprot.csv')
idx2word_p = sub_csv_protein['index'].values
words2idx_p = dict(zip(idx2word_p, range(0, len(idx2word_p))))

vocab_path_drug = '/mnt/research/Datta_Aniruddha/Students/Mondal_Madhurima/SAM-DTI/MolTrans/ESPF/drug_codes_chembl.txt'
bpe_codes_drug = codecs.open(vocab_path_drug)
dbpe = BPE(bpe_codes_drug, merges=-1, separator='')

sub_csv_drug = pd.read_csv('/mnt/research/Datta_Aniruddha/Students/Mondal_Madhurima/SAM-DTI/MolTrans/ESPF/subword_units_map_chembl.csv')
idx2word_d = sub_csv_drug['index'].values
words2idx_d = dict(zip(idx2word_d, range(0, len(idx2word_d))))

def drug2emb_encoder(x, max_d):
    t1 = dbpe.process_line(x).split()
    try:
        i1 = np.asarray([words2idx_d.get(i, 0) for i in t1])
    except KeyError:
        i1 = np.array([0])

    l = len(i1)
    if l < max_d:
        i = np.pad(i1, (0, max_d - l), 'constant', constant_values=0)
        input_mask = ([1] * l) + ([0] * (max_d - l))
    else:
        i = i1[:max_d]
        input_mask = [1] * max_d

    return i, np.asarray(input_mask)

def protein2emb_encoder(x, max_p):
    t1 = pbpe.process_line(x).split()
    try:
        i1 = np.asarray([words2idx_p.get(i, 0) for i in t1])
    except KeyError:
        i1 = np.array([0])

    l = len(i1)
    if l < max_p:
        i = np.pad(i1, (0, max_p - l), 'constant', constant_values=0)
        input_mask = ([1] * l) + ([0] * (max_p - l))
    else:
        i = i1[:max_p]
        input_mask = [1] * max_p

    return i, np.asarray(input_mask)

# Negative sampling function
def negative_sampling(df, num_neg_samples=None):
    df_neg = df.copy()
    df_neg['Label'] = 0
    df_neg['SMILES'] = df_neg['SMILES'].sample(frac=1.0, random_state=42).reset_index(drop=True)
    df_neg['Target Sequence'] = df_neg['Target Sequence'].sample(frac=1.0, random_state=42).reset_index(drop=True)
    
    if num_neg_samples:
        df_neg = df_neg.sample(n=num_neg_samples, random_state=42).reset_index(drop=True)
    
    return df_neg

# Dataset class for DTI
class DTI_Dataset(Dataset):
    def __init__(self, df, labels, drug_dim, protein_dim):
        self.df = df
        self.labels = labels
        self.max_d = drug_dim
        self.max_p = protein_dim

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        d = self.df.iloc[index]['SMILES']
        p = self.df.iloc[index]['Target Sequence']
        y = self.labels[index]

        d_v, d_mask = drug2emb_encoder(d, self.max_d)
        p_v, p_mask = protein2emb_encoder(p, self.max_p)

        return torch.tensor(d_v, dtype=torch.long), torch.tensor(p_v, dtype=torch.long), torch.tensor(d_mask, dtype=torch.float32), torch.tensor(p_mask, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

# Embeddings class
class Embeddings(nn.Module):
    def __init__(self, vocab_size, emb_size, max_seq_len, dropout_rate):
        super(Embeddings, self).__init__()
        self.emb = nn.Embedding(vocab_size, emb_size)
        self.position_embeddings = nn.Embedding(max_seq_len, emb_size)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, input_ids):
        seq_length = input_ids.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=input_ids.device)
        position_ids = position_ids.unsqueeze(0).expand_as(input_ids)

        word_embeddings = self.emb(input_ids)
        position_embeddings = self.position_embeddings(position_ids)
        embeddings = word_embeddings + position_embeddings
        embeddings = self.dropout(embeddings)
        return embeddings
