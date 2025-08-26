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

# Updated configuration function
def BIN_config_DBPE():
    config = {}
    config['batch_size'] = 64
    config['input_dim_drug'] = 23532
    config['input_dim_target'] = 16693
    config['train_epoch'] = 100
    config['max_drug_seq'] = 50
    config['max_protein_seq'] = 100
    config['emb_size'] = 128
    config['dropout_rate'] = 0.37
    
    config['num_attention_heads'] = 8
    config['gating'] = False

    config['flat_dim'] = 2500
    return config
