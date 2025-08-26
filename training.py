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
from config import BIN_config_DBPE
from model import BIN_Interaction_With_SpatialAttention
from data_processing import DTI_Dataset, Embeddings, drug2emb_encoder, protein2emb_encoder, negative_sampling

# Set up for reproducibility and output redirection
seeds = [42]
if os.path.exists("output_biosnap_fulldata.txt"):
    os.remove("output_biosnap_fulldata.txt")
sys.stdout = open('output_biosnap_fulldata.txt', 'w')

torch.autograd.set_detect_anomaly(True)


# Function for testing the model with optimal threshold using ROC curve
def test_with_optimal_threshold(data_generator, model, pos_weight):
    y_pred = []
    y_label = []
    model.eval()
    loss_accumulate = 0.0
    count = 0.0

    with torch.no_grad():
        for d, p, d_mask, p_mask, label in data_generator:
            score = model(d.long().cuda(), p.long().cuda(), d_mask.long().cuda(), p_mask.long().cuda())
            logits = torch.squeeze(score)
            
            if logits.size(0) > label.size(0):
                logits = logits[:label.size(0)]
            elif label.size(0) > logits.size(0):
                label = label[:logits.size(0)]

            loss_fct = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]).cuda())
            label = Variable(torch.from_numpy(np.array(label)).float()).cuda()

            loss = loss_fct(logits, label)

            loss_accumulate += loss
            count += 1

            logits = torch.sigmoid(logits).detach().cpu().numpy()
            label_ids = label.to('cpu').numpy()
            y_label = y_label + label_ids.flatten().tolist()
            y_pred = y_pred + logits.flatten().tolist()

    loss = loss_accumulate / count

    # Use ROC curve to calculate optimal threshold
    fpr, tpr, thresholds_roc = roc_curve(y_label, y_pred)
    optimal_threshold_index = np.argmax(tpr - fpr)
    optimal_threshold = thresholds_roc[optimal_threshold_index]
    optimal_threshold = min(0.6, optimal_threshold)
    print("Optimal threshold (ROC curve): " + str(optimal_threshold))

    y_pred_s = [1 if i >= optimal_threshold else 0 for i in y_pred]

    auc_roc = roc_auc_score(y_label, y_pred)
    auc_pr = average_precision_score(y_label, y_pred)

    precision = precision_score(y_label, y_pred_s)
    recall = recall_score(y_label, y_pred_s)
    f1 = f1_score(y_label, y_pred_s)

    cm = confusion_matrix(y_label, y_pred_s)
    accuracy = (cm[0, 0] + cm[1, 1]) / np.sum(cm)
    sensitivity = cm[1, 1] / (cm[1, 0] + cm[1, 1])
    specificity = cm[0, 0] / (cm[0, 0] + cm[0, 1])

    print(f'AUC ROC: {auc_roc}')
    print(f'AUC PR: {auc_pr}')
    print(f'F1 Score: {f1}')
    print(f'Precision: {precision}')
    print(f'Recall: {recall}')
    print(f'Accuracy: {accuracy}')
    print(f'Sensitivity: {sensitivity}')
    print(f'Specificity: {specificity}')
    print(f'Test Loss: {loss.item()}')

    return auc_roc, auc_pr, f1, loss.item(), precision, recall, sensitivity, specificity, accuracy, optimal_threshold


# Early stopping function
def early_stopping(val_auc_list, patience=10):
    if len(val_auc_list) > patience:
        if all(val_auc_list[-patience] >= val for val in val_auc_list[-patience:]):
            return True
    return False

def run_for_seeds(seeds, lr):
    all_test_roc_auc = []
    all_test_auprc = []
    all_test_f1 = []
    all_test_loss = []
    all_test_precision = []
    all_test_recall = []
    all_test_sensitivity = []
    all_test_specificity = []
    all_test_accuracy = []
    all_optimal_thresholds = []

    for seed in seeds:
        # Set seed for reproducibility
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        fold_n = seed  # Using seed as fold identifier
        s = time.time()

        model_max, test_metrics, loss_history = main(fold_n, lr)
        e = time.time()

        # Collect metrics for each seed
        test_roc_auc, test_auprc, test_f1, test_loss, precision, recall, sensitivity, specificity, accuracy, optimal_threshold = test_metrics
        train_loss_history, val_loss_history = loss_history

        all_test_roc_auc.append(test_roc_auc)
        all_test_auprc.append(test_auprc)
        all_test_f1.append(test_f1)
        all_test_loss.append(test_loss)
        all_test_precision.append(precision)
        all_test_recall.append(recall)
        all_test_sensitivity.append(sensitivity)
        all_test_specificity.append(specificity)
        all_test_accuracy.append(accuracy)
        all_optimal_thresholds.append(optimal_threshold)

        print(f"Seed {seed} - Total time: {e - s} seconds")
        print(f"Test ROC AUC: {test_roc_auc}, Test AUPRC: {test_auprc}, Test F1: {test_f1}, Test Loss: {test_loss}\n")

    # Print mean and standard deviation of test metrics
    print(f"Mean Test ROC AUC: {np.mean(all_test_roc_auc):.3f}, Std: {np.std(all_test_roc_auc):.3f}")
    print(f"Mean Test AUPRC: {np.mean(all_test_auprc):.3f}, Std: {np.std(all_test_auprc):.3f}")
    print(f"Mean Test F1: {np.mean(all_test_f1):.3f}, Std: {np.std(all_test_f1):.3f}")
    print(f"Mean Test Loss: {np.mean(all_test_loss):.3f}, Std: {np.std(all_test_loss):.3f}")
    print(f"Mean Precision: {np.mean(all_test_precision):.3f}, Std: {np.std(all_test_precision):.3f}")
    print(f"Mean Recall: {np.mean(all_test_recall):.3f}, Std: {np.std(all_test_recall):.3f}")
    print(f"Mean Sensitivity: {np.mean(all_test_sensitivity):.3f}, Std: {np.std(all_test_sensitivity):.3f}")
    print(f"Mean Specificity: {np.mean(all_test_specificity):.3f}, Std: {np.std(all_test_specificity):.3f}")
    print(f"Mean Accuracy: {np.mean(all_test_accuracy):.3f}, Std: {np.std(all_test_accuracy):.3f}")
    print(f"Mean Optimal Threshold: {np.mean(all_optimal_thresholds):.3f}, Std: {np.std(all_optimal_thresholds):.3f}")

    return {
        'roc_auc_mean': np.mean(all_test_roc_auc),
        'roc_auc_std': np.std(all_test_roc_auc),
        'auprc_mean': np.mean(all_test_auprc),
        'auprc_std': np.std(all_test_auprc),
        'f1_mean': np.mean(all_test_f1),
        'f1_std': np.std(all_test_f1),
        'loss_mean': np.mean(all_test_loss),
        'loss_std': np.std(all_test_loss),
        'precision_mean': np.mean(all_test_precision),
        'precision_std': np.std(all_test_precision),
        'recall_mean': np.mean(all_test_recall),
        'recall_std': np.std(all_test_recall),
        'sensitivity_mean': np.mean(all_test_sensitivity),
        'sensitivity_std': np.std(all_test_sensitivity),
        'specificity_mean': np.mean(all_test_specificity),
        'specificity_std': np.std(all_test_specificity),
        'accuracy_mean': np.mean(all_test_accuracy),
        'accuracy_std': np.std(all_test_accuracy),
        'optimal_threshold_mean': np.mean(all_optimal_thresholds),
        'optimal_threshold_std': np.std(all_optimal_thresholds)
    }

import matplotlib.pyplot as plt
def main(fold_n, lr):
    config = BIN_config_DBPE()
    train_loss_history = []
    val_loss_history = []
    val_auc_list = []
    patience = 10

    model = BIN_Interaction_With_SpatialAttention(**config)
    model = model.cuda()

    if torch.cuda.device_count() > 1:
        print("Using", torch.cuda.device_count(), "GPUs!")
        model = nn.DataParallel(model, dim=0)

    def weights_init(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
    model.apply(weights_init)

    # Calculate weights for weighted loss
    dataFolder = '/mnt/research/Datta_Aniruddha/Students/Mondal_Madhurima/SAM-DTI/MolTrans/dataset/BIOSNAP/full_data'
    df_train_balanced = pd.read_csv(dataFolder + '/train.csv')
    # pos_weight = df_train_balanced['Label'].value_counts()[0] / df_train_balanced['Label'].value_counts()[1]
    
    # Calculate pos_weight for training set
    pos_weight_train = df_train_balanced['Label'].value_counts()[0] / df_train_balanced['Label'].value_counts()[1]


    opt = torch.optim.Adam(model.parameters(), lr=lr,weight_decay=0.0001116)

    df_val_balanced = pd.read_csv(dataFolder + '/val.csv')
    # Calculate pos_weight for validation set
    pos_weight_val = df_val_balanced['Label'].value_counts()[0] / df_val_balanced['Label'].value_counts()[1]

    df_test_balanced = pd.read_csv(dataFolder + '/test.csv')
     # Calculate pos_weight for test set
    pos_weight_test = df_test_balanced['Label'].value_counts()[0] / df_test_balanced['Label'].value_counts()[1]

    training_set = DTI_Dataset(df_train_balanced, df_train_balanced.Label.values, config['max_drug_seq'], config['max_protein_seq'])
    training_generator = DataLoader(training_set, batch_size=config['batch_size'], shuffle=True, num_workers=4, drop_last=True)

    validation_set = DTI_Dataset(df_val_balanced, df_val_balanced.Label.values, config['max_drug_seq'], config['max_protein_seq'])
    validation_generator = DataLoader(validation_set, batch_size=config['batch_size'], shuffle=False, num_workers=4, drop_last=True)

    testing_set = DTI_Dataset(df_test_balanced, df_test_balanced.Label.values, config['max_drug_seq'], config['max_protein_seq'])
    testing_generator = DataLoader(testing_set, batch_size=config['batch_size'], shuffle=False, num_workers=4, drop_last=True)

    max_auc = 0
    model_max = copy.deepcopy(model)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=5)
    for epo in range(100):  # Epochs set to 100
        model.train()
        total_train_loss = 0
        for i, (d, p, d_mask, p_mask, label) in enumerate(training_generator):
            score = model(d.long().cuda(), p.long().cuda(), d_mask.long().cuda(), p_mask.long().cuda())
            label = label.float().cuda()
            score = score[:label.shape[0]]

            loss_fct = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_train]).cuda())
            n = torch.squeeze(score)
            loss = loss_fct(n, label)
            total_train_loss += loss.item()

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

        avg_train_loss = total_train_loss / len(training_generator)
        train_loss_history.append(avg_train_loss)

        # Validation step
        with torch.set_grad_enabled(False):
            roc_auc, auprc, f1, val_loss, precision, recall, sensitivity, specificity, accuracy, threshold = test_with_optimal_threshold(validation_generator, model, pos_weight_val)

            val_loss_history.append(val_loss)
            val_auc_list.append(roc_auc)
            if roc_auc > max_auc:
                model_max = copy.deepcopy(model)
                max_auc = roc_auc
        scheduler.step(val_loss)

        # Print the current learning rate using get_last_lr()
        if epo + 1 == 14:
            print(f"Validation Loss per batch at Epoch 14")
        if epo + 1 == 14:
            print("Validation Loss per batch at Epoch 14")
            with torch.no_grad():
                model.eval()
                for i, (d, p, d_mask, p_mask, label) in enumerate(validation_generator):
                    score = model(d.cuda(), p.cuda(), d_mask.cuda(), p_mask.cuda())
                    logits = torch.squeeze(score)
                    label = label.float().cuda()

                    if logits.size(0) > label.size(0):
                        logits = logits[:label.size(0)]
                    elif label.size(0) > logits.size(0):
                        label = label[:logits.size(0)]

                    loss_fct = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val]).cuda())
                    loss = loss_fct(logits, label)

                    print(f"Batch {i}: Validation Loss = {loss.item()}")

        current_lr = scheduler.optimizer.param_groups[0]['lr']
        print(f'Epoch {epo + 1}, Current Learning Rate: {current_lr}')
        # Early stopping check
        if early_stopping(val_auc_list, patience):
            print(f"Early stopping at epoch {epo + 1}")
            break

    # Testing with best model
    with torch.set_grad_enabled(False):
        roc_auc, auprc, f1, test_loss, precision, recall, sensitivity, specificity, accuracy, optimal_threshold = test_with_optimal_threshold(testing_generator, model_max, pos_weight_test)

    # Plotting training and validation losses
    plt.figure(figsize=(10, 6))
    plt.plot(train_loss_history, label="Training Loss")
    plt.plot(val_loss_history, label="Validation Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title(f"Training vs Validation Loss for Seed {fold_n}")
    plt.legend()

    # Saving the plot as an image with the seed in the filename
    plt.savefig(f"loss_plot_seed_{fold_n}.png")
    plt.close()

    return model_max, (roc_auc, auprc, f1, test_loss, precision, recall, sensitivity, specificity, accuracy, optimal_threshold), (train_loss_history, val_loss_history)


if __name__ == '__main__':
    lr = 0.0005
    run_for_seeds(seeds, lr)

sys.stdout.close()