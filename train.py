import logging
import time
import os
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from joblib import Parallel, delayed

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
from sklearn.preprocessing import LabelEncoder

from utils import (
    remove_gravity_from_acc,
    compute_angular_acceleration,
    gettempdist,
    gettofdata,
    batch_createtofinstance,
)

from final_model import ModelVariant_GRU
from metrics import score_from_le

DEMOGRAPHICS_PATH = "../train_demographics.csv"
TRAIN_DATA_PATH = "../train.csv"
N_SPLITS = 5
SEQ_LEN = 100
BATCH_SIZE = 64
EPOCHS = 70
LEARNING_RATE = 5e-4

from dataset import FastGestureDataset
from preprocess import load_and_preprocess_data


def run_fold(fold, train_idx, val_idx, full_data, le, run_path):
    """
    Runs the training and validation for a single fold of cross-validation.
    """
    # ... (This function remains unchanged as it operates on the PyTorch Dataset)
    log_filename = f"{run_path}/fold_{fold + 1}.log"
    logging.basicConfig(
        filename=log_filename,
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s - %(message)s",
    )
    logger = logging.getLogger(f"fold_{fold + 1}")
    print(f"Log file for this fold: {log_filename}")

    if(fold<=2):
        gpu_id = 2
    else:
        gpu_id = 3

    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    logger.info(f"==== Fold {fold + 1} on {device} ====")
    print(f"==== Starting Fold {fold + 1}/{N_SPLITS} on {device} ====")

    model = ModelVariant_GRU(num_classes=len(le.classes_)).to(device)
    train_data = full_data[train_idx]    # slice Polars DataFrame
    val_data   = full_data[val_idx]

    train_subset = FastGestureDataset(train_data, le, SEQ_LEN, train=True)
    scaler = train_subset.scaler
    val_subset   = FastGestureDataset(val_data, le, SEQ_LEN, train=False, scaler=scaler)

    # targets = [label for _, _, label,_ in train_subset]
    # class_weights = compute_class_weight(
    #     class_weight="balanced", 
    #     classes=np.arange(len(le.classes_)),  # always all classes
    #     y=targets
    # )
    

    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4
    )
    criterion = nn.CrossEntropyLoss(
        # weight=torch.tensor(class_weights.copy()).float().to(device)
    )
    scheduler = ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=6
    )

    best_score = -float("inf")

    for epoch in range(EPOCHS):
        print(f"  Epoch {epoch + 1}/{EPOCHS}")
        model.train()
        total_loss = 0
        for batch_no, (tof_data, X_batch, y_batch, demo_data) in enumerate(train_loader):
            tof_data, X_batch, y_batch, demo_batch = (
                tof_data.to(device),
                X_batch.to(device),
                y_batch.to(device),
                demo_data.to(device),
            )
            tof_data[torch.isnan(tof_data)] = 0
            optimizer.zero_grad()
            out = model(tof_data, X_batch, demo = None)
            loss = criterion(out, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        y_pred, y_true = [], []
        val_loss = 0.0
        with torch.no_grad():
            for tof_data, X_batch, y_batch, demo_batch in val_loader:
                tof_data, X_batch, y_batch, demo_batch = (
                    tof_data.to(device),
                    X_batch.to(device),
                    y_batch.to(device),
                    demo_batch.to(device),
                )
                tof_data[torch.isnan(tof_data)] = 0
                out = model(tof_data, X_batch, demo = None)
                preds = out.argmax(dim=1)
                y_pred.extend(preds.cpu().numpy())
                y_true.extend(y_batch.cpu().numpy())
                loss = criterion(out, y_batch)
                val_loss += loss.item()

        score = score_from_le(y_true, y_pred, le)
        scheduler.step(score)

        print(f"  Epoch {epoch + 1} | Train Loss: {total_loss / len(train_loader):.4f} | Val Loss: {val_loss / len(val_loader):.4f} | Val Score: {score:.4f}")

        if best_score < score:
            best_score = score
            torch.save(model.state_dict(), f"{run_path}/best_model_fold_{fold + 1}.pth")
            torch.save(optimizer.state_dict(), f"{run_path}/best_optim_fold_{fold + 1}.pth")
            logger.info(f"Fold {fold + 1} Epoch {epoch + 1} - New best score: {score:.4f}")
            print(f"  *** New best score: {score:.4f}. Model saved. ***")

    # Clean up GPU memory at the end of the fold
    del model, train_loader, val_loader, optimizer, criterion, scheduler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return fold, best_score


def main():
    """Main function to run the training pipeline."""
    
    # Create a directory for the current run
    run_dir = "runs"
    os.makedirs(run_dir, exist_ok=True)
    run_number = len(os.listdir(run_dir))
    run_path = os.path.join(run_dir, f"run_{run_number + 1}")
    os.makedirs(run_path, exist_ok=True)

    start_time = time.time()
    data, le, subjects = load_and_preprocess_data(DEMOGRAPHICS_PATH, TRAIN_DATA_PATH)
    end_time = time.time()
    print(f"--- Time taken for data loading and preprocessing: {end_time - start_time:.2f} seconds ---")

    # start_time = time.time()
    # dataset = FastGestureDataset(data, le, seq_len=SEQ_LEN)
    # end_time = time.time()
    # print(f"--- Time taken for dataset creation: {end_time - start_time:.2f} seconds ---")

    # targets = np.array([dataset[i][2] for i in range(len(dataset))])

    seq_level = data.group_by("sequence_id").agg([
    pl.col("gesture_encoded").first().alias("gesture_encoded"),
    pl.col("subject").first().alias("subject")
    ])

    targets = seq_level["gesture_encoded"].to_numpy() 
    print(targets.shape)  # shape [n_sequences]
    groups  = seq_level["subject"].to_numpy()           # shape [n_sequences]

    skf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

    print(f"--- Starting {N_SPLITS}-Fold Cross-Validation ---")
    results = Parallel(n_jobs=1)(
        delayed(run_fold)(fold, train_idx, val_idx, data, le, run_path)
        for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(targets)), targets, groups=groups))
    )

    print("--- Training Complete ---")
    print("Cross-validation results:")
    print(results)

if __name__ == "__main__":
    main()
