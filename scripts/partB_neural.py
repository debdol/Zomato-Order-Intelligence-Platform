import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import joblib
import json
import os
import sys
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.preprocessing import FunctionTransformer

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.features import build_features

# 1. Define the PyTorch Model
class CancelMLP(nn.Module):
    def __init__(self, input_dim):
        super(CancelMLP, self).__init__()
        # Hidden layer 1: Linear -> BatchNorm -> ReLU
        self.h1_linear = nn.Linear(input_dim, 64)
        self.h1_bn = nn.BatchNorm1d(64)
        self.relu1 = nn.ReLU()
        
        # Hidden layer 2: Linear -> BatchNorm -> ReLU
        self.h2_linear = nn.Linear(64, 32)
        self.h2_bn = nn.BatchNorm1d(32)
        self.relu2 = nn.ReLU()
        
        # Output layer: Linear only (no BN, no ReLU)
        self.output = nn.Linear(32, 1)
        
        # He (Kaiming) Initialization for Linear Layers
        nn.init.kaiming_normal_(self.h1_linear.weight, nonlinearity='relu')
        nn.init.kaiming_normal_(self.h2_linear.weight, nonlinearity='relu')
        nn.init.kaiming_normal_(self.output.weight, nonlinearity='relu') # Optional for output, but we'll apply it for completeness

    def forward(self, x):
        x = self.relu1(self.h1_bn(self.h1_linear(x)))
        x = self.relu2(self.h2_bn(self.h2_linear(x)))
        x = self.output(x)
        return x

def calculate_params(model, input_dim):
    """Task 17: Calculate parameters by formula to assert against PyTorch"""
    # Layer 1: (input * 64) + 64 bias + 64 BN scale + 64 BN shift
    p1 = (input_dim * 64) + 64 + 64 + 64
    # Layer 2: (64 * 32) + 32 bias + 32 BN scale + 32 BN shift
    p2 = (64 * 32) + 32 + 32 + 32
    # Output: (32 * 1) + 1 bias
    p3 = (32 * 1) + 1
    return p1 + p2 + p3

def main():
    print("--- Part B Stage 3: Neural Network Challenger ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 2. Load Data and Preprocessing Pipeline from Stage 2
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    train["order_ts"] = pd.to_datetime(train["order_ts"])
    test["order_ts"] = pd.to_datetime(test["order_ts"])
    
    # Load Stage 2 pipeline to extract the fitted preprocessor
    stage2_pipe = joblib.load("models/cancel_pipeline.joblib")
    freq_counts = stage2_pipe.named_steps["feat"].kw_args["freq_counts"]
    preprocessor = stage2_pipe.named_steps["prep"]
    
    # 3. Transform Data
    print("Transforming data using Stage 2 preprocessor...")
    X_train_feat = build_features(train, freq_counts)
    X_test_feat = build_features(test, freq_counts)
    
    X_train = preprocessor.transform(X_train_feat)
    y_train = train["cancelled"].values
    X_test = preprocessor.transform(X_test_feat)
    y_test = test["cancelled"].values
    
    input_dim = X_train.shape[1]
    print(f"Input Feature Dimension: {input_dim}")
    
    # 4. Architecture Verification & Param Count (Task 17)
    model = CancelMLP(input_dim).to(device)
    formula_params = calculate_params(model, input_dim)
    actual_params = sum(p.numel() for p in model.parameters())
    
    print(f"Formula Param Count: {formula_params}")
    print(f"Actual PyTorch Param Count: {actual_params}")
    assert formula_params == actual_params, "Parameter count mismatch!"
    
    # 5. Train/Val Split (20% validation, stratified)
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)
    
    # Create DataLoaders
    train_dataset = TensorDataset(torch.FloatTensor(X_tr), torch.FloatTensor(y_tr).unsqueeze(1))
    val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val).unsqueeze(1))
    
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)
    
    # 6. Setup Loss and Optimizer (Task 18)
    # Weight positive class to counter imbalance
    pos_weight = torch.tensor([(y_train == 0).sum() / (y_train == 1).sum()]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # 7. Scheduler and Early Stopping (Task 20)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=4)
    epochs = 60
    patience = 8
    best_pr_auc = 0.0
    epochs_no_improve = 0
    
    epoch_log = []
    
    print("\nStarting Training...")
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            # Five steps
            optimizer.zero_grad()             # 1. Zero grads
            logits = model(X_batch)           # 2. Forward pass
            loss = criterion(logits, y_batch) # 3. Loss
            loss.backward()                   # 4. Backward pass
            optimizer.step()                  # 5. Update weights
            
            train_loss += loss.item()
            
        # Validation (No gradient tracking)
        model.eval()
        val_probs = []
        val_targets = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                logits = model(X_batch)
                probs = torch.sigmoid(logits)
                val_probs.extend(probs.cpu().numpy())
                val_targets.extend(y_batch.cpu().numpy())
                
        val_pr_auc = average_precision_score(val_targets, val_probs)
        current_lr = optimizer.param_groups[0]["lr"]
        
        epoch_log.append({"epoch": epoch+1, "loss": train_loss/len(train_loader), "val_pr_auc": val_pr_auc, "lr": current_lr})
        
        if val_pr_auc > best_pr_auc:
            best_pr_auc = val_pr_auc
            epochs_no_improve = 0
            torch.save(model.state_dict(), "models/cancel_mlp.pt")
        else:
            epochs_no_improve += 1
            
        scheduler.step(val_pr_auc)
        
        if epochs_no_improve >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    # Save epoch log to CSV to put in report
    pd.DataFrame(epoch_log).to_csv("experiments/neural_training_log.csv", index=False)
    print(f"Best Validation PR-AUC: {best_pr_auc:.4f}")
    
    # 8. Reload Checkpoint (Task 20)
    # 8. Reload Checkpoint (Task 20)
    best_state_dict = torch.load("models/cancel_mlp.pt")

    model.load_state_dict(best_state_dict)
    fresh_model = CancelMLP(input_dim).to(device)
    fresh_model.load_state_dict(best_state_dict)

    model.eval()
    fresh_model.eval()

    with torch.no_grad():
        X_val_tensor = torch.FloatTensor(X_val).to(device)
        logits_original = model(X_val_tensor)
        logits_fresh = fresh_model(X_val_tensor)
        assert torch.allclose(logits_original, logits_fresh, rtol=1e-4, atol=1e-4), "Reload assertion failed!"
    print("Checkpoint reload assertion passed!")
    
    # 9. Test Set Evaluation & Comparison (Task 21)
    with torch.no_grad():
        test_probs = torch.sigmoid(fresh_model(torch.FloatTensor(X_test).to(device))).cpu().numpy().flatten()
    
    nn_pr_auc = average_precision_score(y_test, test_probs)
    
    # Load Stage 2 Threshold
    with open("models/cancel_threshold.json", "r") as f:
        threshold = json.load(f)["threshold"]
        
    nn_preds = (test_probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, nn_preds).ravel()
    nn_cost = (120 * fn + 15 * fp) / len(y_test) * 1000
    nn_recall = tp / (tp + fn)
    nn_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    
    print("\n--- Final Test Set Comparison ---")
    print(f"XGBoost (Stage 2) vs Neural Network (Stage 3)")
    print(f"NN PR-AUC: {nn_pr_auc:.4f}")
    print(f"NN Recall: {nn_recall:.4f}, Precision: {nn_precision:.4f}")
    print(f"NN Cost: INR {nn_cost:.2f} per 1000 orders")

if __name__ == "__main__":
    main()