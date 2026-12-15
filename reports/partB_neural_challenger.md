--- Part B Stage 3: Neural Network Challenger ---
Transforming data using Stage 2 preprocessor...
Input Feature Dimension: 40
Formula Param Count: 4929
Actual PyTorch Param Count: 4929

Starting Training...
Early stopping at epoch 40
Best Validation PR-AUC: 0.3184
Checkpoint reload assertion passed!

--- Final Test Set Comparison ---
XGBoost (Stage 2) vs Neural Network (Stage 3)
NN PR-AUC: 0.3423
NN Recall: 0.9873, Precision: 0.0706
NN Cost: INR 12899.25 per 1000 orders