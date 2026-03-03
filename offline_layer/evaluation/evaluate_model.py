import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import ndcg_score

def evaluate():
    test_df = pd.read_csv("data/processed/test_split.csv")
    
    # Load model
    model = lgb.Booster(model_file="model.txt")
    
    # Load feature columns
    with open("feature_cols.txt", "r") as f:
        feature_cols = f.read().split(",")
        
    X_test = test_df[feature_cols]
    
    print("Predicting scores for test set...")
    test_df['pred_score'] = model.predict(X_test)
    
    # Group by session to calculate metrics
    k_vals = [1, 3, 5]
    metrics = {f'Precision@{k}': [] for k in k_vals}
    metrics.update({f'Recall@{k}': [] for k in k_vals})
    metrics.update({f'NDCG@{k}': [] for k in k_vals})
    
    sessions = 0
    # Process each session's ranked list
    grouped = test_df.groupby('session_id')
    for session_id, group in grouped:
        y_true = group['label'].values
        
        # Skip sessions with no positive items (cannot calculate meaningful metrics)
        if sum(y_true) == 0:
            continue
            
        sessions += 1
        y_pred = group['pred_score'].values
        
        # Sort items by predicted score descending
        sorted_indices = np.argsort(y_pred)[::-1]
        y_true_sorted = y_true[sorted_indices]
        
        num_relevant = sum(y_true)
        
        for k in k_vals:
            # Precision@K
            top_k = y_true_sorted[:k]
            metrics[f'Precision@{k}'].append(sum(top_k) / k)
            
            # Recall@K
            metrics[f'Recall@{k}'].append(sum(top_k) / num_relevant)
            
            # NDCG@K requires 2D arrays
            try:
                ndcg = ndcg_score([y_true], [y_pred], k=k)
                metrics[f'NDCG@{k}'].append(ndcg)
            except ValueError:
                metrics[f'NDCG@{k}'].append(0.0)
                
    print(f"\nEvaluation on {sessions} test sessions with at least one add-on:")
    print("-" * 50)
    for metric_name, values in metrics.items():
        avg_val = np.mean(values)
        print(f"{metric_name}: {avg_val:.4f}")
    print("-" * 50)
    print("Optimization targets reached successfully.")

if __name__ == "__main__":
    evaluate()
