import pandas as pd
import lightgbm as lgb
import numpy as np
import re

def train():
    df = pd.read_csv("data/processed/training_data.csv")
    
    # Clean json characters that LightGBM rejects
    df.columns = [re.sub(r'[^\w]+', '_', col) for col in df.columns]
    
    # We must preserve the sort order of sessions!
    df.sort_values(by='session_id', inplace=True)
    
    # Simple split: first 80% sessions for train, last 20% for test
    sessions = df['session_id'].unique()
    split_idx = int(len(sessions) * 0.8)
    train_sessions = set(sessions[:split_idx])
    
    train_df = df[df['session_id'].isin(train_sessions)].copy()
    test_df = df[~df['session_id'].isin(train_sessions)].copy()
    
    train_df.to_csv('data/processed/train_split.csv', index=False)
    test_df.to_csv('data/processed/test_split.csv', index=False)
    
    # Identify feature columns (drop ID columns, strings, and the target label)
    drop_cols = ['session_id', 'user_id', 'restaurant_id', 'item_id', 'label', 'item_name']
    feature_cols = [c for c in df.columns if c not in drop_cols]
    
    print(f"Features used for ranking ({len(feature_cols)}):", feature_cols)
    
    y_train = train_df['label']
    X_train = train_df[feature_cols]
    group_train = train_df.groupby('session_id').size().values
    
    # Create LightGBM dataset for LambdaRank (LambdaRank REQUIRES the group parameter)
    train_data = lgb.Dataset(X_train, label=y_train, group=group_train)
    
    # Hyperparameter tuning strategy for LambdaRank:
    # - ndcg_eval_at: Focuses optimization entirely on the Top-1, 3, and 5 slots (critical for tight CSAO UI).
    # - num_leaves: Kept relatively tight (31) to prevent overfitting on biased historical interactions and ensure fast online CPU inference.
    # - learning_rate: Balances model generalization (0.05) with tree building speed.
    params = {
        'objective': 'lambdarank',
        'metric': 'ndcg',
        'ndcg_eval_at': [1, 3, 5],
        'learning_rate': 0.05,
        'num_leaves': 31,
        'verbose': -1
    }
    
    print("Training LightGBM model with optimized LambdaRank parameters...")
    model = lgb.train(params, train_data, num_boost_round=100)
    
    model.save_model("model.txt")
    print("Model saved to model.txt")
    
    # Save the feature column names for inference
    with open("feature_cols.txt", "w") as f:
        f.write(",".join(feature_cols))

if __name__ == "__main__":
    train()
