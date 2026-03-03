import pandas as pd
import numpy as np

def build(users_csv, user_stats_csv, out_csv):
    print("Reading CSVs...")
    users = pd.read_csv(users_csv)
    stats = pd.read_csv(user_stats_csv)
    
    print(f"Initial Users: {len(users)}, Initial Stats: {len(stats)}")
    
    # Check for NaN and set types
    users['user_id'] = users['user_id'].astype(str)
    stats['user_id'] = stats['user_id'].astype(str)
    
    # 1. Deduplicate Stats
    # Aggregate only numeric columns!
    numeric_stats = stats[['user_id', 'total_orders', 'avg_order_value']]
    numeric_stats.loc[:, 'total_orders'] = pd.to_numeric(numeric_stats['total_orders'], errors='coerce').fillna(0)
    numeric_stats.loc[:, 'avg_order_value'] = pd.to_numeric(numeric_stats['avg_order_value'], errors='coerce').fillna(0)
    
    print("Deduplicating stats...")
    stats_agg = numeric_stats.groupby('user_id', as_index=False).mean()
    print(f"Stats after deduplication: {len(stats_agg)}")
    
    # 2. Merge demographic data with historical stats
    print("Merging features...")
    user_features = users.merge(stats_agg, on='user_id', how='left').fillna({
        'total_orders': 0, 
        'avg_order_value': 0.0
    })
    
    # Encoding Categorical Features
    print("Encoding categorical features...")
    # 1. Gender 
    try:
        user_features['gender'] = user_features['gender'].map({'Male': 0, 'Female': 1}).fillna(-1)
    except Exception:
        pass
        
    # 2. Occupation - One Hot Encode
    if 'occupation' in user_features.columns:
        occ_dummies = pd.get_dummies(user_features['occupation'], prefix='occ')
        user_features = pd.concat([user_features, occ_dummies], axis=1)
        user_features.drop(['occupation'], axis=1, inplace=True)
        
    # 3. Monthly Income - Ordinal Encode (or One Hot)
    if 'monthly_income' in user_features.columns:
        inc_dummies = pd.get_dummies(user_features['monthly_income'], prefix='inc')
        user_features = pd.concat([user_features, inc_dummies], axis=1)
        user_features.drop(['monthly_income'], axis=1, inplace=True)
        
    # Convert Pincode to integer if possible, else drop or string
    if 'pincode' in user_features.columns:
         user_features['pincode'] = pd.to_numeric(user_features['pincode'], errors='coerce')
         
    print("Saving output...")
    user_features.to_csv(out_csv, index=False)
    print(f"Built user features for {len(user_features)} users. Shape: {user_features.shape}")

if __name__ == "__main__":
    build("data/raw/users.csv", "data/raw/user_order_stats.csv", "data/processed/user_features.csv")
