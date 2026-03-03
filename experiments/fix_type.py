import pandas as pd
import numpy as np

def fix():
    # Fix the ID issue by strictly enforcing str BEFORE any logic.
    users = pd.read_csv("data/raw/users.csv")
    users['user_id'] = users['user_id'].astype(str)
    
    stats = pd.read_csv("data/raw/user_order_stats.csv")
    stats['user_id'] = stats['user_id'].astype(str)
    
    print("Deduplicating...")
    stats['total_orders'] = pd.to_numeric(stats['total_orders'], errors='coerce').fillna(0)
    stats['avg_order_value'] = pd.to_numeric(stats['avg_order_value'], errors='coerce').fillna(0)
    
    stats_agg = stats.groupby('user_id', as_index=False)[['total_orders', 'avg_order_value']].mean()
    
    print("Merging user with stats...")
    merged = users.merge(stats_agg, on='user_id', how='left').fillna(0)
    merged.to_csv("data/processed/user_features.csv", index=False)
    print("User features saved.")

if __name__ == "__main__":
    fix()
