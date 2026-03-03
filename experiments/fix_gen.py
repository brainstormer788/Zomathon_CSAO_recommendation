import pandas as pd
import numpy as np

def fix_gen():
    cart_features = pd.read_csv("data/processed/cart_features.csv")
    item_features = pd.read_csv("data/processed/item_features.csv")
    interactions = pd.read_csv("data/raw/interaction_logs.csv")
    users = pd.read_csv("data/processed/user_features.csv")
    restaurants = pd.read_csv("data/processed/restaurant_features.csv")
    cart_events = pd.read_csv("data/raw/cart_events.csv")
    
    print(f"Loaded {len(interactions)} interaction logs.")
    interactions['label'] = interactions['accepted']
    
    menu_map = pd.read_csv("data/raw/menu_items.csv")[['item_id', 'item_name']].drop_duplicates()
    df = interactions.merge(menu_map, on='item_name', how='left')
    df = df.dropna(subset=['item_id'])
    
    # Clean IDs
    df['user_id'] = df['user_id'].astype(str)
    cart_features['session_id'] = cart_features['session_id'].astype(str)
    
    # When checking cart features, drop duplicate user_id if it got merged back in
    if 'user_id' in cart_features.columns:
        cart_features = cart_features.drop('user_id', axis=1)
        
    df['session_id'] = df['session_id'].astype(str)
    df = df.merge(cart_features, on='session_id', how='left')
    
    df['item_id'] = df['item_id'].astype(str)
    item_features['item_id'] = item_features['item_id'].astype(str)
    df = df.merge(item_features, on='item_id', how='left')
    
    users['user_id'] = users['user_id'].astype(str)
    df = df.merge(users, on='user_id', how='left')
    
    if 'restaurant_id' in df.columns:
        df['restaurant_id'] = df['restaurant_id'].astype(str)
        restaurants['restaurant_id'] = restaurants['restaurant_id'].astype(str)
        df = df.merge(restaurants, on='restaurant_id', how='left')
    
    pop = cart_events.groupby('item_name').size().reset_index(name='item_popularity')
    df = df.merge(pop, on='item_name', how='left').fillna({'item_popularity': 0})
    
    # Sort
    df.sort_values(by=['session_id'], inplace=True)
    df.to_csv("data/processed/training_data.csv", index=False)
    
    group_counts = df.groupby('session_id').size().values
    np.savetxt("data/processed/training_groups.txt", group_counts, fmt='%d')
    
    print(f"Generated {len(df)} candidate ranking records.")
    print(f"Positive labels: {df['label'].sum()} ({df['label'].mean()*100:.1f}%)")

if __name__ == "__main__":
    fix_gen()
