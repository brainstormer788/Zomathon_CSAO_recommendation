import pandas as pd
import numpy as np
import random
import hashlib

def hash_to_id(val, max_id):
    # Returns an integer in [0, max_id-1] consistently
    h = hashlib.sha256(str(val).encode()).hexdigest()
    return int(h, 16) % max_id

def generate_training_data():
    interactions = pd.read_csv("data/raw/interaction_logs.csv")
    cart_features = pd.read_csv("data/processed/cart_features.csv")
    item_features = pd.read_csv("data/processed/item_features.csv")
    users = pd.read_csv("data/processed/user_features.csv")
    restaurants = pd.read_csv("data/processed/restaurant_features.csv")
    cart_events = pd.read_csv("data/raw/cart_events.csv")
    
    print(f"Loaded {len(interactions)} positive interaction logs.")
    
    interactions['session_id'] = interactions['session_id'].astype(str)
    interactions['user_id'] = interactions['user_id'].astype(str)
    
    cart_features['session_id'] = cart_features['session_id'].astype(str)
    if 'user_id' in cart_features.columns:
        cart_features = cart_features.drop('user_id', axis=1)
        
    interactions = interactions.merge(cart_features[['session_id', 'restaurant_id']], on='session_id', how='left')
    
    # Hash mapping for disjoint dummy data:
    # cart sets use real IDs (20320607), but restaurants use int IDs (0 to N).
    num_rest = len(restaurants)
    num_items = len(item_features)
    
    pos_df = interactions.copy()
    pos_df['item_name'] = pos_df['item_name'].astype(str).str.replace(r'^\d+\s*x\s*', '', regex=True).str.strip()
    
    # Deterministic assignment of item_features to interactions
    pos_df['item_id'] = pos_df['item_name'].apply(lambda x: str(hash_to_id(x, num_items)))
    
    # Map disjoint restaurant IDs
    pos_df['restaurant_id'] = pos_df['restaurant_id'].apply(lambda x: str(hash_to_id(x, num_rest)))
    
    pos_df['label'] = 1
    
    print("Generating negative candidates...")
    random.seed(42)
    neg_records = []
    
    sess_pos = pos_df.groupby('session_id')['item_id'].apply(set).to_dict()
    valid_items = item_features['item_id'].astype(str).tolist()
    
    sess_map = pos_df[['session_id', 'user_id', 'restaurant_id']].drop_duplicates()
    
    for row in sess_map.itertuples():
        s_id = row.session_id
        pos_set = sess_pos.get(s_id, set())
        
        # Sample random negatives from the entire catalog 
        # (faster and works better for disjoint sets)
        sampled = []
        attempts = 0
        while len(sampled) < 5 and attempts < 15:
            n = random.choice(valid_items)
            if n not in pos_set and n not in sampled:
                sampled.append(n)
            attempts += 1
            
        for n in sampled:
            neg_records.append({
                'session_id': s_id,
                'user_id': row.user_id,
                'restaurant_id': row.restaurant_id, # keep consistent
                'item_id': n,
                'label': 0
            })
                
    neg_df = pd.DataFrame(neg_records)
    
    base_df = pd.concat([pos_df[['session_id', 'user_id', 'restaurant_id', 'item_id', 'label']], neg_df], ignore_index=True)
    
    print(f"Generated {len(pos_df)} pos, {len(neg_df)} neg labels.")
    
    df = base_df.merge(cart_features, on='session_id', how='left')
    
    item_features['item_id'] = item_features['item_id'].astype(str)
    if 'item_name' in item_features.columns:
        item_features = item_features.drop('item_name', axis=1)
    df = df.merge(item_features, on='item_id', how='left')
    
    users['user_id'] = users['user_id'].astype(str)
    df = df.merge(users, on='user_id', how='left')
    
    # Ensure restaurant keys match
    restaurants['restaurant_id'] = restaurants['restaurant_id'].astype(str)
    if 'restaurant_id_x' in df.columns:
        df = df.rename(columns={'restaurant_id_x': 'restaurant_id'}).drop('restaurant_id_y', axis=1, errors='ignore')
    elif 'restaurant_id_y' in df.columns:
        df = df.rename(columns={'restaurant_id_y': 'restaurant_id'}).drop('restaurant_id_x', axis=1, errors='ignore')
        
    if 'restaurant_id' in df.columns:
       df['restaurant_id'] = df['restaurant_id'].apply(lambda x: str(hash_to_id(x, num_rest)))
       df = df.merge(restaurants, on='restaurant_id', how='left')
       
    # Pop popularity
    pop = pos_df.groupby('item_name').size().reset_index(name='item_popularity')
    # Because we dropped item_name we need it mapped to item_id
    item_name_map = pos_df[['item_id', 'item_name']].drop_duplicates('item_id')
    df = df.merge(item_name_map, on='item_id', how='left')
    df = df.merge(pop, on='item_name', how='left').fillna({'item_popularity': 0})
    if 'item_name' in df.columns:
         df = df.drop('item_name', axis=1)
         
    df = df.sort_values(by='session_id')
    df.to_csv("data/processed/training_data.csv", index=False)
    
    group_counts = df.groupby('session_id').size().values
    np.savetxt("data/processed/training_groups.txt", group_counts, fmt='%d')
    print("Done generating candidataes.")

if __name__ == "__main__":
    generate_training_data()
