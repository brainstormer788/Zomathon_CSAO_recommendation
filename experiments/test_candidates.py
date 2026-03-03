import pandas as pd
import numpy as np

def fix():
    interactions = pd.read_csv("data/raw/interaction_logs.csv")
    cart_features = pd.read_csv("data/processed/cart_features.csv")
    menu = pd.read_csv("data/raw/menu_items.csv")
    rest_map = pd.read_csv("data/raw/restaurants.csv")[['restaurant_id', 'restaurant_name']].drop_duplicates()

    cart_features['session_id'] = cart_features['session_id'].astype(str)
    interactions['session_id'] = interactions['session_id'].astype(str)
    
    interactions = interactions.merge(cart_features[['session_id', 'restaurant_id']], on='session_id', how='left')

    rest_map['restaurant_id'] = rest_map['restaurant_id'].astype(str)
    menu = menu.merge(rest_map, on='restaurant_name', how='left')
    
    menu_map = menu[['item_id', 'item_name', 'restaurant_id']].drop_duplicates()
    menu_map['item_name'] = menu_map['item_name'].astype(str)
    menu_map['restaurant_id'] = menu_map['restaurant_id'].astype(str)
    
    interactions['item_name'] = interactions['item_name'].astype(str).str.replace(r'^\d+\s*x\s*', '', regex=True).str.strip()
    interactions['restaurant_id'] = interactions['restaurant_id'].astype(str)
    
    pos_df = interactions.merge(menu_map, on=['item_name', 'restaurant_id'], how='left')
    
    # Check nulls!
    nans = pos_df['item_id'].isna().sum()
    print(f"Mapped {len(pos_df) - nans} items. {nans} missing item names.")
    print(pos_df[pos_df['item_id'].isna()][['item_name', 'restaurant_id']].head())

if __name__ == "__main__":
    fix()
