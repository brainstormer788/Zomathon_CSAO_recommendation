import pandas as pd

interactions = pd.read_csv("data/raw/interaction_logs.csv")
cart_features = pd.read_csv("data/processed/cart_features.csv")
menu = pd.read_csv("data/raw/menu_items.csv")
rest_map = pd.read_csv("data/raw/restaurants.csv")[['restaurant_id', 'restaurant_name']].drop_duplicates()

cart_features['session_id'] = cart_features['session_id'].astype(str)
interactions['session_id'] = interactions['session_id'].astype(str)

inter_merged = interactions.merge(cart_features[['session_id', 'restaurant_id']], on='session_id', how='left')
inter_rest_ids = pd.to_numeric(inter_merged['restaurant_id'], errors='coerce').fillna(-1).astype(int).astype(str)

print("Interaction restaurant IDs:", inter_rest_ids.iloc[:5].tolist())
print(inter_merged['restaurant_id'].iloc[:5].tolist())

rest_map['restaurant_id'] = rest_map['restaurant_id'].astype(str)
menu = menu.merge(rest_map, on='restaurant_name', how='left')
menu_rest_ids = pd.to_numeric(menu['restaurant_id'], errors='coerce').fillna(-1).astype(int).astype(str)
print("Menu restaurant IDs:", menu_rest_ids.iloc[:5].tolist())
print(menu['restaurant_id'].iloc[:5].tolist())

