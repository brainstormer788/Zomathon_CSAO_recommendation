import pandas as pd

interactions = pd.read_csv("data/raw/interaction_logs.csv")
cart_features = pd.read_csv("data/processed/cart_features.csv")
menu = pd.read_csv("data/raw/menu_items.csv")
rest_map = pd.read_csv("data/raw/restaurants.csv")[['restaurant_id', 'restaurant_name']].drop_duplicates()

interactions['session_id'] = interactions['session_id'].astype(str)
cart_features['session_id'] = cart_features['session_id'].astype(str)
menu['item_id'] = menu['item_id'].astype(str)
rest_map['restaurant_id'] = rest_map['restaurant_id'].astype(str)
menu = menu.merge(rest_map, on='restaurant_name', how='left')

df = interactions.merge(cart_features[['session_id', 'restaurant_id']], on='session_id', how='left')
df['restaurant_id'] = df['restaurant_id'].astype(str)

sessions = df[['session_id', 'user_id', 'restaurant_id']].drop_duplicates()
print(f"Sessions shape: {sessions.shape}")

menu_map = menu[['item_id', 'item_name', 'restaurant_id']].drop_duplicates(subset=['item_name', 'restaurant_id'])
menu_map['restaurant_id'] = menu_map['restaurant_id'].astype(str)

print("Rest items shape:")
rest_items = menu_map[['restaurant_id', 'item_id']].drop_duplicates()
print(rest_items.shape)
print("Max items per rest:", rest_items.groupby('restaurant_id').size().max())

neg_pool = rest_items.groupby('restaurant_id').sample(n=30, replace=True, random_state=42).drop_duplicates()
print(f"Pool shape: {neg_pool.shape}")

res = sessions.merge(neg_pool, on='restaurant_id', how='inner')
print(f"Inner merge result shape: {res.shape}")
