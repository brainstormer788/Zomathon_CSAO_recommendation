import pandas as pd

interactions = pd.read_csv("data/raw/interaction_logs.csv")
menu_map = pd.read_csv("data/raw/menu_items.csv")[['item_id', 'item_name']].drop_duplicates()

print("Interactions tail:")
print(interactions.tail(2))
print("Menu map tail:")
print(menu_map.tail(2))

df = interactions.merge(menu_map, on='item_name', how='left')
print(f"Merge size: {len(df)}, Nans: {df['item_id'].isna().sum()}")

# Maybe there is a leading/trailing space in item_names
interactions['item_name'] = interactions['item_name'].astype(str).str.strip()
menu_map['item_name'] = menu_map['item_name'].astype(str).str.strip()

df2 = interactions.merge(menu_map, on='item_name', how='left')
print(f"Merge size with strip: {len(df2)}, Nans: {df2['item_id'].isna().sum()}")
