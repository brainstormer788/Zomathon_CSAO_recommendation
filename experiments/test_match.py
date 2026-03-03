import pandas as pd
menu = pd.read_csv("data/raw/menu_items.csv")

print("Menu exact matches for 'Grilled Chicken':")
print(menu[menu['item_name'].str.contains('Grilled Chicken', na=False, case=False)].head(5)['item_name'])

print("\nInteractions head:")
interactions = pd.read_csv("data/raw/interaction_logs.csv")
print(interactions['item_name'].head())

print("\nMenu items head:")
print(menu['item_name'].head(10))
