import pandas as pd

def enrich(menu_csv, semantics_csv, out_csv):
    menu = pd.read_csv(menu_csv)
    semantics = pd.read_csv(semantics_csv)
    
    # menu: item_name, restaurant_name, price, veg_flag, cuisine, item_id, popularity_score
    # semantics: item_id, veg_flag, dish_category, meal_role
    
    # Cast IDs to strings
    menu['item_id'] = menu['item_id'].astype(str)
    semantics['item_id'] = semantics['item_id'].astype(str)
    
    # Merge items with their semantics
    items = menu.merge(semantics, on='item_id', how='left')
    
    # Handle the duplicate veg_flag_x and veg_flag_y
    if 'veg_flag_x' in items.columns:
        items['veg_flag'] = items['veg_flag_x']
        items.drop(['veg_flag_x', 'veg_flag_y'], axis=1, inplace=True)
        
    # Encode Categoricals
    
    # 1. dish_category 
    if 'dish_category' in items.columns:
        cat_dummies = pd.get_dummies(items['dish_category'], prefix='cat')
        items = pd.concat([items, cat_dummies], axis=1)
        items.drop('dish_category', axis=1, inplace=True)
        
    # 2. meal_role (core, addon, etc)
    if 'meal_role' in items.columns:
        role_dummies = pd.get_dummies(items['meal_role'], prefix='role')
        items = pd.concat([items, role_dummies], axis=1)
        items.drop('meal_role', axis=1, inplace=True)
        
    # 3. cuisine
    if 'cuisine' in items.columns:
        items.drop('cuisine', axis=1, inplace=True) # Usually redundant to restaurant cuisine.
        
    # Drop string names
    if 'restaurant_name' in items.columns:
        items.drop('restaurant_name', axis=1, inplace=True)
        
    items.to_csv(out_csv, index=False)
    print(f"Enriched menu items semantics for {len(items)} items. Shape: {items.shape}")

if __name__ == "__main__":
    enrich("data/raw/menu_items.csv", "data/raw/item_semantics.csv", "data/processed/item_features.csv")
