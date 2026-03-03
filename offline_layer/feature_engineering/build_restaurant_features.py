import pandas as pd

def build(rest_csv, perf_csv, out_csv):
    restaurants = pd.read_csv(rest_csv)
    perf = pd.read_csv(perf_csv)
    
    # restaurants.csv: restaurant_id, restaurant_name, city, cuisine_types, price_range, avg_rating, is_chain, is_cloud_kitchen
    # restaurant_performance.csv: restaurant_id, avg_order_value, order_volume
    
    # Cast IDs to strings to prevent int64 vs str merge errors
    restaurants['restaurant_id'] = restaurants['restaurant_id'].astype(str)
    perf['restaurant_id'] = perf['restaurant_id'].astype(str)
    
    # Merge
    rest_features = restaurants.merge(perf, on='restaurant_id', how='left').fillna({
        'avg_order_value': 0.0,
        'order_volume': 0
    })
    
    # Encode Categoricals
    
    # 1. City - One hot encode
    if 'city' in rest_features.columns:
        city_dummies = pd.get_dummies(rest_features['city'], prefix='city')
        rest_features = pd.concat([rest_features, city_dummies], axis=1)
        rest_features.drop('city', axis=1, inplace=True)
        
    # 2. Price Range - Ordinal
    price_map = {'low': 1, 'medium': 2, 'high': 3, 'premium': 4}
    if 'price_range' in rest_features.columns:
        rest_features['price_range_num'] = rest_features['price_range'].str.lower().map(price_map).fillna(0)
        rest_features.drop('price_range', axis=1, inplace=True)
        
    # 3. Cuisine Types (comma separated string)
    # We can create a simple feature counting the number of cuisines, or one-hot encode the top ones.
    # For speed and robustness to many categories, let's just create a multi-cuisine flag and drop the raw string
    if 'cuisine_types' in rest_features.columns:
        rest_features['is_multi_cuisine'] = rest_features['cuisine_types'].apply(lambda x: 1 if isinstance(x, str) and ',' in x else 0)
        rest_features.drop('cuisine_types', axis=1, inplace=True)
        
    # Drop name as it's purely descriptive
    if 'restaurant_name' in rest_features.columns:
        rest_features.drop('restaurant_name', axis=1, inplace=True)
        
    rest_features.to_csv(out_csv, index=False)
    print(f"Built restaurant features for {len(rest_features)} restaurants. Shape: {rest_features.shape}")

if __name__ == "__main__":
    build("data/raw/restaurants.csv", "data/raw/restaurant_performance.csv", "data/processed/restaurant_features.csv")
