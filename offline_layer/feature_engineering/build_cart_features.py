import pandas as pd

def build(sessions_csv, context_csv, out_csv):
    sessions = pd.read_csv(sessions_csv)
    context = pd.read_csv(context_csv)
    
    # sessions: session_id, user_id, restaurant_id, session_start_time, final_cart_value, order_completed
    # context: session_id, city, distance_km, offer_active, user_id
    
    # The actual items in the cart are in cart_events.csv.
    # But for contextual features that don't depend on individual steps, we use sessions + context.
    
    # Cast IDs to strings
    sessions['session_id'] = sessions['session_id'].astype(str)
    context['session_id'] = context['session_id'].astype(str)
    
    cart_features = sessions.merge(context.drop('user_id', axis=1), on='session_id', how='left')
    
    # Extract temporal features from session_start_time
    if 'session_start_time' in cart_features.columns:
        # Example format: "11:38 PM, September 10 2024"
        try:
            cart_features['parsed_time'] = pd.to_datetime(cart_features['session_start_time'], format='%I:%M %p, %B %d %Y')
            cart_features['hour'] = cart_features['parsed_time'].dt.hour
            cart_features['day_of_week'] = cart_features['parsed_time'].dt.dayofweek
            cart_features.drop(['session_start_time', 'parsed_time'], axis=1, inplace=True)
        except Exception as e:
            print("Warning: Could not parse session_start_time format. Using defaults.")
            cart_features['hour'] = 12
            cart_features['day_of_week'] = 3
            
    # Parse distance_km (e.g., "3km" -> 3.0)
    if 'distance_km' in cart_features.columns:
        cart_features['distance_num'] = cart_features['distance_km'].astype(str).str.extract(r'(\d+\.?\d*)').astype(float)
        cart_features.drop('distance_km', axis=1, inplace=True)
        
    # Parse offer active (e.g. "40% off upto Rs.80")
    if 'offer_active' in cart_features.columns:
        cart_features['has_offer'] = cart_features['offer_active'].apply(lambda x: 0 if pd.isna(x) or x == 'None' or str(x).strip() == '' else 1)
        cart_features.drop('offer_active', axis=1, inplace=True)
        
    # Drop city (we already have restaurant city)
    if 'city' in cart_features.columns:
        cart_features.drop('city', axis=1, inplace=True)
        
    # In the raw data, we have cart_events.csv showing items added at step=1, step=2.
    # We will use cart_events later during candidate generation to filter out items already in the cart.
    
    cart_features.to_csv(out_csv, index=False)
    print(f"Built cart features for {len(cart_features)} sessions. Shape: {cart_features.shape}")

if __name__ == "__main__":
    build("data/raw/cart_sessions.csv", "data/raw/context_features.csv", "data/processed/cart_features.csv")
