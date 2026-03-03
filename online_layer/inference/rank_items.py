import time
import pandas as pd
import lightgbm as lgb
import os

class InferenceEngine:
    def __init__(self, model_path, feature_cols_path):
        # 1. Load the model into memory (done once at startup in a real service)
        print("Initializing Inference Engine...")
        start_time = time.time()
        self.model = lgb.Booster(model_file=model_path)
        
        with open(feature_cols_path, "r") as f:
            self.feature_cols = f.read().split(",")
            
        print(f"Engine ready in {(time.time() - start_time)*1000:.1f} ms.")
        
    def rank_candidates(self, candidate_features_df):
        """
        Simulate a real-time request where features are already assembled from cache.
        """
        start_time = time.time()
        
        # In a real system, candidate_features_df is assembled by reading from 
        # Redis/Feature Store and joining. Here we just take it as input.
        X = candidate_features_df[self.feature_cols]
        
        # Predict scores
        scores = self.model.predict(X)
        candidate_features_df['score'] = scores
        
        # Sort and return top 10
        top_k = candidate_features_df.sort_values(by='score', ascending=False).head(10)
        
        latency_ms = (time.time() - start_time) * 1000
        
        result = [
            {"item_id": row['item_id'], "item_name": row.get('item_name', f"Item {row['item_id']}"), "score": round(row['score'], 4)}
            for _, row in top_k.iterrows()
        ]
        
        return result, latency_ms

if __name__ == "__main__":
    # Simulate the online environment
    engine = InferenceEngine("model.txt", "feature_cols.txt")
    
    # Simulate a request coming in
    print("\nSimulating Real-Time Request...")
    # Load one session from the test set as our "simulated cache / feature assembly"
    test_df = pd.read_csv("data/processed/test_split.csv")
    sample_session = test_df['session_id'].iloc[0]
    
    # These are the candidates for the cart in this session
    request_candidates = test_df[test_df['session_id'] == sample_session].copy()
    
    print(f"Request received for cart session: {sample_session}")
    print(f"Number of candidates to rank: {len(request_candidates)}")
    
    # Perform Ranking Request
    top_items, latency = engine.rank_candidates(request_candidates)
    
    print("\n" + "="*50)
    print(f"INFERENCE LATENCY: {latency:.2f} ms")
    print("="*50)
    
    if latency < 300:
        print("✅ SUCCESS: Latency is well under the 300ms SLA.")
    else:
        print("❌ FAILED: Latency exceeded 300ms SLA.")
        
    print("\nTop Add-on Recommendations for this Cart:")
    for i, item in enumerate(top_items, 1):
        print(f"{i}. {item['item_name']} (ID: {item['item_id']}) - Score: {item['score']}")
