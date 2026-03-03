# End-to-End Recommendation System

This module implements a scalable ML architecture to predict add-on cart candidates in real-time. It evaluates millions of options across context, behavior, semantics, and popularity to accurately pair users with the best complementary menu items.

The framework consists of multiple pipeline stages spanning from feature extraction to candidate target ranking estimation.

## Prerequisites

1. Create a Python virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate
```

2. Install dependencies:
```bash
pip install pandas numpy scikit-learn lightgbm
```

3. Data Verification:
Ensure the `data/raw/` directory contains all provided CSV files:
`users.csv`, `user_order_stats.csv`, `restaurants.csv`, `restaurant_performance.csv`, `menu_items.csv`, `item_semantics.csv`, `cart_sessions.csv`, `context_features.csv`, `interaction_logs.csv`, `cart_events.csv`.

---

## Pipeline Execution Details

Please execute the following scripts in order to traverse the end-to-end workflow:

### Step 1: Feature Engineering
Transform the raw transactional tables into clean vectorized feature spaces that represent core logic inputs.

```bash
# 1. Compile User Demographic and Behavior Features
python offline_layer/feature_engineering/build_user_features.py

# 2. Compile Restaurant Profiles and Operations Stats 
python offline_layer/feature_engineering/build_restaurant_features.py

# 3. Compile Temporal Session Context (Time, Distance, Weather)
python offline_layer/feature_engineering/build_cart_features.py

# 4. Compile Semantic Menu Graph mappings (NLP Dish Roles & Categories)
python offline_layer/llm/enrich_menu_semantics.py
```

*This step creates `.csv` files inside the `data/processed/` target folder.*

### Step 2: Negative Candidate Generation
Uses randomized mapping logic across menu inventories combined with positive interaction arrays to render pairwise ranking target candidates.

```bash
# Produces train subsets with randomized candidate injections (accepted=0) to balance the real-world dataset.
python offline_layer/candidate_generation/generate_candidates.py
```
*Outputs: `data/processed/training_data.csv`, `train_split.csv`, `test_split.csv` and `feature_cols.txt`*

### Step 3: Model Training
Leverages LightGBM's `LambdaRank` algorithm to iteratively learn mapping functions over gradient-boosted decision trees using pairwise learning.

```bash
# Executes learning loops and persists the offline boosting model.
python offline_layer/modeling/train_lightgbm_ranker.py
```
*Outputs: `model.txt`*

### Step 4: System Evaluation (Offline Metrics)
Measures algorithm performance over the test splits using precision evaluation thresholds (NDCG@K, Recall@K).

```bash
# Validates offline prediction stability globally.
python offline_layer/evaluation/evaluate_model.py
```

### Step 5: Real-time Online Inference Checks
Simulates API latency limitations and verifies online sorting speeds parsing model targets and returning top-10 recommended permutations.

```bash
# Tests SLA bounds ensuring real-time capabilities under 300 ms requirements
python online_layer/inference/rank_items.py
```
