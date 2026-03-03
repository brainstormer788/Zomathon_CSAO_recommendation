#!/bin/bash

# Exit immediately if a command exits with a non-zero status.
set -e

echo "============================================================"
echo "    CSAO Recommendation System - End-to-End Execution"
echo "============================================================"

# Ensure script is run from the project root
if [ ! -d "offline_layer" ] || [ ! -d "online_layer" ]; then
    echo "Error: Please run this script from the project root directory containing the offline_layer and online_layer folders."
    exit 1
fi

echo ""
echo "--- Step 1: Feature Engineering ---"
echo "Compiling User Demographic and Behavior Features..."
python offline_layer/feature_engineering/build_user_features.py

echo "Compiling Restaurant Profiles and Operations Stats..."
python offline_layer/feature_engineering/build_restaurant_features.py

echo "Compiling Temporal Session Context..."
python offline_layer/feature_engineering/build_cart_features.py

echo "Compiling Semantic Menu Graph mappings..."
python offline_layer/llm/enrich_menu_semantics.py

echo ""
echo "--- Step 2: Negative Candidate Generation ---"
echo "Generating candidates for ranking..."
python offline_layer/candidate_generation/generate_candidates.py

echo ""
echo "--- Step 3: Model Training ---"
echo "Training LightGBM Ranker..."
python offline_layer/modeling/train_lightgbm_ranker.py

echo ""
echo "--- Step 4: System Evaluation ---"
echo "Evaluating offline metrics globally..."
python offline_layer/evaluation/evaluate_model.py

echo ""
echo "--- Step 5: Real-time Online Inference Checks ---"
echo "Simulating API latency and ranking top-10 recommendations..."
python online_layer/inference/rank_items.py

echo ""
echo "============================================================"
echo "    Pipeline Execution Complete!"
echo "============================================================"
