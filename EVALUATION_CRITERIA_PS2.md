# CSAO Recommendation System - Evaluation Criteria Mapping (Problem Statement 2)

**Core Framing:** *“We frame CSAO as a real-time, session-level contextual ranking problem, where the goal is to rank candidate add-on items by their probability of acceptance given the evolving cart state and context.”*

This document maps our 10-phase system design (Phase 0 to Phase 9) strictly to the 6 core dimensions of the evaluation rubric, highlighting our end-to-end approach from signal trust to production monitoring, with explicit references to the codebase holding the logic.

---

## 1. Data Preparation & Feature Engineering (20%)

**Data Realism & Signal Trust (Phase 1)** 
- *Dataset Origin:* We utilize real-world datasets (references provided separately), capturing the sparse and messy reality of food delivery.
- *Signal Classification:* *“We explicitly classify input signals by trust level and ensure that only true acceptance behavior is treated as ground truth, while weaker or derived signals are used cautiously to support generalization and cold start.”*
- **Codebase Mapping:** The processing of these clean, historical signals into robust structured entities happens in `feature_engineering/build_user_features.py` and `feature_engineering/build_restaurant_features.py`. Treating features like item popularity or dish names as weaker priors prevents the model from blindly pushing popular items, ensuring metrics like Acceptance Rate reflect true UX preference.

**Contextual Capture & Feature Pipeline (Phase 3)**
- *Feature Focus:* *“Feature engineering focuses on cart-level intent and item semantics to capture what the meal needs at each step, while user and restaurant features act as constraints to personalize and stabilize decisions.”*
- **Dynamic Context:** We capture transitions dynamically. If a user adds a main course, features like "meal completeness" update instantly, shifting the model's preference from bases to drinks or desserts.
- **Codebase Mapping:** This cart-level transition state is aggregated inside `feature_engineering/build_cart_features.py`, passing dynamic variables (like `cart_value` and `item_count`) downstream to the ranking engine.

**Cold Start Strategy**
- By relying heavily on deterministic cart-context and offline LLM-generated item semantics, new items immediately have functional roles (main/drink/dessert) and new users are served based on session intent rather than relying on sparse historical aggregates.

---

## 2. Ideation & Problem Formulation (15%)

**Problem Framing (Phase 0)**
- CSAO is not classification (yes/no) and it is not collaborative filtering ("users like you bought"). These approaches fail because they lack session context—leading to repetitive mains or premature desserts. We mathematically frame this as a **ranking problem**, optimizing for top-K quality.

**Handling Constraints & The "AI Edge" (Phase 2)**
- *Semantic Gap:* Traditional ML doesn't intuitively know that "Paneer Butter Masala" requires rice.
- *LLM Strategy:* *“We use LLMs offline to convert unstructured menu text into structured meal semantics, enabling better meal completion, cold-start handling, and contextual relevance, while keeping real-time inference fast and reliable.”*
- **Codebase Mapping:** The `llm/enrich_menu_semantics.py` layer parses raw text into actionable, ML-friendly categories (`dish_category`, `meal_role`). generating semantic relationships offline and avoiding any online LLM inference. This solves the unstructured data constraint without violating latency SLAs.

---

## 3. Model Architecture & The AI Edge (20%)

**Architecture Rationale: Two-Stage System (Phase 4 & Phase 5)**
- *Stage 1: Guardrails.* *“Candidate generation acts as a conservative eligibility layer that filters the menu based on cart state, meal roles, price sanity, and hard constraints, ensuring that the ranking model operates only on contextually valid options.”*
- **Codebase Mapping:** The critical rules gating latency and protecting UX are executed exclusively in `candidate_generation/generate_candidates.py`.
- *Stage 2: Decision Engine.* *“We use a LightGBM ranking model to learn fine-grained trade-offs between cart context, item semantics, user behavior, and price sensitivity, optimizing top-K ordering to maximize acceptance and AOV under strict latency constraints.”*
- **Codebase Mapping:** Tree construction, LambdaRank objective definition, and deterministic predictions occur within `modeling/train_ranker.py`.

**Handling Sequential Logic**
- The system handles sequential logic natively via the continuous recalculation of "cart state" features. As items are added, the candidate generation rules (e.g., meal-role gating) and ML features dynamically shift to complete the meal naturally.

---

## 4. Model Evaluation & Fine-Tuning Strategy (15%)

**Validation Methodology & Metric Alignment (Phase 6)**
- *“Offline evaluation uses temporal splits, ranking metrics, and segment-level error analysis to ensure that improvements are real, stable, and aligned with downstream business outcomes before any online deployment.”*
- **Codebase Mapping:** We evaluate segment-driven outcomes and metrics (NDCG@K, Precision, Recall) using strictly grouped data (via `session_id`) in `evaluation/evaluate_model.py`. The historical execution record of this strict evaluation protocol is captured in `eval.log` & `train.log`.

**Hyperparameter Tuning Strategy**
- *“We employ a systematic hyperparameter tuning process optimized for LambdaRank, balancing ranking precision against inference latency constraints.”*
- **Key Parameters Tuned:**
  - **`learning_rate` & `num_leaves`:** We constrain tree complexity (e.g., keeping `num_leaves` tight, ~31) to prevent overfitting on biased historical clicks and to guarantee ultra-fast online inference CPU traversal (< 200ms).
  - **`ndcg_eval_at`:** Model optimization explicitly targets `NDCG@[1, 3, 5]` rather than binary log-loss. Because the UI real estate for the CSAO rail is extremely constrained, tuning prioritizes the absolute top slot.
- **Tuning Methodology:** Tuning is executed against a strict time-based or session-grouped validation holdout. We iteratively adjust boosting rounds (`num_boost_round`) and learning rate to find the exact inflection point where `Recall@5` plateaus and `Precision@3` peaks, ensuring the model generalizes to unseen cart combinations without unnecessarily bloating the tree structure (which would negatively impact inference latency).

**Optimization via Error Analysis**
- We evaluate performance across specific segments (e.g., budget vs. premium users, lunch vs. late night). Error analysis here directly drives iteration—if desserts are recommended too early, we tune the "meal completeness" threshold.

---

## 5. System Design & Production Readiness (15%)

**Latency Budget & Scalability (Phase 8)**
- *“The inference pipeline is designed to be fully deterministic, cache-driven, and CPU-efficient, ensuring sub-200 ms responses even under peak traffic while supporting frequent cart updates.”*
- **Codebase Mapping:** The entire rapid real-time loop is documented in `architecture/system_design.md` and runs locally out of `inference/rank_items.py`.
- At peak scale (millions of daily orders), the online prediction path consists entirely of rapid cached feature assembly (mapped via `feature_cols.txt` and `model.txt`), deterministic candidate filtering ($O(|Menu|)$ execution), and single-digit millisecond CPU tree traversal via LightGBM.

**Benchmarking & Monitoring Strategy (Phase 9)**
- *“We treat CSAO as a continuously evolving system, using production monitoring and business insights to iteratively refine features, candidate rules, and models while safeguarding user experience and long-term performance.”*
- This includes tracking segment-level concept drift (e.g., shifting seasonal item popularity) and leveraging a weekly retraining loop to maintain system health.

---

## 6. Business Impact & A/B Testing Design (15%)

**Metric Translation to Business Outcomes (Phase 7)**
- A highly precise contextual ranking directly translates offline metrics (Precision@K) into **Add-On Acceptance Rate**. By filling natural meal gaps rather than forcefully upselling, higher NDCG@K drives organic **Average Order Value (AOV) lift.**
- **Codebase Mapping:** A deeper mapped explanation of precisely how test metric numbers correlate to real-world margin impact and scale sits in `business_impact/metrics_mapping.md`.

**A/B Testing Framework**
- *“Online A/B testing validates that offline ranking improvements translate into real gains in acceptance and AOV while maintaining cart conversion, latency, and user trust through strict guardrail metrics.”*
- Traffic must be split strictly by user or session (to avoid mixing experiences). Uniquely, our design actively protects against the "Aggressive Upsell" failure mode (+10% AOV but -5% Cart-to-Order). 
- **Non-Negotiable Guardrails:** Cart-to-Order (C2O) ratio, Cart Abandonment Rate, and Latency Spikes are strictly monitored to ensure the system is scaling revenue without harming overarching UX or platform trust.
