# CSAO End-to-End Recommendation System

### 🏆 Executive Summary
This repository implements a production-grade Cross-Sell/Add-On (CSAO) Recommendation System. It moves away from standard classification or naive collaborative filtering and frames CSAO as a **real-time, session-level contextual ranking problem**. The goal is to maximize the acceptance rate and AOV by ranking candidate add-ons based on the evolving cart state and user context.

---

## 🏛️ System Architecture & Clear Boundaries

To demonstrate production readiness, this repository explicitly separates the **Offline** and **Online** environments, while putting all experimentation artifacts in a separate folder.

- **`offline_layer/`**: Contains the heavy lifting. Features are engineered, negative samples are generated to balance the real-world dataset, LightGBM models are trained on LambdaRank pairwise objective, and offline semantic enrichments are performed via LLMs.
- **`online_layer/`**: Contains the lightning-fast, highly-optimized inference engine. It uses pre-computed features, model artifacts, and simple heuristic safeguards to guarantee sub-300ms SLA without relying on external online API calls.
- **`experiments/`**: Contains debug scripts, tests, and historical exploratory work separate from the core pipeline.
- **`data/`**: Explicit distinction between `raw/` inputs and pipeline `processed/` outputs.

---

## 💡 Ideation & Problem Formulation

Standard "users like you bought X" fails in food delivery because it lacks sequential session context. You don't want to recommend a dessert if the user hasn't selected a main course yet.

We mathematically frame this as a **Top-K Ranking Problem** maximizing acceptance probability given the *current cart state*. This allows the system to fill natural "meal gaps" dynamically as the user adds items.

---

## 🚀 The "AI Edge" Separation

The system utilizes an LLM (Large Language Model), but strongly isolates its usage to prevent latency and hallucination risks:
- **Offline Semantic Parsing**: Unstructured menu text (like "Paneer Butter Masala") is parsed *offline* by an LLM to inject structured tags (like `dish_category=Curry`, `meal_role=Main`).
- **Online Deterministic Serving**: During inference, no LLM calls are made. The ranking system simply relies on the extracted structure to make lightning-fast decisions.

---

## 📊 Data & Pipeline Narrative

Our data pipeline (`offline_layer/feature_engineering/`) transforms sparse, real-world interactions into structured vectors. Crucially, we differentiate signal trust:
- **High Trust:** Actual user acceptance in cart. (Used for target logic).
- **Lower Trust / Contextual Priors:** Item popularity or item category. (Used for generalization).

This ensures the model learns true causal acceptance rather than blindly latching onto global popular trends.

---

## 💰 Business Impact & A/B Thinking

This ranking infrastructure was designed specifically for **Add-On Acceptance Rate** and **AOV Lift**.
- **Offline Metric Mapping:** We evaluate models against NDCG@5 and Precision@1, which map directly to "Top of Rail Click Share" and "Instant Acceptance".
- **Real-World Projection:** A strong precision at rank 1 acts as a safeguard. Recommending poor items leads to "Recommendation Blindness." By providing mathematically relevant items, we can conservatively project massive volume lift without hurting the base Cart-to-Order (C2O) conversion rate.

---

## 🛠️ Execution

See `EXECUTION_GUIDE.md` for full instructions to run the clean end-to-end pipeline (from feature processing to online inference simulation). For specific detailed rubric mapping on evaluation components, refer to `EVALUATION_CRITERIA_PS2.md`.
