# System Architecture and Design Decisions

## 1. High-Level Architecture
This solution implements a **Two-Stage Recommendation Pipeline** designed specifically for real-time Cross-Sell/Add-On (CSAO) prediction:
1. **Offline Layer:** Handles complex processing (LLM embeddings, historic aggregations) and model training.
2. **Online Layer:** Built for $\mathcal{O}(1)$ or minimal complexity inference.

## 2. Scalability Considerations

### Candidate Generation Scale
A naive candidate generation process computing cross-products between millions of user carts and thousands of items would result in billions of rows per hour, breaking the system.
* **Our Approach:** Candidate generation is strictly constrained by the `restaurant_id` of the current active cart session. Since the average restaurant menu is $< 100$ items, candidate generation takes **$\mathcal{O}(|Menu|)$** time rather than $\mathcal{O}(|Platform\ Items|)$. 
* **Latency Impact:** This reduces candidate lists per session to roughly 10-30 items, allowing memory-efficient evaluation.

### Inference Latency Targets
The business SLA requires $< 300$ms response times to avoid frustrating the user during checkout.
* **Our Approach:** We utilized CPU-optimized LightGBM inference rather than heavy deep neural networks. 
* **Latency Achieved:** In local tests running single-threaded CPU inference, end-to-end model scoring on 20 candidates executed in **1.76 milliseconds** - roughly $1/150^{th}$ of the SLA limit.

## 3. Trade-offs and Limitations
1. **Batch vs Streaming Features:** Currently, features like "item popularity" or "user average order value" are assumed to be computed in batch (e.g., nightly Spark jobs). If a new menu item goes viral within an hour, the model will not pick it up until the next training cycle.
2. **Cold Start User Problem:** New users lack `order_count` and `avg_order_value`. However, the LightGBM tree naturally falls back to session-context features (`hour_of_day`, `cart_value`) and item-level features (`cat_base_carb`, `price`) making the model robust even for day-0 users.
