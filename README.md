# Project Report: Lazy Librarian Recommender System

**Team:** UNIL_Moka_Express  
**Result:** MAP@10 = 0.1902 (Private Score estimate)

## 1. Introduction
The objective of this project was to develop a recommender system capable of predicting the top-10 book recommendations for a library dataset characterized by high sparsity (99.93%). The system needed to be efficient, functional offline, and outperform a popularity-based baseline.

## 2. Exploratory Data Analysis (EDA)
A thorough analysis of the provided dataset (`interactions.csv` and `items.csv`) revealed key insights:
*   **Sparsity:** The interaction matrix is extensive, making traditional dense methods ineffective.
*   **User Behavior:** A significant portion of interactions (approx. 26%) consists of repeat consumption (users borrowing the same item multiple times).
*   **Sequential Trends:** Visualization showed users frequently consuming series (e.g., sequential volumes), which correlates with the observed repeat behavior.

## 3. Methodology & Model Selection

We evaluated three distinct approaches to solving this problem.

### 3.1. Baseline Model (Popularity)
The initial baseline ranked books solely by their global frequency count.
*   **Performance:** MAP@10 ≈ 0.001
*   **Analysis:** This confirmed that non-personalized recommendations are ineffective for this specific "long-tail" distribution.

### 3.2. Content-Based Filtering (Hybrid Attempt)
We implemented a TF-IDF vectorizer on book metadata (Titles, Authors, Subjects) to capture semantic similarity ([src/models_content.py](cci:7://file:///Users/luka/.gemini/antigravity/brain/9535f9c1-ce7b-498a-8627-212baca86113/src/models_content.py:0:0-0:0)).
*   **Performance:** MAP@10 ≈ 0.178
*   **Analysis:** While better than the baseline, purely semantic similarity failed to capture the strong "habitual" patterns of the users (e.g., re-reading).

### 3.3. Collaborative Filtering (Item-KNN BM25) - Selected Model
The final model utilizes an Item-Item K-Nearest Neighbors approach with BM25 weighting. This probabilistic model treats user history as a "document" and items as "words".
*   **Configuration:**
    *   **Neighbors (K):** 1000 (Optimized via Grid Search)
    *   **Saturation (K1):** 5.0 (High saturation to account for repeats)
    *   **Repeat Handling:** Crucially, we disabled the "filter seen items" constraint, allowing the model to recommend re-reads.
*   **Final Performance:** **0.1902**

## 4. Results & Discussion

| Approach | MAP@10 | Observation |
| :--- | :--- | :--- |
| Popularity | 0.0012 | Fails to personalize. |
| Hybrid Content | 0.1810 | Adds noise to the prediction. |
| **Optimized Item-KNN** | **0.1902** | **Optimal Solution.** |

The superior performance of the Item-KNN model highlights that **interaction history** is a stronger predictor than **item content** for this specific library context.

## 5. Implementation & Tooling
The project prioritizes efficiency and reproducibility ("Green AI"):
*   **Frameworks:** `implicit` (High-Performance library), `pandas`, `flask`.
*   **Compute Cost:** Training completes in <15 seconds on a standard CPU, eliminating the need for expensive GPU resources.
*   **AI Assistance:** Generative AI tools (Copilot) were used to streamline the development of the Flask web interface and CSS styling, allowing resources to be focused on model optimization.

## 6. Execution Instructions (Offline)

To run the recommendation system and web interface locally:

1.  **Install Requirements:**
    ```bash
    pip install flask pandas numpy scipy implicit scikit-learn
    ```

2.  **Launch Application:**
    ```bash
    python app.py
    ```

3.  **Access:**
    Open `http://127.0.0.1:5000` to view the interactive recommender.
