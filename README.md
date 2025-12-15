# Book Recommendation System - Team Moka Express

## 1. INTRODUCTION

We are participating in the course competition "The Lazy Librarian. Build an AI to Do Your Job!", hosted on Kaggle as part of a Data Science and Machine Learning course. The project's objective is to build a book recommendation system that predicts, for each university library user, the 10 books they are most likely to borrow next, evaluated using the MAP@10 metric.

Our team, **Moka Express**, consists of **Noah Issah, Marcelo Gonçalves, and Luka Mihajlovic**. throughout the project, we experimented with multiple recommendation approaches (generically referred to as ALS, BM25, PM-MiniLM models) and compared them to simple baselines, with a particular focus on understanding their behavior on this specific dataset rather than solely chasing the best possible leaderboard score. This report presents our data analysis, the different models we explored, the justification for our final design choices, and the main lessons learned during the competition.

---

## 2. DATA AND EXPLORATORY ANALYSIS (EDA)

### 2.1 General Data Description

Our recommendation system relies on two main data sources:
*   `interactions.csv`: history of interactions between users and books
*   `items.csv`: metadata describing the books in the catalog

The `interactions.csv` file contains one line per interaction, representing the fact that a user (`user_id`) borrowed a book (`item_id`) at a given time (`timestamp`). These interactions constitute the basis of the collaborative signal used by our models.

The `items.csv` file contains one line per book and gathers distinct descriptive information such as:
*   the title of the book,
*   the author(s),
*   the subjects (themes),
*   the publisher.

This metadata is essential for *content-based*, *embedding-based*, and hybrid approaches, especially to manage *cold start* situations.

**Temporal Coverage**
The interactions span from January 2, 2023, to October 14, 2024, representing a period of approximately 651 days (1.78 years).
This relatively long temporal coverage allows us to:
*   observe the evolution of reading behaviors,
*   exploit the recency of interactions,
*   and implement realistic *user-time* temporal splits for model training and evaluation.

In the rest of the project, this temporal dimension is explicitly used during train/test splits to avoid any *data leakage*.

### 2.2 Dataset Overview

![Dataset Statistics](docs/images/dataset_stats.png)

The dataset consists of:
*   87,047 interactions
*   7,838 unique users
*   15,291 books in the catalog, of which 15,109 have at least one interaction

On average, we observe:
*   11.11 interactions per user
*   5.76 interactions per book

Almost the entire catalog is used (98.81% of books appear at least once in interactions), indicating good overall coverage, while still showing a long tail of infrequently borrowed items.

### 2.3 User Interactions Analysis

**Descriptive Results**
The distribution of the number of interactions per user is very heterogeneous:
*   Mean: 11.1
*   Median: 6
*   Minimum: 3
*   Maximum: 385
*   90th percentile: 24
*   95th percentile: 38
*   99th percentile: 84

In terms of distribution:
*   47.7% of users have 5 interactions or fewer
*   71.7% of users have 10 interactions or fewer

Conversely, a small fraction of very active users concentrates a significant portion of interactions:
*   The top 10% most active users generate over 43% of interactions alone
*   The top 1% most active users individually exceed 84 interactions

![Long Tail Distribution](docs/images/long_tail_distribution.png)

**Analysis**
This distribution illustrates a classic **long tail** phenomenon on the user side.
The majority of users have a very limited history, while a minority of "heavy readers" generate a disproportionate volume of interactions.

This has several implications:
1.  Pure *collaborative filtering* models are strongly biased towards very active users.
2.  A large portion of users are in a *near cold start* situation, limiting the quality of recommendations based solely on history.
3.  Hybrid or *content-based* approaches are necessary to provide relevant recommendations to less active users.

### 2.4 Item (Book) Interactions Analysis

**Descriptive Results**
The distribution of the number of interactions per book is also very unbalanced:
*   Mean: 5.76
*   Median: 4
*   Minimum: 1
*   Maximum: 380
*   90th percentile: 9 (10% of books exceed 9 interactions)
*   95th percentile: 12 (5% of books exceed 12 interactions)
*   99th percentile: 29 (1% of books exceed 29 interactions)

Regarding popularity:
*   1.19% of books have no interactions
*   4.53% have only one interaction
*   30.1% have three interactions or fewer
*   68.3% have five interactions or fewer

The concentration of popularity is marked:
*   23.6% of books generate 50% of the interactions
*   59.0% of books generate 80% of the interactions

**Analysis**
This distribution highlights a very pronounced long tail of items.
The majority of books are rarely borrowed, while a limited number of works concentrate most of the activity.

Direct consequences:
*   Many books cannot be correctly modeled by collaborative methods.
*   A part of the catalog (≈ 5.7%) can never be recommended by a pure CF model due to insufficient signal.
*   Metadata (titles, subjects, author, etc.) plays a key role in integrating these books into recommendations.

### 2.5 Sparsity of the User x Item Matrix

![Sparsity Matrix](docs/images/sparsity_matrix.png)

The user–book matrix has a theoretical size of:
`7,838 × 15,291 ≈ 119.9 million cells`

However, only 87,047 cells are observed.
This corresponds to a **global sparsity of 99.93%**, or an effective density of only **0.07%**.

Sparsity is high both:
*   on the user side (median ≈ 99.96%),
*   and on the item side (median ≈ 99.95%).

**Analysis**
This extreme sparsity constitutes a major challenge:
*   It strongly limits the ability of collaborative models to generalize.
*   It favors overfitting on the most active users and items.
*   It fully justifies the use of hybrid models, combining collaborative, textual, and semantic signals.

### 2.6 Cold Start

**User Cold Start**
*   No user has a strictly isolated single interaction.
*   However, 31.2% of users have three interactions or fewer.
*   These users generate only 8.4% of total interactions.

**Item Cold Start**
*   1.19% of books have no interactions
*   4.53% have only one interaction
*   30.1% have three interactions or fewer

**Analysis**
The *cold start* is therefore primarily on the item side.
A significant part of the catalog does not have exploitable collaborative signal, making essential:
*   *content-based* approaches (PM-Mini, embeddings)
*   hybrid strategies

### 2.7 Metadata Quality and Completeness

The analysis of `items.csv` shows variable completeness depending on the fields:
*   Title: 100% complete
*   Author: 17.35% missing
*   Subjects: 14.54% missing
*   Publisher: almost entirely complete (0.16% missing)

**Analysis**
While titles are systematically present, a non-negligible portion of books lack information on authors or subjects.
This limits the potential of *content-based* models and justifications:
*   the use of semantic embeddings,
*   or even metadata enrichment (see Tooling & Cost Reflection section).

### 2.8 Author Analysis

*   12,343 unique authors
*   Average of 2.16 authors per book
*   70.6% of authors appear on only one book

The distribution is very fragmented, with few very popular authors and a majority of rare authors.

**Analysis**
This structure makes raw signals (author counts) not very robust.
It motivates the use of normalized features (ratios) and combined signals with other dimensions (subjects, embeddings).

### 2.9 Subject Analysis

*   24,356 unique subjects
*   Average of 4 subjects per book
*   Maximum observed: 150 subjects for a single book
*   14.5% of books have no subjects

Subjects are extremely varied and weakly concentrated: even the most frequent subjects cover only a small part of the catalog.

**Analysis**
This strong thematic diversity makes it difficult to directly exploit subjects in categorical form.
It suggests:
*   the interest in grouping books by semantic similarity,
*   the use of embeddings or latent clustering to capture global themes,
*   rather than a naive encoding of subjects.

### 2.10 EDA Synthesis

In summary, the EDA highlights:
*   extreme sparsity,
*   a marked long tail on both user and item sides,
*   structural *cold start*, particularly for books,
*   strong semantic diversity of subjects,
*   and heterogeneous metadata quality.

These findings fully justify the choices made in the rest of the project:
*   recourse to hybrid models,
*   combination of CF, BM25, and embeddings,
*   consideration of temporality,
*   and advanced feature engineering to overcome the limits of pure collaborative filtering.

---

## 3. BASELINE PERFORMANCE

A reference recommendation system is provided as part of the project to serve as a comparison point. This base model relies on a classic collaborative filtering approach, using only the history of user–book interactions, without exploiting the descriptive metadata of the works (titles, authors, subjects, etc.).

This reference recommender achieves a **MAP@10 score of 0.15283**, which constitutes our main benchmark for the entire project. The goal is not only to match or exceed this score but primarily to have a stable reference point to compare different approaches and understand in which cases and why certain models outperform others.

In the remainder of the project, we therefore seek to equal and then exceed this baseline performance by testing several families of models, including enhanced collaborative methods, *content-based* and *embedding-based* approaches, as well as hybrid models combining multiple signal sources.

---

## 4. DEVELOPED MODELS

### 4.1 Global Strategy and Iterative Approach

The results of the Exploratory Data Analysis highlighted several major constraints: extreme sparsity of the user–book matrix, a marked long tail on the item side, as well as a structural cold start, particularly for infrequently borrowed books. In this context, no single model can capture all available signals.

We therefore adopted an iterative strategy in several phases, aiming to progressively build a recommendation system capable of combining collaborative signals and semantic signals:
1.  Test and optimize several individual models to identify their respective strengths and weaknesses.
2.  Combine the best collaborative models via a hybrid stacking approach.
3.  Enrich this hybrid model with an *embedding-based* content model to capture complementary signals and better handle the long tail and cold start.

Throughout the project, we clearly distinguish:
*   an **experimentation** phase, with local evaluation via a user–time temporal split (80/20),
*   and a **production** phase, where selected models are retrained on 100% of the data to generate Kaggle submissions.

### 4.2 Phase 1 – Individual Models

#### 4.2.1 ALS – Collaborative Filtering by Matrix Factorization
The **ALS (Alternating Least Squares)** model is used to learn latent representations of users and books from implicit interactions. Each user and each item is projected into a reduced-dimensional latent space, and the recommendation relies on the similarity between these vectors.

In our project, ALS is trained exclusively on `interactions.csv`, without using any metadata. It is therefore pure collaborative filtering, particularly effective for active users.

A deep grid search was conducted on:
*   the number of latent factors,
*   the confidence parameter (alpha),
*   regularization,
*   the number of iterations.

The best local results were obtained with:
*   500 latent factors,
*   alpha = 80,
*   regularization = 0.001,
*   20 iterations,

achieving a **local MAP@10 of 0.18315** with a user–time temporal split.
For the Kaggle submission, the script `ALS_Submission_Final.py` then retrains the model on 100% of interactions, allowing it to exploit all available signal.

**Analysis**
ALS effectively captures the latent preferences of frequent users but suffers heavily from cold start and sparsity. Taken in isolation, it fails to correctly cover the catalog's long tail.

#### 4.2.2 BM25 – Item-Based Collaborative Filtering (Co-occurrences)
Although its name might be confusing, the BM25 model used in our project is an *item-based* collaborative filtering model, not a *content-based* model.

It relies on the `BM25Recommender` implementation from the `implicit` library and is trained on the user × item matrix constructed from `interactions.csv`:
*   rows: users
*   columns: books
*   values: implicit feedback (borrow)

The model learns item–item similarities based solely on borrow co-occurrences. In other words, two books are considered similar if they are frequently borrowed by the same users.
The metadata present in `items.csv` (title, authors, subjects) is not used by this model; it only serves to dimension the matrix. In this context, BM25 is essentially an **item-based K-nearest neighbors**, weighted by a formula inspired by BM25 in information retrieval.

Hyperparameters:
*   **K** controls the neighborhood size,
*   **K1** and **B** control the BM25-type weighting.

A grid search showed that values around:
*   K ≥ 500,
*   K1 ≈ 2.5,
*   B ≈ 0.1–0.2

gave the best results, with a **local MAP@10 close to 0.193**, making BM25 the best individual model.
The script `BM25_Submission_Final.py` then retrains the model on 100% of interactions for the Kaggle submission.

**Analysis**
BM25 is particularly robust against item cold start because it directly exploits co-borrows. However, it does not capture complex latent preferences and remains limited to local item-item relationships.

#### 4.2.3 PM-MiniLM – Semantic Embedding Content-Based Model
To capture signals absent from collaborative filtering, we implemented a *content-based* model based on semantic embeddings. Books are represented using the `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` model, chosen specifically because a large part of the catalog is in French.

Embeddings are generated from textual metadata (titles, concatenated subjects). User profiles are built by aggregating the embeddings of previously borrowed books (mean or temporal weighting), and then recommendation relies on cosine similarity.

The best local score reaches **MAP@10 ≈ 0.150**, lower than CF models, but this model provides a complementary semantic signal, notably for:
*   rarely or never borrowed books,
*   users with little history.

The script `PM_Submission1.py` then applies this model on the entire dataset for submission.

**Analysis**
Taken alone, this model performs worse, but it plays a key role in covering the long tail and in recommendation diversity.

### 4.3 Phase 2 – Hybrid Model BM25 + ALS (Stacking)

After identifying BM25 and ALS as the two best collaborative models, we sought to combine their strengths via a **stacking** (learning-to-rank) approach.
The principle of stacking is to no longer combine models with fixed weights, but to let a supervised model learn when to trust each signal.

Concretely:
1.  BM25 and ALS each generate a list of candidates for each user.
2.  For each candidate, we extract features (scores and ranks BM25/ALS).
3.  A `HistGradientBoostingClassifier` learns to predict the probability that a candidate is relevant.

This model acts as a judge, capable of arbitrating between:
*   the item-based robustness of BM25,
*   ALS's ability to model latent preferences.

The hybrid BM25 + ALS model reaches a **local MAP@10 of 0.19726**.
The script `Stacking_Submission_Final.py` then retrains BM25, ALS, and the stacker on 100% of the data, producing a Kaggle submission with a MAP@10 of **0.16199**.

### 4.4 Phase 3 – Ultimate Hybrid Model (CF + Content)

The ultimate hybrid model represents the culmination of our approach. It relies on a two-step architecture, inspired by *learning-to-rank* approaches used in large-scale recommendation systems.

First, the model generates a short list of plausible candidates for each user, about a hundred books. This initial selection is produced from two complementary collaborative models. The ALS model captures global latent preferences by relying on the behaviors of similar users, while the BM25 model, in its item-based version, exploits borrow co-occurrences to identify books frequently borrowed together. This selection phase significantly reduces the search space while retaining relevant candidates.

Second, this list of candidates is re-ranked by a supervised model acting as a "judge", trained via a stacking approach. This model learns to estimate the probability that a user actually borrows a book by combining multiple types of signals. It uses both the scores and ranks provided by ALS and BM25, the semantic similarity derived from the PM-MiniLM model between the user's profile and the candidate book, as well as behavioral information related to authors and subjects. These signals are enriched by normalized features in the form of ratios, which allow measuring preference intensity, and by a lighter version of content embeddings, limited to the first four dimensions after PCA reduction.

Semantic embeddings are generated from book titles and subjects using PM-MiniLM, then compressed by PCA to retain major thematic axes while reducing noise and overfitting risk. This integration proves particularly useful for improving recommendations concerning rarely borrowed books and users with limited history, where collaborative models alone reach their limits.

The stacking model, implemented using a `HistGradientBoostingClassifier`, thus learns when and how to weight each signal, rather than combining models according to fixed rules. In the production phase, the entire pipeline is retrained on all available data, then used to rank candidates and produce the final ten recommendations for each user.

This ultimate hybrid model achieves a **MAP@10 score of 0.16673** on Kaggle, which corresponds to our best final performance. It clearly illustrates that it is not the performance of any single model taken in isolation, but rather the intelligent combination of collaborative and content-based signals, that allows capturing the maximum amount of information and sustainably improving recommendation quality.

---

## 5. PERFORMANCE GAINS

The baseline model provided by the instructors, based on classic collaborative filtering, achieves a MAP@10 of 0.15283. This score constitutes our reference point throughout the project.
Our approach relies on a methodical and iterative progression, where each model is first evaluated individually, then combined to maximize the quantity and diversity of exploited signals. The Kaggle results obtained clearly illustrate this rise in performance.

### 5.1 Performance Evolution (MAP@10 Kaggle)

![Model Progression](docs/images/model_progression.png)

1.  **Content-Based – PM-MiniLM-L12**
    *   **MAP@10 = 0.10861** (–28.9% vs baseline)
    *   Taken in isolation, the content-based model is significantly below the baseline. This result was expected: our initial hypothesis was not to make it a high-performing standalone model, but to use it as a source of complementary semantic signal, especially for the long tail and cold start.

2.  **ALS (Pure CF, best parameters)**
    *   **MAP@10 = 0.15203** (–0.5% vs baseline)
    *   Despite good local performance, ALS alone fails to beat the baseline on Kaggle. This confirms the limits of pure latent collaborative filtering in a very sparse context.

3.  **BM25 (Item-based CF, Grid Search)**
    *   **MAP@10 = 0.16018** (+4.8% vs baseline)
    *   BM25, used as an item-based collaborative filtering model based on borrow co-occurrences, clearly outperforms the baseline. Its robustness to item cold start and the long tail explains this improvement, although it remains limited to local item–item relationships.

4.  **Hybrid Stacking – BM25 + ALS**
    *   **MAP@10 = 0.16199** (+6.0% vs baseline)
    *   The combination of two complementary CF models yields additional gain. Stacking learns to arbitrate between BM25's item-based similarity and the latent preferences captured by ALS, producing more balanced recommendations.

5.  **Hybrid Stacking (Ultimate) – BM25 + ALS + PM-MiniLM**
    *   **MAP@10 = 0.16673** (+9.1% vs baseline)
    *   The integration of the content-based PM-MiniLM model into the stacking confirms our central hypothesis: even if PM-MiniLM performs poorly alone, it brings a decisive semantic signal when combined with collaborative models. This model constitutes our best final performance.

### 5.2 Global Analysis

These results show that performance gains do not come from a single model, but from the intelligent combination of complementary signals:
*   robust and local co-occurrences (BM25),
*   global latent preferences (ALS),
*   deep semantic similarities derived from content (PM-MiniLM).

Coupled with a rigorous strategy of local experimentation (grid search, temporal split) then retraining on 100% of data for the Kaggle submission, this hybrid approach allows sustainably overcoming the limits of classic collaborative filtering, both in performance and generalization capacity.

### 5.3 QUALITATIVE ANALYSIS

We audited the model on real users to verify its behavior beyond simple metrics.

#### ✅ Success Cases (Semantic Match)

**User 2757: The Legal Expert**
*   **History**: *European Human Rights Law*, *Migrationsrecht*, *Federal Constitution*.
*   **Recommendation**: *Annotated Code of Migration Law*.
*   **Analysis**: The model correctly identified a very specific niche (Migration Law) and recommended a reference work, demonstrating strong capabilities based on content ("Content-Based").

**User 6820: The History Enthusiast**
*   **History**: *Colonization Explained to All*, *Atlas of First Colonizations*.
*   **Recommendation**: *Eurafrique: Colonial Origins of the European Union*.
*   **Analysis**: Instead of suggesting a generic duplicate, the model proposed a book exploring a related political angle, demonstrating serendipity (unexpected but relevant discovery).

#### ❌ Failure Analysis (Limitations)

**User 6246: The "Genre Confusion"**
*   **History**: Read 5 volumes of the SF/Space Opera saga *Red Rising*.
*   **Recommendation**: *À contre-sens* (Teen Romance / Drama).
*   **Diagnostic**: Probably a false positive related to metadata. The model matched keywords like "saga" or "young adult" without distinguishing the "Science Fiction" context, highlighting a limitation of purely TF-IDF/BM25 features.

**User 5671: The "Dirty Data" Victim**
*   **History**: Chemistry manuals (*Principles of Chemistry*).
*   **Recommendation**: *"Incorrect document number during registration..."*
*   **Diagnostic**: This highlights data quality issues. The database contains erroneous entries where system error messages were recorded as book titles. The model, finding no better match, surfaced this noise.

---

## 6. TOOLS, GENERATIVE AI, AND OFFLINE CONSTRAINTS

### 6.1 Technical Stack and Libraries

Our recommendation system was developed entirely in Python 3.8+ using a standard ecosystem of open-source machine learning and data science libraries.

**Main Libraries:**
*   **implicit (0.7.2)**
    *   Optimized implementation of the ALS (Alternating Least Squares) algorithm for collaborative filtering on implicit data. This library uses highly optimized matrix calculations via Cython, allowing training a model with 500 factors on 87,000 interactions in less than 2 minutes.
*   **scikit-learn (1.3.0)**
    *   Used for several critical components:
    *   `HistGradientBoostingClassifier` for the final stacking model
    *   PCA for dimensional reduction of embeddings (384 → 32 dimensions)
    *   `GroupShuffleSplit` for cross-validation respecting user groups
    *   Custom evaluation metrics
*   **sentence-transformers (2.2.2)**
    *   PyTorch-based framework to generate semantic embeddings of books. The `paraphrase-multilingual-MiniLM-L12-v2` model produces 384-dimensional vectors capturing the meaning of titles and subjects in a multilingual context.
*   **pandas (2.0.3) & numpy (1.24.3)**
    *   Tabular data manipulation and vectorized calculations. Essential for managing 15,291 books, 7,838 users, and ~280,000 generated candidate pairs.
*   **Flask (2.3.0)**
    *   Lightweight web framework for the interactive demonstration of the system via a simple user interface (optional, not required for submission).

**Development Environment:**
*   **Jupyter Notebook**: Rapid experimentation and prototyping of different models
*   **Git/GitHub**: Code versioning and team collaboration
*   **VSCode**: Main editor for production scripts

**Computing Infrastructure:**
*   **CPU Only**: No GPU needed (training ALS + BM25 + stacking < 30 minutes on a standard laptop)
*   **RAM**: ~8GB recommended to comfortably load sparse matrices and embeddings
*   **Storage**: ~200MB for datasets + embeddings + trained models

### 6.2 Use of Generative AI

In accordance with academic recommendations, we transparently document the use of Large Language Models (LLMs) as development assistants during this project.

**Generative AI Tools Used:**
*   Gemini 3 pro and Claude (Sonnet 3.5): Assistance with development, debugging, and documentation

**Specific AI Contributions:**
1.  **Architecture and Design Patterns**
    *   Suggestion of the *Generate-then-Rank* approach (candidate generation → re-ranking) as a scalable paradigm
    *   Recommendation to separate scripts into distinct modules (embeddings, candidates, stacking)
    *   Explanation of tradeoffs between ALS and SVD for implicit collaborative filtering
2.  **Debugging and Optimization**
    *   Identification of a bottleneck in cosine similarity calculations (suggestion to use `scipy.sparse` instead of Python loops)
    *   Correction of a subtle bug in temporal splitting (users with a single interaction caused a division by zero)
    *   Explanation of why standard cross-validation leaks user data (necessity of `GroupShuffleSplit`)
3.  **Documentation and Code Clarity**
    *   Generation of detailed docstrings for main functions
    *   Suggestions for more explicit variable names (e.g., `user_profile_embedding` instead of `up_emb`)
    *   Help drafting inline comments explaining algorithmic choices
4.  **Theoretical Understanding**
    *   Explanations on the impact of BM25 hyperparameters (K1, B) in the context of recommendations
    *   Clarifications on the difference between PCA on normalized vs. non-normalized embeddings
    *   Tutorial on the MAP@10 metric and why it is suitable for top-N recommendations

**Limitations Encountered with AI:**
*   **Technical Hallucinations**: AI initially suggested non-existent parameters for the implicit library (e.g., `similarity='cosine'` which does not exist in ALS). A systematic check against official documentation was necessary.
*   **Lack of Business Context**: AI did not know the specifics of our dataset (temporal distribution of borrows, academic seasonality). Strategic choices (e.g., prioritizing `author_ratio` vs `publisher_count`) were entirely decided by the team after exploratory analysis.
*   **Unoptimized Code**: Code suggestions work but are not always the most efficient (e.g., Python loops instead of vectorized operations with NumPy).

**Validation and Human Adaptation:**
Each AI suggestion was:
1.  Tested on a subset of data
2.  Validated against official library documentation
3.  Adapted to the specific constraints of our project (dataset size, evaluation metric, execution time)
4.  Understood by the team before integration (no "black box" code)

**Summary**
Generative AI accelerated development by approximately 50% (subjective estimate), mainly by reducing time spent on literature search and initial debugging. However, it did not replace:
*   Deep algorithmic understanding (why ALS converges, how gradient boosting works)
*   Business design decisions (what features to include, how to manage cold start)
*   Critical analysis of results (why certain models fail on certain users)

### 6.3 Offline Constraints and Reproducibility

The project strictly respects the offline execution constraint: no Internet connection is required once dependencies are installed.

**No External Dependency:**
*   No calls to external APIs (AWS SageMaker, Google Cloud AI, OpenAI API)
*   No web scraping or dynamic data downloading
*   All calculations performed locally on standard hardware

**Local Model Storage:**
*   The Sentence-Transformers model (`paraphrase-multilingual-MiniLM-L12-v2`) is downloaded once during installation and cached locally in the standard PyTorch directory
*   All generated embeddings are saved in CSV format and reused between runs
*   Trained models (ALS, BM25, stacking classifier) can be serialized with pickle or joblib for immediate reuse

**Guaranteed Reproducibility:**
The project includes a `requirements.txt` file with exact dependency versions:
```text
implicit==0.7.2
scikit-learn==1.3.0
sentence-transformers==2.2.2
pandas==2.0.3
numpy==1.24.3
scipy==1.11.0
```
Installation is simple: `pip install -r requirements.txt`

**Economic Cost and Computation Time:**
*   **Total Cost: $0**. All libraries are free and open-source (MIT/Apache 2.0 licenses). No API fees or cloud computing costs.
*   **Computation Time**:
    *   Embeddings generation (one-time): ~5 minutes
    *   Full pipeline training: ~10 minutes on standard CPU
    *   Inference (top-10 for all test users): <2 minutes

**Advantages of Offline Approach:**
*   **Stability**: No dependency on third-party service availability or network connectivity
*   **Transparency**: All calculations are fully auditable and locally reproducible
*   **Privacy**: No user data transmitted to external servers, respecting library reader privacy
*   **Pedagogy**: Complete understanding of every pipeline component without relying on "black box" cloud services

---

## 7. COLLABORATION AND SOURCES

### 7.1 Team Collaboration

**Team Members:**
Noah Issah, Marcelo Gonçalves, Luka Mihajlovic

**Work Distribution:**
The project followed an iterative development approach with regular synchronization meetings. Each member contributed to multiple components while maintaining awareness of the global system architecture through shared documentation and code reviews.

**Development Workflow:**
*   **Week 1**: Exploratory data analysis, baseline implementations, research on recommendation approaches
*   **Week 2**: Parallel development of collaborative filtering components (ALS, BM25) and content-based components (embeddings)
*   **Week 3**: Integration phase, candidate generation pipeline, feature engineering, stacking model training
*   **Week 4**: Hyperparameter optimization, validation, final submission preparation, report writing

**Communication Tools:**
*   GitHub: Versioning, code review, issue tracking
*   Discord/Slack: Daily communication, rapid problem resolution
*   Google Docs: Shared notes on experiments, results tracking, report writing

**Collaborative Decision Making:**
Major architectural decisions (e.g., adoption of the Generate-then-Rank paradigm, selection of 13 features for stacking, choice of `author_ratio` over `publisher_count`) were made collectively during team discussions supported by experimental evidence.

### 7.2 External Resources

**Technical Documentation:**
*   `implicit` library documentation: Implementation details for ALS and BM25Recommender classes, optimization strategies
*   `scikit-learn` documentation: HistGradientBoostingClassifier hyperparameters, GroupShuffleSplit validation methodology, PCA dimensional reduction
*   `sentence-transformers` documentation: Model selection criteria, multilingual support, embedding generation with MiniLM

**Educational Videos:**
*   Knowledge Doctor (YouTube): Machine learning fundamentals, collaborative filtering concepts, gradient boosting explanations
*   Various YouTube tutorials: Practical implementations of recommendation systems, matrix factorization techniques, feature engineering strategies

**Course Material:**
*   Lecture notes on recommendation system fundamentals and data clustering
*   Assignment code examples for data cleaning and basic recommendation approaches

### 7.3 Code Originality

**Original Implementation:**
All code in this project was written by the team. Although we consulted documentation and examples from official library repositories (e.g., implicit examples, scikit-learn tutorials), no code was directly copied from external sources or other competition teams.

**Inspiration vs. Copying:**
*   **Inspired by**: General patterns from library documentation (e.g., standard ALS training loop)
*   **Adapted**: Feature engineering pipeline, multi-model candidate fusion strategy, stacking architecture
*   **Entirely Original**: Profile matching similarity calculation, ratio-based feature normalization, 13-feature selection process

All team members reviewed each other's code to ensure understanding and maintainability.

### 7.4 Interactions with Other Teams

We participated in general conceptual discussions with other course teams regarding high-level approaches (trade-offs between collaborative and content-based) and evaluation methodology (verification of MAP@10 calculation).
In accordance with academic integrity policies, no code, feature engineering details, or specific model architecture were shared between teams. All competitive insights were derived independently through experimentation.

### 7.5 Acknowledgments

We thank the professor and course assistants for providing the dataset and competition framework. Special recognition to the open-source community maintaining the libraries that made this project possible (implicit, scikit-learn, sentence-transformers). Generative AI tools (Gemini, Claude) provided valuable assistance as documented in Section 6.2, although all final decisions and implementations remain our own work.

---

## 8. KAGGLE SCORE AND EXECUTION GUIDE

### 8.1 Competition Results
*   **Team Name**: Moka Express
*   **Final Kaggle Score**: **0.16673** (MAP@10 on public leaderboard)
*   **Performance vs Baseline**: +9.1% improvement over the baseline score of 0.15283

### 8.2 System Prerequisites
*   Python 3.8 or higher
*   pip package manager
*   Internet connection only for initial installation (downloading pre-trained models)

### 8.3 Installation Instructions

**Step 1: Clone the Repository**
```bash
git clone https://github.com/marcelo-fg/Moka_Express
cd Moka_Express
```

**Step 2: Install Dependencies**
```bash
pip install -r requirements.txt
```
This will install all required libraries with exact versions:
*   `implicit` 0.7.2
*   `scikit-learn` 1.3.0
*   `sentence-transformers` 2.2.2
*   `pandas` 2.0.3
*   `numpy` 1.24.3
*   `scipy` 1.11.0
*   `Flask` 2.3.0 (optional, for web demo)

### 8.4 Execution Pipeline

The project is designed to be operational immediately after installation ("Plug & Play").

**A. Quick Start (Demo Mode)**
Once dependencies are installed, the application is ready to use because predictions from the best model are already included.
```bash
cd frontend
python3 app.py
# Open your browser at http://127.0.0.1:5000/
# Use ID '12' or '42' to test.
```

**B. Result Reproduction (Optional)**
If you wish to retrain the entire pipeline (Embeddings + Stacking) and regenerate the predictions file from scratch:
```bash
# Full pipeline execution (Embeddings -> Training -> Prediction)
python model/final_model.py
```
*Note: This operation may take several minutes as it recalculates AI vectors and retrains the classifier. The result will overwrite the `submission_stacking_ultimate.csv` file.*

### 8.5 Project Structure

Here is the organization of the main folders and files in the Git repository:

*   **`frontend/`**: Contains the Web application code.
    *   `app.py`: The Flask server (Backend) that loads data and manages pages.
*   **`model/`**: The algorithmic heart.
    *   `final_model.py`: "All-in-one" script to regenerate the model and predictions (Embeddings + Stacking).
*   **`data/`**: Input data (not tracked by Git for large files, except `.gitkeep`).
    *   `items.csv`: Book metadata.
    *   `interactions.csv`: User history.
*   **`submissions/`**: Result files.
    *   `submission_stacking_ultimate.csv`: The final prediction file used by the application.
*   **`experiments/`**: Research laboratory (Notebooks, trial scripts, archives).
*   **`static/`**: Web resources (CSS files, Images, Wallpapers).
*   **`templates/`**: HTML files (Site pages: `home.html`, `index.html`).
*   **`requirements.txt`**: List of Python libraries needed to install the project.

---

**Support**
For any additional help, consult the documentation in `docs/` or contact the team members at their UNIL email address.

*This guide ensures full reproducibility of our recommendation system, from raw data to final Kaggle submission, allowing independent verification of our reported performance metrics.*
