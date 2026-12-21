# TeamMatch — Personality-Aware Team Formation

**Course:** AI3201 Machine Learning

**Institution:** Umm Al-Qura University, College of Computers

**Supervisor:** Dr. Afaf Almehmadi

# Overview

Most student teams are formed by chance: friends, seat order or a random list. TeamMatch is a platform that helps a user find teammates who suit them, and this project builds its machine learning module.

The module works in two phases:

1. **Personality prediction:** the user answers only **10 questions** (instead of the full 50-item IPIP test), and a classifier predicts whether each of the five Big Five traits is High or Low.
2. **Teammate recommendation:** a compatibility score (0–100) combines **personality fit** with **skill complementarity**, and the user receives a ranked list of the top candidates. The system recommends; the user decides whom to contact.

---

# Datasets

| Dataset | Use | Size after cleaning |
|---|---|---|
| [IPIP-FFM](https://www.kaggle.com/datasets/tunguz/big-five-personality-test) | Training and testing (80/20 split) | 603,322 responses (from 1,015,341) |
| [BIG5](https://www.kaggle.com/datasets/lucasgreenwell/ocean-five-factor-personality-test-responses) | Independent generalization test, never used for training | 19,718 responses |

Both datasets use the same 50-item IPIP questionnaire (5-point Likert scale). The notebook downloads them automatically with `kagglehub`.

**Preprocessing:**
- Removed missing values, unanswered items (0) and duplicate submissions (`IPC == 1`).
- Flipped reverse-keyed items with `6 − x`.
- Each trait score = mean of its 10 items; labeled **High / Low** at the IPIP-FFM median. The same thresholds are reused on BIG5 so the generalization test is fair.
- Selected the **2 items per trait** most correlated with the trait score → 10 questions.

| Trait | Selected questions |
|---|---|
| Extraversion | EXT4 (R) “I keep in the background.” · EXT5 “I start conversations.” |
| Neuroticism | EST6 “I get upset easily.” · EST8 “I have frequent mood swings.” |
| Agreeableness | AGR4 “I sympathize with others’ feelings.” · AGR9 “I feel others’ emotions.” |
| Conscientiousness | CSN5 “I get chores done right away.” · CSN6 (R) “I often forget to put things back in their proper place.” |
| Openness | OPN2 (R) “I have difficulty understanding abstract ideas.” · OPN10 “I am full of ideas.” |

(R) = reverse-keyed.

---

# Phase 1 — Personality Prediction

One binary classifier per trait, for three models, all trained on the same split and evaluated with Accuracy, macro Recall and macro F1:

| Model | Tuning | Final settings |
|---|---|---|
| Logistic Regression | GridSearchCV, 5-fold | L1 penalty, C = 1, liblinear |
| Random Forest | RandomizedSearchCV + OOB error curve | 100 trees, min_samples_leaf = 5 (OOB error flat after ~100 trees) |
| XGBoost | RandomizedSearchCV, 15 combinations | 200 trees, max depth 6, learning rate 0.05 |

## Results (mean over the five traits)

| Model | Accuracy | Recall | **F1 (IPIP-FFM)** | **F1 (BIG5)** | Drop |
|---|---|---|---|---|---|
| **XGBoost** | 0.8369 | 0.8367 | **0.8367** | **0.8348** | 0.0019 |
| Logistic Regression | 0.8343 | 0.8338 | 0.8340 | 0.8322 | 0.0018 |
| Random Forest | 0.8332 | 0.8329 | 0.8329 | 0.8306 | 0.0023 |
| Majority-class baseline (EXT) | 0.52 | — | 0.34 | — | — |

**Key findings:**
- All three models reach about **0.83 F1**, far above the 0.34 baseline. The gap between them is under 0.004, so the **10 questions, not model complexity, set the ceiling**.
- On the independent BIG5 dataset, F1 drops by **less than 0.003** for every model.
- Extraversion and Neuroticism are the easiest traits (≈0.85); Agreeableness and Openness are the hardest (≈0.82), because their answers cluster at 4–5.
- **Explainability:** LR coefficients, Random Forest importances (impurity and permutation) and XGBoost **SHAP** values all agree: each trait is predicted almost entirely from its own two questions.

---

# Phase 2 — Teammate Recommendation

**Trait estimation:** for both the user and every candidate, the best model (XGBoost) turns the 10 answers into a score on the 1–5 scale: `1 + 4 × P(High)`.

**Compatibility score:**

```
Skill score        = new skills the candidate adds / 4
Relational         = 1 − |EXT_user − EXT_candidate|            (traits normalized to 0–1)
Desirability       = 0.55·CSN + 0.35·(1 − Neuroticism) + 0.10·AGR   (candidate only)
Personality score  = 0.5·Relational + 0.5·Desirability
Compatibility      = 100 × (0.5·Skill score + 0.5·Personality score)
```

| Level | Score |
|---|---|
| Strong | ≥ 70 |
| Medium | 40 – 70 |
| Weak | < 40 |

The personality rules and weights are based on the literature (e.g. Vasiljević & Lavbič, 2024; Bhuvaneswari et al., 2025), and the three levels are inspired by the fuzzy-logic matching of Munir et al. (2025).

**K-Means (descriptive only):** on BIG5, K = 2 gave the best Silhouette score (0.1987), producing two profiles: *Social, Cooperative & Open* (9,735) and *Reserved & Reflective* (9,983). Because the separation is weak, clusters describe users but do not drive recommendations.

**Demo (three fictional users):**

| User | Top compatibility score |
|---|---|
| Social | 99.77 (Strong) |
| Organized | 99.19 (Strong) |
| Creative | 98.38 (Strong) |

- The three top-5 lists share **no candidates**, and each top candidate’s Extraversion mirrors the user’s.
- Over all 19,718 candidates the scores spread out: Strong 19.8%, Medium 57.7%, Weak 22.4%.

---

# Limitations & Future Work

- Skill profiles are **synthetic** (2–4 random skills per person) → collect real skills from TeamMatch users.
- Compatibility weights come from earlier studies, not learned from data → validate them with real team outcomes.
- K-Means clusters overlap → explore better clustering of personality profiles.
- Recommendations are not yet tested with real teams → measure how recommended teams actually perform.

---

# How to Run

1. Open `TeamMatch.ipynb` in Google Colab or Kaggle.
2. Install the dependencies if needed:
   ```bash
   pip install kagglehub pandas numpy scikit-learn xgboost shap matplotlib seaborn
   ```
3. Run all cells in order. The datasets are downloaded with `kagglehub` (a Kaggle account may be required).

All models use `random_state = 42`, so the results are reproducible.

---

# Authors

- Maryam Ayman Ajabnoor
- Retaj Bakri Mohammed
- Rifan Matar Al-Jahdali
- Rimas Adel Al-Otaibi
- Meral Mohammed Bawareth
- Fatimah Abdullah Al-Husni

Each member’s sections are listed at the end of the notebook.
