# 🎯 Project 3 — AI Recommendation Logic

> **DecodeLabs Industrial Training Kit** | Batch 2026  
> Powered by [DecodeLabs](http://www.decodelabs.tech) · Greater Lucknow, India

---

## 📌 Overview

| Field          | Details                                                            |
|----------------|--------------------------------------------------------------------|
| **Project**    | Project 3 — AI Recommendation Logic                               |
| **Goal**       | Create a recommendation system based on user preferences          |
| **Phase**      | Personalisation — Pattern Alignment                               |
| **Key Skills** | Logic building, pattern matching, recommendation concepts          |
| **Approach**   | Content-Based Filtering (no historical user data needed)           |
| **Algorithm**  | TF-IDF Vectorization + Cosine Similarity                          |
| **Dataset**    | 15 job roles with skill tags — hardcoded knowledge base           |
| **Language**   | Python 3.8 or higher                                              |
| **Libraries**  | scikit-learn, numpy                                               |
| **Script**     | project3_recommendation.py                                        |

---

## 📁 File Structure

```
project3_recommendation/
│
└── project3_recommendation.py    ← Main script — run this file
```

---

## ⚙️ Setup & Installation

Install the required libraries with one command:

```bash
pip install scikit-learn numpy
```

---

## 🚀 How to Run

```bash
# Navigate to the project folder
cd project3_recommendation

# Run the recommender
python project3_recommendation.py
```

**Sample session:**

```
============================================================
    Tech Stack Recommender  |  DecodeLabs Batch 2026
============================================================

Enter your skills one at a time.
Type 'done' when finished (minimum 3 skills required).
------------------------------------------------------------
  Skill 1: python
  [+] Added: 'python'  (Total: 1)
  Skill 2: machine learning
  [+] Added: 'machine learning'  (Total: 2)
  Skill 3: deep learning
  [+] Added: 'deep learning'  (Total: 3)
  Skill 4: done

  [~] Analysing your profile against 15 career paths...
  [~] Applying TF-IDF weighting...
  [~] Computing Cosine Similarity scores...

============================================================
         TOP CAREER PATH RECOMMENDATIONS
============================================================
  Based on your skills: python, machine learning, deep learning
------------------------------------------------------------

  🥇  AI Engineer
      Match Score : 87.3%
      Key Skills  : python, machine learning, deep learning...
      Your Match  : python, machine learning, deep learning

  🥈  Machine Learning Engineer
      Match Score : 82.1%
      Key Skills  : python, machine learning, tensorflow...
      Your Match  : python, machine learning, deep learning

  🥉  Data Scientist
      Match Score : 74.6%
      Key Skills  : python, machine learning, statistics...
      Your Match  : python, machine learning
============================================================
```

---

## 🧠 How It Works — The Architecture

The system follows the IPO (Input → Process → Output) model with a strict **4-step ranking pipeline**:

```
INPUT
  ├── User enters skills (minimum 3 enforced)
  └── Knowledge base: 15 job roles with skill tags
          ↓
PROCESS  (4-step pipeline)
  ├── Step 1 — INGESTION   → Capture user skill profile
  ├── Step 2 — SCORING     → TF-IDF + Cosine Similarity vs all 15 roles
  ├── Step 3 — SORTING     → Rank roles by score descending
  └── Step 4 — FILTERING   → Return Top-3 only (prevent choice overload)
          ↓
OUTPUT
  └── Ranked list: role name, match %, key skills, overlapping skills
```

---

## 🔵 Why Content-Based Filtering?

| Method                   | How It Works                                            | Needs Historical Data |
|--------------------------|---------------------------------------------------------|-----------------------|
| Collaborative Filtering  | Finds patterns across similar users ("users like you...") | ✅ Yes — large datasets |
| **Content-Based Filtering** | Matches user directly to item attributes             | ❌ No — works immediately |

Project 3 uses Content-Based Filtering so the engine works from the very first input — no user history required.

---

## 💡 Key Concepts

### Vector Mapping
Machines understand numbers, not words. Every skill tag is converted into a numerical dimension in a shared vector space. Both user profiles and job role descriptions must use the exact same vocabulary — naming mismatches (e.g., `"Web Design"` vs `"Frontend Development"`) silently break the similarity math.

---

### TF-IDF Weighting
Simple binary vectors (1 = present, 0 = absent) treat generic terms identically to specific ones. TF-IDF fixes this:

| Component | Formula | Effect |
|---|---|---|
| Term Frequency (TF) | Count of term in doc / Total terms | Rewards terms frequent within one role |
| Inverse Document Frequency (IDF) | log(Total docs / Docs with term) | Penalizes terms common across all roles |
| **TF-IDF Weight** | **TF × IDF** | **High for specific terms, low for generic** |

The `log()` acts as a dampening effect so the penalty scales logarithmically, keeping values comparable.

---

### Cosine Similarity — The Industry Standard
Euclidean distance fails at scale because it is sensitive to vector magnitude (length of skill list). Cosine Similarity measures the **angle** between two vectors instead — invariant to magnitude, only orientation (direction of interests) matters.

```
cos(θ) = (A · B) / (||A|| × ||B||)
```

| Score | Meaning |
|---|---|
| 1.0 | Perfect alignment — identical interest orientation |
| 0.5–0.9 | Strong match |
| 0.1–0.5 | Partial match |
| 0.0 | No common characteristics |

---

### The Cold Start Problem
A brand-new user with no history has a zero vector — any vector multiplied by zero equals zero, producing no recommendations. The fix used in this project: **enforced onboarding** — the input loop requires a minimum of 3 skills before proceeding, bootstrapping a baseline profile vector.

---

## 📚 Knowledge Base — 15 Job Roles

| Job Role | Key Skills (sample) |
|---|---|
| Data Scientist | python, machine learning, statistics, sql, tensorflow |
| Machine Learning Engineer | python, tensorflow, pytorch, model deployment, mlops |
| Data Analyst | sql, data analysis, excel, visualization, tableau |
| Backend Developer | python, java, sql, api, docker |
| Frontend Developer | javascript, html, css, react, typescript |
| Full Stack Developer | javascript, python, react, nodejs, sql |
| DevOps Engineer | docker, kubernetes, aws, linux, ci cd |
| Cloud Engineer | aws, azure, cloud, kubernetes, terraform |
| Cybersecurity Analyst | networking, security, linux, penetration testing |
| AI Engineer | python, machine learning, nlp, computer vision, api |
| Database Administrator | sql, databases, oracle, mysql, performance tuning |
| Mobile Developer | swift, kotlin, react, flutter, firebase |
| Systems Administrator | linux, windows, networking, automation, monitoring |
| NLP Engineer | python, nlp, transformers, pytorch, text processing |
| Computer Vision Engineer | python, computer vision, opencv, tensorflow, pytorch |

---

## 🔧 How to Extend the Knowledge Base

To add a new job role, add one entry to the `JOB_ROLES` dictionary in the script:

```python
JOB_ROLES = {
    # existing roles ...
    "Blockchain Developer": [
        "solidity", "ethereum", "python", "javascript",
        "smart contracts", "web3", "cryptography", "git", "api", "security"
    ],
}
```

No other changes needed — the TF-IDF vectorizer automatically absorbs new vocabulary on the next run.

---

## 📊 Project Progression at DecodeLabs

| Project | Phase | Algorithm | Type |
|---|---|---|---|
| Project 1 | Foundation | Dictionary O(1) lookup | Rule-Based Logic |
| Project 2 | Predictive | KNN + Euclidean Distance | Supervised Classification |
| **Project 3** | **Personalisation** | **TF-IDF + Cosine Similarity** | **Recommendation Engine** |

---

## 🏢 Organisation

**DecodeLabs**  
📞 +91 89330 06408  
✉️ decodelabs.tech@gmail.com  
🌐 [www.decodelabs.tech](http://www.decodelabs.tech)  
📍 Greater Lucknow, India

---

*"Before you build complex neural collaborative filtering models, you must master the fundamental art of matching user profiles with item attributes using pure similarity logic."*  
*— DecodeLabs, Project 3 Brief*
