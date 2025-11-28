# Federated Semantic Similarity for Survey Metadata Alignment

This project simulates a federated learning approach to measure semantic similarity between survey questions.  
It is inspired by real metadata harmonization challenges at Statistics Indonesia (BPS), where similar or duplicated questions appear across surveys.

## 📌 What the Experiment Does

1. Splits survey questions into 3 “clients” (simulating provincial BPS offices).
2. Each client trains a local TF‑IDF text embedding model.
3. A federated-style aggregation (FedAvg simulation) averages the representations.
4. A global similarity matrix is computed.
5. A heatmap visualizes clusters of semantically similar questions.

## 📊 Understanding the Results

### ✔ similarity_matrix.csv

A 10×10 cosine similarity matrix.  
Interpretation:

- 1.00 → identical / very similar
- 0.70–0.90 → semantically close
- 0.30–0.50 → moderately related
- 0.00–0.20 → unrelated

### ✔ similarity_heatmap.png

Bright clusters indicate groups of similar questions.  
Findings:

- Economic questions (income, expenditure, work hours) form a cluster.
- Household structure questions (members, housing, education) form another cluster.
- Some cross-topic similarities appear, indicating potential redundancy.

## 🎯 Why This Is Useful for BPS

- Detect duplicated questions across surveys
- Identify harmonization opportunities
- Reduce respondent burden
- Standardize metadata across directorates
- Automatically group questionnaire items into thematic clusters

## 🔧 Future Work

- Replace TF-IDF with SentenceTransformers (research-grade embeddings)
- Add PyTorch-based federated averaging
- Use real survey metadata
- Add clustering + topic modeling
