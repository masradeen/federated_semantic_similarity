import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create results folder
os.makedirs("results", exist_ok=True)

# Dummy survey questions (will replace with real metadata later)
questions = [
    "What is your monthly income?",
    "How much do you spend on food each month?",
    "How many hours do you work per week?",
    "What is your main occupation?",
    "Do you have health insurance?",
    "What type of housing do you live in?",
    "How many household members do you have?",
    "What is your highest educational attainment?",
    "What is your electricity usage per month?",
    "Do you own agricultural land?"
]

# Simulate 3 federated clients
client_data = {
    "client_1": questions[:3],
    "client_2": questions[3:7],
    "client_3": questions[7:]
}

# Build global vocabulary
all_questions = [q for q_list in client_data.values() for q in q_list]
global_vectorizer = TfidfVectorizer()
global_vectorizer.fit(all_questions)

# Transform local data using global vocabulary
local_vectors = []
for name, data in client_data.items():
    print(f"Processing local data for {name}...")
    X_local = global_vectorizer.transform(data)
    local_vectors.append(X_local.toarray())

# FedAvg: average TF-IDF vectors across all questions
global_matrix = np.mean(np.vstack(local_vectors), axis=0)

# Compute similarity matrix across all questions
sim_matrix = cosine_similarity(np.vstack(local_vectors))

# Save similarity matrix
np.savetxt("results/similarity_matrix.csv", sim_matrix, delimiter=",")

# Plot heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(sim_matrix, annot=True, cmap="viridis")
plt.title("Semantic Similarity Heatmap (Federated Simulation)")
plt.tight_layout()
plt.savefig("results/similarity_heatmap.png", dpi=300)
plt.close()

print("✔ Training local TF-IDF models...")
print("✔ Aggregating global matrix...")
print("✔ Similarity matrix saved to results/similarity_matrix.csv")
print("✔ Heatmap saved to results/similarity_heatmap.png")

print("Results saved to 'results/' folder.")
