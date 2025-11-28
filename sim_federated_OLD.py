import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create results folder
os.makedirs("results", exist_ok=True)

# Dummy survey questions (replace with real metadata later)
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

local_models = []
local_vectors = []

for name, data in client_data.items():
    print(f"Training local model for {name}...")

    vectorizer = TfidfVectorizer()
    X_local = vectorizer.fit_transform(data)

    local_models.append(vectorizer)
    local_vectors.append(X_local.toarray())

# FedAvg: average TF-IDF matrices (simple simulation)
global_matrix = np.mean(np.vstack(local_vectors), axis=0)

# Compute similarity
sim_matrix = cosine_similarity([global_matrix], [global_matrix])
sim_matrix = cosine_similarity(np.vstack(local_vectors))

# Save results
np.savetxt("results/similarity_matrix.csv", sim_matrix, delimiter=",")

# Plot heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(sim_matrix, annot=False, cmap="viridis")
plt.title("Semantic Similarity Heatmap (Federated Simulation)")
plt.savefig("results/similarity_heatmap.png", dpi=300)
plt.close()

print("Results saved to results/ folder.")