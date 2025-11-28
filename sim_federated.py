from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("results", exist_ok=True)

# Dummy survey questions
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

# Split into federated clients
client_data = {
    "client_1": questions[:3],
    "client_2": questions[3:7],
    "client_3": questions[7:]
}

model_name = "sentence-transformers/all-MiniLM-L6-v2"

local_embeds = []

for name, data in client_data.items():
    print(f"Encoding {name}...")
    model = SentenceTransformer(model_name)
    emb = model.encode(data)
    local_embeds.append(emb)

# Federated averaging
global_embedding = np.mean(np.vstack(local_embeds), axis=0)

# Compute similarity
sim_matrix = cosine_similarity(np.vstack(local_embeds))

np.savetxt("results/similarity_matrix_st.csv", sim_matrix, delimiter=",")

plt.figure(figsize=(8, 6))
sns.heatmap(sim_matrix, cmap="viridis")
plt.title("Semantic Similarity Heatmap (SentenceTransformer Fed Simulation)")
plt.savefig("results/similarity_heatmap_st.png", dpi=300)
plt.close()

print("Done. Check results/ folder.")
