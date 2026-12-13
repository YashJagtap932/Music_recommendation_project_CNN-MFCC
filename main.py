from baseline_model import run_baseline
from cnn_model_pipeline import run_cnn
from simillarity import compute_similarity
from evaluation import precision_at_k, recall_at_k

import numpy as np

# Dataset path
DATASET_PATH = "songs"

# Load embeddings
songs, mfcc_embeddings = run_baseline(DATASET_PATH)
_, cnn_embeddings = run_cnn(DATASET_PATH)

# Compute similarity matrices
mfcc_similarity = compute_similarity(mfcc_embeddings)
cnn_similarity = compute_similarity(cnn_embeddings)

# Labels (MUST match number of songs)
labels = ["rock", "rock", "jazz", "jazz", "rock"]

# Top-K function
def get_top_k(similarity_matrix, index, songs, k=3):
    sims = similarity_matrix[index]
    sorted_idx = np.argsort(sims)[::-1]
    top = sorted_idx[1:k+1]  # skip itself
    return [songs[i] for i in top]

print("\n===== MODEL COMPARISON =====\n")

for i in range(len(songs)):

    print("Query Song:", songs[i])

    # 🔹 Get recommendations
    mfcc_top = get_top_k(mfcc_similarity, i, songs, k=3)
    cnn_top = get_top_k(cnn_similarity, i, songs, k=3)

    print("\nMFCC Recommendations:")
    for s in mfcc_top:
        print(" -", s)

    print("\nCNN Recommendations:")
    for s in cnn_top:
        print(" -", s)

    # 🔹 Evaluation
    mfcc_precision = precision_at_k(mfcc_similarity, labels, i, k=3)
    cnn_precision = precision_at_k(cnn_similarity, labels, i, k=3)

    mfcc_recall = recall_at_k(mfcc_similarity, labels, i, k=3)
    cnn_recall = recall_at_k(cnn_similarity, labels, i, k=3)

    print("\nMetrics:")
    print("MFCC Precision:", mfcc_precision)
    print("CNN Precision:", cnn_precision)
    print("MFCC Recall:", mfcc_recall)
    print("CNN Recall:", cnn_recall)

    print("\n-----------------------------\n")