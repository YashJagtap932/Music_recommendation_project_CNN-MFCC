from baseline_model import run_baseline
from cnn_model_pipeline import run_cnn
from feature_extraction import extract_mfcc, extract_mel
from cnn_model import AudioCNN

import numpy as np
import pandas as pd
import torch
from sklearn.metrics.pairwise import cosine_similarity


# load metadata
tracks = pd.read_csv(
    "fma_metadata/tracks.csv",
    index_col=0,
    header=[0, 1]
)
def get_song_info(filename):
    try:
        track_id = int(filename.split(".")[0])

        title = tracks.loc[track_id, ('track', 'title')]
        artist = tracks.loc[track_id, ('artist', 'name')]
        genre = tracks.loc[track_id, ('track', 'genre_top')]

        return f"{title} – {artist} ({genre})"

    except:
        return filename  # fallback if something breaks
# -----------------------------
# PATHS
# -----------------------------
DATASET_PATH = "fma_small"          # your dataset folder
QUERY_PATH = "query/sample.mp3"  # your input song


# -----------------------------
# LOAD DATASET EMBEDDINGS
# -----------------------------
songs = np.load("songs.npy", allow_pickle=True)
mfcc_embeddings = np.load("mfcc_embeddings.npy")
cnn_embeddings = np.load("cnn_embeddings.npy")

print("✅ Loaded precomputed embeddings!")


# -----------------------------
# QUERY: MFCC
# -----------------------------
query_mfcc = extract_mfcc(QUERY_PATH)


# -----------------------------
# QUERY: CNN
# -----------------------------
mel = extract_mel(QUERY_PATH)

# ensure fixed size
mel = mel[:128, :128]

query_tensor = torch.tensor(mel).unsqueeze(0).unsqueeze(0).float()

model = AudioCNN()
model.load_state_dict(torch.load("cnn_trained.pth"))
model.eval()
query_cnn = model(query_tensor).detach().numpy().flatten()


# -----------------------------
# SIMILARITY
# -----------------------------
mfcc_sim = cosine_similarity([query_mfcc], mfcc_embeddings)[0]
cnn_sim = cosine_similarity([query_cnn], cnn_embeddings)[0]


# -----------------------------
# TOP-K FUNCTION
# -----------------------------
def get_top_k(similarity, songs, k=5):
    idx = np.argsort(similarity)[::-1]
    return [(songs[i], similarity[i]) for i in idx[:k]]


# -----------------------------
# OUTPUT
# -----------------------------
print("\n===== QUERY-BASED RECOMMENDATION =====")

print("\nQuery Song:", QUERY_PATH)

print("\nMFCC Recommendations:")
for song, score in get_top_k(mfcc_sim, songs, k=5):
    print(f" - {get_song_info(song)} | score: {score:.4f}")

print("\nCNN Recommendations:")
for song, score in get_top_k(cnn_sim, songs, k=5):
    print(f" - {get_song_info(song)} | score: {score:.4f}")
print("\n======================================\n")