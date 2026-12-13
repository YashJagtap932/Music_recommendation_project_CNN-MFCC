##Load metadata + dataset
import os
import random
import torch
import librosa
import numpy as np
import pandas as pd

from cnn_model import AudioCNN

def fix_length(mel, target_size=(128, 128)):
    h, w = mel.shape

    # Trim height if needed
    mel = mel[:target_size[0], :]

    # Pad height if needed
    if h < target_size[0]:
        pad_h = target_size[0] - h
        mel = np.pad(mel, ((0, pad_h), (0, 0)), mode='constant')

    # Trim width
    mel = mel[:, :target_size[1]]

    # Pad width
    if mel.shape[1] < target_size[1]:
        pad_w = target_size[1] - mel.shape[1]
        mel = np.pad(mel, ((0, 0), (0, pad_w)), mode='constant')

    return mel

DATASET_PATH = "fma_small"

tracks = pd.read_csv("fma_metadata/tracks.csv", index_col=0, header=[0,1])
##Load clean file list
with open("clean_audio_files.txt") as f:
    audio_files = [line.strip() for line in f]
##Extract features + metadata
def load_data(audio_files):
    data = []
    genres = []
    artists = []

    for path in audio_files:

        try:
            y, sr = librosa.load(path, sr=22050)

            mel = librosa.feature.melspectrogram(y=y, sr=sr)
            mel = librosa.power_to_db(mel)
            mel = fix_length(mel)

            track_id = int(os.path.basename(path).split(".")[0])

            genre = tracks.loc[track_id, ('track', 'genre_top')]
            artist = tracks.loc[track_id, ('artist', 'name')]

            if pd.isna(genre):
                continue

            data.append(mel)
            genres.append(genre)
            artists.append(artist)

        except:
            continue

    return np.array(data), genres, artists
##create smart triplets
def create_triplets(data, genres, artists):

    triplets = []

    for i in range(len(data)):

        g = genres[i]
        a = artists[i]

        # positive: same genre, different artist
        pos_candidates = [
            j for j in range(len(data))
            if genres[j] == g and artists[j] != a
        ]

        if not pos_candidates:
            continue

        pos_idx = random.choice(pos_candidates)

        # negative: different genre
        neg_candidates = [
            j for j in range(len(data))
            if genres[j] != g
        ]

        neg_idx = random.choice(neg_candidates)

        triplets.append((i, pos_idx, neg_idx))

    return triplets

import torch.nn.functional as F
##triplet loss
def triplet_loss(anchor, positive, negative, margin=1.0):
    pos_dist = F.pairwise_distance(anchor, positive)
    neg_dist = F.pairwise_distance(anchor, negative)
    return torch.mean(torch.relu(pos_dist - neg_dist + margin))
##training loop
model = AudioCNN()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

data, genres, artists = load_data(audio_files)
triplets = create_triplets(data, genres, artists)

data_tensor = torch.tensor(data).unsqueeze(1).float()

print("Starting training...")

for epoch in range(5):

    total_loss = 0

    for a, p, n in triplets:

        anchor = model(data_tensor[a].unsqueeze(0))
        positive = model(data_tensor[p].unsqueeze(0))
        negative = model(data_tensor[n].unsqueeze(0))

        loss = triplet_loss(anchor, positive, negative)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")
##save mdoel
    torch.save(model.state_dict(), "cnn_trained.pth")
print("✅ Model saved!")

