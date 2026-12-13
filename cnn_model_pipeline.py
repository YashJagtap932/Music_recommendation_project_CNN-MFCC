import os
import torch
import numpy as np

from feature_extraction import extract_mel
from cnn_model import AudioCNN


def get_audio_files(dataset_path):
    audio_files = []

    for root, _, files in os.walk(dataset_path):
        for file in files:
            if file.lower().endswith((".mp3", ".wav", ".flac")):
                audio_files.append(os.path.join(root, file))

    return audio_files


def run_cnn(dataset_path):

    songs = []
    embeddings = []

    audio_files = get_audio_files(dataset_path)

    print("Total audio files:", len(audio_files))

    model = AudioCNN()
    model.load_state_dict(torch.load("cnn_trained.pth"))
    model.eval()
    for path in audio_files:

        try:
            mel = extract_mel(path)

            if mel is None:
                continue

            mel = mel[:128, :128]

            tensor = torch.tensor(mel).unsqueeze(0).unsqueeze(0).float()

            with torch.no_grad():   # IMPORTANT
                emb = model(tensor).numpy().flatten()

            embeddings.append(emb)
            songs.append(os.path.basename(path))

        except Exception as e:
            print("Skipping:", path, e)

    embeddings = np.array(embeddings)

    print("CNN songs loaded:", len(songs))
    print("CNN embeddings shape:", embeddings.shape)

    return songs, embeddings