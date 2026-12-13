import os
import numpy as np
from feature_extraction import extract_mfcc


# ✅ MUST BE ABOVE run_baseline
def get_audio_files(dataset_path):

    audio_files = []

    for root, _, files in os.walk(dataset_path):
        for file in files:
            if file.lower().endswith((".mp3", ".wav", ".flac")):
                audio_files.append(os.path.join(root, file))

    return audio_files


def run_baseline(dataset_path):

    songs = []
    mfcc_embeddings = []

    with open("clean_audio_files.txt", "r") as f:
        audio_files = [line.strip() for line in f]

    print("Total audio files found:", len(audio_files))  # DEBUG LINE

    for path in audio_files:

        mfcc = extract_mfcc(path)

        if mfcc is None:
            continue

        mfcc_embeddings.append(mfcc)
        songs.append(os.path.basename(path))

    mfcc_embeddings = np.array(mfcc_embeddings)

    print("Songs loaded:", len(songs))
    print("MFCC shape:", mfcc_embeddings.shape)
    print("Total files:", len(audio_files))
    print("Processed:", len(songs))
    print("Skipped:", len(audio_files) - len(songs))

    return songs, mfcc_embeddings