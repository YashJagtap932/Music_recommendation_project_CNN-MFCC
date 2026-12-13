import librosa
import numpy as np

def extract_mfcc(file_path):

    try:
        y, sr = librosa.load(file_path, sr=22050)

        if len(y) == 0:
            return None

        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)

        return np.mean(mfcc, axis=1)

    except Exception as e:
        print(f"Skipping file: {file_path}")
        return None


def extract_mel(file_path):

    y, sr = librosa.load(file_path, sr=22050)

    mel = librosa.feature.melspectrogram(y=y, sr=sr)

    mel_db = librosa.power_to_db(mel)

    return mel_db