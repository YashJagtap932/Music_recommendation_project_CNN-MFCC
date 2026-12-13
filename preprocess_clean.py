import os
import librosa

DATASET_PATH = "fma_small"
CLEAN_FILE = "clean_audio_files.txt"

def is_valid_audio(path):
    try:
        y, sr = librosa.load(path, sr=22050)
        return len(y) > 1000
    except:
        return False


def get_audio_files(dataset_path):
    files = []
    for root, _, filenames in os.walk(dataset_path):
        for f in filenames:
            if f.endswith((".mp3", ".wav", ".flac")):
                files.append(os.path.join(root, f))
    return files


audio_files = get_audio_files(DATASET_PATH)

valid_files = []

print("Checking files...")

for path in audio_files:
    if is_valid_audio(path):
        valid_files.append(path)

print("Total:", len(audio_files))
print("Valid:", len(valid_files))
print("Skipped:", len(audio_files) - len(valid_files))

# save clean list
with open(CLEAN_FILE, "w") as f:
    for p in valid_files:
        f.write(p + "\n")

print("Saved clean file list to:", CLEAN_FILE)