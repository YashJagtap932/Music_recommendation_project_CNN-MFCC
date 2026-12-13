# Music Recommendation System Using Machine Learning

## Project Overview

This project focuses on developing a music recommendation system using machine learning and deep learning techniques. The aim is to analyse music characteristics and recommend songs based on similarities between tracks.

The project explores different approaches to music recommendation, including traditional machine learning techniques and Convolutional Neural Networks (CNNs).

By extracting audio features and learning patterns from music data, the system attempts to identify similarities between songs and provide relevant recommendations.

## Key Features

- Audio preprocessing and cleaning.
- Music feature extraction.
- MFCC-based audio feature analysis.
- CNN-based feature extraction and modelling.
- Music similarity analysis.
- Song recommendation based on extracted features.
- Model evaluation and comparison.

## Technologies Used

- **Python** – Main programming language.
- **NumPy** – Numerical operations and feature processing.
- **Pandas** – Data manipulation.
- **Scikit-learn** – Machine learning algorithms and evaluation.
- **PyTorch** – Deep learning and CNN implementation.
- **Librosa** – Audio processing and feature extraction.

## Project Structure


music_project/
│
├── baseline_model.py
├── cnn_model.py
├── cnn_model_pipeline.py
├── evaluation.py
├── feature_extraction.py
├── main.py
├── main_query.py
├── main_query1.py
├── preprocess_clean.py
├── simillarity.py
├── train_cnn.py
│
├── fma_small/          # Music dataset
├── fma_medium/         # Music dataset
├── fma_metadata/       # Dataset metadata
├── songs/              # Song files
├── query/              # Query audio files
│
└── README.md


*Note: The dataset and generated model files are not included in this GitHub repository because of their large file sizes.*

## Dataset

This project uses the Free Music Archive (FMA) dataset.

The FMA dataset provides a collection of music tracks and associated metadata that can be used for music information retrieval and machine learning research.

**Dataset download:**

https://github.com/mdeff/fma

The dataset and metadata should be downloaded separately and placed in the appropriate project directories.

## Installation

### 1. Clone the repository


git clone https://github.com/YashJagtap932/music_project.git
cd music_project


### 2. Create a virtual environment


python3 -m venv .venv


### 3. Activate the environment

For macOS and Linux:


source .venv/bin/activate


For Windows:


.venv\Scripts\activate


### 4. Install dependencies

pip install numpy pandas scikit-learn librosa torch torchaudio matplotlib


Additional dependencies may be required depending on the script being executed.

### 5. Download the dataset

Download the required FMA dataset and metadata from the link provided above.

Place the downloaded files in the corresponding project directories.

## Running the Project

The project contains separate Python scripts for preprocessing, feature extraction, model training, evaluation and recommendations.

Some of the main scripts include:

| Script | Purpose |
|---|---|
| `preprocess_clean.py` | Audio preprocessing and cleaning |
| `feature_extraction.py` | Audio feature extraction |
| `baseline_model.py` | Baseline machine learning model |
| `cnn_model.py` | CNN model implementation |
| `cnn_model_pipeline.py` | CNN processing pipeline |
| `train_cnn.py` | CNN model training |
| `evaluation.py` | Model evaluation |
| `main.py` | Main project execution |
| `main_query.py` | Music recommendation query |
| `main_query1.py` | Alternative query implementation |
| `simillarity.py` | Music similarity functionality |

Run the required script using:


python3 main.py


The exact execution requirements depend on the dataset and generated model files available locally.

## Project Goals

The main objectives of this project are:

1. Explore machine learning techniques for music recommendation.
2. Extract meaningful information from audio files.
3. Investigate the use of CNNs for learning audio representations.
4. Identify similarities between music tracks.
5. Develop a system capable of recommending songs based on audio characteristics.

## Future Improvements

- Improve recommendation accuracy through model optimisation.
- Explore additional deep learning architectures.
- Implement more advanced similarity measurement techniques.
- Develop a user-friendly web interface.
- Improve recommendation personalisation.
- Experiment with larger music datasets.

## Author

**Yash Jagtap**

MSc Data Science and Analytics

University of Hertfordshire

## GitHub Repository

https://github.com/YashJagtap932/music_project
