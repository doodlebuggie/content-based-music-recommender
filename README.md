# Spotify Track Recommendation System

A content-based music recommendation system built with Python and the Spotify Tracks Dataset. The project explores Spotify audio features and uses **cosine similarity** to recommend tracks that are acoustically similar to a given song, with genre similarity included as an additional signal.

## Overview

This project builds a simple content-based recommender using:

* Spotify track metadata
* Spotify audio features
* Track genres
* Feature standardization
* Cosine similarity
* Genre matching

The recommendation score combines **80% audio-feature similarity** with **20% genre similarity**.

The project also includes an exploratory data-cleaning stage to identify missing values, invalid audio features, unusually long tracks, and duplicate tracks.

---

## Dataset

The project uses the **Spotify Tracks Dataset** available on Kaggle.

Dataset:

`maharshipandya/-spotify-tracks-dataset`

The dataset contains approximately 114,000 Spotify tracks and 21 columns before cleaning.

Each track contains metadata such as:

* Artist
* Album
* Track name
* Popularity
* Duration
* Genre

as well as Spotify audio features such as:

* Danceability
* Energy
* Loudness
* Speechiness
* Acousticness
* Instrumentalness
* Liveness
* Valence
* Tempo

---

## Project Pipeline

The notebook follows this workflow:

```text
Download Dataset
       ↓
Explore Dataset
       ↓
Identify Invalid / Missing Data
       ↓
Clean Dataset
       ↓
Train/Test Split
       ↓
Sample Training Data
       ↓
Standardize Audio Features
       ↓
Calculate Audio Similarity
       ↓
Calculate Genre Similarity
       ↓
Combine Similarity Scores
       ↓
Generate Recommendations
       ↓
Evaluate Results
```

---

## Requirements

The project uses Python 3.12 and the following packages:

```text
kagglehub
pandas
numpy
scikit-learn
```

Install them with:

```bash
pip install kagglehub pandas numpy scikit-learn
```

---

## Running the Project

The project is currently implemented as a Jupyter Notebook.

Start Jupyter:

```bash
jupyter notebook
```

Then open the notebook and run the cells from top to bottom.

The dataset is downloaded automatically using `kagglehub`:

```python
import kagglehub

path = kagglehub.dataset_download(
    "maharshipandya/-spotify-tracks-dataset"
)
```

The CSV is then loaded with pandas:

```python
df = pd.read_csv(
    os.path.join(path, "dataset.csv")
)
```

---

# 1. Data Exploration

The first stage examines the dataset and searches for potential data-quality problems.

Examples include:

```python
df[df["duration_ms"] == 0]
df[df["tempo"] == 0]
df[df["time_signature"] == 0]
df[df["artists"].isnull()]
df[df["album_name"].isnull()]
df[df["track_name"].isnull()]
```

The notebook also investigates unusually long tracks and duplicate Spotify track IDs.

### Findings

Some notable issues identified during exploration:

* One row contained missing artist, album, and track-name information.
* Some tracks had a duration of `0`.
* Some tracks had a tempo of `0`.
* Some tracks had a time signature of `0`.
* Very long tracks included continuous DJ mixes and ambient recordings.
* Some Spotify track IDs appeared multiple times because tracks could occur under different genre labels.

---

# 2. Data Cleaning

The dataset is cleaned using several rules.

### Remove broken row

The row with missing artist, album, and track name is removed.

### Remove tracks without usable tempo/time-signature information

Tracks where either `tempo` or `time_signature` is zero are removed:

```python
df = df[
    (df["tempo"] != 0) &
    (df["time_signature"] != 0)
]
```

This removes tracks where these features could not provide useful information for the recommendation model.

### Remove unusually long tracks

Tracks longer than 10 minutes are removed:

```python
df = df[df["duration_ms"] <= 600000]
```

This is intended to exclude long continuous mixes and other recordings that may behave differently from conventional songs.

### Remove the CSV index

The `Unnamed: 0` column is removed because it is an artifact of the CSV export rather than a meaningful feature:

```python
df = df.drop(columns=["Unnamed: 0"])
```

### Remove duplicate track IDs

Only the first occurrence of each Spotify track ID is retained:

```python
df = df.drop_duplicates(
    subset="track_id",
    keep="first"
)
```

After cleaning, the dataset contains approximately **89,000 unique tracks**.

---

# 3. Data Dictionary

| Column             | Description                                            |
| ------------------ | ------------------------------------------------------ |
| `track_id`         | Unique Spotify identifier for a track                  |
| `artists`          | Artist or artists associated with the track            |
| `album_name`       | Album containing the track                             |
| `track_name`       | Track title                                            |
| `popularity`       | Spotify popularity score from 0–100                    |
| `duration_ms`      | Track duration in milliseconds                         |
| `explicit`         | Whether the track contains explicit content            |
| `danceability`     | How suitable a track is for dancing                    |
| `energy`           | Perceptual intensity and activity of the track         |
| `key`              | Musical key represented as a pitch class from 0–11     |
| `loudness`         | Overall loudness in decibels                           |
| `mode`             | Musical modality: major or minor                       |
| `speechiness`      | Presence of spoken words                               |
| `acousticness`     | Confidence that the track is acoustic                  |
| `instrumentalness` | Likelihood that the track contains no vocals           |
| `liveness`         | Likelihood that the recording contains a live audience |
| `valence`          | Musical positivity/happiness                           |
| `tempo`            | Estimated tempo in BPM                                 |
| `time_signature`   | Estimated time signature                               |
| `track_genre`      | Genre assigned to the track                            |

---

# 4. Train/Test Split

The cleaned dataset is split into training and test sets using an 80/20 split:

```python
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42
)
```

The training set is then reduced to 8,000 tracks:

```python
train_df = train_df.sample(
    n=8000,
    random_state=42
).reset_index(drop=True)
```

The resulting datasets are approximately:

```text
Training set: 8,000 tracks
Test set:     17,806 tracks
```

The smaller training set keeps the pairwise similarity calculation manageable.

---

# 5. Recommendation Model

The recommender uses a **content-based filtering** approach.

Instead of relying on user listening history, the system recommends tracks based on properties of the tracks themselves.

## Audio Features

The following nine features are used:

```python
audio_features = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo"
]
```

Features have different scales, particularly `tempo` and `loudness`, so they are standardized before calculating similarity.

```python
scaler = StandardScaler()

scaled_data = scaler.fit_transform(
    train_df[audio_features]
)
```

Standardization prevents features with larger numerical ranges from dominating the similarity calculation.

---

# 6. Audio Similarity

Cosine similarity is calculated between every pair of tracks:

```python
matrix = cosine_similarity(scaled_data)
```

This produces an `8000 × 8000` similarity matrix.

Each value represents the similarity between two tracks based on their standardized audio features.

A higher value means the tracks have more similar audio characteristics.

---

# 7. Genre Similarity

Genre is incorporated as a second similarity signal.

Tracks belonging to the same genre receive a genre similarity score of `1`; otherwise they receive `0`.

```python
genres = train_df["track_genre"].to_numpy()

row_vector = genres
col_vector = genres.reshape(-1, 1)

genre_similarity = (
    col_vector == row_vector
).astype(int)
```

This creates another `8000 × 8000` matrix.

For example:

```text
Same genre      → 1
Different genre → 0
```

---

# 8. Combined Similarity Score

Audio similarity and genre similarity are combined using a weighted score:

```python
weighted_sum = (
    0.8 * matrix +
    0.2 * genre_similarity
)
```

The final score is therefore:

```text
Final Similarity
    = 80% Audio Similarity
    + 20% Genre Similarity
```

This allows the system to prioritize musical/audio characteristics while still encouraging recommendations from the same genre.

---

# 9. Generating Recommendations

The `topNfunction()` function accepts a Spotify `track_id` and returns the most similar tracks.

```python
def topNfunction(track_id, n=10):
    idx = train_df[
        train_df["track_id"] == track_id
    ].index[0]

    scores = weighted_sum[idx]

    sorted_positions = np.argsort(scores)[::-1]

    sorted_positions = sorted_positions[
        sorted_positions != idx
    ]

    top_n_positions = sorted_positions[:n]

    return train_df.iloc[
        top_n_positions
    ][
        ["track_id", "track_name", "artists", "track_genre"]
    ]
```

Example:

```python
topNfunction(
    "2xkrujtSjZz7EKAYGbIIzH",
    n=10
)
```

The function returns:

| track_id | track_name | artists | track_genre |
| -------- | ---------- | ------- | ----------- |
| ...      | ...        | ...     | ...         |
| ...      | ...        | ...     | ...         |
| ...      | ...        | ...     | ...         |

---

# 10. Example Recommendations

The notebook tests recommendations using several tracks and genres.

For example, an EDM track is used as an input:

```text
Blah Blah Blah
Armin van Buuren
Genre: EDM
```

The system then searches for tracks with similar audio characteristics and genre.

The notebook also tests recommendations using other examples such as Brazilian music.

---

# 11. Evaluation

The current evaluation is primarily qualitative.

The results show that the recommender can produce reasonably genre-consistent recommendations for some distinctive genres.

For example, the notebook observed stronger consistency for genres such as:

* Brazilian music
* EDM
* Other relatively distinctive genres

However, broader or less precisely defined genres can produce less consistent recommendations.

For example, **indie** is a broad category, so relying on a single genre label does not necessarily guarantee that two tracks will sound similar.

### Current Evaluation Limitation

The project does not currently calculate formal recommendation metrics such as:

* Precision@K
* Recall@K
* NDCG@K
* MAP@K
* Hit Rate@K

The current evaluation is therefore exploratory rather than a rigorous benchmark.

---

# 12. Important Design Decisions

### Why standardize the features?

The audio features have different numerical ranges.

For example:

* `tempo` is measured in BPM.
* `loudness` is measured in decibels.
* Most other audio features range from 0 to 1.

Standardization puts these features onto a comparable scale before calculating cosine similarity.

### Why cosine similarity?

Cosine similarity compares the direction of feature vectors rather than their absolute magnitude.

This makes it useful for comparing multidimensional audio profiles.

### Why include genre?

Two songs can have similar audio characteristics but belong to completely different genres.

Adding genre similarity helps the recommender favor tracks that share both:

1. Similar audio characteristics
2. The same genre

The current weighting gives audio features more influence than genre.

---

# 13. Limitations

This is a relatively simple content-based recommendation system and has several limitations.

### 1. No user preferences

The model does not know what an individual user likes.

Recommendations are based entirely on track characteristics.

### 2. No collaborative filtering

The project does not use:

* User listening history
* Playlists
* Ratings
* Likes
* Skip behavior

Therefore, it cannot learn patterns such as:

> "Users who listened to this song also liked these songs."

### 3. Genre labels can be noisy

The dataset contains many genres, and genre boundaries can be subjective.

Broad categories may also contain tracks with substantially different sounds.

### 4. Duplicate handling loses information

Duplicate `track_id` values are removed by keeping the first occurrence.

This means potentially useful information about a track appearing under multiple genre labels is discarded.

### 5. The similarity matrix is memory-intensive

The model calculates an `8000 × 8000` matrix.

Increasing the training dataset substantially would increase memory and computational requirements.

### 6. No formal ranking evaluation

The current project evaluates results manually rather than using standard recommender-system metrics.

---

# 14. Future Improvements

Several improvements could make the system more accurate and scalable.

## Improve the similarity model

Experiment with different feature weights rather than treating all standardized audio features equally.

For example:

```text
Danceability   → higher weight
Energy         → higher weight
Valence        → higher weight
Tempo          → moderate weight
Loudness       → moderate weight
```

The weights could be optimized using validation data.

## Improve genre handling

Instead of a binary same/different genre score, genre information could be represented using:

* One-hot encoding
* Multi-label genre vectors
* Genre embeddings
* Hierarchical genre relationships

## Add popularity

Popularity could be incorporated into ranking to avoid recommending obscure tracks when a user prefers popular music.

## Evaluate quantitatively

Implement metrics such as:

```text
Precision@10
Recall@10
NDCG@10
MAP@10
```

This would make it possible to compare different versions of the recommendation algorithm objectively.

## Scale the recommender

Instead of calculating a complete pairwise similarity matrix, larger datasets could use nearest-neighbor methods such as:

* `NearestNeighbors`
* Approximate nearest neighbors
* FAISS
* Vector databases

## Build a user interface

The model could be exposed through a small web application where a user enters a song and receives recommendations.

Potential stack:

```text
Python
    ↓
Recommendation Model
    ↓
FastAPI / Flask
    ↓
Web Interface
```

---

# 15. Project Structure

A possible repository structure is:

```text
spotify-recommender/
│
├── README.md
├── spotify_recommender.ipynb
├── requirements.txt
│
└── data/
    └── dataset.csv
```

The dataset does not need to be committed to the repository if it is downloaded automatically through KaggleHub.

---

# 16. Technologies Used

* **Python 3.12**
* **Pandas** — data manipulation
* **NumPy** — numerical operations
* **Scikit-learn** — preprocessing, train/test splitting, and cosine similarity
* **KaggleHub** — dataset downloading
* **Jupyter Notebook** — development and experimentation

---

# 17. Key Takeaway

This project demonstrates a basic **content-based music recommendation system** using Spotify audio features.

The core idea is:

```text
Spotify Audio Features
        +
     Genre
        ↓
Feature Standardization
        ↓
Cosine Similarity
        ↓
Weighted Similarity Score
        ↓
Top-N Recommendations
```

The resulting system can identify tracks with similar musical characteristics without requiring user listening history.

While the current implementation is intentionally simple, it provides a foundation that can be extended with better feature engineering, quantitative evaluation, scalable nearest-neighbor search, and user-specific recommendation models.

## License

This project is intended for educational and research purposes. Refer to the original dataset's licensing and usage terms before redistributing the dataset.

