<div align="center">

# Urdu Speech Data Analysis

**Exploring speech characteristics, dataset quality, and demographic representation in Urdu speech data.**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-orange?style=for-the-badge)
![Seaborn](https://img.shields.io/badge/Seaborn-Statistical_Analysis-blue?style=for-the-badge)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

![Recordings](https://img.shields.io/badge/Recordings-65%2C340-2EA44F?style=flat-square)
![Language](https://img.shields.io/badge/Language-Urdu-blue?style=flat-square)
![Year](https://img.shields.io/badge/Year-2026-lightgrey?style=flat-square)

[![Dataset](https://img.shields.io/badge/Dataset-Mozilla_Common_Voice-black?style=for-the-badge&logo=mozilla)](https://commonvoice.mozilla.org/)

</div>

---

## Overview

Urdu Speech Data Analysis is an exploratory data analysis (EDA) project investigating the characteristics, quality, and demographic representation of Urdu speech data.

Using 65,340 recordings from the Mozilla Common Voice dataset, the project examines recording duration, sentence length, missing metadata, duplicate entries, and speaker demographics through statistical analysis and visualization.

The project explores the importance of data quality and representation in developing multilingual artificial intelligence systems, particularly for low-resource languages such as Urdu.

---

## Dataset at a Glance

<div align="center">

<table>
  <tr>
    <td align="center">
      <h2>65,340</h2>
      Speech Recordings
    </td>
    <td align="center">
      <h2>Urdu</h2>
      Target Language
    </td>
    <td align="center">
      <h2>EDA</h2>
      Methodology
    </td>
    <td align="center">
      <h2>2026</h2>
      Project Year
    </td>
  </tr>
</table>

</div>

| Attribute | Details |
|---|---|
| Dataset | Mozilla Common Voice |
| Language | Urdu (اردو) |
| Recordings Analyzed | 65,340 |
| Data Type | Speech recordings and associated metadata |
| Analysis | Statistical and exploratory data analysis |
| Source | [Mozilla Common Voice](https://commonvoice.mozilla.org/) |

---

## Motivation

Speech recognition systems depend heavily on the quality, diversity, and representativeness of their training data.

While large speech datasets are available for widely spoken languages, low-resource languages often face challenges involving limited annotated recordings, incomplete metadata, and uneven demographic representation.

This project investigates these challenges within Urdu speech data and explores how exploratory analysis can support better dataset preparation for downstream AI applications.

---

## Project Objectives

- Understand the characteristics of Urdu speech recordings.
- Identify missing, inconsistent, and duplicate metadata.
- Analyze audio duration and sentence length distributions.
- Examine age and gender representation.
- Investigate relationships between demographic and recording characteristics.
- Understand data quality challenges in low-resource speech datasets.
- Establish a foundation for future speech recognition research.

---

## Data Analysis Pipeline

```mermaid
flowchart TD
    A[Mozilla Common Voice Urdu] --> B[Data Loading]
    B --> C[Initial Data Inspection]
    C --> D[Missing Value Analysis]
    C --> E[Duplicate Detection]
    D --> F[Data Cleaning]
    E --> F
    F --> G[Metadata Standardization]
    G --> H[Feature Extraction]
    H --> I[Exploratory Data Analysis]
    I --> J[Statistical Visualization]
    J --> K[Dataset Quality Assessment]
    K --> L[Research Insights]
```

---

## Exploratory Data Analysis

### 1. Audio Duration Distribution

<div align="center">

<img src="assets/duration_distribution.png" width="85%" alt="Audio Duration Distribution">

<p><i>Figure 1 — Distribution of Urdu speech recording durations.</i></p>

</div>

Recording duration analysis helps identify variation in speech sample lengths and provides insight into the temporal characteristics of the dataset.

Understanding these distributions is useful when preparing audio samples for speech recognition systems, particularly when considering segmentation, padding, and batching strategies.

---

### 2. Sentence Length Distribution

<div align="center">

<img src="assets/sentence_length.png" width="85%" alt="Sentence Length Distribution">

<p><i>Figure 2 — Distribution of Urdu sentence lengths.</i></p>

</div>

Sentence length analysis examines the variation in textual transcriptions associated with speech recordings.

This provides insight into the textual characteristics of the dataset and helps identify differences in transcription length across samples.

---

### 3. Age and Gender Representation

<div align="center">

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/age_distribution.png" width="100%" alt="Age Distribution">
      <br>
      <b>Figure 3 — Age Distribution</b>
    </td>
    <td align="center" width="50%">
      <img src="assets/gender_distribution.png" width="100%" alt="Gender Distribution">
      <br>
      <b>Figure 4 — Gender Distribution</b>
    </td>
  </tr>
</table>

</div>

Demographic analysis examines how recordings are distributed across self-reported age and gender categories.

Uneven representation may affect the diversity of training data available to speech recognition systems. However, recording-level distributions should not be interpreted as unique speaker counts.

---

### 4. Missing Metadata Analysis

<div align="center">

<img src="assets/missing_metadata.png" width="85%" alt="Missing Metadata Analysis">

<p><i>Figure 5 — Missing values across dataset attributes.</i></p>

</div>

Missing metadata analysis evaluates the completeness of important dataset attributes.

Incomplete demographic information can limit the ability to assess speaker diversity, while missing recording paths or transcriptions can affect the usability of individual samples.

---

### 5. Duration by Age and Gender

<div align="center">

<img src="assets/duration_by_age_gender.png" width="85%" alt="Duration by Age and Gender">

<p><i>Figure 6 — Comparison of average recording duration across demographic categories.</i></p>

</div>

Grouped statistical analysis examines average recording duration across age and gender categories.

This provides additional context for understanding recording characteristics and potential differences between demographic groups.

---

## Dataset Attributes

| Attribute | Description |
|---|---|
| `client_id` | Anonymized contributor identifier |
| `path` | Audio recording filename |
| `sentence` | Urdu sentence transcription |
| `duration` | Audio clip duration |
| `age` | Self-reported speaker age category |
| `gender` | Self-reported speaker gender |
| `accents` | Reported speaker accent information |

---

## Data Preprocessing

### Missing Value Handling

Essential metadata fields are checked for missing values to identify unusable or incomplete recording entries.

```python
df = df.dropna(subset=["client_id", "path", "sentence"])
```

Optional demographic information is handled separately to preserve otherwise usable recordings.

```python
df["age"] = df["age"].fillna("unknown")
df["gender"] = df["gender"].fillna("unknown")
df["accents"] = df["accents"].fillna("unknown")
```

### Duplicate Detection

Duplicate recording entries are identified using their audio file paths.

```python
df = df.drop_duplicates(subset="path")
```

This prevents repeated recording entries from unnecessarily influencing statistical distributions.

### Metadata Standardization

Inconsistent categorical labels are standardized to support meaningful demographic comparisons.

```python
df["gender"] = df["gender"].replace({
    "male_masculine": "male",
    "female_feminine": "female"
})
```

### Feature Extraction

Sentence length can be derived from transcription text to support additional statistical analysis.

```python
df["sentence_length"] = df["sentence"].str.len()
```

This example measures sentence length in characters.

### Grouped Statistical Analysis

Recording duration is examined across combinations of demographic categories.

```python
df.groupby(["age", "gender"])["duration"].mean()
```

These operations demonstrate practical applications of data cleaning, transformation, aggregation, and feature extraction using Pandas.

---

## Analytical Methodology

| Method | Application |
|---|---|
| Descriptive Statistics | Understanding numerical characteristics |
| Missing Value Analysis | Evaluating metadata completeness |
| Duplicate Detection | Identifying repeated recording entries |
| Categorical Analysis | Examining demographic representation |
| Feature Extraction | Deriving sentence length |
| Grouped Aggregation | Comparing recording characteristics |
| Histograms | Visualizing numerical distributions |
| Bar Charts | Comparing categorical distributions |
| Exploratory Analysis | Understanding dataset quality |

---

## Key Insights

### Metadata Completeness

The availability of complete metadata is important for reliable dataset analysis.

Missing demographic attributes can limit conclusions about speaker diversity, even when the associated audio recordings remain usable.

### Demographic Representation

Dataset size alone does not guarantee balanced speaker representation.

Examining age and gender distributions helps identify potential limitations in the diversity of available speech samples.

### Recording Characteristics

Audio duration and sentence length provide useful information about the structure and variability of speech datasets.

These characteristics are relevant when designing preprocessing pipelines for automatic speech recognition.

### Data Quality

Duplicate detection, missing value handling, and categorical standardization are essential steps before performing meaningful statistical analysis.

### Low-Resource Language Challenges

The project demonstrates the importance of understanding available speech resources before developing AI systems for languages such as Urdu.

---

## Technologies Used

| Technology | Application |
|---|---|
| Python | Data processing and analysis |
| Pandas | Data cleaning, manipulation, and aggregation |
| Matplotlib | Statistical visualization |
| Seaborn | Distribution and categorical visualization |
| Jupyter Notebook | Interactive analysis and documentation |
| Mozilla Common Voice | Multilingual speech dataset |

---

## Project Structure

```text
Urdu-Speech-Data-Analysis/
│
├── Urdu_Speech_Analysis.ipynb
│
├── assets/
│   ├── duration_distribution.png
│   ├── sentence_length.png
│   ├── age_distribution.png
│   ├── gender_distribution.png
│   ├── missing_metadata.png
│   └── duration_by_age_gender.png
│
├── requirements.txt
├── .gitignore
└── README.md
```

| File / Directory | Description |
|---|---|
| `Urdu_Speech_Analysis.ipynb` | Data preprocessing, statistical analysis, and visualization |
| `assets/` | Generated charts and analytical visualizations |
| `requirements.txt` | Required Python libraries |
| `.gitignore` | Excludes local datasets and temporary files |
| `README.md` | Project documentation |

---

## Getting Started

### Prerequisites

- Python 3
- Pandas
- Matplotlib
- Seaborn
- Jupyter Notebook

### Installation

Clone the repository:

```bash
git clone https://github.com/m-ibraheem-isb/Urdu-Speech-Data-Analysis.git
```

Navigate to the project directory:

```bash
cd Urdu-Speech-Data-Analysis
```

Install the required libraries:

```bash
pip install pandas matplotlib seaborn notebook
```

### Dataset Setup

1. Visit the Mozilla Common Voice dataset website.
2. Download the Urdu speech dataset.
3. Extract the dataset locally.
4. Update the dataset path inside the notebook.

Dataset source:

https://commonvoice.mozilla.org/

### Running the Analysis

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open the analysis notebook and execute the cells sequentially to reproduce the preprocessing, statistical analysis, and visualizations.

---

## Limitations

- The analysis focuses primarily on speech metadata rather than raw acoustic signals.
- Missing demographic information limits representation analysis.
- Recording counts do not necessarily represent unique speaker counts.
- The project does not train or evaluate a speech recognition model.
- Statistical observations depend on the dataset version and preprocessing decisions.

---

## Potential Applications

- Automatic Speech Recognition (ASR).
- Multilingual Natural Language Processing.
- Low-resource language AI research.
- Speech dataset quality assessment.
- Urdu language technology development.
- Data-centric artificial intelligence.
- Speech preprocessing pipelines.

---

## Future Scope

- Acoustic feature extraction using MFCCs.
- Mel-spectrogram analysis.
- Speaker-level demographic analysis.
- Urdu transcription normalization.
- Vocabulary and phonetic distribution analysis.
- Evaluation of pretrained speech recognition models.
- Fine-tuning multilingual ASR models such as Whisper.
- Investigation of demographic representation and recognition performance.

---

## Research and Learning Objectives

This project represents an initial exploration of data-centric artificial intelligence, speech processing, and low-resource language technology.

The broader objective is to understand how dataset quality, preprocessing, and representation influence the development of reliable multilingual AI systems.

---

## Academic Context

| | |
|---|---|
| University | FAST-NUCES Islamabad |
| Degree | BS Artificial Intelligence |
| Course | Programming for AI |
| Year | 2026 |
| Domain | Data Science, Speech Processing and Multilingual AI |

---

## Author

**Muhammad Ibrahim Raja**

BS Artificial Intelligence  
FAST-NUCES Islamabad

[![GitHub](https://img.shields.io/badge/GitHub-m--ibraheem--isb-181717?style=for-the-badge&logo=github)](https://github.com/m-ibraheem-isb)

---

## Acknowledgements

The dataset used in this project is provided by Mozilla Common Voice and its community of volunteer contributors, supporting the development of open and accessible multilingual speech technologies.

---

<div align="center">

**Understanding Speech Data — Building Foundations for Multilingual AI.**

</div>
