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

The project analyzes metadata associated with 65,340 recordings from the Mozilla Common Voice Urdu dataset, examining audio duration, sentence length, missing metadata, duplicate entries, and speaker demographics.

The objective is to understand how data quality, preprocessing, and representation influence the development of multilingual artificial intelligence systems, particularly for low-resource languages such as Urdu.

---

## Dataset at a Glance

<div align="center">

<table>
  <tr>
    <td align="center">
      <h2>65,340</h2>
      Recordings Analyzed
    </td>
    <td align="center">
      <h2>Urdu</h2>
      Target Language
    </td>
    <td align="center">
      <h2>5</h2>
      Visualization Figures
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
| Methodology | Exploratory Data Analysis |
| Source | [Mozilla Common Voice](https://commonvoice.mozilla.org/) |

---

## Motivation

Speech recognition systems depend heavily on the quality, diversity, and representativeness of their training data.

Low-resource languages often face challenges involving limited annotated speech resources, incomplete metadata, and uneven demographic representation.

This project investigates these challenges within Urdu speech data and explores how statistical analysis and preprocessing can support the development of reliable multilingual AI systems.

---

## Project Objectives

- Analyze the characteristics of Urdu speech recordings.
- Identify missing and inconsistent metadata.
- Detect and remove duplicate recording entries.
- Examine audio duration and sentence length distributions.
- Investigate age and gender representation.
- Compare recording characteristics across demographic groups.
- Understand dataset quality challenges in low-resource languages.

---

## Analysis Pipeline

```mermaid
flowchart TD
    A[Mozilla Common Voice Urdu Dataset] --> B[Data Loading]
    B --> C[Initial Data Inspection]
    C --> D[Missing Value Analysis]
    C --> E[Duplicate Detection]
    D --> F[Data Cleaning]
    E --> F
    F --> G[Metadata Standardization]
    G --> H[Feature Extraction]
    H --> I[Statistical Analysis]
    I --> J[Data Visualization]
    J --> K[Dataset Quality Assessment]
```

---

## Exploratory Data Analysis

### 1. Audio Duration Analysis

<div align="center">

<img src="./figures/q1_audio_durations.png" width="95%" alt="Urdu Audio Duration Analysis">

<p><i>Figure 1 — Audio duration analysis of Urdu speech recordings.</i></p>

</div>

Audio duration analysis examines the temporal characteristics of speech recordings and the variability in recording lengths.

Understanding these characteristics is important for audio preprocessing, segmentation, padding, and batching in automatic speech recognition systems.

---

### 2. Sentence Length Analysis

<div align="center">

<img src="./figures/q1_sentence_lengths.png" width="95%" alt="Urdu Sentence Length Analysis">

<p><i>Figure 2 — Sentence length characteristics of Urdu transcriptions.</i></p>

</div>

Sentence length analysis examines the textual characteristics of the transcriptions associated with speech recordings.

This analysis provides insight into the variation in transcription lengths and supports a better understanding of the dataset's textual composition.

---

### 3. Demographic Representation

<div align="center">

<img src="./figures/q1_demographics.png" width="95%" alt="Speaker Demographic Analysis">

<p><i>Figure 3 — Demographic representation within the Urdu speech dataset.</i></p>

</div>

Demographic analysis examines the distribution of recordings across self-reported speaker categories, including age and gender.

Understanding demographic representation is important when evaluating dataset diversity and identifying potential limitations in the available speech resources.

Recording-level distributions should not be interpreted as unique speaker counts.

---

### 4. Comparative Statistical Analysis

<div align="center">

<img src="./figures/q1_comparisons.png" width="95%" alt="Comparative Statistical Analysis">

<p><i>Figure 4 — Comparative analysis of speech dataset characteristics.</i></p>

</div>

Comparative analysis helps examine relationships and differences between selected dataset attributes.

Grouped statistical operations provide additional insight into recording characteristics across different categories and support a more detailed understanding of the dataset.

---

### 5. Distribution Analysis Using Violin Plots

<div align="center">

<img src="./figures/q1_violin.png" width="95%" alt="Violin Plot Distribution Analysis">

<p><i>Figure 5 — Statistical distribution analysis using violin plots.</i></p>

</div>

Violin plots combine distribution density with statistical summaries, providing a more detailed representation of numerical data than simple averages.

They help visualize:

- Distribution shape.
- Data concentration.
- Variability across categories.
- Potential skewness.
- Differences between group distributions.

This visualization complements conventional histograms and bar charts by providing additional statistical context.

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

Real-world speech datasets frequently contain missing values, inconsistent labels, and duplicate entries.

The preprocessing stage focuses on improving metadata consistency before statistical analysis.

### 1. Missing Value Handling

Essential metadata fields are checked for missing values to identify incomplete recording entries.

```python
df = df.dropna(subset=["client_id", "path", "sentence"])
```

Optional demographic information is handled separately to preserve otherwise usable recordings.

```python
df["age"] = df["age"].fillna("unknown")
df["gender"] = df["gender"].fillna("unknown")
df["accents"] = df["accents"].fillna("unknown")
```

### 2. Duplicate Detection

Duplicate recording entries are identified using audio file paths.

```python
df = df.drop_duplicates(subset="path")
```

Removing duplicate entries prevents repeated observations from unnecessarily influencing statistical distributions.

### 3. Metadata Standardization

Inconsistent categorical labels are standardized to improve the reliability of demographic analysis.

```python
df["gender"] = df["gender"].replace({
    "male_masculine": "male",
    "female_feminine": "female"
})
```

### 4. Feature Extraction

Sentence length can be derived from transcription text to support additional statistical analysis.

```python
df["sentence_length"] = df["sentence"].str.len()
```

This example measures sentence length in characters.

### 5. Grouped Statistical Analysis

Grouped aggregation is used to examine recording characteristics across demographic categories.

```python
df.groupby(["age", "gender"])["duration"].mean()
```

These representative operations demonstrate practical applications of data cleaning, transformation, feature extraction, and aggregation using Pandas.

---

## Analytical Methods

| Method | Application |
|---|---|
| Descriptive Statistics | Understanding numerical data characteristics |
| Missing Value Analysis | Evaluating metadata completeness |
| Duplicate Detection | Identifying repeated recordings |
| Categorical Analysis | Examining demographic representation |
| Feature Extraction | Deriving analytical features |
| Grouped Aggregation | Comparing recording characteristics |
| Histograms | Examining numerical distributions |
| Bar Charts | Comparing categorical distributions |
| Violin Plots | Visualizing statistical distributions and density |
| Exploratory Analysis | Assessing overall dataset quality |

---

## Key Insights

### Metadata Quality

Incomplete metadata limits the reliability of conclusions about speaker diversity, even when the associated audio recordings remain usable.

### Demographic Representation

A large number of recordings does not necessarily guarantee balanced representation across demographic groups.

### Recording Characteristics

Audio duration and sentence length provide important context for understanding speech dataset composition and preprocessing requirements.

### Data Consistency

Duplicate detection, missing value handling, and categorical standardization are important steps before performing meaningful statistical analysis.

### Low-Resource Language Challenges

Understanding the characteristics and limitations of available speech resources is an important step toward developing reliable Urdu language technologies.

---

## Technologies Used

| Technology | Application |
|---|---|
| Python | Data processing and statistical analysis |
| Pandas | Data cleaning, transformation, and aggregation |
| Matplotlib | Statistical visualization |
| Seaborn | Distribution and categorical visualization |
| Jupyter Notebook | Interactive analysis and experimentation |
| Mozilla Common Voice | Multilingual speech dataset |

---

## Project Structure

```text
Urdu-Speech-Data-Analysis/
│
├── figures/
│   ├── q1_audio_durations.png
│   ├── q1_comparisons.png
│   ├── q1_demographics.png
│   ├── q1_sentence_lengths.png
│   └── q1_violin.png
│
├── results/
│
├── analysis.py
├── urdu_speech_analysis.ipynb
├── requirements.txt
└── README.md
```

| File / Directory | Description |
|---|---|
| [`figures/`](./figures/) | Generated statistical visualizations |
| [`results/`](./results/) | Exported analytical results |
| [`analysis.py`](./analysis.py) | Python analysis script |
| [`urdu_speech_analysis.ipynb`](./urdu_speech_analysis.ipynb) | Interactive Jupyter Notebook |
| [`requirements.txt`](./requirements.txt) | Required Python dependencies |
| `README.md` | Project documentation |

---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/m-ibraheem-isb/Urdu-Speech-Data-Analysis.git
cd Urdu-Speech-Data-Analysis
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the Dataset

Download the Urdu speech dataset from:

[Mozilla Common Voice](https://commonvoice.mozilla.org/)

Extract the dataset locally and configure the dataset path inside the analysis script or notebook.

### 4. Run the Analysis

Using the Python script:

```bash
python analysis.py
```

Alternatively, launch the Jupyter Notebook:

```bash
jupyter notebook urdu_speech_analysis.ipynb
```

Execute the notebook cells sequentially to reproduce the analysis and visualizations.

---

## Results and Visualizations

The generated analytical outputs are organized into dedicated directories for visualizations and exported results.

<div align="center">

[![Notebook](https://img.shields.io/badge/View-Jupyter_Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](./urdu_speech_analysis.ipynb)

[![Figures](https://img.shields.io/badge/View-All_Figures-3776AB?style=for-the-badge)](./figures/)

[![Results](https://img.shields.io/badge/View-Analysis_Results-2EA44F?style=for-the-badge)](./results/)

</div>

---

## Limitations

- The analysis primarily focuses on speech metadata rather than raw acoustic signals.
- Missing demographic information limits representation analysis.
- Recording counts do not necessarily correspond to unique speaker counts.
- The project does not train or evaluate an automatic speech recognition model.
- Statistical observations depend on the dataset version and preprocessing decisions.

---

## Potential Applications

- Automatic Speech Recognition (ASR).
- Multilingual Natural Language Processing.
- Low-resource language AI research.
- Speech dataset quality assessment.
- Urdu language technology development.
- Data-centric artificial intelligence.
- Speech data preprocessing pipelines.

---

## Future Scope

- Acoustic feature extraction using MFCCs and Mel-spectrograms.
- Speaker-level demographic analysis.
- Urdu transcription normalization.
- Vocabulary and phonetic distribution analysis.
- Evaluation of pretrained speech recognition models.
- Fine-tuning multilingual ASR models such as Whisper.
- Comparison with other low-resource language datasets.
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
