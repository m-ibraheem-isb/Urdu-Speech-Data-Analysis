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
| Methodology | Exploratory Data Analysis |
| Source | [Mozilla Common Voice](https://commonvoice.mozilla.org/) |

---

## Motivation

Speech recognition systems depend heavily on the quality, diversity, and representativeness of their training data.

Low-resource languages often face challenges involving limited annotated speech resources, incomplete metadata, and uneven demographic representation.

This project investigates these challenges within Urdu speech data and explores how statistical analysis and preprocessing can support the development of more reliable multilingual AI systems.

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
flowchart LR
    A[Raw Dataset] --> B[Data Inspection]
    B --> C[Data Cleaning]
    C --> D[Feature Extraction]
    D --> E[Statistical Analysis]
    E --> F[Visualization]
    F --> G[Insights]
```

The analysis follows a structured data science workflow, beginning with raw metadata inspection and progressing through cleaning, transformation, statistical analysis, and visualization.

---

## Exploratory Data Analysis

### 1. Audio Duration Distribution

<div align="center">

<img src="./figures/duration_distribution.png" width="85%" alt="Audio Duration Distribution">

<p><i>Figure 1 — Distribution of Urdu speech recording durations.</i></p>

</div>

Recording duration analysis helps identify variability in speech sample lengths and provides insight into the temporal characteristics of the dataset.

These characteristics are relevant when designing audio preprocessing pipelines for automatic speech recognition systems.

---

### 2. Sentence Length Distribution

<div align="center">

<img src="./figures/sentence_length.png" width="85%" alt="Sentence Length Distribution">

<p><i>Figure 2 — Distribution of Urdu sentence lengths.</i></p>

</div>

Sentence length analysis examines the variation in textual transcriptions associated with speech recordings.

This provides insight into the textual composition of the dataset and the variation in transcription lengths.

---

### 3. Age and Gender Representation

<div align="center">

<table>
  <tr>
    <td align="center" width="50%">
      <img src="./figures/age_distribution.png" width="100%" alt="Age Distribution">
      <br>
      <b>Figure 3 — Age Distribution</b>
    </td>
    <td align="center" width="50%">
      <img src="./figures/gender_distribution.png" width="100%" alt="Gender Distribution">
      <br>
      <b>Figure 4 — Gender Distribution</b>
    </td>
  </tr>
</table>

</div>

Demographic analysis examines the distribution of recordings across self-reported age and gender categories.

Understanding demographic representation is important when evaluating the diversity of speech datasets and identifying potential representation limitations.

Recording-level distributions do not necessarily represent the number of unique speakers.

---

### 4. Missing Metadata Analysis

<div align="center">

<img src="./figures/missing_metadata.png" width="85%" alt="Missing Metadata Analysis">

<p><i>Figure 5 — Missing values across dataset attributes.</i></p>

</div>

Missing metadata analysis evaluates the completeness of important dataset attributes.

Incomplete demographic information limits the ability to assess speaker diversity, while missing essential information may affect the usability of individual recordings.

---

### 5. Duration by Age and Gender

<div align="center">

<img src="./figures/duration_by_age_gender.png" width="85%" alt="Duration by Age and Gender">

<p><i>Figure 6 — Average recording duration across demographic categories.</i></p>

</div>

Grouped statistical analysis examines average recording duration across combinations of age and gender categories.

This provides additional insight into recording characteristics across demographic groups.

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

### Duplicate Detection

Duplicate recording entries are identified using audio file paths.

```python
df = df.drop_duplicates(subset="path")
```

This helps prevent repeated observations from influencing statistical distributions.

### Metadata Standardization

Inconsistent categorical labels are standardized to support meaningful demographic comparisons.

```python
df["gender"] = df["gender"].replace({
    "male_masculine": "male",
    "female_feminine": "female"
})
```

### Feature Extraction

Sentence length can be derived from transcription text for additional analysis.

```python
df["sentence_length"] = df["sentence"].str.len()
```

This example measures sentence length in characters.

### Grouped Statistical Analysis

Average recording duration is examined across combinations of age and gender categories.

```python
df.groupby(["age", "gender"])["duration"].mean()
```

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
| Histograms | Visualizing numerical distributions |
| Bar Charts | Comparing categorical distributions |
| Exploratory Analysis | Assessing dataset quality |

---

## Key Insights

| Area | Insight |
|---|---|
| Metadata Quality | Incomplete metadata limits reliable analysis of speaker diversity. |
| Speaker Representation | Dataset size alone does not guarantee balanced demographic representation. |
| Recording Characteristics | Audio duration and sentence length are relevant to speech preprocessing requirements. |
| Data Consistency | Duplicate entries and inconsistent labels can influence statistical results. |
| Low-Resource Languages | Understanding available speech resources is important before developing language-specific AI systems. |

The analysis emphasizes the importance of data-centric AI, where understanding and improving dataset quality is an essential step before model development.

---

## Technologies Used

| Technology | Application |
|---|---|
| Python | Data processing and analysis |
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
│   └── Generated visualizations
│
├── results/
│   └── Analysis results
│
├── analysis.py
├── urdu_speech_analysis.ipynb
├── requirements.txt
└── README.md
```

| File / Directory | Description |
|---|---|
| [`figures/`](./figures/) | Generated charts and statistical visualizations |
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
```

```bash
cd Urdu-Speech-Data-Analysis
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the Dataset

Download the Urdu speech dataset from:

[Mozilla Common Voice](https://commonvoice.mozilla.org/)

Extract the dataset locally and configure the dataset path in the analysis script or notebook.

### 4. Run the Analysis

Using the Python script:

```bash
python analysis.py
```

Alternatively, use Jupyter Notebook:

```bash
jupyter notebook urdu_speech_analysis.ipynb
```

Execute the notebook cells sequentially to reproduce the analysis.

---

## Results and Visualizations

Generated analytical outputs are organized into two directories:

- [`figures/`](./figures/) — Statistical plots and visualizations.
- [`results/`](./results/) — Exported analysis results.

The complete interactive analysis is available in the Jupyter Notebook.

[![Notebook](https://img.shields.io/badge/View-Jupyter_Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](./urdu_speech_analysis.ipynb)

[![Figures](https://img.shields.io/badge/View-All_Figures-3776AB?style=for-the-badge)](./figures/)

[![Results](https://img.shields.io/badge/View-Analysis_Results-2EA44F?style=for-the-badge)](./results/)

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

The dataset used in this project is provided by Mozilla Common Voice and its community of volunteer contributors, supporting the development of accessible multilingual speech technologies.

---

<div align="center">

**Understanding Speech Data — Building Foundations for Multilingual AI.**

</div>
