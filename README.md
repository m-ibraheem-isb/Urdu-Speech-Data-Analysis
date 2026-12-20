<div align="center">

# Urdu Speech Data Analysis

**Exploring speech characteristics, dataset quality, and speaker representation in a low-resource language.**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-orange?style=for-the-badge)
![Seaborn](https://img.shields.io/badge/Seaborn-Statistical_Visualization-blue?style=for-the-badge)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

[![Dataset](https://img.shields.io/badge/Dataset-Mozilla_Common_Voice-black?style=for-the-badge&logo=mozilla)](https://commonvoice.mozilla.org/)

</div>

---

## Overview

Urdu Speech Data Analysis is an exploratory data analysis (EDA) project focused on understanding the characteristics and quality of Urdu speech data using the Mozilla Common Voice dataset.

The project analyzes metadata associated with 65,340 Urdu speech recordings, examining clip duration, sentence length, missing information, duplicate entries, and speaker demographics.

The objective is to understand how dataset composition, metadata quality, and speaker representation influence the suitability of speech datasets for downstream artificial intelligence applications.

---

## Motivation

Modern speech recognition systems rely heavily on the availability of diverse, representative, and high-quality training data.

Languages such as Urdu face challenges related to limited annotated speech resources, incomplete speaker metadata, and uneven demographic representation.

Before developing speech recognition or multilingual AI systems, it is important to understand the underlying characteristics and limitations of the available datasets.

This project explores these challenges through statistical analysis, data preprocessing, and visualization of real-world Urdu speech data.

---

## Dataset

The dataset is sourced from Mozilla Common Voice, an open initiative for collecting multilingual speech data.

| Attribute | Details |
|---|---|
| Dataset | Mozilla Common Voice |
| Language | Urdu |
| Recordings Analyzed | 65,340 |
| Data Type | Speech recordings and associated metadata |
| Analysis Type | Exploratory Data Analysis |
| Year | 2026 |
| Source | [Mozilla Common Voice](https://commonvoice.mozilla.org/) |

### Metadata Attributes

| Attribute | Description |
|---|---|
| `client_id` | Anonymized contributor identifier |
| `path` | Audio recording filename |
| `sentence` | Text associated with the recording |
| `duration` | Audio clip duration |
| `age` | Speaker age category |
| `gender` | Self-reported speaker gender |
| `accents` | Reported speaker accent information |

---

## Project Objectives

- Examine the structure and characteristics of Urdu speech data.
- Identify missing and inconsistent metadata.
- Detect and handle duplicate recording entries.
- Analyze audio clip duration distributions.
- Examine sentence length characteristics.
- Explore speaker age and gender representation.
- Understand demographic imbalances and dataset limitations.
- Develop practical skills in speech dataset preprocessing.

---

## Data Analysis Pipeline

```mermaid
flowchart TD
    A[Mozilla Common Voice Urdu Dataset] --> B[Data Loading]
    B --> C[Initial Data Inspection]
    C --> D[Missing Value Analysis]
    D --> E[Duplicate Detection]
    E --> F[Metadata Cleaning]
    F --> G[Feature Extraction]
    G --> H[Exploratory Data Analysis]
    H --> I[Statistical Visualization]
    I --> J[Dataset Quality Assessment]
```

---

## Data Preprocessing

Real-world speech datasets frequently contain missing values, inconsistent labels, and duplicate entries.

The preprocessing stage focuses on improving metadata consistency before performing statistical analysis.

### 1. Missing Value Analysis

Missing values are examined across relevant metadata attributes, including:

- Speaker identifiers.
- Audio recording paths.
- Sentence transcriptions.
- Speaker age.
- Speaker gender.
- Accent information.

Essential missing fields are handled separately from optional demographic information to avoid unnecessarily discarding usable recordings.

### 2. Duplicate Detection

Duplicate recording entries are identified using audio file paths.

Removing repeated entries helps prevent duplicated observations from influencing statistical distributions.

### 3. Metadata Standardization

Inconsistent categorical labels are standardized to improve the reliability of grouping and demographic analysis.

Missing demographic information is retained as an unknown category where appropriate.

### 4. Feature Extraction

Additional analytical features are derived from existing metadata, including sentence length.

These features support the examination of relationships between textual and speech-related characteristics.

---

## Exploratory Data Analysis

### 1. Audio Clip Duration

Examines the distribution of recording durations to understand the temporal characteristics of the speech dataset.

This analysis is useful for identifying recording variability and understanding potential preprocessing requirements for speech recognition systems.

### 2. Sentence Length

Analyzes the length of Urdu sentence transcriptions associated with the recordings.

Sentence length provides useful context for understanding textual complexity and the variation of speech samples.

### 3. Speaker Age Distribution

Examines the representation of different age groups within the dataset.

Age-related representation is important because speech characteristics can vary across demographic groups.

### 4. Speaker Gender Distribution

Explores the distribution of self-reported gender categories.

The analysis helps identify potential representation imbalances that may influence downstream speech recognition performance.

### 5. Age and Gender-Based Analysis

Examines recording characteristics across combinations of speaker age and gender categories.

Grouped statistical analysis provides additional insight into how speech characteristics vary across demographic categories.

### 6. Missing Metadata

Evaluates the completeness of speaker-related information.

Missing demographic metadata limits the ability to assess dataset diversity and representation accurately.

---

## Analytical Methods

| Method | Application |
|---|---|
| Descriptive statistics | Understanding numerical data characteristics |
| Missing value analysis | Assessing metadata completeness |
| Duplicate detection | Identifying repeated observations |
| Categorical grouping | Analyzing demographic categories |
| Feature extraction | Deriving sentence length |
| Distribution analysis | Examining recording characteristics |
| Data visualization | Communicating patterns and relationships |

---

## Dataset Quality Considerations

The analysis highlights several important considerations when working with real-world speech datasets.

### Metadata Completeness

Incomplete demographic information can limit the reliability of conclusions about speaker diversity.

### Speaker Representation

A large number of recordings does not necessarily guarantee balanced representation across demographic groups.

### Recording Variability

Differences in recording duration and sentence length may influence preprocessing requirements and model training strategies.

### Data Consistency

Duplicate entries and inconsistent categorical labels can distort statistical analysis if not handled appropriately.

These considerations are particularly relevant when preparing datasets for low-resource language speech recognition systems.

---

## Technologies Used

| Technology | Application |
|---|---|
| Python | Data processing and analysis |
| Pandas | Data cleaning, manipulation, and aggregation |
| Matplotlib | Statistical visualization |
| Seaborn | Distribution and categorical visualization |
| Jupyter Notebook | Interactive analysis and documentation |
| Mozilla Common Voice | Speech dataset source |

---

## Getting Started

### Prerequisites

- Python 3
- Jupyter Notebook
- Pandas
- Matplotlib
- Seaborn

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
2. Download the Urdu language dataset.
3. Extract the dataset locally.
4. Update the dataset path in the analysis notebook.

Dataset source:

https://commonvoice.mozilla.org/

### Running the Analysis

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open the project notebook and execute the cells sequentially to reproduce the data preprocessing, statistical analysis, and visualizations.

---

## Key Learning Outcomes

- Working with large-scale real-world speech metadata.
- Identifying and handling missing values.
- Detecting duplicate observations.
- Performing categorical data analysis.
- Extracting analytical features from textual data.
- Visualizing statistical distributions.
- Understanding demographic representation in speech datasets.
- Recognizing data quality challenges in low-resource language AI.

---

## Limitations

- The analysis primarily focuses on speech metadata rather than raw acoustic signals.
- Missing demographic information limits representation analysis.
- Recording-level distributions do not necessarily reflect unique speaker distributions.
- The project does not train or evaluate an automatic speech recognition model.
- Statistical observations depend on the dataset version and preprocessing decisions.

---

## Potential Applications

- Automatic Speech Recognition (ASR).
- Multilingual natural language processing.
- Low-resource language AI research.
- Speech dataset quality assessment.
- Urdu language technology development.
- Demographic representation analysis.
- Speech data preprocessing pipelines.

---

## Future Scope

- Acoustic feature extraction using MFCCs and spectrograms.
- Speaker-level demographic analysis.
- Urdu transcription normalization.
- Phonetic and vocabulary distribution analysis.
- Evaluation of pretrained speech recognition models.
- Fine-tuning multilingual ASR models such as Whisper.
- Comparison of Urdu with other low-resource language datasets.
- Investigation of demographic representation and recognition performance.

---

## Research and Learning Objectives

This project represents an initial exploration of data-centric artificial intelligence, particularly in the context of speech processing and low-resource languages.

The broader objective is to understand how data quality, representation, and preprocessing influence the development of reliable multilingual AI systems.

---

## Academic Context

| | |
|---|---|
| University | FAST-NUCES Islamabad |
| Degree | BS Artificial Intelligence |
| Course | Programming for AI |
| Year | 2026 |
| Domain | Data Science, Speech Processing and Exploratory Data Analysis |

---

## Author

**Muhammad Ibrahim Raja**

BS Artificial Intelligence  
FAST-NUCES Islamabad

[![GitHub](https://img.shields.io/badge/GitHub-m--ibraheem--isb-181717?style=for-the-badge&logo=github)](https://github.com/m-ibraheem-isb)

---

## Acknowledgements

The speech dataset used in this project is provided by Mozilla Common Voice and its community of volunteer contributors.

---

<div align="center">

**Understanding Speech Data — Building Foundations for Multilingual AI.**

</div>
