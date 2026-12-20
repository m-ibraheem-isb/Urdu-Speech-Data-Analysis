# %% [markdown]
# Common Voice Urdu Exploratory Data Analysis
# Muhammad Ibrahim Raja
#
# Use the official Urdu archive from Mozilla Data Collective. Set AUDIO_ARCHIVE to
# its location. Alternatively, set DATA_FOLDER to an extracted Urdu folder.
# This notebook analyzes the full validated Urdu subset, not a random audio sample.
# It does not combine train/dev/test with validated.tsv, because they overlap.
# No results are claimed until this notebook has been run on the real files.

# %% [markdown]
# Task 1 - Load the dataset and check missing values
# Drop rows missing a path, sentence or contributor ID. Optional demographic fields
# are filled with Unknown. This removes null entries without deleting clips just
# because a speaker did not provide demographic information. No demographics are guessed.

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from mutagen.mp3 import MP3
import json
import os
import tarfile
import io

plt.style.use('default')
# Look in the project folder and Downloads for this release.
DATA_FOLDER = Path(os.environ.get('COMMON_VOICE_URDU', 'data/ur'))
archive_name = '1789494128299-cv-corpus-27.0-2026-09-11-ur.tar'
candidates = [folder / (archive_name + suffix)
              for folder in (Path.home() / 'Downloads', Path.cwd(), Path.cwd() / 'data')
              for suffix in ('', '.gz')]
# You can also set AUDIO_ARCHIVE directly to your file's full path.
AUDIO_ARCHIVE = Path(os.environ.get('COMMON_VOICE_ARCHIVE', str(next((path for path in candidates if path.is_file()), candidates[0]))))
if not AUDIO_ARCHIVE.is_file() and not (DATA_FOLDER / 'validated.tsv').is_file():
    raise FileNotFoundError('Set AUDIO_ARCHIVE to the Urdu .tar or .tar.gz file, '
                            'or DATA_FOLDER to the folder containing validated.tsv and clips.')
Path('figures').mkdir(exist_ok=True)
Path('results').mkdir(exist_ok=True)
if AUDIO_ARCHIVE.is_file():
    # Read the table without extracting thousands of files.
    with tarfile.open(AUDIO_ARCHIVE, 'r|*') as archive:
        for member in archive:
            if member.name.lstrip('./').endswith('ur/validated.tsv'):
                table_bytes = archive.extractfile(member).read()
                raw = pd.read_csv(io.BytesIO(table_bytes), sep='\t', low_memory=False)
                break
        else:
            raise ValueError('The archive does not contain Urdu validated.tsv.')
else:
    raw = pd.read_csv(DATA_FOLDER / 'validated.tsv', sep='\t', low_memory=False)
print('Original rows and columns:', raw.shape)
print('Original columns:', list(raw.columns))
print('Missing values before cleaning:')
print(raw.isnull().sum())
raw_missing = raw.isnull().sum()
df = raw.dropna(subset=['client_id', 'path', 'sentence']).copy()
df = df[df['sentence'].str.strip() != ''].copy()
df = df.drop_duplicates(subset='path')
df = df.fillna('Unknown')
if 'accents' in df.columns and 'accent' not in df.columns:
    df = df.rename(columns={'accents': 'accent'})
for column in ['age', 'gender', 'accent']:
    if column not in df.columns:
        df[column] = 'Unknown'
    df[column] = df[column].astype(str).str.strip().replace('', 'Unknown')
# Newer Common Voice releases use these gender labels.
df['gender'] = df['gender'].replace({'male_masculine': 'male',
                                    'female_feminine': 'female'})
print('Cleaned rows and columns:', df.shape)
print('Missing values after cleaning:')
print(df.isnull().sum())
print('Random rows:')
print(df[['age', 'gender']].sample(n=min(5, len(df)), random_state=42).to_string(index=False))

# %% [markdown]
# Task 2 - Describe columns and plot demographics
# Counts represent clips, so a person with many recordings contributes many times.
# client_id is an anonymous speaker identifier, not a real name.

# %%
descriptions = {
    'client_id': 'Anonymous contributor ID', 'path': 'Audio filename in clips folder',
    'sentence': 'Text spoken in the recording', 'sentence_id': 'Sentence identifier',
    'up_votes': 'Number of positive validation votes',
    'down_votes': 'Number of negative validation votes',
    'age': 'Self-reported age group', 'gender': 'Self-reported gender',
    'accent': 'Self-reported accent', 'locale': 'Language code, ur for Urdu',
    'segment': 'Dataset segment metadata', 'variant': 'Language variant metadata',
    'sentence_domain': 'Topic or domain of the sentence'
}
for column in df.columns:
    print(column + ': ' + descriptions.get(column, 'Additional release metadata'))
print('Unique contributors:', df['client_id'].nunique())
age_order = ['teens', 'twenties', 'thirties', 'fourties', 'fifties',
             'sixties', 'seventies', 'eighties', 'nineties', 'Unknown']
age_groups = [age for age in age_order if age in df['age'].unique()]
age_groups += [age for age in sorted(df['age'].unique()) if age not in age_groups]
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, column, title in zip(axes, ['gender', 'age', 'accent'],
                             ['Gender distribution', 'Age group distribution', 'Accent distribution']):
    counts = df[column].value_counts()
    if column == 'age':
        counts = counts.reindex(age_groups, fill_value=0)
    if column == 'accent':
        # Keep long Urdu descriptions out of the small subplot labels.
        if len(counts) > 8:
            counts = pd.concat([counts.iloc[:7], pd.Series({'Other accents': counts.iloc[7:].sum()})])
        accent_labels = []
        for i, accent in enumerate(counts.index, start=1):
            label = accent if accent in ['Unknown', 'Other accents'] else 'Accent ' + str(i)
            accent_labels.append(label)
            print(label + ': ' + accent)
        counts.index = accent_labels
    counts.plot.bar(ax=ax, color='skyblue', edgecolor='black')
    ax.set_title(title)
    ax.set_xlabel(column.capitalize())
    ax.set_ylabel('Number of clips')
    ax.tick_params(axis='x', rotation=65)
fig.tight_layout()
fig.savefig('figures/q1_demographics.png', dpi=180)
plt.show()

# %% [markdown]
# Task 3 - Sentence length analysis
# str.len counts Unicode characters, including spaces and punctuation.
# Common Voice's label fourties means ages 40 to 49. Unknown is kept separate.
# A violin plot shows the shape and spread of sentence lengths in each age group.

# %%
df['sentence_length'] = df['sentence'].str.len()
print(df['sentence_length'].describe())
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
length_bins = np.logspace(np.log10(df['sentence_length'].min()),
                         np.log10(df['sentence_length'].max()), 30)
axes[0].hist(df['sentence_length'], bins=length_bins, color='skyblue', edgecolor='black')
axes[0].set_xscale('log')
axes[0].set_title('Sentence length distribution')
axes[0].set_xlabel('Sentence length (characters, log scale)')
axes[0].set_ylabel('Number of clips')
df.groupby('gender')['sentence_length'].mean().plot.bar(ax=axes[1], color='skyblue', edgecolor='black')
df.groupby('age')['sentence_length'].mean().reindex(age_groups).plot.bar(
    ax=axes[2], color='skyblue', edgecolor='black')
for ax, title, label in zip(axes[1:], ['Average length by gender', 'Average length by age'], ['Gender', 'Age group']):
    ax.set_title(title)
    ax.set_xlabel(label)
    ax.set_ylabel('Mean sentence length (characters)')
    ax.tick_params(axis='x', rotation=65)
fig.tight_layout()
fig.savefig('figures/q1_sentence_lengths.png', dpi=180)
plt.show()
# A few very long text entries would hide the normal range on a linear scale.
# Keep every entry and show the violin distribution of log10(length + 1).
groups = [np.log10(df.loc[df['age'] == age, 'sentence_length'].to_numpy() + 1)
          for age in age_groups]
positions = []
violin_groups = []
plt.figure(figsize=(10, 5))
for position, values in enumerate(groups, start=1):
    if len(values) > 1 and np.ptp(values) > 0:
        positions.append(position)
        violin_groups.append(values)
    else:
        plt.scatter([position] * len(values), values, color='black')
if violin_groups:
    parts = plt.violinplot(violin_groups, positions=positions, showmeans=True, showextrema=True)
    for body in parts['bodies']:
        body.set_facecolor('skyblue')
        body.set_edgecolor('black')
        body.set_alpha(1)
plt.xticks(range(1, len(age_groups) + 1), age_groups, rotation=60)
plt.xlabel('Age group')
plt.ylabel('Sentence length log10(characters + 1)')
plt.title('Sentence length distribution by age group')
plt.tight_layout()
plt.savefig('figures/q1_violin.png', dpi=180)
plt.show()

# %% [markdown]
# Task 4 - Read audio durations and remove duration outliers
# Mutagen reads each MP3's audio information. It avoids loading the whole waveform.
# Missing or unreadable files are logged and excluded from audio calculations.
# A missing file is not treated as a zero-second recording.
# The 1 to 10 second filter includes the endpoints and is used for the revised plot.

# %%
durations = {}
audio_errors = []
def read_duration(filename, audio_source):
    try:
        duration = MP3(audio_source).info.length
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError('Invalid duration')
        durations[filename] = duration
    except Exception as error:
        durations[filename] = np.nan
        audio_errors.append({'path': filename, 'error': str(error)})
if AUDIO_ARCHIVE.is_file():
    required_paths = set(df['path'])
    with tarfile.open(AUDIO_ARCHIVE, 'r|*') as archive:
        for member in archive:
            filename = Path(member.name).name
            if filename in required_paths and member.isfile():
                audio_bytes = archive.extractfile(member).read()
                read_duration(filename, io.BytesIO(audio_bytes))
                if len(durations) % 5000 == 0:
                    print('Audio files checked:', len(durations))
                if len(durations) == len(required_paths):
                    break
    for filename in required_paths - set(durations):
        audio_errors.append({'path': filename, 'error': 'Missing from archive'})
else:
    for i, filename in enumerate(df['path']):
        read_duration(filename, DATA_FOLDER / 'clips' / filename)
        if (i + 1) % 5000 == 0:
            print('Audio files checked:', i + 1)
df['duration'] = df['path'].map(durations)
pd.DataFrame(audio_errors, columns=['path', 'error']).to_csv('results/audio_errors.csv', index=False)
audio_df = df.dropna(subset=['duration']).copy()
if len(audio_df) == 0:
    raise ValueError('No audio could be read. Check DATA_FOLDER and the clips folder.')
filtered_audio = audio_df[(audio_df['duration'] >= 1) & (audio_df['duration'] <= 10)]
print('Readable audio files:', len(audio_df))
print('Unreadable or missing files:', len(audio_errors))
print('Duration outliers:', len(audio_df) - len(filtered_audio))
print(audio_df['duration'].describe())
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
axes[0, 0].hist(audio_df['duration'], bins=25, color='skyblue', edgecolor='black')
axes[0, 0].set_title('Original audio duration distribution')
axes[0, 1].hist(filtered_audio['duration'], bins=25, color='skyblue', edgecolor='black')
axes[0, 1].set_title('Revised audio duration distribution')
for ax in axes[0]:
    ax.set_xlabel('Duration (seconds)')
    ax.set_ylabel('Number of clips')
audio_df.groupby('gender')['duration'].mean().plot.bar(ax=axes[1, 0], color='skyblue', edgecolor='black')
audio_df.groupby('age')['duration'].mean().reindex(age_groups).plot.bar(
    ax=axes[1, 1], color='skyblue', edgecolor='black')
for ax, label in zip(axes[1], ['Gender', 'Age group']):
    ax.set_title('Average duration by ' + label.lower())
    ax.set_xlabel(label)
    ax.set_ylabel('Mean audio duration (seconds)')
    ax.tick_params(axis='x', rotation=65)
fig.tight_layout()
fig.savefig('figures/q1_audio_durations.png', dpi=180)
plt.show()

# %% [markdown]
# Task 5 - Compare gender and age groups in one figure
# Sentence means use every cleaned text row. Duration means use readable audio
# before the outlier filter, so filtering does not silently change the comparisons.
# Male and female groups are compared explicitly. Other genders and Unknown were
# retained in the earlier plots. These are clip-weighted means, not speaker means.

# %%
gender_sentence = df.groupby('gender')['sentence_length'].mean().reindex(['male', 'female'])
gender_duration = audio_df.groupby('gender')['duration'].mean().reindex(['male', 'female'])
age_sentence = df.groupby('age')['sentence_length'].mean().reindex(age_groups)
age_duration = audio_df.groupby('age')['duration'].mean().reindex(age_groups)
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for series, ax, title, ylabel, xlabel in [
    (gender_sentence, axes[0, 0], 'Sentence length by gender', 'Characters', 'Gender'),
    (gender_duration, axes[0, 1], 'Audio duration by gender', 'Seconds', 'Gender'),
    (age_sentence, axes[1, 0], 'Sentence length by age', 'Characters', 'Age group'),
    (age_duration, axes[1, 1], 'Audio duration by age', 'Seconds', 'Age group')]:
    if series.notna().any():
        series.plot.bar(ax=ax, color='skyblue', edgecolor='black')
    else:
        ax.text(0.5, 0.5, 'No reported data', ha='center', transform=ax.transAxes)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Mean ' + ylabel.lower())
    ax.tick_params(axis='x', rotation=60)
fig.tight_layout()
fig.savefig('figures/q1_comparisons.png', dpi=180)
plt.show()
print('Male and female comparison:')
print(pd.DataFrame({'mean_sentence_length': gender_sentence, 'mean_duration': gender_duration}))
print('Age comparison:')
print(pd.DataFrame({'mean_sentence_length': age_sentence, 'mean_duration': age_duration}))

# %% [markdown]
# Task 6 - Summarize findings
# Unknown demographics limit demographic conclusions. Repeated speakers and
# repeated sentences mean clips are not independent observations. Group differences
# describe this dataset and do not prove differences in ability or speaking speed.
# If audio_errors.csv is nonempty, the audio analysis is incomplete and must be fixed.

# %%
summary = {
    'original_rows': len(raw), 'original_columns': len(raw.columns),
    'cleaned_rows': len(df), 'unique_speakers': df['client_id'].nunique(),
    'missing_before': {k: int(v) for k, v in raw_missing.items()},
    'gender_counts': {k: int(v) for k, v in df['gender'].value_counts().items()},
    'age_counts': {k: int(v) for k, v in df['age'].value_counts().items()},
    'mean_sentence_length': float(df['sentence_length'].mean()),
    'median_sentence_length': float(df['sentence_length'].median()),
    'max_sentence_length': int(df['sentence_length'].max()),
    'sentences_over_500_characters': int((df['sentence_length'] > 500).sum()),
    'mean_duration': float(audio_df['duration'].mean()),
    'readable_audio': len(audio_df), 'audio_errors': len(audio_errors),
    'duration_outliers': len(audio_df) - len(filtered_audio),
    'gender_sentence_means': gender_sentence.dropna().to_dict(),
    'gender_duration_means': gender_duration.dropna().to_dict(),
    'age_sentence_means': age_sentence.dropna().to_dict(),
    'age_duration_means': age_duration.dropna().to_dict()
}
with open('results/q1_summary.json', 'w') as file:
    json.dump(summary, file, indent=2)
df[['path', 'age', 'gender', 'sentence_length', 'duration']].to_csv(
    'results/urdu_analysis.csv', index=False)
print(f'Cleaned clips: {len(df)}; contributors: {df["client_id"].nunique()}.')
print(f'Mean sentence length: {summary["mean_sentence_length"]:.2f} characters.')
print('Median sentence length:', summary['median_sentence_length'])
print('Longest sentence:', summary['max_sentence_length'], 'characters')
print('Sentences over 500 characters:', summary['sentences_over_500_characters'])
print(f'Mean duration: {summary["mean_duration"]:.2f} seconds.')
print('Largest reported gender group:', df['gender'].value_counts().index[0])
print('Largest age group:', df['age'].value_counts().index[0])
print('Duration outliers removed from revised plot:', summary['duration_outliers'])
print('Check audio_errors.csv before treating audio results as complete.')

# %% [markdown]
# References and additional functions
# Coursework reference: pandas lecture notebook.
# Dataset: https://mozilladatacollective.com/datasets/cmu5x1w3400cyo107st8cgsoq
# Mutagen: https://mutagen.readthedocs.io/en/latest/api/mp3.html
# Matplotlib violinplot: https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.violinplot.html
# str.len counts characters; MP3.info.length reads seconds; violinplot shows
# distribution shapes. These functions are needed for the analysis tasks.
# Python tarfile and io read the downloaded compressed archive without extracting
# all audio files. MP3 durations are still measured from the actual audio bytes.
# Logarithmic sentence plots keep extreme text entries visible without hiding the
# common sentence range. Extreme entries are retained and flagged for review.
