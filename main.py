import os
import os
import numpy as np
import pandas as pd


def create_student_data() -> pd.DataFrame:
    students = ['Lawal', 'Bilal', 'Ayomide', 'Pixel', 'Evoski']
    data = {
        'Name': students,
        'Math': [90, 80, 70, 60, 50],
        'English': [85, 78, 88, 70, 65],
        'Science': [92, 76, 79, 64, 58]
    }
    df = pd.DataFrame(data)
    df['Total'] = df[['Math', 'English', 'Science']].sum(axis=1)
    df['Average'] = df[['Math', 'English', 'Science']].mean(axis=1)
    df['Grade'] = df['Average'].apply(
        lambda score: 'A' if score >= 85 else 'B' if score >= 70 else 'C' if score >= 60 else 'D'
    )
    return df


def introduce_missing_data(df: pd.DataFrame, missing_frac: float = 0.2, seed: int | None = None) -> pd.DataFrame:
    """Return a copy of `df` with missing values introduced in numeric columns.

    missing_frac is the fraction of values per numeric column to set to NaN.
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    numeric_cols = out.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        mask = rng.random(len(out)) < missing_frac
        out.loc[mask, col] = np.nan
    return out


def clean_missing_drop(df: pd.DataFrame) -> pd.DataFrame:
    """Drop any rows containing missing values."""
    return df.dropna()


def clean_missing_fill(df: pd.DataFrame, strategy: str = 'mean') -> pd.DataFrame:
    """Fill missing values in numeric columns using the given strategy: 'mean', 'median', or 'zero'.

    Non-numeric columns are filled with their mode or 'Unknown'.
    """
    out = df.copy()
    num_cols = out.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        if strategy == 'mean':
            fill_val = out[col].mean()
        elif strategy == 'median':
            fill_val = out[col].median()
        elif strategy == 'zero':
            fill_val = 0
        else:
            raise ValueError('Unknown strategy: choose mean, median, or zero')
        out[col] = out[col].fillna(fill_val)

    # Fill non-numeric with mode or 'Unknown'
    obj_cols = out.select_dtypes(exclude=[np.number]).columns
    for col in obj_cols:
        mode_vals = out[col].mode()
        if not mode_vals.empty:
            out[col] = out[col].fillna(mode_vals.iloc[0])
        else:
            out[col] = out[col].fillna('Unknown')
    return out


def recalc_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Recalculate `Total`, `Average`, and `Grade` columns from subject scores."""
    out = df.copy()
    subjects = [c for c in ['Math', 'English', 'Science'] if c in out.columns]
    if subjects:
        out['Total'] = out[subjects].sum(axis=1)
        out['Average'] = out[subjects].mean(axis=1)
        out['Grade'] = out['Average'].apply(
            lambda score: 'A' if score >= 85 else 'B' if score >= 70 else 'C' if score >= 60 else 'D'
        )
    return out


def save_to_csv(df: pd.DataFrame, filename: str) -> None:
    df.to_csv(filename, index=False)


def load_from_csv(filename: str) -> pd.DataFrame:
    if not os.path.exists(filename):
        raise FileNotFoundError(f'CSV file not found: {filename}')
    return pd.read_csv(filename)


def view_data(df: pd.DataFrame, rows: int = 5) -> None:
    print('First rows of the data:')
    print(df.head(rows))
    print()
    print('Last rows of the data:')
    print(df.tail(rows))
    print()
    print('Data info:')
    print(df.info())
    print()


def print_summary(df: pd.DataFrame) -> None:
    print('Student marks summary:')
    print(df)
    print()
    print('Statistics:')
    print(df[['Math', 'English', 'Science', 'Total', 'Average']].describe())
    print()
    print('Top student(s):')
    print(df.loc[df['Average'] == df['Average'].max()])
    print()
    print('Students needing improvement:')
    print(df.loc[df['Average'] < 60])
    print()


def main() -> None:
    print('Student Mark Analysis')
    print('---------------------')

    marks = pd.Series(
        [90, 80, 70, 60, 50],
        index=['Lawal', 'Bilal', 'Ayomide', 'Pixel', 'Evoski']
    )
    print('Marks Series:')
    print(marks)
    print()
    print('Series statistics:')
    print(marks.describe())
    print()

    student_data = create_student_data()
    print('Student DataFrame:')
    print(student_data)
    print()

    csv_file = 'student_marks.csv'
    save_to_csv(student_data, csv_file)
    print(f'Saved DataFrame to {csv_file}')
    print()

    loaded_data = load_from_csv(csv_file)
    print('Loaded DataFrame from CSV:')
    loaded_data = recalc_scores(loaded_data)
    print(loaded_data)
    print()

    # Demonstrate missing-data handling
    print('Introducing missing values (20%) into numeric columns...')
    missing = introduce_missing_data(loaded_data, missing_frac=0.2, seed=42)
    print(missing)
    print()

    print('Cleaning by dropping rows with any missing values:')
    dropped = clean_missing_drop(missing)
    dropped = recalc_scores(dropped)
    print(dropped)
    print()

    print("Cleaning by filling missing values (strategy='mean'):")
    filled_mean = clean_missing_fill(missing, strategy='mean')
    filled_mean = recalc_scores(filled_mean)
    print(filled_mean)
    print()

    view_data(filled_mean)
    print_summary(filled_mean)


if __name__ == '__main__':
    main()

