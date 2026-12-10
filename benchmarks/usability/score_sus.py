"""Compute System Usability Scale (SUS) scores and summary stats from Google Form CSV."""
from pathlib import Path
import numpy as np
import pandas as pd

CSV_PATH = Path("responses.csv")  # Export from Google Forms -> Download responses (.csv)

# Exact prefixes of the 10 standard Brooke (1996) SUS questions in your Google Form
SUS_PREFIXES = [
    "1. I think that I would like to use this system frequently",
    "2. I found the system unnecessarily complex",
    "3. I thought the system was easy to use",
    "4. I think that I would need the support of a technical person",
    "5. I found the various functions in this system were well integrated",
    "6. I thought there was too much inconsistency in this system",
    "7. I would imagine that most people would learn to use this system very quickly",
    "8. I found the system very cumbersome to use",
    "9. I felt very confident using the system",
    "10. I needed to learn a lot of things before I could get going",
]


def score_sus(df: pd.DataFrame) -> pd.DataFrame:
    # 1. Keep only rows where the user agreed to the informed consent question
    consent_cols = [c for c in df.columns if "consent" in c.lower()]
    if consent_cols:
        df = df[df[consent_cols[0]].astype(str).str.contains("agree", case=False, na=False)].copy()

    # 2. Match the 10 SUS columns in order (1..10)
    sus_cols = []
    for prefix in SUS_PREFIXES:
        matches = [c for c in df.columns if prefix.lower() in c.lower()]
        if len(matches) != 1:
            raise ValueError(f"Expected 1 column matching '{prefix}', found {len(matches)}: {matches}")
        sus_cols.append(matches[0])

    # 3. Convert to numeric; fill any skipped item with neutral 3 (per LAU right-to-skip rule)
    raw = df[sus_cols].apply(pd.to_numeric, errors="coerce")
    n_skipped = int(raw.isna().sum().sum())
    if n_skipped:
        print(f"Note: {n_skipped} skipped SUS item(s) imputed with neutral 3.")
    raw = raw.fillna(3.0)

    # 4. Brooke (1996) scoring: odd items (idx 0,2,4,6,8) -> x - 1; even items (idx 1,3,5,7,9) -> 5 - x
    adjusted = pd.DataFrame(index=raw.index)
    for i, col in enumerate(sus_cols):
        if (i + 1) % 2 == 1:
            adjusted[f"Q{i+1}"] = raw[col] - 1.0
        else:
            adjusted[f"Q{i+1}"] = 5.0 - raw[col]

    df["sus_score"] = adjusted.sum(axis=1) * 2.5
    return df


def main():
    df = pd.read_csv(CSV_PATH)
    scored = score_sus(df)
    scores = scored["sus_score"].to_numpy()

    print(f"\nConsented participants (n): {len(scores)}")
    print(f"Individual SUS scores:      {np.round(scores, 1).tolist()}")
    print(f"Mean SUS score:             {scores.mean():.1f}")
    print(f"SD (sample, ddof=1):        {scores.std(ddof=1):.1f}")
    print(f"Median SUS score:           {np.median(scores):.1f}")
    print(f"Range (min - max):          {scores.min():.1f} - {scores.max():.1f}")

    # Optional breakdown of background & installation questions if present
    for keyword, label in [
        ("programming experience", "Programming background"),
        ("familiar are you with clustering", "Clustering familiarity"),
        ("operating system", "Operating system"),
        ("smooth was installing", "Installation & launch smoothness"),
    ]:
        cols = [c for c in scored.columns if keyword in c.lower()]
        if cols:
            print(f"\n--- {label} ---")
            print(scored[cols[0]].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
