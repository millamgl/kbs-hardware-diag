"""[INSIEME] Pulizia e campionamento dei dataset reali senza data leakage."""

from pathlib import Path
import pandas as pd

SMART_COLUMNS_MAP = {
    "date": "date",
    "serial_number": "serial_number",
    "smart_5_raw": "reallocated_sectors",
    "smart_183_raw": "runtime_bad_blocks",
    "smart_187_raw": "uncorrectable_errors",
    "smart_197_raw": "pending_sectors",
    "smart_198_raw": "offline_uncorrectable",
    "smart_188_raw": "command_timeout",
    "smart_199_raw": "udma_crc_errors",
    "smart_194_raw": "temperature_c",
    "smart_9_raw": "power_on_hours",
    "smart_12_raw": "power_cycles",
    "smart_193_raw": "load_cycle_count",
    "smart_1_normalized": "read_error_score",
    "smart_7_normalized": "seek_error_score",
    "failure": "failure",
}


def prepare_smart_dataset(
    raw_files: list[str] | None = None,
    output_path: str = "data/processed/server_smart_clean.csv",
    max_per_class: int = 1000,
    random_state: int = 42,
) -> pd.DataFrame:
    if raw_files is None:
        raw_files = [
            "data/raw/model_2017_ST4000DM000.csv",
            "data/raw/model_2018_ST4000DM000.csv",
        ]

    usecols = list(SMART_COLUMNS_MAP.keys())
    frames = []
    for path in raw_files:
        if Path(path).exists():
            print(f"Lettura {path}...")
            df_part = pd.read_csv(path, usecols=usecols)
            frames.append(df_part)

    if not frames:
        raise FileNotFoundError("Nessun CSV BackBlaze trovato in data/raw/.")

    df = pd.concat(frames, ignore_index=True).rename(columns=SMART_COLUMNS_MAP)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.sort_values("date")

    # Identifica i dischi fisici unici che hanno avuto almeno un guasto
    failed_serials = set(df.loc[df["failure"] == 1, "serial_number"].unique())

    # 1 sola fotografia per disco fisico (evita data leakage tra train e test)
    df_failed = (
        df[df["failure"] == 1]
        .drop_duplicates(subset=["serial_number"], keep="last")
        .copy()
    )
    df_healthy = (
        df[~df["serial_number"].isin(failed_serials)]
        .drop_duplicates(subset=["serial_number"], keep="last")
        .copy()
    )

    print(
        f"Dischi fisici unici trovati -> Guasti: {len(df_failed)} | Sani: {len(df_healthy)}"
    )

    # Rimozione righe con valori mancanti nelle feature selezionate
    feature_cols = [
        c for c in SMART_COLUMNS_MAP.values() if c not in {"date", "serial_number", "failure"}
    ]
    df_failed = df_failed.dropna(subset=feature_cols)
    df_healthy = df_healthy.dropna(subset=feature_cols)

    # Campionamento controllato (veloce anche per il reasoner OWL)
    n_fail = min(len(df_failed), max_per_class)
    n_ok = min(len(df_healthy), max_per_class)
    sample_failed = df_failed.sample(n=n_fail, random_state=random_state)
    sample_healthy = df_healthy.sample(n=n_ok, random_state=random_state)

    clean_df = (
        pd.concat([sample_failed, sample_healthy], ignore_index=True)
        .sample(frac=1.0, random_state=random_state)
        .reset_index(drop=True)
    )

    # Non teniamo date e serial_number nelle feature finali di addestramento
    clean_df = clean_df[feature_cols + ["failure"]]

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(out, index=False)

    print(f"\nSalvato dataset pulito in: {out} ({out.stat().st_size / 1024:.1f} KB)")
    print("Distribuzione finale target:", clean_df["failure"].value_counts().to_dict())
    print("\nStatistiche sintetiche (mediana e max) per tarare le soglie OWL/SWRL:")
    summary = clean_df.groupby("failure")[feature_cols].agg(["median", "max"]).T
    print(summary.to_string())

    return clean_df


if __name__ == "__main__":
    prepare_smart_dataset()
