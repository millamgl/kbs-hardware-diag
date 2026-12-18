"""[INSIEME] Pulizia e campionamento dei 2 dataset reali senza data/target leakage."""

from pathlib import Path
import numpy as np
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
    frames = [pd.read_csv(p, usecols=usecols) for p in raw_files if Path(p).exists()]
    if not frames:
        raise FileNotFoundError("Nessun CSV BackBlaze trovato in data/raw/.")

    df = pd.concat(frames, ignore_index=True).rename(columns=SMART_COLUMNS_MAP)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.sort_values("date")

    # 1 sola fotografia per disco fisico (evita data leakage tra train e test)
    failed_serials = set(df.loc[df["failure"] == 1, "serial_number"].unique())
    df_failed = df[df["failure"] == 1].drop_duplicates(subset=["serial_number"], keep="last")
    df_healthy = df[~df["serial_number"].isin(failed_serials)].drop_duplicates(
        subset=["serial_number"], keep="last"
    )

    feature_cols = [
        c for c in SMART_COLUMNS_MAP.values() if c not in {"date", "serial_number", "failure"}
    ]
    df_failed = df_failed.dropna(subset=feature_cols)
    df_healthy = df_healthy.dropna(subset=feature_cols)

    sample_failed = df_failed.sample(n=min(len(df_failed), max_per_class), random_state=random_state)
    sample_healthy = df_healthy.sample(n=min(len(df_healthy), max_per_class), random_state=random_state)

    clean_df = (
        pd.concat([sample_failed, sample_healthy], ignore_index=True)
        .sample(frac=1.0, random_state=random_state)
        .reset_index(drop=True)[feature_cols + ["failure"]]
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(out, index=False)
    print(f"[Dataset 1] Salvato {out} ({out.stat().st_size / 1024:.1f} KB) | target: {clean_df['failure'].value_counts().to_dict()}")
    return clean_df


def prepare_ai4i_dataset(
    raw_file: str = "data/raw/ai4i_predictive_maintenance.csv",
    output_path: str = "data/processed/machine_telemetry_clean.csv",
    max_healthy: int = 1000,
    random_state: int = 42,
) -> pd.DataFrame:
    if not Path(raw_file).exists():
        raise FileNotFoundError(f"File non trovato: {raw_file}")

    df = pd.read_csv(raw_file)

    # Rimozione duplicati per Product ID (se presenti)
    if "Product ID" in df.columns:
        df = df.drop_duplicates(subset=["Product ID"], keep="last")

    # Mappatura pulita dei soli sensori grezzi (ESCLUSI UDI, Product ID e flag TWF/HDF/PWF/OSF/RNF per evitare target leakage)
    quality_map = {"L": 0, "M": 1, "H": 2}
    clean = pd.DataFrame({
        "quality_tier": df["Type"].map(quality_map),
        "air_temp_c": (df["Air temperature [K]"] - 273.15).round(2),
        "process_temp_c": (df["Process temperature [K]"] - 273.15).round(2),
        "rotational_speed_rpm": df["Rotational speed [rpm]"],
        "torque_nm": df["Torque [Nm]"],
        "tool_wear_min": df["Tool wear [min]"],
        "failure": df["Machine failure"].astype(int),
    }).dropna()

    df_failed = clean[clean["failure"] == 1]
    df_healthy = clean[clean["failure"] == 0]

    sample_healthy = df_healthy.sample(n=min(len(df_healthy), max_healthy), random_state=random_state)
    final_df = (
        pd.concat([df_failed, sample_healthy], ignore_index=True)
        .sample(frac=1.0, random_state=random_state)
        .reset_index(drop=True)
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(out, index=False)

    print(f"\n[Dataset 2] Salvato {out} ({out.stat().st_size / 1024:.1f} KB) | target: {final_df['failure'].value_counts().to_dict()}")

    # Statistiche esplorative (inclusi indicatori fisici calcolati SOLO per tarare le soglie OWL/SWRL)
    diag = final_df.copy()
    diag["temp_diff_c"] = (diag["process_temp_c"] - diag["air_temp_c"]).round(2)
    diag["power_w"] = (diag["torque_nm"] * diag["rotational_speed_rpm"] * 2 * np.pi / 60).round(1)
    diag["wear_torque_product"] = (diag["tool_wear_min"] * diag["torque_nm"]).round(1)

    cols = [
        "air_temp_c", "process_temp_c", "temp_diff_c",
        "rotational_speed_rpm", "torque_nm", "power_w",
        "tool_wear_min", "wear_torque_product",
    ]
    print("\nStatistiche sintetiche Dataset 2 (min, mediana, max) per tarare le soglie OWL/SWRL:")
    print(diag.groupby("failure")[cols].agg(["min", "median", "max"]).T.to_string())
    return final_df


if __name__ == "__main__":
    prepare_smart_dataset()
    prepare_ai4i_dataset()
