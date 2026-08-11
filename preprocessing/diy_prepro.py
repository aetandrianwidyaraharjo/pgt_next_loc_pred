"""
DIY Dataset Preprocessing
Final output for the model .pk files.

Input: data/raw_{dataset_name}/
Output:
    data/{dataset_name}_eps{epsilon}/interim/
    data/{dataset_name}_eps{epsilon}/processed/
"""

import os
import sys
import json
import pickle
import argparse

import yaml
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.preprocessing import OrdinalEncoder
from joblib import Parallel, delayed, parallel_backend

import trackintel as ti


RANDOM_SEED = 42


def _get_time(df):
    """Extract temporal features from timestamps."""
    min_day = pd.to_datetime(df["started_at"].min().date())

    df["started_at"] = df["started_at"].dt.tz_localize(tz=None)
    df["finished_at"] = df["finished_at"].dt.tz_localize(tz=None)

    df["start_day"] = (df["started_at"] - min_day).dt.days
    df["end_day"] = (df["finished_at"] - min_day).dt.days

    df["start_min"] = df["started_at"].dt.hour * 60 + df["started_at"].dt.minute
    df["end_min"] = df["finished_at"].dt.hour * 60 + df["finished_at"].dt.minute
    df.loc[df["end_min"] == 0, "end_min"] = 24 * 60

    df["weekday"] = df["started_at"].dt.weekday

    return df


def enrich_time_info(sp):
    """Add temporal features to staypoints."""
    sp = sp.groupby("user_id", group_keys=False).apply(_get_time)

    sp.drop(columns={"finished_at", "started_at"}, inplace=True)
    sp.sort_values(by=["user_id", "start_day", "start_min"], inplace=True)
    sp = sp.reset_index(drop=True)

    # Convert user_id to integer if it's not already
    if sp["user_id"].dtype == "object" or sp["user_id"].dtype == "string":
        unique_users = sp["user_id"].unique()
        user_mapping = {user: idx for idx, user in enumerate(unique_users)}
        sp["user_id"] = sp["user_id"].map(user_mapping)
    else:
        sp["user_id"] = sp["user_id"].astype(int)

    sp["location_id"] = sp["location_id"].astype(int)

    # Final cleaning, reassign IDs
    sp.index.name = "id"
    sp.reset_index(inplace=True)

    return sp


def load_raw_data(config):
    """Load raw DIY staypoints and valid users."""
    print("\nLoading Raw Data")

    dataset_name = config["dataset"]["name"]
    raw_path = f"data/raw_{dataset_name}"

    print(f"Reading preprocessed staypoints from {raw_path}...")

    sp = ti.read_staypoints_csv(
        f"{raw_path}/3_staypoints_fun_generate_trips.csv",
        columns={"geometry": "geom"},
        index_col="id"
    )

    print(f"Loaded {len(sp):,} staypoints")

    print("Reading valid users...")

    valid_user_df = pd.read_csv(
        f"{raw_path}/10_filter_after_user_quality_DIY_slide_filteres.csv"
    )

    valid_user = valid_user_df["user_id"].values

    print(f"Loaded {len(valid_user):,} valid users")

    sp = sp.loc[sp["user_id"].isin(valid_user)]

    print(f"Staypoints after quality filter: {len(sp):,}")
    print(f"Users after quality filter: {sp['user_id'].nunique():,}")

    sp = sp.loc[sp["is_activity"] == True]

    print(f"Activity staypoints: {len(sp):,}")

    if len(sp) == 0:
        print("\n Error: No valid staypoints found after quality filtering.")
        sys.exit(1)

    return sp, valid_user


def generate_locations(sp, config, interim_dir, epsilon):
    """Generate locations from staypoints using DBSCAN clustering."""
    print("\nGenerating Locations")

    loc_params = config["preprocessing"]["location"]

    print(f"Clustering staypoints with epsilon={epsilon}m...")

    sp, locs = sp.as_staypoints.generate_locations(
        epsilon=epsilon,
        num_samples=loc_params["num_samples"],
        distance_metric=loc_params["distance_metric"],
        agg_level=loc_params["agg_level"],
        n_jobs=-1
    )

    # Filter noise staypoints
    sp = sp.loc[~sp["location_id"].isna()].copy()

    print(f"After filtering non-location staypoints: {len(sp):,}")

    if len(sp) == 0:
        print("\nError: No staypoints remain after location clustering.")
        sys.exit(1)

    # Save locations
    locs = locs[~locs.index.duplicated(keep="first")]
    filtered_locs = locs.loc[locs.index.isin(sp["location_id"].unique())]

    locations_file = os.path.join(interim_dir, f"locations_eps{epsilon}.csv")
    filtered_locs.as_locations.to_csv(locations_file)

    print(f"Saved {len(filtered_locs):,} unique locations to: {locations_file}")

    return sp, filtered_locs


def merge_staypoints(sp, config, interim_dir, epsilon):
    """Merge consecutive staypoints at the same location."""
    print("\nMerging Staypoints")

    merge_params = config["preprocessing"]["staypoint_merging"]

    sp = sp[["user_id", "started_at", "finished_at", "geom", "location_id"]]

    if sp.index.name != "id":
        sp.index.name = "id"

    print(f"Merging consecutive staypoints (max gap: {merge_params['max_time_gap']})...")

    sp_merged = sp.as_staypoints.merge_staypoints(
        triplegs=pd.DataFrame([]),
        max_time_gap=merge_params["max_time_gap"],
        agg={"location_id": "first"}
    )

    print(f"After merging: {len(sp_merged):,} staypoints")

    sp_merged_file = os.path.join(interim_dir, f"staypoints_merged_eps{epsilon}.csv")
    sp_merged.to_csv(sp_merged_file)

    print(f"Saved merged staypoints to: {sp_merged_file}")

    # Recalculate staypoint duration
    sp_merged["duration"] = (
        sp_merged["finished_at"] - sp_merged["started_at"]
    ).dt.total_seconds() // 60

    return sp_merged


def process_temporal_features(sp, interim_dir, epsilon):
    """Add temporal features to staypoints."""
    print("\nEnriching Temporal Features")

    print("Extracting temporal features (day, time, weekday)...")

    sp_time = enrich_time_info(sp)

    print(f"Staypoints with temporal features: {len(sp_time):,}")
    print(f"Users with temporal features: {sp_time['user_id'].nunique():,}")
    print(f"Locations: {sp_time['location_id'].nunique():,}")

    # Save interim dataset
    interim_file = os.path.join(interim_dir, f"intermediate_eps{epsilon}.csv")
    sp_time.to_csv(interim_file, index=False)

    print(f"Saved interim data to: {interim_file}")

    # Save interim statistics
    interim_stats = {
        "epsilon": epsilon,
        "total_staypoints": len(sp_time),
        "total_users": sp_time["user_id"].nunique(),
        "total_locations": sp_time["location_id"].nunique(),
        "staypoints_per_user_mean": len(sp_time) / sp_time["user_id"].nunique(),
        "duration_mean_min": float(sp_time["duration"].mean()),
        "duration_median_min": float(sp_time["duration"].median()),
        "duration_max_min": float(sp_time["duration"].max()),
        "days_tracked_mean": float(sp_time.groupby("user_id")["start_day"].max().mean()),
    }

    interim_stats_file = os.path.join(interim_dir, f"interim_stats_eps{epsilon}.json")

    with open(interim_stats_file, "w") as f:
        json.dump(interim_stats, f, indent=2)

    print(f"Saved interim statistics to: {interim_stats_file}")

    return sp_time


def run_raw_to_interim(config, interim_dir, epsilon):
    """Process raw data into interim dataset."""
    sp, valid_users = load_raw_data(config)

    valid_users_file = os.path.join(interim_dir, f"valid_users_eps{epsilon}.csv")
    pd.DataFrame({"user_id": valid_users}).to_csv(valid_users_file, index=False)

    print(f"Saved valid users to: {valid_users_file}")

    sp, locs = generate_locations(sp, config, interim_dir, epsilon)
    sp_merged = merge_staypoints(sp, config, interim_dir, epsilon)
    sp_time = process_temporal_features(sp_merged, interim_dir, epsilon)

    return sp_time


def split_dataset(totalData, split_ratios):
    """Split dataset into train, val and test per user."""
    totalData = totalData.groupby("user_id", group_keys=False).apply(
        _get_split_days_user,
        split_ratios=split_ratios
    )

    train_data = totalData.loc[totalData["Dataset"] == "train"].copy()
    vali_data = totalData.loc[totalData["Dataset"] == "vali"].copy()
    test_data = totalData.loc[totalData["Dataset"] == "test"].copy()

    train_data.drop(columns={"Dataset"}, inplace=True)
    vali_data.drop(columns={"Dataset"}, inplace=True)
    test_data.drop(columns={"Dataset"}, inplace=True)

    return train_data, vali_data, test_data


def _get_split_days_user(df, split_ratios):
    """Split the dataset according to the tracked day of each user."""
    maxDay = df["start_day"].max()

    train_split = maxDay * split_ratios["train"]
    validation_split = maxDay * (split_ratios["train"] + split_ratios["val"])

    df["Dataset"] = "test"

    df.loc[df["start_day"] < train_split, "Dataset"] = "train"

    df.loc[
        (df["start_day"] >= train_split)
        & (df["start_day"] < validation_split),
        "Dataset"
    ] = "vali"

    return df


def get_valid_sequence(input_df, previous_day=7, min_length=3):
    """Get valid sequence IDs based on previous_day requirement."""
    valid_id = []

    for user in input_df["user_id"].unique():
        df = input_df.loc[input_df["user_id"] == user].copy().reset_index(drop=True)

        min_days = df["start_day"].min()
        df["diff_day"] = df["start_day"] - min_days

        for index, row in df.iterrows():

            # Exclude records without enough previous days
            if row["diff_day"] < previous_day:
                continue

            hist = df.iloc[:index]

            hist = hist.loc[
                hist["start_day"] >= (row["start_day"] - previous_day)
            ]

            if len(hist) < min_length:
                continue

            valid_id.append(row["id"])

    return valid_id


def _get_valid_sequence_user(args):
    """Get valid sequences per user for parallel processing."""
    df, previous_day, valid_ids = args

    df = df.reset_index(drop=True)
    data_single_user = []

    # Get the first tracked day
    min_days = df["start_day"].min()
    df["diff_day"] = df["start_day"] - min_days

    for index, row in df.iterrows():

        # Exclude records without enough previous_day history
        if row["diff_day"] < previous_day:
            continue

        # Get historical records within previous_day window
        hist = df.iloc[:index]

        hist = hist.loc[
            hist["start_day"] >= (row["start_day"] - previous_day)
        ]

        # Target must be valid
        if row["id"] not in valid_ids:
            continue

        data_dict = {}

        # Historical features
        data_dict["X"] = hist["location_id"].values
        data_dict["X_raw"] = hist["location_id_raw"].values
        data_dict["user_X"] = hist["user_id"].values
        data_dict["weekday_X"] = hist["weekday"].values
        data_dict["start_min_X"] = hist["start_min"].values
        data_dict["dur_X"] = hist["duration"].values
        data_dict["diff"] = (
            row["diff_day"] - hist["diff_day"]
        ).astype(int).values

        # Target location
        data_dict["Y"] = int(row["location_id"])
        data_dict["Y_raw"] = int(row["location_id_raw"])

        data_single_user.append(data_dict)

    return data_single_user


def generate_sequences(data, valid_ids, previous_day, split_name):
    """Generate sequences from data using parallel processing."""
    print(f"Processing {split_name} sequences...")

    valid_ids_set = set(valid_ids)

    user_groups = [
        (group.copy(), previous_day, valid_ids_set)
        for _, group in data.groupby("user_id")
    ]

    with parallel_backend("threading", n_jobs=-1):
        valid_user_ls = Parallel()(
            delayed(_get_valid_sequence_user)(args)
            for args in tqdm(user_groups, desc=f"  {split_name}")
        )

    # Flatten list of lists
    valid_records = [
        item
        for sublist in valid_user_ls
        for item in sublist
    ]

    return valid_records


def process_for_previous_day(
    sp,
    split_ratios,
    max_duration,
    previous_day,
    epsilon,
    dataset_name,
    output_base_path,
    min_length=3
):
    """Process data for a specific previous_day value."""
    output_name = f"{dataset_name}_eps{epsilon}_prev{previous_day}"
    processed_path = os.path.join(output_base_path, "processed")

    os.makedirs(processed_path, exist_ok=True)

    print(f"\nProcessing previous_day={previous_day}")

    # Truncate too long duration
    sp_copy = sp.copy()

    sp_copy.loc[
        sp_copy["duration"] > max_duration - 1,
        "duration"
    ] = max_duration - 1

    print("Splitting dataset into train/val/test...")

    train_data, vali_data, test_data = split_dataset(
        sp_copy,
        split_ratios
    )

    print(
        f"Train: {len(train_data):,}, "
        f"Val: {len(vali_data):,}, "
        f"Test: {len(test_data):,}"
    )

    if len(train_data) == 0:
        print(f" Error: Training data is empty for previous_day={previous_day}")
        return None

    print("Encoding location IDs...")

    enc = OrdinalEncoder(
        dtype=np.int64,
        handle_unknown="use_encoded_value",
        unknown_value=-1
    ).fit(
        train_data["location_id"].values.reshape(-1, 1)
    )

    # Add 2:
    # 0 = padding
    # 1 = unseen/OOV location
    # 2+ = known locations
    train_data["location_id"] = (
        enc.transform(train_data["location_id"].values.reshape(-1, 1)).ravel() + 2
    )

    vali_data["location_id"] = (
        enc.transform(vali_data["location_id"].values.reshape(-1, 1)).ravel() + 2
    )

    test_data["location_id"] = (
        enc.transform(test_data["location_id"].values.reshape(-1, 1)).ravel() + 2
    )

    print(f"Max location ID: {train_data['location_id'].max()}")
    print(f"Unique locations in train: {train_data['location_id'].nunique()}")

    print(f"Filtering valid sequences (previous_day={previous_day})...")

    all_ids = sp_copy[["id"]].copy()

    valid_ids = get_valid_sequence(
        train_data,
        previous_day=previous_day,
        min_length=min_length
    )

    valid_ids.extend(
        get_valid_sequence(
            vali_data,
            previous_day=previous_day,
            min_length=min_length
        )
    )

    valid_ids.extend(
        get_valid_sequence(
            test_data,
            previous_day=previous_day,
            min_length=min_length
        )
    )

    all_ids[f"{previous_day}"] = 0

    all_ids.loc[
        all_ids["id"].isin(valid_ids),
        f"{previous_day}"
    ] = 1

    all_ids.set_index("id", inplace=True)

    final_valid_id = (
        all_ids.loc[
            all_ids.sum(axis=1) == all_ids.shape[1]
        ]
        .reset_index()["id"]
        .values
    )

    print(f"Valid staypoints: {len(final_valid_id):,}")

    print("Filtering users with valid sequences in all splits...")

    valid_users_train = train_data.loc[
        train_data["id"].isin(final_valid_id),
        "user_id"
    ].unique()

    valid_users_vali = vali_data.loc[
        vali_data["id"].isin(final_valid_id),
        "user_id"
    ].unique()

    valid_users_test = test_data.loc[
        test_data["id"].isin(final_valid_id),
        "user_id"
    ].unique()

    valid_users = set.intersection(
        set(valid_users_train),
        set(valid_users_vali),
        set(valid_users_test)
    )

    print(f"Valid users (in all splits): {len(valid_users):,}")

    if len(valid_users) == 0:
        print(
            f" Error: No users have valid sequences in all splits "
            f"for previous_day={previous_day}"
        )
        return None

    filtered_sp = sp_copy.loc[
        sp_copy["user_id"].isin(valid_users)
    ].copy()

    # Re-split after filtering users
    train_data, vali_data, test_data = split_dataset(
        filtered_sp,
        split_ratios
    )

    # Save raw location IDs before final encoding
    train_data["location_id_raw"] = train_data["location_id"].copy()
    vali_data["location_id_raw"] = vali_data["location_id"].copy()
    test_data["location_id_raw"] = test_data["location_id"].copy()

    # Re-encode locations using filtered training data
    enc = OrdinalEncoder(
        dtype=np.int64,
        handle_unknown="use_encoded_value",
        unknown_value=-1
    ).fit(
        train_data["location_id"].values.reshape(-1, 1)
    )

    train_data["location_id"] = (
        enc.transform(train_data["location_id"].values.reshape(-1, 1)).ravel() + 2
    )

    vali_data["location_id"] = (
        enc.transform(vali_data["location_id"].values.reshape(-1, 1)).ravel() + 2
    )

    test_data["location_id"] = (
        enc.transform(test_data["location_id"].values.reshape(-1, 1)).ravel() + 2
    )

    # Re-encode user IDs continuously
    user_enc = OrdinalEncoder(dtype=np.int64)

    filtered_sp["user_id"] = (
        user_enc.fit_transform(
            filtered_sp["user_id"].values.reshape(-1, 1)
        ).ravel() + 1
    )

    train_data["user_id"] = (
        user_enc.transform(
            train_data["user_id"].values.reshape(-1, 1)
        ).ravel() + 1
    )

    vali_data["user_id"] = (
        user_enc.transform(
            vali_data["user_id"].values.reshape(-1, 1)
        ).ravel() + 1
    )

    test_data["user_id"] = (
        user_enc.transform(
            test_data["user_id"].values.reshape(-1, 1)
        ).ravel() + 1
    )

    print(f"Final max location ID: {train_data['location_id'].max()}")
    print(f"Final unique locations: {train_data['location_id'].nunique()}")
    print(f"Final user count: {filtered_sp['user_id'].nunique()}")

    # Save valid IDs
    valid_ids_file = os.path.join(
        processed_path,
        f"{output_name}_valid_ids.pk"
    )

    with open(valid_ids_file, "wb") as f:
        pickle.dump(
            final_valid_id,
            f,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    print(f"Saved valid IDs to: {valid_ids_file}")

    # Save filtered dataset
    dataset_file = os.path.join(
        processed_path,
        f"{output_name}_dataset.csv"
    )

    filtered_sp.to_csv(dataset_file, index=False)

    print(f"Saved filtered dataset to: {dataset_file}")

    print("Generating sequences and saving .pk files...")

    train_sequences = generate_sequences(
        train_data,
        final_valid_id,
        previous_day,
        "train"
    )

    print(f"Generated {len(train_sequences):,} train sequences")

    val_sequences = generate_sequences(
        vali_data,
        final_valid_id,
        previous_day,
        "validation"
    )

    print(f"Generated {len(val_sequences):,} validation sequences")

    test_sequences = generate_sequences(
        test_data,
        final_valid_id,
        previous_day,
        "test"
    )

    print(f"Generated {len(test_sequences):,} test sequences")

    # Save sequence pickle files
    train_pk_file = os.path.join(
        processed_path,
        f"{output_name}_train.pk"
    )

    val_pk_file = os.path.join(
        processed_path,
        f"{output_name}_validation.pk"
    )

    test_pk_file = os.path.join(
        processed_path,
        f"{output_name}_test.pk"
    )

    with open(train_pk_file, "wb") as f:
        pickle.dump(
            train_sequences,
            f,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    print(f"Saved train sequences to: {train_pk_file}")

    with open(val_pk_file, "wb") as f:
        pickle.dump(
            val_sequences,
            f,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    print(f"Saved validation sequences to: {val_pk_file}")

    with open(test_pk_file, "wb") as f:
        pickle.dump(
            test_sequences,
            f,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    print(f"Saved test sequences to: {test_pk_file}")

    # Save metadata
    metadata = {
        "dataset_name": dataset_name,
        "output_dataset_name": output_name,
        "epsilon": epsilon,
        "previous_day": previous_day,
        "total_user_num": int(train_data["user_id"].max() + 1),
        "total_loc_num": int(train_data["location_id"].max() + 1),
        "unique_users": int(train_data["user_id"].nunique()),
        "unique_locations": int(train_data["location_id"].nunique()),
        "total_staypoints": int(len(filtered_sp)),
        "valid_staypoints": int(len(final_valid_id)),
        "train_staypoints": int(len(train_data)),
        "val_staypoints": int(len(vali_data)),
        "test_staypoints": int(len(test_data)),
        "train_sequences": len(train_sequences),
        "val_sequences": len(val_sequences),
        "test_sequences": len(test_sequences),
        "total_sequences": (
            len(train_sequences)
            + len(val_sequences)
            + len(test_sequences)
        ),
        "split_ratios": split_ratios,
        "max_duration_minutes": max_duration,
    }

    metadata_file = os.path.join(
        processed_path,
        f"{output_name}_metadata.json"
    )

    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(
            metadata,
            f,
            ensure_ascii=False,
            indent=2
        )

    print(f"Saved metadata to: {metadata_file}")

    return metadata


def main():
    parser = argparse.ArgumentParser(
        description="DIY Dataset Preprocessing - Raw to Processed"
    )

    parser.add_argument(
        "--config",
        type=str,
        default="config/diy.yaml",
        help="Path to dataset configuration file"
    )

    args = parser.parse_args()

    # Load configuration
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Set random seed
    np.random.seed(config.get("random_seed", RANDOM_SEED))

    dataset_name = config["dataset"]["name"]
    epsilon = config["dataset"]["epsilon"]
    previous_day_list = config["dataset"]["previous_day"]

    # Ensure previous_day is a list
    if not isinstance(previous_day_list, list):
        previous_day_list = [previous_day_list]

    split_ratios = config["preprocessing"]["split"]
    max_duration = config["preprocessing"].get("max_duration", 2880)
    min_length = config["preprocessing"].get("min_sequence_length", 3)

    # Paths
    raw_path = f"data/raw_{dataset_name}"
    output_folder = f"{dataset_name}_eps{epsilon}"
    output_base_path = os.path.join("data", output_folder)
    interim_dir = os.path.join(output_base_path, "interim")
    processed_dir = os.path.join(output_base_path, "processed")

    os.makedirs(interim_dir, exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)

    print("DIY Dataset Preprocessing")
    print(f"Dataset: {dataset_name}")
    print(f"Epsilon: {epsilon}")
    print(f"Previous days: {previous_day_list}")
    print(f"Random seed: {config.get('random_seed', RANDOM_SEED)}")
    print(f"Raw data: {raw_path}")
    print(f"Interim output: {interim_dir}")
    print(f"Processed output: {processed_dir}")

    # Raw -> Interim
    # The resulting dataframe is passed directly to processing.
    # The interim CSV is still saved as a checkpoint.
    sp = run_raw_to_interim(
        config,
        interim_dir,
        epsilon
    )

    all_metadata = {}

    # Interim -> Processed
    for previous_day in previous_day_list:
        metadata = process_for_previous_day(
            sp,
            split_ratios,
            max_duration,
            previous_day,
            epsilon,
            dataset_name,
            output_base_path,
            min_length
        )

        if metadata is not None:
            all_metadata[previous_day] = metadata

    print("\nPreprocessing Complete")
    print(f"Interim folder: {interim_dir}")
    print(f"Processed folder: {processed_dir}")

    for previous_day, meta in all_metadata.items():
        print(f"\nprevious_day={previous_day}")
        print(
            f"Train: {meta['train_sequences']:,}, "
            f"Val: {meta['val_sequences']:,}, "
            f"Test: {meta['test_sequences']:,}"
        )
        print(
            f"Users: {meta['unique_users']:,}, "
            f"Locations: {meta['unique_locations']:,}"
        )


if __name__ == "__main__":
    main()