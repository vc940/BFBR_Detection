import polars as pl
import numpy as np
from sklearn.preprocessing import LabelEncoder
from utils import remove_gravity_from_acc, compute_angular_acceleration


def load_and_preprocess_data(demographics_path, train_data_path):

    print("--- Starting Data Loading and Preprocessing with Polars ---")

    # Load initial data
    demographics = pl.read_csv(demographics_path)
    data = pl.read_csv(train_data_path)
    print(f"Loaded demographics data with shape: {demographics.shape}")
    print(f"Loaded training data with shape: {data.shape}")

    # Merge dataframes
    data = data.join(demographics, on="subject", how="left")
    print(f"Shape after merging with demographics: {data.shape}")

    drop_subs = ["SUBJ_045235", "SUBJ_019262"]
    data = data.filter(~pl.col("subject").is_in(drop_subs))

    # Correct sensor data based on handedness using Polars expressions
    print("Correcting sensor data based on handedness...")
    mask = pl.col("handedness") == 0
    
    # Swap thermal sensor data
    data = data.with_columns([
        pl.when(mask).then(pl.col("thm_5")).otherwise(pl.col("thm_3")).alias("thm_3_new"),
        pl.when(mask).then(pl.col("thm_3")).otherwise(pl.col("thm_5")).alias("thm_5_new"),
    ]).drop(["thm_3", "thm_5"]).rename({"thm_3_new": "thm_3", "thm_5_new": "thm_5"})

    # Swap ToF sensor data
    tof5_cols = [f"tof_5_v{i}" for i in range(64)]
    tof3_cols = [f"tof_3_v{i}" for i in range(64)]
    for col3, col5 in zip(tof3_cols, tof5_cols):
        data = data.with_columns([
            pl.when(mask).then(pl.col(col5)).otherwise(pl.col(col3)).alias(f"{col3}_new"),
            pl.when(mask).then(pl.col(col3)).otherwise(pl.col(col5)).alias(f"{col5}_new"),
        ]).drop([col3, col5]).rename({f"{col3}_new": col3, f"{col5}_new": col5})

    # Negate acceleration and rotation
    data = data.with_columns([
        pl.when(mask).then(-pl.col("acc_x")).otherwise(pl.col("acc_x")).alias("acc_x"),
        pl.when(mask).then(-pl.col("rot_x")).otherwise(pl.col("rot_x")).alias("rot_x"),
    ])

    # --- Feature Engineering ---
    print("Starting feature engineering...")

    # Fill NaNs in quaternion columns
    quat_cols = ["rot_x", "rot_y", "rot_z"]
    data = data.with_columns(pl.col(quat_cols).fill_null(0.0))
    data = data.with_columns(pl.col(["rot_w"]).fill_null(1.0))

    # Vectorized quaternion to Euler angle conversion
    print("Converting quaternions to Euler angles...")
    x = pl.col("rot_x")
    y = pl.col("rot_y")
    z = pl.col("rot_z")
    w = pl.col("rot_w")

    data = data.with_columns([
        pl.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)).alias("roll"),
        (2 * (w * y - z * x)).clip(-1.0, 1.0).arcsin().alias("pitch"),
        pl.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)).alias("yaw"),
    ])

    # Remove gravity from acceleration
    print("Removing gravity from acceleration data...")
    linear_acc = remove_gravity_from_acc(data, data)
    linearacc = pl.DataFrame(linear_acc, schema=["accx", "accy", "accz"])
    data = pl.concat([data, linearacc], how="horizontal")

    # Compute angular acceleration
    print("Computing angular acceleration...")
    data = compute_angular_acceleration(data)

    # Encode labels
    le = LabelEncoder()
    data = data.with_columns(pl.Series("gesture_encoded", le.fit_transform(data["gesture"])))
    print(f"Encoded {len(le.classes_)} gesture classes.")

    # Remove sequences with all NaN ToF sensor data
    print("Removing sequences with all NaN ToF sensor data...")
    tof_cols = [f"tof_{i}_v{j}" for i in range(1, 6) for j in range(64)]
    sequences_to_keep = data.group_by("sequence_id").agg(
        pl.any_horizontal([pl.col(c).is_not_null() for c in tof_cols]).any().alias("has_data")
    ).filter(pl.col("has_data")).select("sequence_id")
    data = data.join(sequences_to_keep, on="sequence_id")
    data = data.fill_null(0)
    print(f"Shape after removing NaN sequences and filling remaining NaNs: {data.shape}")

    print("Computing gradient features...")
    grad_features = ["alphax", "alphay", "alphaz", "gradt1", "gradt2", "gradt4", "gradt5"]
    featurestotake = ["gx", "gy", "gz", "thm_1", "thm_2", "thm_4", "thm_5"]

    def compute_gradients(group_df):
        values = group_df.select(featurestotake).to_numpy()
        grads = np.gradient(values, axis=1)
        return pl.DataFrame(grads, schema=grad_features)

    grad_data = data.group_by("sequence_id", maintain_order=True).map_groups(compute_gradients)
    data = pl.concat([data, grad_data], how="horizontal")
    suben = LabelEncoder()
    suben.fit(data["subject"].to_list())

    # transform and assign back
    data = data.with_columns(
        pl.Series("subject", suben.transform(data["subject"].to_list()))
    )

    # get unique subject values corresponding to sequence_id
    subjects = (
        data.select(["sequence_id", "subject"])
            .unique(subset=["sequence_id", "subject"])
            .select("subject")
            .to_numpy()
            .flatten()
    )

    print("--- Data Preprocessing Complete ---")
    return data, le, subjects