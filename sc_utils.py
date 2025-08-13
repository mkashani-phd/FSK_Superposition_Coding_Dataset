
from typing import Dict, List, Tuple, Optional
import pickle
import pandas as pd
import numpy as np

EXPECTED_SIGNAL_KEYS = {"0.1","0.15","0.2","0.25","0.3","0.35","0.4"}
GROUND_TRUTH_KEYS = {"strong_msg_ground_truth","weak_msg_ground_truth"}

def load_pickle(path: str) -> Dict[str, object]:
    """Load the pickle file and perform very light validation."""
    with open(path, "rb") as f:
        dfs = pickle.load(f)
    if not isinstance(dfs, dict):
        raise ValueError("Top-level object must be a dict with alpha keys and ground truths.")
    return dfs

def list_alphas(dfs: Dict[str, object]) -> List[float]:
    """Return sorted numeric alpha values that exist in the dict."""
    alphas = []
    for k in dfs.keys():
        if k in GROUND_TRUTH_KEYS:
            continue
        try:
            alphas.append(float(k))
        except Exception:
            # ignore non-numeric keys
            pass
    return sorted(alphas)

def get_ground_truths(dfs: Dict[str, object]) -> Tuple[Optional[pd.Series], Optional[pd.Series]]:
    """Return (strong_gt, weak_gt) as pandas Series if present."""
    strong = dfs.get("strong_msg_ground_truth", None)
    weak = dfs.get("weak_msg_ground_truth", None)
    return strong, weak

def _coerce_numeric(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """Coerce listed columns to numeric, setting non-parsable values to NaN."""
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out

def concat_with_alpha(dfs: Dict[str, object]) -> pd.DataFrame:
    """Concatenate all alpha DataFrames into one long DataFrame with a numeric 'alpha' column."""
    frames = []
    for k, v in dfs.items():
        if k in GROUND_TRUTH_KEYS:
            continue
        try:
            alpha = float(k)
        except Exception:
            continue
        if not isinstance(v, pd.DataFrame):
            continue
        df = v.copy()
        df["alpha"] = alpha
        # normalize dtypes
        df = _coerce_numeric(df, ["BER_tag","BER_msg","r0","r1","SNR","sigma_n2","alpha"])
        frames.append(df)
    if not frames:
        raise ValueError("No alpha DataFrames found.")
    big = pd.concat(frames, ignore_index=True)
    return big

def snr_bin(df: pd.DataFrame, bin_width: float = 0.5) -> pd.DataFrame:
    """Add an 'SNR_bin' column by rounding to the nearest bin_width (in dB)."""
    out = df.copy()
    out["SNR_bin"] = (out["SNR"] / bin_width).round() * bin_width
    return out

def summarize_by_alpha_snr(df: pd.DataFrame, bin_width: float = 0.5) -> pd.DataFrame:
    """Group by alpha and SNR_bin and compute mean, median, count for BERs and other fields."""
    dfb = snr_bin(df, bin_width)
    grp = (
        dfb.groupby(["alpha","SNR_bin"])
           .agg(
                n=("BER_msg","size"),
                BER_msg_mean=("BER_msg","mean"),
                BER_tag_mean=("BER_tag","mean"),
                BER_msg_median=("BER_msg","median"),
                BER_tag_median=("BER_tag","median"),
                r0_mean=("r0","mean"),
                r1_mean=("r1","mean"),
                sigma_n2_mean=("sigma_n2","mean"),
            )
           .reset_index()
           .sort_values(["alpha","SNR_bin"])
    )
    return grp

def find_crossover_SNR(summary_df: pd.DataFrame) -> pd.DataFrame:
    """For each alpha, estimate SNR where BER_msg_mean == BER_tag_mean (linear interpolation)."""
    out_rows = []
    for a, sub in summary_df.groupby("alpha"):
        s = sub.dropna(subset=["BER_msg_mean","BER_tag_mean"]).sort_values("SNR_bin")
        if s.empty:
            continue
        diff = s["BER_msg_mean"].values - s["BER_tag_mean"].values
        snr = s["SNR_bin"].values
        # Find sign changes
        for i in range(len(diff)-1):
            if np.isnan(diff[i]) or np.isnan(diff[i+1]):
                continue
            if diff[i] == 0:
                out_rows.append({"alpha": a, "SNR_crossover": snr[i]})
            elif diff[i] * diff[i+1] < 0:
                # linear interpolation
                x0, x1 = snr[i], snr[i+1]
                y0, y1 = diff[i], diff[i+1]
                x_cross = x0 - y0 * (x1 - x0) / (y1 - y0)
                out_rows.append({"alpha": a, "SNR_crossover": x_cross})
                break
    return pd.DataFrame(out_rows)

def configs_overview(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize common fields found inside 'config' if it is dict-like or JSON strings.
    Returns a dataframe of key frequencies across rows.
    """
    cfg = df.get("config")
    if cfg is None:
        return pd.DataFrame()
    def to_dict(x):
        if isinstance(x, dict): 
            return x
        try:
            import json
            return json.loads(x)
        except Exception:
            return None
    cfg_dicts = cfg.map(to_dict)
    # Flatten keys frequency
    key_counts = {}
    for row in cfg_dicts.dropna():
        for k in row.keys():
            key_counts[k] = key_counts.get(k, 0) + 1
    if not key_counts:
        return pd.DataFrame()
    return pd.DataFrame(
        [{"key": k, "count": v} for k, v in sorted(key_counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    )
