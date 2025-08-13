
#!/usr/bin/env python3
"""
Analyze Real-World Superposition Coding (SC) Dataset

Usage:
  python analyze_sc_dataset.py --data SC_df.pkl --outdir outputs

This script:
  1) Loads the pickle dict (alpha-keyed DataFrames + ground truths)
  2) Concatenates DataFrames with an 'alpha' column
  3) Produces grouped summaries by alpha and SNR bins
  4) Finds per-alpha BER crossover SNRs (where BER_msg ~= BER_tag)
  5) Saves CSV summaries and PNG plots

Note: This script does not ship the dataset. Place your SC_df.pkl alongside or pass --data.
"""
import argparse
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sc_utils import load_pickle, list_alphas, get_ground_truths, concat_with_alpha, summarize_by_alpha_snr, find_crossover_SNR, configs_overview

def ensure_out(outdir: str):
    os.makedirs(outdir, exist_ok=True)

def plot_ber_curves(summary_df: pd.DataFrame, outdir: str):
    """Plot BER_msg_mean and BER_tag_mean vs SNR for each alpha on separate figures."""
    alphas = sorted(summary_df["alpha"].unique())
    for a in alphas:
        sub = summary_df[summary_df["alpha"] == a]
        if sub.empty: 
            continue
        # BER_msg
        plt.figure()
        plt.plot(sub["SNR_bin"], sub["BER_msg_mean"], marker="o", label="BER_msg_mean")
        plt.xlabel("SNR (dB)")
        plt.ylabel("BER_msg_mean")
        plt.title(f"Message BER vs SNR (alpha={a})")
        plt.grid(True, which="both", linestyle=":")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"ber_msg_vs_snr_alpha_{a}.png"), dpi=200)
        plt.close()

        # BER_tag
        plt.figure()
        plt.plot(sub["SNR_bin"], sub["BER_tag_mean"], marker="o", label="BER_tag_mean")
        plt.xlabel("SNR (dB)")
        plt.ylabel("BER_tag_mean")
        plt.title(f"Tag BER vs SNR (alpha={a})")
        plt.grid(True, which="both", linestyle=":")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"ber_tag_vs_snr_alpha_{a}.png"), dpi=200)
        plt.close()

def plot_scatter_r0_r1(df: pd.DataFrame, outdir: str, sample: int = 50000):
    """Quick look at r0/r1 constellation-like scatter for a random sample (per alpha)."""
    rng = np.random.default_rng(0)
    alphas = sorted(df["alpha"].dropna().unique())
    for a in alphas:
        sub = df[df["alpha"] == a][["r0","r1"]].dropna()
        if sub.empty: continue
        if len(sub) > sample:
            idx = rng.choice(len(sub), size=sample, replace=False)
            sub = sub.iloc[idx]
        plt.figure()
        plt.scatter(sub["r0"], sub["r1"], s=2, alpha=0.5)
        plt.xlabel("r0")
        plt.ylabel("r1")
        plt.title(f"r0 vs r1 scatter (alpha={a})")
        plt.grid(True, linestyle=":")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"scatter_r0_r1_alpha_{a}.png"), dpi=200)
        plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to SC_df.pkl")
    ap.add_argument("--outdir", default="outputs", help="Directory to write CSVs and PNGs")
    ap.add_argument("--snr_bin", type=float, default=0.5, help="SNR bin width in dB for summaries")
    args = ap.parse_args()

    ensure_out(args.outdir)

    # Load
    dfs = load_pickle(args.data)
    alphas = list_alphas(dfs)
    strong_gt, weak_gt = get_ground_truths(dfs)

    # Concatenate and summarize
    big = concat_with_alpha(dfs)
    summary = summarize_by_alpha_snr(big, bin_width=args.snr_bin)
    crossover = find_crossover_SNR(summary)
    cfg_over = configs_overview(big)

    # Save tables
    big.to_parquet(os.path.join(args.outdir, "all_samples.parquet"))
    summary.to_csv(os.path.join(args.outdir, "summary_by_alpha_snr.csv"), index=False)
    crossover.to_csv(os.path.join(args.outdir, "crossover_snrs.csv"), index=False)
    if not cfg_over.empty:
        cfg_over.to_csv(os.path.join(args.outdir, "config_keys_overview.csv"), index=False)

    # Plots
    plot_ber_curves(summary, args.outdir)
    plot_scatter_r0_r1(big, args.outdir)

    # Ground-truth dump (if provided)
    if isinstance(strong_gt, pd.Series):
        strong_gt.to_csv(os.path.join(args.outdir, "strong_msg_ground_truth.csv"), index=False)
    if isinstance(weak_gt, pd.Series):
        weak_gt.to_csv(os.path.join(args.outdir, "weak_msg_ground_truth.csv"), index=False)

    # Console report
    print("=== SC Dataset Report ===")
    print(f"Found alphas: {alphas}")
    print(f"Total rows: {len(big):,}")
    print(f"Rows per alpha: {big.groupby('alpha').size().to_dict()}")
    print("\nSaved:")
    print(f"- {os.path.join(args.outdir, 'all_samples.parquet')}")
    print(f"- {os.path.join(args.outdir, 'summary_by_alpha_snr.csv')}")
    print(f"- {os.path.join(args.outdir, 'crossover_snrs.csv')}")
    if not cfg_over.empty:
        print(f"- {os.path.join(args.outdir, 'config_keys_overview.csv')}")
    print("Plots saved in outputs/: BER vs SNR per alpha (msg/tag) and r0-r1 scatter per alpha.")

if __name__ == "__main__":
    main()
