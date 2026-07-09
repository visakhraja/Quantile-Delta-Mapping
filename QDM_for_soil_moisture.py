"""
monthly_multiplicative_qdm.py
==============================
Monthly multiplicative Quantile Delta Mapping (QDM) for satellite soil moisture bias correction.

Reference
---------
Cannon, A. J., Sobie, S. R., & Murdock, T. Q. (2015).
Bias correction of GCM precipitation by quantile mapping: How well
do methods preserve changes in quantiles and extremes?
Journal of Climate, 28(17), 6938–6959.
https://doi.org/10.1175/JCLI-D-14-00754.1

Method
------
Monthly multiplicative QDM corrects the source product (e.g. AMSR-E/2)
toward a target climatology (e.g. SMAP L3 or a land surface model
open-loop) while preserving the relative temporal anomaly structure
of the source.

For each calendar month m and each grid cell:

    p         = F_{src,m}(obs)                  # quantile rank in source CDF
    delta     = F_{tgt,m}^{-1}(p)               # target value at that quantile
              / F_{src,m}^{-1}(p)               # source value at that quantile
    corrected = obs × delta                     # scale, do not replace

Because QDM scales by the ratio rather than replacing the value, it
preserves the sign and relative magnitude of temporal anomalies —
i.e. a dry anomaly stays a dry anomaly after correction.

Why multiplicative (not additive)?
-----------------------------------
Soil moisture is bounded in [0, 1] m³/m³. Additive correction can
produce physically impossible negative values. Multiplicative
correction keeps the corrected values positive and bounded.

Usage
-----
See the example at the bottom of this file or the companion
Jupyter notebook (monthly_multiplicative_qdm_demo.ipynb).

Inputs
------
source   : xr.DataArray (time, y, x) — satellite SM to be corrected
target   : xr.DataArray (time, y, x) — reference climatology
           (must share the same spatial grid as source)

Optional parameters
-------------------
n_quantiles : int   — number of quantile levels for CDF estimation (default 200)
min_obs     : int   — minimum valid observations per pixel per month (default 100)
clip        : tuple — physical bounds after correction (default (0.001, 0.95))
mask        : np.ndarray (y, x) bool — spatial mask (True = correct this pixel)

Output
------
xr.DataArray — bias-corrected source, same shape and coordinates as input

Requirements
------------
numpy >= 1.24
xarray >= 2023.1
pandas >= 2.0
scipy >= 1.10

Author
------
Visakh Sivaprasad (v.sivaprasad@fz-juelich.de)
Forschungszentrum Jülich, IBG-3 Agrosphere
"""

import numpy as np
import xarray as xr
import pandas as pd
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


# =============================================================================
# QDM FUNCTION
# =============================================================================

def monthly_multiplicative_qdm(
    source,
    target,
    n_quantiles=200,
    min_obs=100,
    clip=(0.001, 0.95),
    mask=None,
    verbose=True
):
    """
    Apply monthly multiplicative QDM: source → target.

    For each calendar month, builds per-pixel empirical CDFs from all
    available data in both source and target, then scales each source
    observation by the ratio of target-to-source at the same quantile rank.

    Parameters
    ----------
    source : xr.DataArray, shape (time, y, x)
        Satellite SM observations to be corrected. Must be loaded into
        memory before calling (call .load() or .compute() on dask arrays).
    target : xr.DataArray, shape (time, y, x)
        Reference dataset defining the target climatology. Must be on the
        same spatial grid as source. Does not need to share time axis
        with source; only calendar month is used for CDF matching.
    n_quantiles : int
        Number of quantile levels for CDF estimation. Higher = smoother
        correction but slower. Default 200 is sufficient for daily data
        over multi-year periods.
    min_obs : int
        Minimum number of valid (non-NaN) observations required per pixel
        per calendar month in both source and target to apply correction.
        Pixels with fewer observations are left uncorrected (NaN preserved).
    clip : tuple of (float, float)
        Physical lower and upper bounds for corrected values in m³/m³.
        Applied after QDM correction. Default (0.001, 0.95) avoids
        unphysical zero or saturated values.
    mask : np.ndarray of bool, shape (y, x), optional
        Spatial mask. If provided, only pixels where mask=True are
        corrected. Unmasked pixels retain their original source values.
        If None, all pixels with sufficient data are corrected.
    verbose : bool
        If True, print progress for each calendar month.

    Returns
    -------
    xr.DataArray
        Bias-corrected source DataArray. Same shape, dimensions, and
        coordinates as the input source. Includes provenance attributes.

    Notes
    -----
    The function loops over 12 calendar months (outer) and over timesteps
    within each month (inner). Pixel-level operations are vectorised with
    NumPy, so performance is acceptable for large spatial domains
    (e.g. 432 × 444 grid at ~25 km resolution over Europe).

    For very large domains or many years of data, consider pre-loading
    both source and target into memory before calling this function.
    """
    # ── Input checks ──────────────────────────────────────────────────────────
    if not isinstance(source, xr.DataArray):
        raise TypeError("source must be an xr.DataArray")
    if not isinstance(target, xr.DataArray):
        raise TypeError("target must be an xr.DataArray")
    if source.shape[1:] != target.shape[1:]:
        raise ValueError(
            f"source and target must share spatial dimensions. "
            f"Got source {source.shape} vs target {target.shape}"
        )

    percentiles = np.linspace(1, 99, n_quantiles)

    # ── Extract numpy arrays ───────────────────────────────────────────────────
    src_vals  = np.array(source.values, dtype=np.float64)   # (T_src, Y, X)
    tgt_vals  = np.array(target.values, dtype=np.float64)   # (T_tgt, Y, X)
    src_times = pd.DatetimeIndex(source.time.values)
    tgt_times = pd.DatetimeIndex(target.time.values)

    corrected = src_vals.copy()

    # ── Monthly loop ───────────────────────────────────────────────────────────
    for m in range(1, 13):
        src_idx = np.where(src_times.month == m)[0]
        tgt_idx = np.where(tgt_times.month == m)[0]

        if len(src_idx) == 0 or len(tgt_idx) == 0:
            if verbose:
                print(f"  Month {m:02d}: no data, skipping")
            continue

        src_m = src_vals[src_idx]   # (n_src_month, Y, X)
        tgt_m = tgt_vals[tgt_idx]   # (n_tgt_month, Y, X)

        # ── Pixel validity check ───────────────────────────────────────────────
        src_vc = np.sum(np.isfinite(src_m), axis=0)   # (Y, X)
        tgt_vc = np.sum(np.isfinite(tgt_m), axis=0)   # (Y, X)
        enough = (src_vc >= min_obs) & (tgt_vc >= min_obs)

        if mask is not None:
            enough = enough & mask

        iv, jv = np.where(enough)
        n_valid = len(iv)

        if n_valid == 0:
            if verbose:
                print(f"  Month {m:02d}: 0 valid pixels (min_obs={min_obs}), skipping")
            continue

        src_pix = src_m[:, iv, jv]   # (n_src_month, n_valid)
        tgt_pix = tgt_m[:, iv, jv]   # (n_tgt_month, n_valid)

        # ── Per-pixel empirical CDFs ───────────────────────────────────────────
        # src_q[k, q] = q-th percentile of source at pixel k
        # tgt_q[k, q] = q-th percentile of target at pixel k
        src_q = np.nanpercentile(src_pix, percentiles, axis=0).T  # (n_valid, n_q)
        tgt_q = np.nanpercentile(tgt_pix, percentiles, axis=0).T  # (n_valid, n_q)

        # ── Timestep loop (vectorised over pixels) ─────────────────────────────
        for t_global in src_idx:
            v = corrected[t_global, iv, jv]   # (n_valid,)
            fin = np.isfinite(v)
            if not fin.any():
                continue

            # Quantile rank of each observation in its pixel's source CDF
            # rank_hi[k] = number of CDF bins with value <= v[k]
            rank_hi = np.clip(
                np.sum(src_q <= v[:, None], axis=1),  # (n_valid,) int
                1,
                n_quantiles - 1
            )
            rank_lo = rank_hi - 1
            k_idx   = np.arange(n_valid)

            # Linear interpolation bracket values
            src_lo = src_q[k_idx, rank_lo]
            src_hi = src_q[k_idx, rank_hi]
            tgt_lo = tgt_q[k_idx, rank_lo]
            tgt_hi = tgt_q[k_idx, rank_hi]

            # Interpolation weight within the bracket
            denom = src_hi - src_lo
            w = np.clip(
                np.where(denom > 1e-10, (v - src_lo) / denom, 0.5),
                0.0, 1.0
            )

            # Interpolated source and target values at quantile p
            src_at_p = src_lo + w * (src_hi - src_lo)   # F_src^{-1}(p)
            tgt_at_p = tgt_lo + w * (tgt_hi - tgt_lo)   # F_tgt^{-1}(p)

            # Multiplicative delta: avoid division by near-zero source values
            delta = np.where(src_at_p > 1e-6, tgt_at_p / src_at_p, 1.0)

            # Apply correction and clip to physical bounds
            corr_vals = np.where(
                fin,
                np.clip(v * delta, clip[0], clip[1]),
                np.nan
            )
            corrected[t_global, iv, jv] = corr_vals

        if verbose:
            print(f"  Month {m:02d}: {n_valid} valid pixels, "
                  f"{len(src_idx)} source timesteps corrected")

    # ── Return as DataArray with provenance attributes ─────────────────────────
    return xr.DataArray(
        corrected.astype(np.float32),
        dims=source.dims,
        coords=source.coords,
        attrs={
            **source.attrs,
            'bias_correction_method': 'monthly_multiplicative_QDM',
            'reference': ('Cannon et al. 2015, J. Climate, '
                          'doi:10.1175/JCLI-D-14-00754.1'),
            'formula': 'corrected = obs * (F_target(p) / F_source(p))',
            'n_quantiles': n_quantiles,
            'min_obs_per_pixel_per_month': min_obs,
            'physical_clip_m3m3': str(clip),
        }
    )


# =============================================================================
# VALIDATION UTILITIES
# =============================================================================

def compute_innovation_stats(corrected, target, label=''):
    """
    Compute and print innovation statistics (corrected - target).

    For QDM scaled to a given target, the domain-mean innovation should
    be close to zero if the correction is well-calibrated.

    Parameters
    ----------
    corrected : xr.DataArray — bias-corrected source
    target    : xr.DataArray — reference target (same grid, aligned in time)
    label     : str          — label for printing
    """
    innov = (corrected - target).values
    innov_flat = innov[np.isfinite(innov)]

    print(f"\nInnovation statistics ({label}):")
    print(f"  Mean     = {innov_flat.mean():.5f}  (well-calibrated QDM: ~0)")
    print(f"  Std      = {innov_flat.std():.5f}")
    print(f"  Skewness = {stats.skew(innov_flat):.4f}  (symmetric: ~0)")
    return innov_flat


def plot_qq_check(source, corrected, target, months=(1, 4, 7), title=''):
    """
    QQ-plot to verify distribution matching after QDM correction.

    Plots source vs target quantiles (should show bias) and
    corrected vs target quantiles (should lie on 1:1 line).

    Parameters
    ----------
    source    : xr.DataArray — original uncorrected source
    corrected : xr.DataArray — QDM-corrected source
    target    : xr.DataArray — reference target
    months    : tuple of int — calendar months to check (default Jan, Apr, Jul)
    title     : str          — plot title prefix
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available for QQ plot")
        return

    src_times  = pd.DatetimeIndex(source.time.values)
    tgt_times  = pd.DatetimeIndex(target.time.values)
    corr_times = pd.DatetimeIndex(corrected.time.values)

    month_names = {1:'January', 2:'February', 3:'March', 4:'April',
                   5:'May', 6:'June', 7:'July', 8:'August',
                   9:'September', 10:'October', 11:'November', 12:'December'}

    fig, axes = plt.subplots(1, len(months), figsize=(5 * len(months), 5))
    if len(months) == 1:
        axes = [axes]

    pcts = np.linspace(5, 95, 50)

    for ax, m in zip(axes, months):
        src_v  = source.values[src_times.month == m].flatten()
        tgt_v  = target.values[tgt_times.month == m].flatten()
        corr_v = corrected.values[corr_times.month == m].flatten()

        src_v  = src_v[np.isfinite(src_v)]
        tgt_v  = tgt_v[np.isfinite(tgt_v)]
        corr_v = corr_v[np.isfinite(corr_v)]

        qs_src  = np.percentile(src_v,  pcts)
        qs_tgt  = np.percentile(tgt_v,  pcts)
        qs_corr = np.percentile(corr_v, pcts)

        ax.plot(qs_tgt, qs_src,  'o', ms=3, color='gray',
                label='Original source', alpha=0.7)
        ax.plot(qs_tgt, qs_corr, 'o', ms=3, color='steelblue',
                label='QDM corrected', alpha=0.7)
        lim = [min(qs_tgt.min(), qs_corr.min()),
               max(qs_tgt.max(), qs_corr.max())]
        ax.plot(lim, lim, 'k--', lw=1, label='1:1 line')
        ax.set_xlabel('Target quantiles (m³/m³)')
        ax.set_ylabel('Source quantiles (m³/m³)')
        ax.set_title(month_names.get(m, f'Month {m}'))
        ax.legend(fontsize=8)

    plt.suptitle(
        f'{title} QQ-plot: corrected should lie on 1:1 line',
        fontsize=11
    )
    plt.tight_layout()
    plt.show()


# =============================================================================
# EXAMPLE USAGE
# =============================================================================

if __name__ == '__main__':
    """
    Minimal self-contained example with synthetic data.
    Replace with your actual file paths to run on real data.

    Scenario: correct AMSR-E/2 soil moisture (wet-biased C-band) toward
    a target climatology (e.g. SMAP L3 or model open loop).
    """

    print("=" * 60)
    print("Monthly Multiplicative QDM — Example with Synthetic Data")
    print("=" * 60)

    # ── Generate synthetic source and target (replace with real data) ──────────
    np.random.seed(42)
    times_src = pd.date_range('2003-01-01', '2023-12-31', freq='D')
    times_tgt = pd.date_range('2015-04-01', '2023-12-31', freq='D')

    ny, nx = 10, 10   # small grid for demo; replace with your actual grid size

    # Synthetic AMSR-E/2: uniformly wet-biased relative to target
    src_data = np.random.beta(3, 5, size=(len(times_src), ny, nx)).astype(np.float32)
    src_data = src_data * 0.5 + 0.1   # range ~0.1-0.6 (wet bias)

    # Synthetic target (e.g. SMAP): drier climatology
    tgt_data = np.random.beta(2, 6, size=(len(times_tgt), ny, nx)).astype(np.float32)
    tgt_data = tgt_data * 0.4 + 0.05  # range ~0.05-0.45

    # Add seasonal cycle to both
    doy_src = times_src.dayofyear.values
    doy_tgt = times_tgt.dayofyear.values
    for i in range(ny):
        for j in range(nx):
            src_data[:, i, j] += 0.05 * np.sin(2 * np.pi * doy_src / 365)
            tgt_data[:, i, j] += 0.03 * np.sin(2 * np.pi * doy_tgt / 365)

    src_data = np.clip(src_data, 0.001, 0.95)
    tgt_data = np.clip(tgt_data, 0.001, 0.95)

    # ── Wrap in xarray DataArrays ──────────────────────────────────────────────
    source = xr.DataArray(
        src_data,
        dims=['time', 'y', 'x'],
        coords={'time': times_src},
        attrs={'long_name': 'AMSR-E/2 soil moisture', 'units': 'm3/m3'}
    )

    target = xr.DataArray(
        tgt_data,
        dims=['time', 'y', 'x'],
        coords={'time': times_tgt},
        attrs={'long_name': 'SMAP L3 soil moisture', 'units': 'm3/m3'}
    )

    print(f"\nSource: {source.shape}, {source.time.values[0]} to "
          f"{source.time.values[-1]}")
    print(f"Target: {target.shape}, {target.time.values[0]} to "
          f"{target.time.values[-1]}")
    print(f"\nSource mean: {float(source.mean()):.4f} m³/m³")
    print(f"Target mean: {float(target.mean()):.4f} m³/m³")
    print(f"Bias before correction: "
          f"{float(source.mean()) - float(target.mean()):.4f} m³/m³")

    # ── Apply QDM ─────────────────────────────────────────────────────────────
    print("\nApplying monthly multiplicative QDM...")
    print("Note: min_obs=30 used here for the short synthetic demo. "
          "Use min_obs=100 for real multi-year data.")

    corrected = monthly_multiplicative_qdm(
        source=source,
        target=target,
        n_quantiles=100,  # lower for demo speed; use 200 for real data
        min_obs=30,       # lower for demo; use 100 for real multi-year data
        clip=(0.001, 0.95),
        verbose=True
    )

    # ── Check results ──────────────────────────────────────────────────────────
    # Align source and target in time for innovation check
    src_aligned, tgt_aligned = xr.align(
        corrected.sel(time=slice('2015-04-01', '2023-12-31')),
        target,
        join='inner'
    )

    print(f"\nCorrected mean: {float(corrected.mean()):.4f} m³/m³")
    print(f"Target mean:    {float(target.mean()):.4f} m³/m³")
    print(f"Bias after correction: "
          f"{float(src_aligned.mean()) - float(tgt_aligned.mean()):.4f} m³/m³")

    compute_innovation_stats(src_aligned, tgt_aligned, label='corrected vs target')

    print("\nDone. Check corrected.attrs for provenance:")
    for k, v in corrected.attrs.items():
        print(f"  {k}: {v}")

    print("\nTo save output:")
    print("  corrected.to_dataset(name='soil_moisture').to_netcdf('output.nc')")
