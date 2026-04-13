"""
Statistical analysis for avalanche data.

Provides power-law fitting via maximum likelihood estimation,
scaling relation checks, and branching ratio analysis.
"""

import numpy as np
from scipy import stats


def fit_power_law(data, xmin=None):
    """
    Fit a power-law distribution to data using the powerlaw package.

    Parameters
    ----------
    data : array-like
        Avalanche sizes or durations (positive integers).
    xmin : float or None
        Minimum value for fitting. If None, estimated automatically.

    Returns
    -------
    results : dict
        'alpha': fitted exponent,
        'xmin': lower cutoff,
        'sigma': standard error on alpha,
        'D': KS distance,
        'p': p-value from KS test (if computable),
        'fit_object': the powerlaw.Fit object.
    """
    import powerlaw

    data = np.array(data, dtype=float)
    data = data[data > 0]

    nan_result = {
        'alpha': np.nan, 'xmin': np.nan, 'sigma': np.nan,
        'D': np.nan, 'p': np.nan, 'fit_object': None,
    }

    if len(data) < 50 or len(np.unique(data)) < 3:
        return nan_result

    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = powerlaw.Fit(data, discrete=True, xmin=xmin, verbose=False)
            alpha = fit.power_law.alpha
            if np.isnan(alpha):
                return nan_result
            return {
                'alpha': alpha,
                'xmin': fit.power_law.xmin,
                'sigma': fit.power_law.sigma,
                'D': fit.power_law.D,
                'p': np.nan,
                'fit_object': fit,
            }
    except (ValueError, ZeroDivisionError, RuntimeError):
        return nan_result


def compare_distributions(fit_object):
    """
    Compare power-law fit against alternative distributions.

    Parameters
    ----------
    fit_object : powerlaw.Fit
        A fitted power-law object.

    Returns
    -------
    comparisons : dict
        For each alternative ('lognormal', 'exponential', 'truncated_power_law'):
        (loglikelihood_ratio, p_value). Positive R favors power law.
    """
    if fit_object is None:
        return {}

    alternatives = ['lognormal', 'exponential', 'truncated_power_law']
    comparisons = {}
    for alt in alternatives:
        try:
            R, p = fit_object.distribution_compare('power_law', alt,
                                                   normalized_ratio=True)
            comparisons[alt] = {'R': R, 'p': p}
        except (ValueError, ZeroDivisionError, FloatingPointError, Exception):
            comparisons[alt] = {'R': np.nan, 'p': np.nan}

    return comparisons


def compute_scaling_relation(sizes, durations):
    """
    Compute the mean avalanche size as a function of duration.

    For critical systems: <s>(T) ~ T^gamma with gamma = (alpha-1)/(tau-1).

    Parameters
    ----------
    sizes : array-like
        Avalanche sizes.
    durations : array-like
        Corresponding avalanche durations.

    Returns
    -------
    results : dict
        'unique_durations': sorted unique T values,
        'mean_sizes': <s>(T) for each T,
        'std_sizes': std(s) for each T,
        'counts': number of avalanches at each T,
        'gamma': fitted scaling exponent,
        'gamma_err': error on gamma,
        'r_squared': R^2 of log-log linear fit.
    """
    sizes = np.array(sizes)
    durations = np.array(durations)

    unique_T = np.unique(durations)
    mean_s = np.zeros(len(unique_T))
    std_s = np.zeros(len(unique_T))
    counts = np.zeros(len(unique_T), dtype=int)

    for i, T in enumerate(unique_T):
        mask = durations == T
        s_T = sizes[mask]
        mean_s[i] = s_T.mean()
        std_s[i] = s_T.std() if len(s_T) > 1 else 0
        counts[i] = len(s_T)

    # Fit in log-log space for T > 1 with sufficient data
    valid = (unique_T > 1) & (counts >= 5)
    if valid.sum() >= 3:
        log_T = np.log10(unique_T[valid])
        log_s = np.log10(mean_s[valid])
        slope, intercept, r_value, p_value, std_err = stats.linregress(log_T, log_s)
        gamma = slope
        gamma_err = std_err
        r_squared = r_value ** 2
    else:
        gamma = np.nan
        gamma_err = np.nan
        r_squared = np.nan

    return {
        'unique_durations': unique_T,
        'mean_sizes': mean_s,
        'std_sizes': std_s,
        'counts': counts,
        'gamma': gamma,
        'gamma_err': gamma_err,
        'r_squared': r_squared,
    }


def compute_branching_ratio_stats(branching_ratios, window=1000):
    """
    Compute running statistics of the branching ratio over time.

    Parameters
    ----------
    branching_ratios : array-like
        Time series of branching ratio estimates.
    window : int
        Sliding window size for smoothing.

    Returns
    -------
    results : dict
        'running_mean': smoothed branching ratio time series,
        'overall_mean': mean over the last half of data,
        'overall_std': std over the last half of data.
    """
    br = np.array(branching_ratios, dtype=float)
    br = br[np.isfinite(br)]

    if len(br) < window:
        return {
            'running_mean': br,
            'overall_mean': np.nanmean(br),
            'overall_std': np.nanstd(br),
        }

    # Running mean via convolution
    kernel = np.ones(window) / window
    running_mean = np.convolve(br, kernel, mode='valid')

    half = len(br) // 2
    return {
        'running_mean': running_mean,
        'overall_mean': np.nanmean(br[half:]),
        'overall_std': np.nanstd(br[half:]),
    }


def log_binned_pdf(data, num_bins=30):
    """
    Compute logarithmically binned probability density function.

    Parameters
    ----------
    data : array-like
        Positive data values (e.g. avalanche sizes).
    num_bins : int
        Number of logarithmic bins.

    Returns
    -------
    bin_centers : ndarray
        Geometric centers of bins.
    pdf : ndarray
        Probability density at each bin center.
    """
    data = np.array(data, dtype=float)
    data = data[data > 0]

    if len(data) == 0:
        return np.array([]), np.array([])

    log_min = np.log10(data.min())
    log_max = np.log10(data.max())

    if log_min == log_max:
        return np.array([data[0]]), np.array([1.0])

    bin_edges = np.logspace(log_min, log_max, num_bins + 1)
    counts, _ = np.histogram(data, bins=bin_edges)
    bin_widths = np.diff(bin_edges)
    bin_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])

    pdf = counts / (len(data) * bin_widths)

    nonzero = pdf > 0
    return bin_centers[nonzero], pdf[nonzero]
