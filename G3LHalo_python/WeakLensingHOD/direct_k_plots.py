"""Plotting utilities for the grouped direct-k analysis notebooks."""

import matplotlib.colors as colors
import matplotlib.pyplot as plt
import numpy as np


PARAMETER_LABELS = [
    r"$\Omega_\mathrm{c}$", r"$\Omega_\mathrm{b}$", r"$h$", r"$\sigma_8$",
    r"$n_\mathrm{s}$", r"$\alpha$", r"$\sigma$",
    r"$\log_{10}(M_\mathrm{th}/M_\odot)$",
    r"$\log_{10}(M^\prime/M_\odot)$", r"$\beta$", r"$z$",
]


def binned_summary(k, values, edges, percentiles=None):
    """Statistics of sampled k rows; the final bin includes the upper edge."""
    k, values, edges = np.asarray(k), np.asarray(values), np.asarray(edges)
    if k.ndim != 1 or values.ndim == 0 or len(values) != len(k) or edges.ndim != 1 or len(edges) < 2:
        raise ValueError("Incompatible k, values, or bin edges")
    if np.any(~np.isfinite(k)) or np.any(~np.isfinite(values)) or np.any(~np.isfinite(edges)):
        raise ValueError("Non-finite k or values")
    if np.any(np.diff(edges) <= 0) or np.any(k < edges[0]) or np.any(k > edges[-1]):
        raise ValueError("Invalid edges or k outside the bins")
    indices = np.clip(np.searchsorted(edges, k, side="right") - 1, 0, len(edges) - 2)
    shape = values.shape[1:]
    result = []
    counts = []
    for i in range(len(edges) - 1):
        selected = values[indices == i]
        counts.append(len(selected))
        if len(selected) == 0:
            result.append(np.full((2 if percentiles is None else len(percentiles), *shape), np.nan))
        elif percentiles is None:
            result.append(np.stack((selected.mean(axis=0), selected.std(axis=0))))
        else:
            result.append(np.percentile(selected, percentiles, axis=0))
    return np.asarray(result), np.asarray(counts)


def group_errors(group_ids, errors):
    """Sum absolute per-k total-spectrum errors for each parameter group."""
    group_ids, errors = np.asarray(group_ids), np.asarray(errors)
    if group_ids.ndim != 1 or errors.shape != group_ids.shape:
        raise ValueError("Expected one error and group ID per row")
    if np.any(~np.isfinite(errors)) or np.any(errors < 0):
        raise ValueError("Errors must be finite and nonnegative")
    unique, first, inverse = np.unique(group_ids, return_index=True, return_inverse=True)
    return unique, first, np.bincount(inverse, weights=errors)


def density_corner(parameters):
    """Lower-triangle binned counts of independent parameter groups."""
    data = np.asarray(parameters)
    if data.ndim != 2 or data.shape[1] != len(PARAMETER_LABELS) or not np.isfinite(data).all():
        raise ValueError("Expected finite 11-column group parameters")
    edges = [np.linspace(data[:, i].min(), data[:, i].max(), 41) for i in range(data.shape[1])]
    if any(edge[0] == edge[-1] for edge in edges):
        raise ValueError("A parameter has no range for the density plot")
    counts = {(i, j): np.histogram2d(data[:, j], data[:, i], bins=(edges[j], edges[i]))[0]
              for i in range(data.shape[1]) for j in range(i)}
    norm = colors.Normalize(vmin=0, vmax=max(a.max() for a in counts.values()))
    fig, axes = plt.subplots(data.shape[1], data.shape[1], figsize=(24, 24))
    mesh = None
    for i in range(data.shape[1]):
        for j in range(data.shape[1]):
            ax = axes[i, j]
            if i < j:
                ax.set_visible(False)
                continue
            if i == j:
                ax.hist(data[:, i], bins=20, color="gray", alpha=0.7)
                ax.set_yticks([])
            else:
                mesh = ax.pcolormesh(edges[j], edges[i], counts[(i, j)].T,
                                     cmap="viridis", norm=norm, shading="auto")
            if i == data.shape[1] - 1:
                ax.set_xlabel(PARAMETER_LABELS[j], fontsize=13)
            else:
                ax.tick_params(labelbottom=False)
            if j == 0 and i != j:
                ax.set_ylabel(PARAMETER_LABELS[i], fontsize=13)
            elif i != j:
                ax.tick_params(labelleft=False)
            ax.tick_params(labelsize=8)
    fig.suptitle("Parameterraum: Dichte der Trainingsgruppen", fontsize=20)
    fig.subplots_adjust(right=0.91, top=0.95, wspace=0.08, hspace=0.08)
    cax = fig.add_axes([0.93, 0.12, 0.015, 0.78])
    fig.colorbar(mesh, cax=cax, label="Anzahl Gruppen pro 2D-Bin")
    return fig


def error_corner(parameters, errors, title):
    """Group parameter scatter with size and colour showing prediction error."""
    data, errors = np.asarray(parameters), np.asarray(errors)
    if data.ndim != 2 or data.shape != (len(errors), len(PARAMETER_LABELS)):
        raise ValueError("Expected one 11-column parameter row per group error")
    if not np.isfinite(data).all() or not np.isfinite(errors).all() or np.any(errors < 0):
        raise ValueError("Group parameters and errors must be finite and errors nonnegative")
    positive = errors[errors > 0]
    if not len(positive):
        raise ValueError("No positive prediction errors to display on a log colour scale")
    upper = np.percentile(errors, 95)
    lower = positive.min()
    upper = max(upper, np.nextafter(lower, np.inf))
    norm = colors.LogNorm(vmin=lower, vmax=upper, clip=True)
    sizes = 50 * np.clip(errors / upper, 0, 1)
    fig, axes = plt.subplots(data.shape[1], data.shape[1], figsize=(22, 22), dpi=75)
    scatter = None
    for i in range(data.shape[1]):
        for j in range(data.shape[1]):
            ax = axes[i, j]
            if i < j:
                ax.set_visible(False)
                continue
            if i == j:
                ax.hist(data[:, i], bins=30, color="gray", alpha=0.7)
                ax.set_yticks([])
            else:
                scatter = ax.scatter(data[:, j], data[:, i], s=sizes, c=errors,
                                     norm=norm, cmap="viridis", alpha=0.6, edgecolors="none")
            if i == data.shape[1] - 1:
                ax.set_xlabel(PARAMETER_LABELS[j], fontsize=13)
            else:
                ax.tick_params(labelbottom=False)
            if j == 0 and i != j:
                ax.set_ylabel(PARAMETER_LABELS[i], fontsize=13)
            elif i != j:
                ax.tick_params(labelleft=False)
            ax.tick_params(labelsize=8)
    fig.suptitle(title, fontsize=20)
    fig.subplots_adjust(right=0.91, top=0.95, wspace=0.08, hspace=0.08)
    cax = fig.add_axes([0.93, 0.12, 0.015, 0.78])
    fig.colorbar(scatter, cax=cax, label=r"$\sum_k |P_\mathrm{NN}/P_\mathrm{Halo}-1|$")
    return fig
