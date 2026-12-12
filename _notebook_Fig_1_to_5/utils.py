"""Shared figure-analysis utilities.

Numerical implementations are preserved from the supplied utils.py.
Extraction and FC-estimation routines are in the sibling utils_fc.py.
Non-FC imports remain for compatibility with notebooks using wildcard imports;
this is not yet a minimal dependency module. Legacy projection helpers remain
until calls in the final notebooks have been audited.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import seaborn as sns
import glob
import re
import itertools
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import ListedColormap
import matplotlib as mpl
try:
    from matplotlib.cm import get_cmap
except ImportError:
    import matplotlib as mpl
    def get_cmap(name):
        return mpl.colormaps[name]
from matplotlib.colors import LinearSegmentedColormap
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import SpectralClustering
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import CCA
from sklearn.linear_model import LinearRegression
from sklearn.utils import check_random_state
from sklearn.metrics import r2_score
from scipy.stats import ttest_rel
from scipy.spatial import procrustes
from scipy import stats

import nibabel as nib
from nilearn.image import load_img, mean_img, new_img_like, math_img, resample_img, threshold_img,  resample_to_img, crop_img
from nilearn.masking import apply_mask
from nilearn import signal
from nilearn import datasets
from nilearn import plotting

from brainspace.utils.parcellation import reduce_by_labels
from brainspace.gradient import gradient, kernels, embedding
from brainspace.datasets import load_fsa5, load_conte69, load_parcellation
from brainspace.plotting import plot_hemispheres
from brainspace.utils.parcellation import map_to_labels

# read json file into dict()


def read_config(config_file):
    with open(config_file) as js_file:
        params = json.load(js_file)
    return params



def fit_gradients(FC_mat, rois_incl, rois_list, rois_incl_y = None, n_components=10, approach='dm', kernel='cosine', sparsity=0.9, alpha=0.5, random_state=42):
    """Fit gradients on sub-FC of FC_mat, specified using RoIs in rois_incl. Uses BrainSpace GradientMaps module for gradient fitting.

    Args:
        FC_mat (numpy array): FC matrix on which to fit gradients, with rows and columns in the order of rois_list
        rois_incl (list of str): List of RoIs (subset of rois_list) to include in the sub-FC. The gradients fit are projected into this space of len(rois_incl) dimensions. By default, this is the list of RoIs to include in both x and y axes of the FC matrix, unless rois_incl_y is not None.
        rois_list (list of str): List of all RoIs corresponding to rows and columns of FC_mat
        rois_incl_y (list of str, optional): List of RoIs (subset of rois_list) to include in the y-axis of the sub-FC. This is relevant when the subFC is intended to be non-square with cortex X cortex + SC connections. Defaults to None.
        n_components (int, optional): Number of gradient components to fit. Defaults to 10 
        approach (str, optional): Approach to use for gradient fitting. Options are 'dm' for diffusion maps and 'pca' for principal component analysis. Defaults to 'dm'.
        kernel (str, optional): Kernel to use for diffusion maps. Options are 'pearson', 'spearman', 'cosine', 'normalized_angle', 'gaussian'. Defaults to 'cosine'.
        sparsity (float, optional): Sparsity to use for pre-sparsification of functional connectivity. Defaults to 0.9.
        alpha(float, optional): Alpha value for DM embedding. Defaults to 0.5.
        random_state (int, optional): Random state for reproducibility. Defaults to 42.

    Returns:
        tuple: (Gradients values in array of shape (len(rois_incl),n_components), 
        relative component weights (%) normalized over returned components,
        not PCA explained variance,
        sub-FC matrix on which gradients were fit in array of shape (len(rois_incl), len(rois_incl))) if rois_incl_y is None, and (len(rois_incl), len(rois_incl_y))) otherwise
    """
    if rois_incl_y is None:
        rois_incl_y = rois_incl
    FC_ = FC_mat[[rois_list.index(roi) for roi in rois_incl],:][:, [rois_list.index(roi) for roi in rois_incl_y]]    
    gm = gradient.GradientMaps(n_components=n_components, approach=approach, kernel=kernel, random_state=random_state)
    gm.fit(FC_, sparsity=sparsity, alpha=alpha)
    return gm.gradients_, 100*gm.lambdas_/np.sum(gm.lambdas_), FC_

def align_procrustes(grad ,ref_grad, align_dims=2):
    """Perform procrustes alignment of grad to reference axis ref_grad for the top align_ndims dimensions

    Args:
        grad (array): gradient axis to be aligned, of shape (n_rois_incl, n_components) where n_components is the number of gradient components that were fit. The order of RoIs in grad should be the same as the order of RoIs in ref_grad.
        ref_grad (array): reference axis to which grad will be aligned using procrustes analysis
        align_dims (int, optional): Number of dimensions of the gradient that have to be aligned. Defaults to 2.

    Returns:
        tuple: (matrix of shape (n_rois_incl, align_dims) containing the normalized reference axis values for the top align_dims dimensions,
        matrix of shape (n_rois_incl, align_dims) containing the aligned gradient axis values for the top align_dims dimensions,
        disparity value indicating the quality of the alignment, with lower values indicating better alignment)

    """
    m1, m2, disparity = procrustes(ref_grad[:,:align_dims],grad[:,:align_dims])
    return m1, m2, disparity



def procrustes_matlab_style(X, Y, scaling=False, reflection=False):
    """
    MATLAB-like Procrustes analysis for X (ref) and Y (to align).
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)

    n, m = X.shape

    # Center
    muX = X.mean(axis=0)
    muY = Y.mean(axis=0)
    X0 = X - muX
    Y0 = Y - muY

    # Norms (Frobenius)
    ssX = np.sum(X0**2)
    ssY = np.sum(Y0**2)

    # Scale to unit norm (internal step, like MATLAB)
    normX = np.sqrt(ssX)
    normY = np.sqrt(ssY)
    X0 /= normX
    Y0 /= normY

    # Cross-covariance
    A = X0.T @ Y0

    # SVD
    U, S, Vt = np.linalg.svd(A)
    V = Vt.T

    # Reflection control
    T = V @ U.T
    if not reflection:
        if np.linalg.det(T) < 0:
            V[:, -1] *= -1
            S[-1] *= -1
            T = V @ U.T

    # Scaling factor
    if scaling:
        b = np.sum(S) * normX / normY
    else:
        b = 1.0

    # Translation
    c = muX - b * muY @ T

    # Transform Y -> Z
    Z = b * Y @ T + c

    # Disparity
    d = 1.0 - np.sum(S)**2

    tform = {'T': T, 'b': b, 'c': c}
    return d, Z, tform



def align_procrustes_matlab(grad, ref_grad, align_dims=3):
    """
    Align gradients to a fixed reference using orthogonal Procrustes.

    Columns are independently z-scored with ddof=0 before alignment.
    Reflections are permitted; no additional scaling is fitted.

    Returns
    -------
    ref_aligned : ndarray
        Standardized reference coordinates.
    grad_aligned : ndarray
        Standardized gradient coordinates after orthogonal alignment.
    disparity : float
        Squared alignment residual divided by the squared norm of
        the standardized reference.
    """
    ref_mat = np.asarray(ref_grad, dtype=float)[:, :align_dims]
    grad_mat = np.asarray(grad, dtype=float)[:, :align_dims]

    if ref_mat.shape != grad_mat.shape:
        raise ValueError("Gradient and reference shapes must match.")

    if (
        not np.isfinite(ref_mat).all()
        or not np.isfinite(grad_mat).all()
    ):
        raise ValueError("Gradient coordinates must be finite.")

    ref_std = ref_mat.std(axis=0, ddof=0)
    grad_std = grad_mat.std(axis=0, ddof=0)

    if np.any(ref_std <= 0) or np.any(grad_std <= 0):
        raise ValueError("Cannot standardize a constant gradient axis.")

    ref_z = (ref_mat - ref_mat.mean(axis=0)) / ref_std
    grad_z = (grad_mat - grad_mat.mean(axis=0)) / grad_std

    _, aligned, _ = procrustes_matlab_style(
        ref_z,
        grad_z,
        scaling=False,
        reflection=True
    )

    disparity = (
        np.sum((ref_z - aligned) ** 2)
        / np.sum(ref_z ** 2)
    )

    return ref_z, aligned, float(disparity)



def project_brainspace_arr(g, rois_incl=None, fill = np.nan, nrois_schaefer=400):
    """Project the input array g into the full Schaefer brain, and then map to surface labels array compatible with plotting on brainspace. The output array can be saved to drive, for e.g. as a .npy file and then loaded locally via the mounted drive for direct plotting with brainspace.plotting.surface_plotting.plot_hemispheres().
    COMPATIBLE ONLY IF SCHAEFER PARCELLATION IS USED FOR THE GRADIENT.

    Args:
        g (numpy array): Array consisting of either the full or sub set of Schaefer RoIs in the order rois_incl. This is the array to be projected on to the full brain, filling empty values as fill variable, and then mapped to surface labels for surface plotting
        rois_incl (list of str, optional): List of Schaefer RoIs included in the g, this helps to project g back on to the full Schaefer atlas space by listing the RoI names in the order they appear in g. Defaults to None, for cases where g is already the nrois_schaefer long array with all Schaefer RoIs
        fill (float, optional): Value to fill in empty spaces (for e.g. rest of brain in cases where g is a subset of the Schaefer full brain, or otherwise any nan values). Defaults to nan
        nrois_schaefer (int, optional): Number of RoIs in the Schaefer parcellation used. Defaults to 400.

    Returns:
        numpy array: Numpy array of the values in g for each surface label, ready for plotting using brainspace's surface plotting function
    """
    if len(g.shape)==1:
        g = g.reshape(-1,1)
    schaefer_atlas = datasets.fetch_atlas_schaefer_2018(n_rois=nrois_schaefer,resolution_mm=2, verbose=0)
    schaefer_labels = list(schaefer_atlas.labels.astype(str))
    g_full = np.empty((len(schaefer_labels),g.shape[1]))    
    
    if g.shape[0] == len(schaefer_labels):
        g_full = g
    else:
        g_full[:] = fill
        for j, roi in enumerate(rois_incl):
            g_full[schaefer_labels.index(roi),:] = g[j,:]
    
    labeling = load_parcellation('schaefer', scale=nrois_schaefer, join=True)
    mask=labeling!=0
    g_vec = [None]*g.shape[1]
    for i in range(g.shape[1]):
        g_vec[i] = map_to_labels(g_full[:, i], labeling, mask=mask, fill=fill)
    g_vec =np.array(g_vec)
    return g_vec

