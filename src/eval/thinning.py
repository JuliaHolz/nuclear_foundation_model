"""Count splitting by binomial thinning (student decision 2026-12-04: P2 labels on x1, P2 evaluation on x2).

thin(X, section) -> (x1, x2): x1 ~ Binomial(x, 0.5) per cell x gene, x2 = x - x1, seed stable_seed(0, "thin", section).
X must be the integer count matrix of src.eval.labels.build_adata(section, "all", cfg).X (cells with >= min_counts,
all panel genes, panel gene order), as a scipy CSR matrix. The binomial is drawn over X.data in CSR order with
numpy.random.default_rng, exactly as scripts/leakage.py did, so x1/x2 are bit-identical to the leakage run's halves.
"""
import numpy as np
import scipy.sparse as sp

from src.dataset import stable_seed


def thin(X, section):
    X = sp.csr_matrix(X).astype(np.int64)
    if not np.array_equal(X.data, np.round(X.data)):
        raise ValueError("counts not integer")
    rng = np.random.default_rng(stable_seed(0, "thin", section))
    X1 = X.copy()
    X1.data = rng.binomial(X.data, 0.5)
    X2 = (X - X1).tocsr()
    if X2.data.min(initial=0) < 0:
        raise ValueError("negative x2")
    X1.eliminate_zeros()
    X2.eliminate_zeros()
    return X1, X2
