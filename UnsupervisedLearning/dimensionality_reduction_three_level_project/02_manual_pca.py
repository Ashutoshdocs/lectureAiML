"""
LEVEL 2: MANUAL PCA (Principal Component Analysis)
Install: python -m pip install numpy
Run:     python 02_manual_pca.py

Shows standardization, covariance, eigenvalues/eigenvectors, sorting,
and projection from 4 dimensions to 2.
"""
import numpy as np

X = np.array([
    [2, 60, 55, 50], [3, 65, 60, 55],
    [4, 70, 65, 60], [5, 75, 70, 65],
    [6, 80, 78, 75], [7, 85, 82, 80],
    [8, 90, 88, 86], [9, 95, 92, 90],
], dtype=float)

print("LEVEL 2: MANUAL PCA")
print("Original shape (rows, features):", X.shape)

# 1. Standardize each column to mean 0 and sample standard deviation 1.
means = X.mean(axis=0)
stds = X.std(axis=0, ddof=1)
stds[stds == 0] = 1
X_scaled = (X - means) / stds

print("\nMeans:", np.round(means, 2))
print("Standard deviations:", np.round(stds, 2))

# 2. Calculate covariance between every pair of features.
cov = np.cov(X_scaled, rowvar=False)
print("\nCovariance matrix:\n", np.round(cov, 3))

# 3. Eigenvectors are component directions; eigenvalues measure variance
#    in those directions. eigh is for symmetric matrices.
values, vectors = np.linalg.eigh(cov)

# 4. Sort components from largest eigenvalue to smallest.
order = np.argsort(values)[::-1]
values = values[order]
vectors = vectors[:, order]
print("\nSorted eigenvalues:", np.round(values, 4))

# 5. Select two directions and project each observation onto them.
components = vectors[:, :2]
X_reduced = X_scaled @ components
ratios = values / values.sum()

print("\nComponent directions (columns):\n", np.round(components, 3))
print("\nReduced values:")
for i, row in enumerate(X_reduced, start=1):
    print(f"Student {i}: PC1={row[0]:.3f}, PC2={row[1]:.3f}")

print("\nExplained variance ratio:", np.round(ratios, 4))
print(f"Variance retained by two components: {ratios[:2].sum():.2%}")
print("\nPCA creates new dimensions from combinations of original features.")
