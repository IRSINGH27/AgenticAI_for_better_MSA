# Composite weight tuning

**Adopted:** `w = 0.80` on nRF, form `sum` (the distance statistic gets 0.20)

| form | w | AUC vs tree outcome | lnL-verdict agreement | max composite | bounded |
|---|---|---|---|---|---|
| sum | 0.50 | 0.9113 | 92.1% | 0.907 | yes |
| sum | 0.55 | 0.9165 | 92.1% | 0.916 | yes |
| sum | 0.60 | 0.9262 | 92.2% | 0.926 | yes |
| sum | 0.65 | 0.9312 | 92.0% | 0.935 | yes |
| sum | 0.70 | 0.9314 | 92.2% | 0.944 | yes |
| sum | 0.75 | 0.9315 | 92.0% | 0.954 | yes |
| sum | 0.80 **<-** | 0.9316 | 92.2% | 0.963 | yes |
| sum | 0.85 | 0.9316 | 92.0% | 0.972 | yes |
| sum | 0.90 | 0.9316 | 92.2% | 0.981 | yes |
| sum | 0.95 | 0.9316 | 92.0% | 0.991 | yes |
| sum | 1.00 | 0.9480 | 86.6% | 1.000 | yes |
| geo | 0.50 | 0.7468 | 92.1% | 0.902 | yes |
| geo | 0.55 | 0.7551 | 92.1% | 0.912 | yes |
| geo | 0.60 | 0.7859 | 92.0% | 0.921 | yes |
| geo | 0.65 | 0.8036 | 92.1% | 0.931 | yes |
| geo | 0.70 | 0.8434 | 92.0% | 0.940 | yes |
| geo | 0.75 | 0.8784 | 91.9% | 0.950 | yes |
| geo | 0.80 | 0.8991 | 91.8% | 0.960 | yes |
| geo | 0.85 | 0.9056 | 91.8% | 0.970 | yes |
| geo | 0.90 | 0.9210 | 91.8% | 0.980 | yes |
| geo | 0.95 | 0.9310 | 91.8% | 0.990 | yes |
| geo | 1.00 | 0.9480 | 86.6% | 1.000 | yes |

The composite is a weighted sum of two distances that each live in [0, 1], so it cannot exceed 1; it is 0 only when both components are 0 ("perfect match").

The lnL column is a sanity check, not a selector: the Mantel permutation test is invalid for trees (Guillot & Rousset 2013), so the log-likelihood is reported (how much signal a trim destroyed) while the tree-level composite decides the labels.
