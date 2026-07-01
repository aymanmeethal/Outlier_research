import sys
sys.path.append('e:/Research_paper/Implementation/Outlier_research/tirth')
import numpy as np
from NaN_Algorithms import nan_early_term_count, nan_paper_algo2

# Let's create a synthetic dataset that triggers the bug
# We want A and B to be mutual NNs at r=1.
# C's 1NN is B.
# B's 2NN is C.
# D's 1NN is C, 2NN is B, 3NN is A
# If C's 2NN is D.
# Let's just place points on a 1D line.
# A = 0
# B = 1
# C = 2.1  (C's 1NN is B dist 1.1, 2NN is A dist 2.1 or D dist ?)
# D = 3.3  (C to D is 1.2, so C's 1NN is B(1.1), 2NN is D(1.2). B's 1NN is A(1), 2NN is C(1.1).
# E = 4.6  (D to E is 1.3. D's 1NN is C(1.2), 2NN is E(1.3).

X = np.array([[0.0], [1.0], [2.1], [3.3], [4.6]])

print("Running nan_early_term_count...")
r1 = nan_early_term_count(X)
print("nan_early_term_count returned:", r1)

print("Running nan_paper_algo2...")
r2 = nan_paper_algo2(X)
print("nan_paper_algo2 returned:", r2)
