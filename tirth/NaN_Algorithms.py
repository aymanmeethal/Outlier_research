import numpy as np
from sklearn.neighbors import NearestNeighbors
from math import sqrt

def get_clean_nn_list(X):
    """
    Fits NearestNeighbors and returns nn_list, where nn_list[i] is the list
    of all other points sorted by distance from point i (excluding point i itself).
    This handles duplicate points correctly.
    """
    n = len(X)
    nbrs = NearestNeighbors(n_neighbors=n, metric='euclidean',algorithm='kd_tree').fit(X)
    _, indices = nbrs.kneighbors(X)
    
    nn_list_list = []
    for i in range(n):
        row = indices[i]
        row_filtered = row[row != i]
        nn_list_list.append(row_filtered)
    return np.array(nn_list_list)

def nan_no_early_term(X):
    """
    1. NaN with no early termination:
    Terminates only when we get mutual neighbors for all the points (cnt_r == 0).
    """
    n = len(X)
    if n <= 1:
        return n
    
    nbrs = NearestNeighbors(n_neighbors=min(2, n), metric='euclidean', algorithm='kd_tree').fit(X)
    
    r = 1
    nb = np.zeros(n, dtype=int)
    
    while True:
        if r >= n:
            break
            
        _, indices_r = nbrs.kneighbors(X, n_neighbors=int(r + 1))
        mask = (indices_r == np.arange(n)[:, None])
        sorted_indices = np.argsort(mask, axis=1, kind='stable')
        nn_list_r = np.take_along_axis(indices_r, sorted_indices, axis=1)[:, :r]
        
        y_array = nn_list_r[:, r - 1]
        for y in y_array:
            nb[y] += 1
            
        cnt_r = np.sum(nb == 0)
        if cnt_r == 0:
            break
        r += 1
    return r

def nan_early_term_count(X):
    """
    2. NaN with early termination:
    Terminates when cnt_r == 0 or when the size of unmatched points list repeats (cnt_r == count[r-1]).
    """
    n = len(X)
    if n <= 1:
        return n
    
    nbrs = NearestNeighbors(n_neighbors=min(2, n), metric='euclidean', algorithm='kd_tree').fit(X)
    
    r = 1
    nb = np.zeros(n, dtype=int)
    count = {0: n}
    
    while True:
        if r >= n:
            break
            
        _, indices_r = nbrs.kneighbors(X, n_neighbors=int(r + 1))
        mask = (indices_r == np.arange(n)[:, None])
        sorted_indices = np.argsort(mask, axis=1, kind='stable')
        nn_list_r = np.take_along_axis(indices_r, sorted_indices, axis=1)[:, :r]
        
        y_array = nn_list_r[:, r - 1]
        for y in y_array:
            nb[y] += 1
            
        cnt_r = np.sum(nb == 0)
        count[r] = cnt_r
        
        if cnt_r == 0 or cnt_r == count[r - 1]:
            break
        r += 1
    return r

def asnn(X, alpha=0.5):
    """
    3. ASNN (Accelerated Search for Natural Neighbors):
    Algorithm 2 from Cheng et al. (2023).
    """
    n = len(X)
    if n <= 1:
        return n
    
    nbrs = NearestNeighbors(n_neighbors=min(2, n), metric='euclidean',algorithm='kd_tree').fit(X)
    dists, indices = nbrs.kneighbors(X)
    
    # Robustly find 1-nearest neighbor and distance (handling duplicates)
    nn_1 = np.zeros(n, dtype=int)
    nn_1_dists = np.zeros(n)
    for i in range(n):
        if indices[i, 0] == i:
            nn_1[i] = indices[i, 1]
            nn_1_dists[i] = dists[i, 1]
        else:
            nn_1[i] = indices[i, 0]
            nn_1_dists[i] = dists[i, 0]
            
    rd = np.max(nn_1_dists)
    
    rn_indices = nbrs.radius_neighbors(X, radius=rd, return_distance=False)
    rn_sizes = np.array([len(rn) for rn in rn_indices])
    tau = alpha * np.mean(rn_sizes)
    
    rp_mask = rn_sizes < tau
    RP = set(np.where(rp_mask)[0])
    
    RRP = set()
    for i in RP:
        RRP.update(rn_indices[i])
        
    if len(RP) == 0:
        RP = set(range(n))
        RRP = set(range(n))
        
    # Start checking at r = 1
    Nrp = {nn_1[i] for i in RRP}
    InS = RP.intersection(Nrp)
    RP = RP.difference(InS)
    
    if len(RP) == 0:
        mu = 1
    else:
        r = 2
        while True:
            if r >= n:
                mu = n - 1
                break
            
            RRP_list = list(RRP)
            _, indices_r = nbrs.kneighbors(X[RRP_list], n_neighbors=int(r + 1))
            
            q_array = np.array(RRP_list)
            mask = (indices_r == q_array[:, None])
            sorted_indices = np.argsort(mask, axis=1, kind='stable')
            row_filtered = np.take_along_axis(indices_r, sorted_indices, axis=1)[:, :r]
            Nrp = set(row_filtered[:, -1])
            
            InS = RP.intersection(Nrp)
            RP = RP.difference(InS)
            
            if len(RP) == 0:
                mu = r
                break
            r += 1
    return mu

def asnn_early_term_current_lambda(X, alpha=0.5):
    """
    3a. ASNN with Early Termination (Current lambda):
    Stops when len(RP) == 0 or rep >= sqrt(r - rep).
    Returns the current lambda (r) at termination.
    """
    n = len(X)
    if n <= 1:
        return n
    
    nbrs = NearestNeighbors(n_neighbors=min(2, n), metric='euclidean',algorithm='kd_tree').fit(X)
    dists, indices = nbrs.kneighbors(X)
    
    nn_1 = np.zeros(n, dtype=int)
    nn_1_dists = np.zeros(n)
    for i in range(n):
        if indices[i, 0] == i:
            nn_1[i] = indices[i, 1]
            nn_1_dists[i] = dists[i, 1]
        else:
            nn_1[i] = indices[i, 0]
            nn_1_dists[i] = dists[i, 0]
            
    rd = np.max(nn_1_dists)
    
    rn_indices = nbrs.radius_neighbors(X, radius=rd, return_distance=False)
    rn_sizes = np.array([len(rn) for rn in rn_indices])
    tau = alpha * np.mean(rn_sizes)
    
    rp_mask = rn_sizes < tau
    RP = set(np.where(rp_mask)[0])
    
    RRP = set()
    for i in RP:
        RRP.update(rn_indices[i])
        
    if len(RP) == 0:
        RP = set(range(n))
        RRP = set(range(n))
        
    Nrp = {nn_1[i] for i in RRP}
    InS = RP.intersection(Nrp)
    RP = RP.difference(InS)
    
    if len(RP) == 0:
        return 1
        
    r = 2
    rep = 0
    prev_cnt = None
    
    while True:
        if r >= n:
            return n - 1
            
        RRP_list = list(RRP)
        _, indices_r = nbrs.kneighbors(X[RRP_list], n_neighbors=int(r + 1))
        
        q_array = np.array(RRP_list)
        mask = (indices_r == q_array[:, None])
        sorted_indices = np.argsort(mask, axis=1, kind='stable')
        row_filtered = np.take_along_axis(indices_r, sorted_indices, axis=1)[:, :r]
        Nrp = set(row_filtered[:, -1])
        
        InS = RP.intersection(Nrp)
        RP = RP.difference(InS)
        
        cnt = len(RP)
        if cnt != prev_cnt:
            prev_cnt = cnt
            rep = 0
        else:
            rep += 1
            
        if cnt == 0 or rep >= sqrt(max(1, r - rep)):
            return r
            
        r += 1

def asnn_early_term_plateau_start(X, alpha=0.5):
    """
    3b. ASNN with Early Termination (Plateau start):
    Stops when len(RP) == 0 or rep >= sqrt(max(1, r - rep)).
    Returns the plateau start round.
    """
    n = len(X)
    if n <= 1:
        return n
    
    nbrs = NearestNeighbors(n_neighbors=min(2, n), metric='euclidean',algorithm='kd_tree').fit(X)
    dists, indices = nbrs.kneighbors(X)
    
    nn_1 = np.zeros(n, dtype=int)
    nn_1_dists = np.zeros(n)
    for i in range(n):
        if indices[i, 0] == i:
            nn_1[i] = indices[i, 1]
            nn_1_dists[i] = dists[i, 1]
        else:
            nn_1[i] = indices[i, 0]
            nn_1_dists[i] = dists[i, 0]
            
    rd = np.max(nn_1_dists)
    
    rn_indices = nbrs.radius_neighbors(X, radius=rd, return_distance=False)
    rn_sizes = np.array([len(rn) for rn in rn_indices])
    tau = alpha * np.mean(rn_sizes)
    
    rp_mask = rn_sizes < tau
    RP = set(np.where(rp_mask)[0])
    
    RRP = set()
    for i in RP:
        RRP.update(rn_indices[i])
        
    if len(RP) == 0:
        RP = set(range(n))
        RRP = set(range(n))
        
    Nrp = {nn_1[i] for i in RRP}
    InS = RP.intersection(Nrp)
    RP = RP.difference(InS)
    
    if len(RP) == 0:
        return 1
        
    r = 2
    rep = 0
    prev_cnt = None
    plateau_start = 2
    
    while True:
        if r >= n:
            return n - 1
            
        RRP_list = list(RRP)
        _, indices_r = nbrs.kneighbors(X[RRP_list], n_neighbors=int(r + 1))
        
        q_array = np.array(RRP_list)
        mask = (indices_r == q_array[:, None])
        sorted_indices = np.argsort(mask, axis=1, kind='stable')
        row_filtered = np.take_along_axis(indices_r, sorted_indices, axis=1)[:, :r]
        Nrp = set(row_filtered[:, -1])
        
        InS = RP.intersection(Nrp)
        RP = RP.difference(InS)
        
        cnt = len(RP)
        if cnt != prev_cnt:
            prev_cnt = cnt
            plateau_start = r
            rep = 0
        else:
            rep += 1
            
        if cnt == 0:
            return r
            
        if rep >= sqrt(max(1, r - rep)):
            return plateau_start
            
        r += 1

def nan_paper_algo1_current_lambda(X):
    """
    4a. NaN from NaN.pdf paper algorithm 1:
    Resets the rep counter to 0 when cnt changes.
    Returns the current lambda (r) at termination.
    """
    n = len(X)
    if n <= 1:
        return n
    
    nbrs = NearestNeighbors(n_neighbors=min(2, n), metric='euclidean', algorithm='kd_tree').fit(X)
    
    r = 1
    rep = 0
    prev_cnt = None
    
    while True:
        if r >= n:
            break
            
        _, indices_r = nbrs.kneighbors(X, n_neighbors=int(r + 1))
        mask = (indices_r == np.arange(n)[:, None])
        sorted_indices = np.argsort(mask, axis=1, kind='stable')
        nn_list_r = np.take_along_axis(indices_r, sorted_indices, axis=1)[:, :r]
            
        nan_num = np.zeros(n, dtype=int)
        for i in range(n):
            nbrs_i = nn_list_r[i]
            for nb in nbrs_i:
                if i in nn_list_r[nb]:
                    nan_num[i] += 1
                    
        cnt = np.sum(nan_num == 0)
        
        if cnt != prev_cnt:
            prev_cnt = cnt
            rep = 0
        else:
            rep += 1
            
        if cnt == 0 or rep >= sqrt(max(1, r - rep)):
            break
            
        r += 1
        
    return r

def nan_paper_algo1_plateau_start(X):
    """
    4b. NaN from NaN.pdf paper algorithm 1:
    Resets the rep counter to 0 when cnt changes.
    Returns the plateau start round.
    """
    n = len(X)
    if n <= 1:
        return n
    
    nbrs = NearestNeighbors(n_neighbors=min(2, n), metric='euclidean', algorithm='kd_tree').fit(X)
    
    r = 1
    rep = 0
    prev_cnt = None
    plateau_start = 1
    
    while True:
        if r >= n:
            break
            
        _, indices_r = nbrs.kneighbors(X, n_neighbors=int(r + 1))
        mask = (indices_r == np.arange(n)[:, None])
        sorted_indices = np.argsort(mask, axis=1, kind='stable')
        nn_list_r = np.take_along_axis(indices_r, sorted_indices, axis=1)[:, :r]
            
        nan_num = np.zeros(n, dtype=int)
        for i in range(n):
            nbrs_i = nn_list_r[i]
            for nb in nbrs_i:
                if i in nn_list_r[nb]:
                    nan_num[i] += 1
                    
        cnt = np.sum(nan_num == 0)
        
        if cnt != prev_cnt:
            prev_cnt = cnt
            plateau_start = r
            rep = 0
        else:
            rep += 1
            
        if cnt == 0:
            return r
            
        if rep >= sqrt(max(1, r - rep)):
            return plateau_start
            
        r += 1
        
    return plateau_start

def nan_paper_algo2(X):
    """
    5. NaN from NaN.pdf paper algorithm 2:
    Estimation-based natural neighbor eigenvalue algorithm using weights.
    """
    n = len(X)
    if n <= 1:
        return n
    
    nbrs = NearestNeighbors(n_neighbors=min(2, n), metric='euclidean', algorithm='kd_tree').fit(X)
    
    vertexWithoutNeighbor = set(range(n))
    r = 1
    
    while len(vertexWithoutNeighbor) > 0:
        if r >= n:
            break
            
        _, indices_r = nbrs.kneighbors(X, n_neighbors=int(r + 1))
        mask = (indices_r == np.arange(n)[:, None])
        sorted_indices = np.argsort(mask, axis=1, kind='stable')
        nn_list_r = np.take_along_axis(indices_r, sorted_indices, axis=1)[:, :r]
            
        zeroNum_start = len(vertexWithoutNeighbor)
        to_remove = set()
        
        for x in vertexWithoutNeighbor:
            for y in nn_list_r[x]:
                if x in nn_list_r[y]:
                    to_remove.add(x)
                    to_remove.add(y)
                    break
                
        vertexWithoutNeighbor = vertexWithoutNeighbor.difference(to_remove)
        zeroNum_new = len(vertexWithoutNeighbor)
        
        if zeroNum_new == 0:
            return r
            
        if zeroNum_new < zeroNum_start:
            r += 1
        else:
            break
            
    if len(vertexWithoutNeighbor) > 0:
        weights = {}
        for x in vertexWithoutNeighbor:
            nbrs_x = nn_list_r[x]
            x_weights = []
            for i, y_i in enumerate(nbrs_x):
                rank_y_in_x = i + 1
                
                _, indices_y = nbrs.kneighbors(X[[y_i]], n_neighbors=n)
                row_y = indices_y[0]
                row_y = row_y[row_y != y_i]
                rank_x_in_y = np.where(row_y == x)[0][0] + 1
                
                w_y_x = max(rank_y_in_x, rank_x_in_y)
                
                x_weights.append(w_y_x)
                
            weights[x] = min(x_weights)
            
        unique_weights = sorted(list(set(weights.values())))
        k = len(unique_weights)
        
        lambd = r
        for i in range(k - 1):
            w_i = unique_weights[i]
            w_next = unique_weights[i + 1]
            if w_next - w_i > sqrt(w_i):
                lambd = w_i
                break
        return lambd
    else:
        return r

def nan_paper_algo2_strict(X):
    """
    NaN Algorithm 2 with proper tie-aware distance ranking and incremental neighbor checking.
    """
    n = len(X)
    if n <= 1:
        return n
    
    nbrs = NearestNeighbors(n_neighbors=min(2, n), metric='euclidean', algorithm='kd_tree').fit(X)
    
    vertexWithoutNeighbor = set(range(n))
    r = 1
    
    while len(vertexWithoutNeighbor) > 0:
        if r >= n:
            break
            
        _, indices_r = nbrs.kneighbors(X, n_neighbors=int(r + 1))
        mask = (indices_r == np.arange(n)[:, None])
        sorted_indices = np.argsort(mask, axis=1, kind='stable')
        nn_list_r = np.take_along_axis(indices_r, sorted_indices, axis=1)[:, :r]
            
        zeroNum_start = len(vertexWithoutNeighbor)
        
        # Incremental neighbor checking (Line 3 & 4 of paper)
        for x in list(vertexWithoutNeighbor):
            if x not in vertexWithoutNeighbor:
                continue
            y = nn_list_r[x, r - 1]
            if x in nn_list_r[y]:
                vertexWithoutNeighbor.discard(x)
                vertexWithoutNeighbor.discard(y)
                
        zeroNum_new = len(vertexWithoutNeighbor)
        
        if zeroNum_new == 0:
            return r
            
        if zeroNum_new < zeroNum_start:
            r += 1
        else:
            break

    if len(vertexWithoutNeighbor) > 0:
        weights = {}
        for x in vertexWithoutNeighbor:
            nbrs_x = nn_list_r[x]
            x_weights = []
            
            for i, y_i in enumerate(nbrs_x):
                # Strict distance-based rank calculation
                dists_y = np.linalg.norm(X - X[y_i], axis=1)
                dists_x = np.linalg.norm(X - X[x], axis=1)
                
                dist_xy = dists_x[y_i]
                
                # Rank is the number of strictly closer points + 1
                # This ensures tied points share the same rank mathematically
                rank_y_in_x = np.sum(dists_x < dist_xy) + 1
                rank_x_in_y = np.sum(dists_y < dist_xy) + 1
                
                w_y_x = max(rank_y_in_x, rank_x_in_y)
                x_weights.append(w_y_x)
                
            weights[x] = min(x_weights)
            
        unique_weights = sorted(list(set(weights.values())))
        k = len(unique_weights)
        
        lambd = r
        for i in range(k - 1):
            w_i = unique_weights[i]
            w_next = unique_weights[i + 1]
            if w_next - w_i > sqrt(w_i):
                lambd = w_i
                break
        return lambd
    else:
        return r

def nan_paper_algo2_correct(X):
    """
    Correct NaN Algorithm 2 implementation.
    - Main loop: checks all r neighbors (not just r-th) to catch pairs
      where one member was already removed from vertexWithoutNeighbor.
    - Rank: strict distance-based with the self-distance bug fixed
      (np.sum(dists < dist_xy), not np.sum(...) + 1).
    """
    from math import sqrt

    n = len(X)
    if n <= 1:
        return n

    nbrs = NearestNeighbors(n_neighbors=min(2, n), metric='euclidean',
                            algorithm='kd_tree').fit(X)

    vertexWithoutNeighbor = set(range(n))
    r = 1
    nn_list_r = None

    while len(vertexWithoutNeighbor) > 0:
        if r >= n:
            break

        # Fetch r nearest neighbors (r+1 to absorb possible self-inclusion, then strip)
        _, indices_r = nbrs.kneighbors(X, n_neighbors=min(r + 1, n))
        mask = (indices_r == np.arange(n)[:, None])
        sorted_indices = np.argsort(mask, axis=1, kind='stable')
        nn_list_r = np.take_along_axis(indices_r, sorted_indices, axis=1)[:, :r]

        # O(1) membership lookup per point
        nn_sets = [set(nn_list_r[i]) for i in range(n)]

        zeroNum_start = len(vertexWithoutNeighbor)
        to_remove = set()

        # Check ALL r neighbors of x, not just the r-th.
        # This catches mutual pairs where one member was already removed
        # from vertexWithoutNeighbor (it found a different partner earlier).
        for x in vertexWithoutNeighbor:
            for y in nn_list_r[x]:
                if x in nn_sets[y]:          # x and y are mutual r-NNs
                    to_remove.add(x)
                    to_remove.add(y)
                    break                    # x is settled; move on

        vertexWithoutNeighbor -= to_remove
        zeroNum_new = len(vertexWithoutNeighbor)

        if zeroNum_new == 0:
            return r

        if zeroNum_new < zeroNum_start:
            r += 1
        else:
            break

    # Weight estimation for remaining noise-like isolated points
    if len(vertexWithoutNeighbor) > 0 and nn_list_r is not None:
        weights = {}

        for x in vertexWithoutNeighbor:
            dists_x = np.linalg.norm(X - X[x], axis=1)
            x_weights = []

            for y_i in nn_list_r[x]:
                dists_y = np.linalg.norm(X - X[y_i], axis=1)
                dist_xy = dists_x[y_i]

                # Correct strict rank (ties share same rank):
                #   np.sum(dists < dist_xy) counts self (distance=0 < dist_xy),
                #   which inflates by 1. We want:
                #     (non-self points strictly closer) + 1
                #   = np.sum(dists < dist_xy) - 1 + 1
                #   = np.sum(dists < dist_xy)
                rank_y_in_x = int(np.sum(dists_x < dist_xy))   # NO +1
                rank_x_in_y = int(np.sum(dists_y < dist_xy))   # NO +1

                w_y_x = max(rank_y_in_x, rank_x_in_y)
                x_weights.append(w_y_x)

            if x_weights:
                weights[x] = min(x_weights)

        if not weights:
            return r

        unique_weights = sorted(set(weights.values()))

        lambd = r                               # default if no clear gap found
        for i in range(len(unique_weights) - 1):
            w_i   = unique_weights[i]
            w_next = unique_weights[i + 1]
            if w_next - w_i > sqrt(w_i):       # first significant gap → cutoff
                lambd = w_i
                break

        return lambd
    else:
        return r


def nan_paper_algo2_final_rth(X):
    """
    Algorithm 2 (paper-faithful variant):
    Phase 1 checks ONLY the r-th neighbor of each point in vertexWithoutNeighbor
    per round, exactly as the paper's pseudocode specifies (step 3: "Find rth
    neighbor y of each point x").

    This can miss mutual pairs where the partner was removed in an earlier round
    (see worked example in the analysis). Points that are missed fall through to
    the weight estimation phase.

    Uses:
      - Per-round kneighbors query (O(n*r) space per round)
      - nn_sets for O(1) mutual membership check
      - Batch removal (deterministic, order-independent)
      - Index-based rank for weight calculation
      - Gap condition '>' (find first significant gap)
    """
    from math import sqrt

    n = len(X)
    if n <= 1:
        return n

    nbrs = NearestNeighbors(metric='euclidean', algorithm='kd_tree').fit(X)

    vertexWithoutNeighbor = set(range(n))
    r = 1
    nn_list_r = None

    while vertexWithoutNeighbor:
        if r >= n:
            break

        # Query r+1 neighbors for ALL n points (need all for mutual check)
        _, indices_r = nbrs.kneighbors(X, n_neighbors=min(r + 1, n))
        # Strip self-index: push self to end, then take first r columns
        mask = (indices_r == np.arange(n)[:, None])
        sorted_indices = np.argsort(mask, axis=1, kind='stable')
        nn_list_r = np.take_along_axis(indices_r, sorted_indices, axis=1)[:, :r]

        # Build sets for O(1) mutual membership check
        nn_sets = [set(nn_list_r[i]) for i in range(n)]

        zeroNum_start = len(vertexWithoutNeighbor)
        to_remove = set()

        # Paper-faithful: check ONLY the r-th (newest) neighbor
        for x in vertexWithoutNeighbor:
            y = int(nn_list_r[x, r - 1])       # r-th neighbor of x
            if x in nn_sets[y]:                  # x in y's first r neighbors?
                to_remove.add(x)
                to_remove.add(y)

        vertexWithoutNeighbor -= to_remove
        zeroNum_new = len(vertexWithoutNeighbor)

        if zeroNum_new == 0:
            return r

        if zeroNum_new < zeroNum_start:
            r += 1
        else:
            break   # Plateau — no progress this round

    # --- Phase 2: Weight estimation for remaining isolated points ---
    if vertexWithoutNeighbor and nn_list_r is not None:
        weights = {}

        for x in vertexWithoutNeighbor:
            x_weights = []
            for i, y_i in enumerate(nn_list_r[x]):
                y_i = int(y_i)
                rank_y_in_x = i + 1     # y_i is x's (i+1)-th neighbor

                # Find rank of x in y_i's neighbor list using k-d tree
                # O(n log n) per query, but Phase 2 has very few points
                _, idx_y = nbrs.kneighbors(X[[y_i]], n_neighbors=n)
                row_y = idx_y[0]
                row_y = row_y[row_y != y_i]     # strip self
                rank_x_in_y = int(np.where(row_y == x)[0][0]) + 1

                w = max(rank_y_in_x, rank_x_in_y)
                x_weights.append(w)

            if x_weights:
                weights[x] = min(x_weights)

        if not weights:
            return r

        unique_w = sorted(set(weights.values()))
        lambd = r       # default if no gap found
        for i in range(len(unique_w) - 1):
            if unique_w[i + 1] - unique_w[i] > sqrt(unique_w[i]):
                lambd = unique_w[i]
                break
        return lambd
    else:
        return r


def nan_paper_algo2_final_allr(X):
    """
    Algorithm 2 (all-r-neighbors variant):
    Phase 1 checks ALL r neighbors of each point in vertexWithoutNeighbor per
    round, not just the r-th. This catches mutual pairs where the partner was
    removed in an earlier round (e.g. B removed at r=1, but A↔B is mutual at
    r=2 — A finds B by scanning its full top-r list).

    Uses:
      - Per-round kneighbors query (O(n*r) space per round)
      - nn_sets for O(1) mutual membership check
      - Batch removal (deterministic, order-independent)
      - Index-based rank for weight calculation
      - Gap condition '>' (find first significant gap)
    """
    from math import sqrt

    n = len(X)
    if n <= 1:
        return n

    nbrs = NearestNeighbors(metric='euclidean', algorithm='kd_tree').fit(X)

    vertexWithoutNeighbor = set(range(n))
    r = 1
    nn_list_r = None

    while vertexWithoutNeighbor:
        if r >= n:
            break

        # Query r+1 neighbors for ALL n points (need all for mutual check)
        _, indices_r = nbrs.kneighbors(X, n_neighbors=min(r + 1, n))
        # Strip self-index: push self to end, then take first r columns
        mask = (indices_r == np.arange(n)[:, None])
        sorted_indices = np.argsort(mask, axis=1, kind='stable')
        nn_list_r = np.take_along_axis(indices_r, sorted_indices, axis=1)[:, :r]

        # Build sets for O(1) mutual membership check
        nn_sets = [set(nn_list_r[i]) for i in range(n)]

        zeroNum_start = len(vertexWithoutNeighbor)
        to_remove = set()

        # Check ALL r neighbors of x — catches orphaned mutual pairs
        for x in vertexWithoutNeighbor:
            for y in nn_list_r[x]:
                y = int(y)
                if x in nn_sets[y]:              # x and y are mutual r-NNs
                    to_remove.add(x)
                    to_remove.add(y)
                    break                        # x is settled; move on

        vertexWithoutNeighbor -= to_remove
        zeroNum_new = len(vertexWithoutNeighbor)

        if zeroNum_new == 0:
            return r

        if zeroNum_new < zeroNum_start:
            r += 1
        else:
            break   # Plateau — no progress this round

    # --- Phase 2: Weight estimation for remaining isolated points ---
    if vertexWithoutNeighbor and nn_list_r is not None:
        weights = {}

        for x in vertexWithoutNeighbor:
            x_weights = []
            for i, y_i in enumerate(nn_list_r[x]):
                y_i = int(y_i)
                rank_y_in_x = i + 1     # y_i is x's (i+1)-th neighbor

                # Find rank of x in y_i's neighbor list using k-d tree
                # O(n log n) per query, but Phase 2 has very few points
                _, idx_y = nbrs.kneighbors(X[[y_i]], n_neighbors=n)
                row_y = idx_y[0]
                row_y = row_y[row_y != y_i]     # strip self
                rank_x_in_y = int(np.where(row_y == x)[0][0]) + 1

                w = max(rank_y_in_x, rank_x_in_y)
                x_weights.append(w)

            if x_weights:
                weights[x] = min(x_weights)

        if not weights:
            return r

        unique_w = sorted(set(weights.values()))
        lambd = r       # default if no gap found
        for i in range(len(unique_w) - 1):
            if unique_w[i + 1] - unique_w[i] > sqrt(unique_w[i]):
                lambd = unique_w[i]
                break
        return lambd
    else:
        return r


def nan_reverse_plateau_start(X):
    """
    Nan from Autoglosh NNE paper.
    Uses Reverse Neighbors only.
    Stopping condition of NaN algorithm 1 of NaN paper.
    and taking lambda as plateau start.
    """
    n = len(X)
    if n <= 1:
        return n
    
    nbrs = NearestNeighbors(n_neighbors=min(2, n), metric='euclidean', algorithm='kd_tree').fit(X)
    
    r = 1
    nb = np.zeros(n, dtype=int)
    rep = 0
    prev_cnt = None
    plateau_start = 1
    
    while True:
        if r >= n:
            break
            
        _, indices_r = nbrs.kneighbors(X, n_neighbors=int(r + 1))
        mask = (indices_r == np.arange(n)[:, None])
        sorted_indices = np.argsort(mask, axis=1, kind='stable')
        nn_list_r = np.take_along_axis(indices_r, sorted_indices, axis=1)[:, :r]
        
        y_array = nn_list_r[:, r - 1]
        for y in y_array:
            nb[y] += 1
            
        cnt_r = np.sum(nb == 0)

        if cnt_r != prev_cnt:
            prev_cnt = cnt_r
            plateau_start = r
            rep = 0
        else:
            rep += 1

        if cnt_r == 0 :
            return r
        
        if rep >= sqrt(max(1,r-rep)):
            return plateau_start

        r += 1

    return plateau_start