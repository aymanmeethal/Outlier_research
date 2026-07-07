import numpy as np
# Monkeypatch numpy float/int for covertree compatibility (since numpy 2.0+ removed np.float and np.int)
if not hasattr(np, 'float'):
    np.float = float
if not hasattr(np, 'int'):
    np.int = int

from covertree import CoverTree

# Python 3 compatibility: monkeypatch heap comparison of CoverTree nodes
CoverTree._Node.__lt__ = lambda self, other: id(self) < id(other)
CoverTree._Node.__le__ = lambda self, other: id(self) <= id(other)
CoverTree._Node.__gt__ = lambda self, other: id(self) > id(other)
CoverTree._Node.__ge__ = lambda self, other: id(self) >= id(other)

# pyrefly: ignore [missing-import]
from mlpack import knn
from math import sqrt




def nan_early_term_count_MLPACK(X):
    """
    2. NaN with early termination using Cover Tree from mlpack:
    Terminates when cnt_r == 0 or when the size of unmatched points list repeats (cnt_r == count[r-1]).
    """
    n = len(X)
    if n <= 1:
        return n
    
    # mlpack requires double-precision contiguous float array for reference matrix
    X_double = np.ascontiguousarray(X, dtype=np.float64)
    
    # Build the Cover Tree model once at the beginning
    # We query with k=1 to build the tree model and get output_model
    init_out = knn(reference=X_double, k=1, tree_type='cover')
    model = init_out['output_model']
    
    r = 1
    nb = np.zeros(n, dtype=int)
    count = {0: n}
    
    while True:
        if r >= n:
            break
            
        # Query the pre-built model with k=r+1 neighbors
        output_r = knn(input_model=model, k=int(r + 1))
        indices_r = output_r['neighbors']
        
        # Remove self-loops (where neighbor index is equal to the point index)
        # indices_r is shape (n, r+1)
        mask = (indices_r == np.arange(n)[:, None])
        sorted_indices = np.argsort(mask, axis=1, kind='stable')
        nn_list_r = np.take_along_axis(indices_r, sorted_indices, axis=1)[:, :r]
        
        # Increment natural neighbor degree counts
        y_array = nn_list_r[:, r - 1]
        for y in y_array:
            nb[y] += 1
            
        cnt_r = np.sum(nb == 0)
        count[r] = cnt_r
        
        if cnt_r == 0 or cnt_r == count[r - 1]:
            break
        r += 1
        
    return r


def nan_paper_algo1_plateau_start_MLPACK(X):
    """
    4b. NaN from NaN.pdf paper algorithm 1 using cover tree:
    Resets the rep counter to 0 when cnt changes.
    Returns the plateau start round.
    """
    n = len(X)
    if n <= 1:
        return n

    # mlpack requires double-precision contiguous float array for reference matrix
    X_double = np.ascontiguousarray(X, dtype=np.float64)
    
    # Build the Cover Tree model once at the beginning
    # We query with k=1 to build the tree model and get output_model
    init_out = knn(reference=X_double, k=1, tree_type='cover')
    model = init_out['output_model']


    r = 1
    rep = 0
    prev_cnt = None
    plateau_start = 1
    
    while True:
        if r >= n:
            break
            
        # Query the pre-built model with k=r+1 neighbors
        output_r = knn(input_model=model, k=int(r + 1))
        indices_r = output_r['neighbors']

        # Remove self-loops (where neighbor index is equal to the point index)
        # indices_r is shape (n, r+1)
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


def nan_paper_algo2_final_allr_MLPACK(X):
    """
    Algorithm 2 (all-r-neighbors variant) using mlpack cover tree:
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

    # mlpack requires double-precision contiguous float array for reference matrix
    X_double = np.ascontiguousarray(X, dtype=np.float64)
    
    # Build the Cover Tree model once at the beginning
    init_out = knn(reference=X_double, k=1, tree_type='cover')
    model = init_out['output_model']

    vertexWithoutNeighbor = set(range(n))
    r = 1
    nn_list_r = None

    while vertexWithoutNeighbor:
        if r >= n:
            break

        # Query r+1 neighbors for ALL n points (need all for mutual check) using pre-built cover tree
        output_r = knn(input_model=model, k=int(min(r + 1, n)))
        indices_r = output_r['neighbors']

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
        # Collect all unique neighbors y_i of the points in vertexWithoutNeighbor
        q_indices = sorted(list(set(int(y_i) for x in vertexWithoutNeighbor for y_i in nn_list_r[x])))
        
        # Build query matrix for these specific points
        q_matrix = np.ascontiguousarray(X[q_indices], dtype=np.float64)
        
        # Query these points against the reference set X using cover tree
        output_y = knn(reference=X_double, query=q_matrix, k=int(n), tree_type='cover')
        indices_y = output_y['neighbors']
        
        # Map each y_i index to its sorted neighbor list
        y_to_neighbors = {q_indices[idx]: indices_y[idx] for idx in range(len(q_indices))}
        
        weights = {}

        for x in vertexWithoutNeighbor:
            x_weights = []
            for i, y_i in enumerate(nn_list_r[x]):
                y_i = int(y_i)
                rank_y_in_x = i + 1     # y_i is x's (i+1)-th neighbor

                # Find rank of x in y_i's neighbor list using pre-built cover tree
                # O(n log n) per query, but Phase 2 has very few points
                row_y = y_to_neighbors[y_i]
                row_y = row_y[row_y != y_i]     # strip self
                
                matching_indices = np.where(row_y == x)[0]
                if len(matching_indices) > 0:
                    rank_x_in_y = int(matching_indices[0]) + 1
                else:
                    # If x is not in the neighbor list, set it to n
                    rank_x_in_y = n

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


def nan_reverse_plateau_start_MLPACK(X):
    """
    cover tree implementation
    Nan from Autoglosh NNE paper.
    Uses Reverse Neighbors only.
    Stopping condition of NaN algorithm 1 of NaN paper.
    and taking lambda as plateau start.
    """
    n = len(X)
    if n <= 1:
        return n
    
    # mlpack requires double-precision contiguous float array for reference matrix
    X_double = np.ascontiguousarray(X, dtype=np.float64)
    
    # Build the Cover Tree model once at the beginning
    # We query with k=1 to build the tree model and get output_model
    init_out = knn(reference=X_double, k=1, tree_type='cover')
    model = init_out['output_model']

    r = 1
    nb = np.zeros(n, dtype=int)
    rep = 0
    prev_cnt = None
    plateau_start = 1
    
    while True:
        if r >= n:
            break
            
        # Query the pre-built model with k=r+1 neighbors
        output_r = knn(input_model=model, k=int(r + 1))
        indices_r = output_r['neighbors']

        # Remove self-loops (where neighbor index is equal to the point index)
        # indices_r is shape (n, r+1)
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


def nan_early_term_count_Py(X):
    """
    2. NaN with early termination using python CoverTree:
    Terminates when cnt_r == 0 or when the size of unmatched points list repeats (cnt_r == count[r-1]).
    """
    n = len(X)
    if n <= 1:
        return n
    
    # Construct CoverTree
    ct = CoverTree(X)
    
    r = 1
    nb = np.zeros(n, dtype=int)
    count = {0: n}
    
    while True:
        if r >= n:
            break
            
        # Query the pre-built model with k=r+1 neighbors
        _, indices_r = ct.query(X, k=int(r + 1))
        
        # Remove self-loops (where neighbor index is equal to the point index)
        # indices_r is shape (n, r+1)
        mask = (indices_r == np.arange(n)[:, None])
        sorted_indices = np.argsort(mask, axis=1, kind='stable')
        nn_list_r = np.take_along_axis(indices_r, sorted_indices, axis=1)[:, :r]
        
        # Increment natural neighbor degree counts
        y_array = nn_list_r[:, r - 1]
        for y in y_array:
            nb[y] += 1
            
        cnt_r = np.sum(nb == 0)
        count[r] = cnt_r
        
        if cnt_r == 0 or cnt_r == count[r - 1]:
            break
        r += 1
        
    return r


def nan_paper_algo1_plateau_start_Py(X):
    """
    4b. NaN from NaN.pdf paper algorithm 1 using python CoverTree:
    Resets the rep counter to 0 when cnt changes.
    Returns the plateau start round.
    """
    n = len(X)
    if n <= 1:
        return n

    # Construct CoverTree
    ct = CoverTree(X)

    r = 1
    rep = 0
    prev_cnt = None
    plateau_start = 1
    
    while True:
        if r >= n:
            break
            
        # Query the pre-built model with k=r+1 neighbors
        _, indices_r = ct.query(X, k=int(r + 1))

        # Remove self-loops (where neighbor index is equal to the point index)
        # indices_r is shape (n, r+1)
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


def nan_paper_algo2_final_allr_Py(X):
    """
    Algorithm 2 (all-r-neighbors variant) using python CoverTree:
    Phase 1 checks ALL r neighbors of each point in vertexWithoutNeighbor per
    round, not just the r-th. This catches mutual pairs where the partner was
    removed in an earlier round (e.g. B removed at r=1, but A↔B is mutual at
    r=2 — A finds B by scanning its full top-r list).

    Uses:
      - Per-round kneighbors query
      - nn_sets for O(1) mutual membership check
      - Batch removal (deterministic, order-independent)
      - Index-based rank for weight calculation
      - Gap condition '>' (find first significant gap)
    """
    from math import sqrt

    n = len(X)
    if n <= 1:
        return n

    # Construct CoverTree
    ct = CoverTree(X)

    vertexWithoutNeighbor = set(range(n))
    r = 1
    nn_list_r = None

    while vertexWithoutNeighbor:
        if r >= n:
            break

        # Query r+1 neighbors for ALL n points (need all for mutual check) using pre-built cover tree
        _, indices_r = ct.query(X, k=int(min(r + 1, n)))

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
        # Collect all unique neighbors y_i of the points in vertexWithoutNeighbor
        q_indices = sorted(list(set(int(y_i) for x in vertexWithoutNeighbor for y_i in nn_list_r[x])))
        
        # Build query matrix for these specific points
        q_matrix = X[q_indices]
        
        # Query these points against the reference set X using cover tree
        _, indices_y = ct.query(q_matrix, k=int(n))
        
        # Map each y_i index to its sorted neighbor list
        y_to_neighbors = {q_indices[idx]: indices_y[idx] for idx in range(len(q_indices))}
        
        weights = {}

        for x in vertexWithoutNeighbor:
            x_weights = []
            for i, y_i in enumerate(nn_list_r[x]):
                y_i = int(y_i)
                rank_y_in_x = i + 1     # y_i is x's (i+1)-th neighbor

                # Find rank of x in y_i's neighbor list using pre-built cover tree
                row_y = y_to_neighbors[y_i]
                row_y = row_y[row_y != y_i]     # strip self
                
                matching_indices = np.where(row_y == x)[0]
                if len(matching_indices) > 0:
                    rank_x_in_y = int(matching_indices[0]) + 1
                else:
                    # If x is not in the neighbor list, set it to n
                    rank_x_in_y = n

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


def nan_reverse_plateau_start_Py(X):
    """
    python CoverTree implementation
    Nan from Autoglosh NNE paper.
    Uses Reverse Neighbors only.
    Stopping condition of NaN algorithm 1 of NaN paper.
    and taking lambda as plateau start.
    """
    n = len(X)
    if n <= 1:
        return n
    
    # Construct CoverTree
    ct = CoverTree(X)

    r = 1
    nb = np.zeros(n, dtype=int)
    rep = 0
    prev_cnt = None
    plateau_start = 1
    
    while True:
        if r >= n:
            break
            
        # Query the pre-built model with k=r+1 neighbors
        _, indices_r = ct.query(X, k=int(r + 1))

        # Remove self-loops (where neighbor index is equal to the point index)
        # indices_r is shape (n, r+1)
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


