# distutils: define_macros=NPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION
# cython: boundscheck=False
# cython: nonecheck=False
# cython: wraparound=False
# cython: initializedcheck=False
# Minimum spanning tree single linkage implementation for hdbscan
# Authors: Leland McInnes
# License: 3-clause BSD

# Code to implement a Dual Tree Boruvka Minimimum Spanning Tree computation
# The algorithm is largely tree independent, but fine details of handling
# different tree types has resulted in separate implementations. In
# due course this should be cleaned up to remove unnecessarily duplicated
# code, but it stands for now.
#
# The core idea of the algorithm is to do repeated sweeps through the dataset,
# adding edges to the tree with each sweep until a full tree is formed.
# To do this, start with each node (or point) existing in it's own component.
# On each sweep find all the edges of minimum weight (in this instance
# of minimal mutual reachability distance) that join separate components.
# Add all these edges to the list of edges in the spanning tree, and then
# combine together all the components joined by edges. Begin the next sweep ...
#
# Eventually we end up with only one component, and all edges in we added
# form the minimum spanning tree. The key insight is that each sweep is
# essentially akin to a nearest neighbor search (with the caveat about being
# in separate components), and so can be performed very efficiently using
# a space tree such as a kdtree or ball tree. By using a dual tree formalism
# with a query tree and reference tree we can prune when all points im the
# query node are in the same component, as are all the points of the reference
# node. This allows for rapid pruning in the dual tree traversal in later
# stages. Importantly, we can construct the full tree in O(log N) sweeps
# and since each sweep has complexity equal to that of an all points
# nearest neighbor query within the tree structure we are using we end
# up with sub-quadratic complexity at worst, and in the case of cover
# trees (still to be implemented) we can achieve O(N log N) complexity!
#
# This code is based on the papers:
#
# Fast Euclidean Minimum Spanning Tree: Algorithm, analysis, and applications
# William B. March, Parikshit Ram, Alexander Gray
# Conference: Proceedings of the 16th ACM SIGKDD International Conference on
#  Knowledge Discovery and Data Mining
# 2010
#
# Tree-Independent Dual-Tree Algorithms
# Ryan R. Curtin, William B. March, Parikshit Ram, David V. Anderson,
# Alexander G. Gray, Charles L. Isbell Jr
# 2013, arXiv 1304.4327
#
# As per the sklearn BallTree and KDTree implementations we make use of
# the rdist, which is a faster to compute notion of distance (for example
# in the euclidean case it is the distance squared).
#
# To combine together components in between sweeps we make use of
# a union find data structure. This is a separate implementation
# from that used in the labelling of the single linkage tree as
# we can perform more specific optimizations here for what
# is a simpler version of the structure.

import numpy as np
cimport numpy as np

from libc.float cimport DBL_MAX
from libc.math cimport fabs, pow

from sklearn.neighbors import KDTree, BallTree

import hdbscan.dist_metrics as dist_metrics
cimport hdbscan.dist_metrics as dist_metrics

from joblib import Parallel, delayed

from libc.stdlib cimport malloc, free
from libc.string cimport memcpy
from CoverTree._cover_tree cimport CoverTreeNode
from CoverTree._cover_tree cimport ChildData, std_sort
from CoverTree._cover_tree cimport euclidean_avx2, manhattan_avx2, chebyshev_avx2
from CoverTree._cover_tree import CoverTree

cdef np.double_t INF = np.inf


# ---------------------------------------------------------------------------
# BoruvkaCtx: C struct packing all arrays for the fast dual-tree traversal.
# Eliminates memoryview / self. attribute overhead in the tight recursive loop.
# ---------------------------------------------------------------------------
cdef struct BoruvkaCtx:
    # Tree structure (from _flatten_tree)
    const np.double_t* data     # raw point data [num_points * num_features]
    np.intp_t nfeat             # num_features
    np.intp_t* C                # node_point_index[node_id] -> point index
    np.double_t* R              # node_max_dist[node_id] -> radius
    np.intp_t* cstart           # node_children_start[node_id]
    np.intp_t* cnum             # node_num_children[node_id]
    np.intp_t* cval             # children_val[offset] -> child node_id
    np.intp_t* lvl              # node_level[node_id]
    np.int8_t* is_leaf          # node_is_leaf[node_id]
    np.intp_t* par              # node_parent[node_id]

    # Boruvka-specific state
    np.intp_t* comp_of_point    # component_of_point[point_id]
    np.intp_t* comp_of_node     # component_of_node[node_id]
    np.double_t* bounds         # bounds[node_id] (pruning upper bound)
    np.double_t* cand_dist      # candidate_distance[component_id]
    np.intp_t* cand_neighbor    # candidate_neighbor[component_id]
    np.intp_t* cand_point       # candidate_point[component_id]
    np.double_t* core_dist      # core_distance[point_id]
    np.double_t alpha

    # Descendant tracking for exact bound tightening
    np.intp_t* dstart           # descendant start index into subpts
    np.intp_t* dend             # descendant end index into subpts
    np.intp_t* ndc              # descendant count
    np.intp_t* subpts           # flat list of descendant point indices


# Define the NodeData struct used in sklearn trees for faster
# access to the node data internals in Cython.
cdef struct NodeData_t:
    np.intp_t idx_start
    np.intp_t idx_end
    np.intp_t is_leaf
    np.double_t radius


# Define a function giving the minimum distance between two
# nodes of a ball tree
cdef inline np.double_t balltree_min_dist_dual(
    np.double_t radius1,
    np.double_t radius2,
    np.intp_t node1,
    np.intp_t node2,
    np.double_t[:, ::1] centroid_dist) except -1 nogil:

    cdef np.double_t dist_pt = centroid_dist[node1, node2]
    return max(0, (dist_pt - radius1 - radius2))


# Define a function giving the minimum distance between two
# nodes of a kd-tree
cdef inline np.double_t kdtree_min_dist_dual(
    dist_metrics.DistanceMetric metric,
    np.intp_t node1,
    np.intp_t node2,
    np.double_t[:, :, ::1] node_bounds,
    np.intp_t num_features) except -1:

    cdef np.double_t d, d1, d2, rdist = 0.0
    cdef np.double_t zero = 0.0
    cdef np.intp_t j

    if metric.p == INF:
        for j in range(num_features):
            d1 = (node_bounds[0, node1, j] -
                  node_bounds[1, node2, j])
            d2 = (node_bounds[0, node2, j] -
                  node_bounds[1, node1, j])
            d = (d1 + fabs(d1)) + (d2 + fabs(d2))

            rdist = max(rdist, 0.5 * d)
    else:
        # here we'll use the fact that x + abs(x) = 2 * max(x, 0)
        for j in range(num_features):
            d1 = (node_bounds[0, node1, j] -
                  node_bounds[1, node2, j])
            d2 = (node_bounds[0, node2, j] -
                  node_bounds[1, node1, j])
            d = (d1 + fabs(d1)) + (d2 + fabs(d2))

            rdist += pow(0.5 * d, metric.p)

    return metric._rdist_to_dist(rdist)


# As above, but this time we use the rdist as per the kdtree
# implementation. This allows us to release the GIL over
# larger sections of code
cdef inline np.double_t kdtree_min_rdist_dual(
    dist_metrics.DistanceMetric metric,
    np.intp_t node1,
    np.intp_t node2,
    np.double_t[:, :, ::1] node_bounds,
    np.intp_t num_features) except -1 nogil:

    cdef np.double_t d, d1, d2, rdist = 0.0
    cdef np.double_t zero = 0.0
    cdef np.intp_t j

    if metric.p == INF:
        for j in range(num_features):
            d1 = (node_bounds[0, node1, j] -
                  node_bounds[1, node2, j])
            d2 = (node_bounds[0, node2, j] -
                  node_bounds[1, node1, j])
            d = (d1 + fabs(d1)) + (d2 + fabs(d2))

            rdist = max(rdist, 0.5 * d)
    else:
        # here we'll use the fact that x + abs(x) = 2 * max(x, 0)
        for j in range(num_features):
            d1 = (node_bounds[0, node1, j] -
                  node_bounds[1, node2, j])
            d2 = (node_bounds[0, node2, j] -
                  node_bounds[1, node1, j])
            d = (d1 + fabs(d1)) + (d2 + fabs(d2))

            rdist += pow(0.5 * d, metric.p)

    return rdist


cdef class BoruvkaUnionFind (object):
    """Efficient union find implementation.

    Parameters
    ----------

    size : int
        The total size of the set of objects to
        track via the union find structure.

    Attributes
    ----------

    is_component : array of bool; shape (size, 1)
        Array specifying whether each element of the
        set is the root node, or identifier for
        a component.
    """

    cdef np.ndarray _parent_arr
    cdef np.intp_t[::1] _parent
    cdef np.ndarray _rank_arr
    cdef np.uint8_t[::1] _rank
    cdef np.ndarray is_component

    def __init__(self, size):
        self._parent_arr = np.arange(size, dtype=np.intp)
        self._parent = (<np.intp_t[:size:1]> (<np.intp_t *>
                                              self._parent_arr.data))
        self._rank_arr = np.zeros(size, dtype=np.uint8)
        self._rank = (<np.uint8_t[:size:1]> (<np.uint8_t *>
                                             self._rank_arr.data))
        self.is_component = np.ones(size, dtype=bool)

    cdef int union_(self, np.intp_t x, np.intp_t y) except -1:
        """Union together elements x and y"""
        cdef np.intp_t x_root = self.find(x)
        cdef np.intp_t y_root = self.find(y)

        if x_root == y_root:
            return 0

        if self._rank[x_root] < self._rank[y_root]:
            self._parent[x_root] = y_root
            self.is_component[x_root] = False
        elif self._rank[x_root] > self._rank[y_root]:
            self._parent[y_root] = x_root
            self.is_component[y_root] = False
        else:
            self._rank[x_root] += 1
            self._parent[y_root] = x_root
            self.is_component[y_root] = False

        return 0

    cdef np.intp_t find(self, np.intp_t x) except -1:
        """Find the root or identifier for the component that x is in"""
        cdef np.intp_t x_parent
        cdef np.intp_t x_grandparent

        x_parent = self._parent[x]
        while True:
            if x_parent == x:
                return x
            x_grandparent = self._parent[x_parent]
            self._parent[x] = x_grandparent
            x = x_parent
            x_parent = x_grandparent

    cdef np.ndarray[np.intp_t, ndim=1] components(self):
        """Return an array of all component roots/identifiers"""
        return self.is_component.nonzero()[0]


def _core_dist_query(tree, data, min_samples):
    return tree.query(data, k=min_samples, dualtree=True, breadth_first=True)


cdef class KDTreeBoruvkaAlgorithm (object):
    """A Dual Tree Boruvka Algorithm implemented for the sklearn
    KDTree space tree implementation.

    Parameters
    ----------

    tree : KDTree
        The kd-tree to run Dual Tree Boruvka over.

    min_samples : int, optional (default= 5)
        The min_samples parameter of HDBSCAN used to
        determine core distances.

    metric : string, optional (default='euclidean')
        The metric used to compute distances for the tree

    leaf_size : int, optional (default=20)
        The Boruvka algorithm benefits from a smaller leaf size than
        standard kd-tree nearest neighbor searches. The tree passed in
        is used for a kNN search for core distance. A second tree is
        constructed with a smaller leaf size for Boruvka; this is that
        leaf size.

    alpha : float, optional (default=1.0)
        The alpha distance scaling parameter as per Robust Single Linkage.

    approx_min_span_tree : bool, optional (default=False)
        Take shortcuts and only approximate the min spanning tree.
        This is considerably faster but does not return a true
        minimal spanning tree.

    n_jobs : int, optional (default=4)
        The number of parallel jobs used to compute core distances.

    **kwargs :
        Keyword args passed to the metric.
    """

    cdef object tree
    cdef object core_dist_tree
    cdef dist_metrics.DistanceMetric dist
    cdef np.ndarray _data
    cdef np.double_t[:, ::1] _raw_data
    cdef np.double_t[:, :, ::1] node_bounds
    cdef np.double_t alpha
    cdef np.int8_t approx_min_span_tree
    cdef np.intp_t n_jobs
    cdef np.intp_t min_samples
    cdef np.intp_t num_points
    cdef np.intp_t num_nodes
    cdef np.intp_t num_features

    cdef public np.double_t[::1] core_distance
    cdef public np.double_t[::1] bounds
    cdef public np.intp_t[::1] component_of_point
    cdef public np.intp_t[::1] component_of_node
    cdef public np.intp_t[::1] candidate_neighbor
    cdef public np.intp_t[::1] candidate_point
    cdef public np.double_t[::1] candidate_distance
    cdef public np.double_t[:, ::1] centroid_distances
    cdef public np.intp_t[::1] idx_array
    cdef public NodeData_t[::1] node_data
    cdef BoruvkaUnionFind component_union_find
    cdef np.ndarray edges
    cdef np.intp_t num_edges

    cdef np.intp_t *component_of_point_ptr
    cdef np.intp_t *component_of_node_ptr
    cdef np.double_t *candidate_distance_ptr
    cdef np.intp_t *candidate_neighbor_ptr
    cdef np.intp_t *candidate_point_ptr
    cdef np.double_t *core_distance_ptr
    cdef np.double_t *bounds_ptr

    cdef np.ndarray components
    cdef public np.ndarray neighbor_arr
    cdef public np.ndarray core_distance_arr
    cdef np.ndarray bounds_arr
    cdef np.ndarray _centroid_distances_arr
    cdef np.ndarray component_of_point_arr
    cdef np.ndarray component_of_node_arr
    cdef np.ndarray candidate_point_arr
    cdef np.ndarray candidate_neighbor_arr
    cdef np.ndarray candidate_distance_arr

    def __init__(self, tree, min_samples=5, metric='euclidean', leaf_size=20,
                 alpha=1.0, approx_min_span_tree=False, n_jobs=4, **kwargs):

        self.core_dist_tree = tree
        self.tree = KDTree(tree.data, metric=metric, leaf_size=leaf_size,
                           **kwargs)
        self._data = np.array(self.tree.data)
        self._raw_data = self.tree.data
        self.node_bounds = self.tree.node_bounds
        self.min_samples = min_samples
        self.alpha = alpha
        self.approx_min_span_tree = approx_min_span_tree
        self.n_jobs = n_jobs

        self.num_points = self.tree.data.shape[0]
        self.num_features = self.tree.data.shape[1]
        self.num_nodes = self.tree.node_data.shape[0]

        self.dist = dist_metrics.DistanceMetric.get_metric(metric, **kwargs)

        self.components = np.arange(self.num_points)
        self.bounds_arr = np.empty(self.num_nodes, np.double)
        self.component_of_point_arr = np.empty(self.num_points, dtype=np.intp)
        self.component_of_node_arr = np.empty(self.num_nodes, dtype=np.intp)
        self.candidate_neighbor_arr = np.empty(self.num_points, dtype=np.intp)
        self.candidate_point_arr = np.empty(self.num_points, dtype=np.intp)
        self.candidate_distance_arr = np.empty(self.num_points,
                                               dtype=np.double)
        self.component_union_find = BoruvkaUnionFind(self.num_points)

        self.edges = np.empty((self.num_points - 1, 3))
        self.num_edges = 0

        self.idx_array = self.tree.idx_array
        self.node_data = self.tree.node_data

        self.bounds = (<np.double_t[:self.num_nodes:1]> (<np.double_t *>
                                                         self.bounds_arr.data))
        self.component_of_point = (<np.intp_t[:self.num_points:1]> (
            <np.intp_t *> self.component_of_point_arr.data))
        self.component_of_node = (<np.intp_t[:self.num_nodes:1]> (
            <np.intp_t *> self.component_of_node_arr.data))
        self.candidate_neighbor = (<np.intp_t[:self.num_points:1]> (
            <np.intp_t *> self.candidate_neighbor_arr.data))
        self.candidate_point = (<np.intp_t[:self.num_points:1]> (
            <np.intp_t *> self.candidate_point_arr.data))
        self.candidate_distance = (<np.double_t[:self.num_points:1]> (
            <np.double_t *> self.candidate_distance_arr.data))

        # self._centroid_distances_arr = self.dist.pairwise(
        #     self.tree.node_bounds[0])
        # self.centroid_distances = (
        #     <np.double_t [:self.num_nodes,
        #                   :self.num_nodes:1]> (
        #                       <np.double_t *>
        #                       self._centroid_distances_arr.data))

        self._initialize_components()
        self._compute_bounds()

        # Set up fast pointer access to arrays
        self.component_of_point_ptr = <np.intp_t *> &self.component_of_point[0]
        self.component_of_node_ptr = <np.intp_t *> &self.component_of_node[0]
        self.candidate_distance_ptr = (
            <np.double_t *> &self.candidate_distance[0])
        self.candidate_neighbor_ptr = <np.intp_t *> &self.candidate_neighbor[0]
        self.candidate_point_ptr = <np.intp_t *> &self.candidate_point[0]
        self.core_distance_ptr = <np.double_t *> &self.core_distance[0]
        self.bounds_ptr = <np.double_t *> &self.bounds[0]

    cdef _compute_bounds(self):
        """Initialize core distances"""

        cdef np.intp_t n
        cdef np.intp_t i
        cdef np.intp_t m

        cdef np.ndarray[np.double_t, ndim=2] knn_dist
        cdef np.ndarray[np.intp_t, ndim=2] knn_indices

        # A shortcut: if we have a lot of points then we can split the points
        # into four piles and query them in parallel. On multicore systems
        # (most systems) this amounts to a 2x-3x wall clock improvement.
        if self.tree.data.shape[0] > 16384 and self.n_jobs > 1:
            split_cnt = self.num_points // self.n_jobs
            datasets = []
            for i in range(self.n_jobs):
                if i == self.n_jobs - 1:
                    datasets.append(np.asarray(self.tree.data[i*split_cnt:]))
                else:
                    datasets.append(np.asarray(self.tree.data[i*split_cnt:(i+1)*split_cnt]))

            knn_data = Parallel(n_jobs=self.n_jobs, max_nbytes=None)(
                delayed(_core_dist_query)
                (self.core_dist_tree, points,
                 self.min_samples + 1)
                for points in datasets)
            knn_dist = np.vstack([x[0] for x in knn_data])
            knn_indices = np.vstack([x[1] for x in knn_data])
        else:
            knn_dist, knn_indices = self.core_dist_tree.query(
                self.tree.data,
                k=self.min_samples + 1,
                dualtree=True,
                breadth_first=True)

        self.neighbor_arr = knn_indices[:, 1:]
        self.core_distance_arr = knn_dist[:, self.min_samples].copy()
        self.core_distance = (<np.double_t[:self.num_points:1]> (
            <np.double_t *> self.core_distance_arr.data))

        # Since we do everything in terms of rdist to free up the GIL
        # we need to convert all the core distances beforehand
        # to make comparison feasible.
        for n in range(self.num_points):
            self.core_distance[n] = self.dist._dist_to_rdist(
                self.core_distance[n])

        # Since we already computed NN distances for the min_samples closest
        # points we can use this to do the first round of boruvka -- we won't
        # get every point due to core_distance/mutual reachability distance
        # issues, but we'll get quite a few, and they are the hard ones to
        # get, so fill in any we can and then run update components.
        for n in range(self.num_points):
            for i in range(0, self.min_samples + 1):
                m = knn_indices[n, i]
                if n == m:
                    continue
                if self.core_distance[m] <= self.core_distance[n]:
                    self.candidate_point[n] = n
                    self.candidate_neighbor[n] = m
                    self.candidate_distance[n] = self.core_distance[n]
                    break

        self.update_components()

        for n in range(self.num_nodes):
            self.bounds_arr[n] = <np.double_t> DBL_MAX

    cdef _initialize_components(self):
        """Initialize components of the min spanning tree (eventually there
        is only one component; initially each point is its own component)"""

        cdef np.intp_t n

        for n in range(self.num_points):
            self.component_of_point[n] = n
            self.candidate_neighbor[n] = -1
            self.candidate_point[n] = -1
            self.candidate_distance[n] = DBL_MAX

        for n in range(self.num_nodes):
            self.component_of_node[n] = -(n+1)

    cdef int update_components(self) except -1:
        """Having found the nearest neighbor not in the same component for
        each current component (via tree traversal), run through adding
        edges to the min spanning tree and recomputing components via
        union find."""

        cdef np.intp_t source
        cdef np.intp_t sink
        cdef np.intp_t c
        cdef np.intp_t component
        cdef np.intp_t n
        cdef np.intp_t i
        cdef np.intp_t p
        cdef np.intp_t current_component
        cdef np.intp_t current_source_component
        cdef np.intp_t current_sink_component
        cdef np.intp_t child1
        cdef np.intp_t child2

        cdef NodeData_t node_info

        # For each component there should be a:
        #   - candidate point (a point in the component)
        #   - candiate neighbor (the point to join with)
        #   - candidate_distance (the distance from point to neighbor)
        #
        # We will go through and and an edge to the edge list
        # for each of these, and the union the two points
        # together in the union find structure

        for c in range(self.components.shape[0]):
            component = self.components[c]
            source = self.candidate_point[component]
            sink = self.candidate_neighbor[component]
            if source == -1 or sink == -1:
                continue
                # raise ValueError('Source or sink of edge is not defined!')
            current_source_component = self.component_union_find.find(source)
            current_sink_component = self.component_union_find.find(sink)
            if current_source_component == current_sink_component:
                # We've already joined these, so ignore this edge
                self.candidate_point[component] = -1
                self.candidate_neighbor[component] = -1
                self.candidate_distance[component] = DBL_MAX
                continue
            self.edges[self.num_edges, 0] = source
            self.edges[self.num_edges, 1] = sink
            self.edges[self.num_edges, 2] = self.dist._rdist_to_dist(
                self.candidate_distance[component])
            self.num_edges += 1

            self.component_union_find.union_(source, sink)

            # Reset everything,and check if we're done
            self.candidate_distance[component] = DBL_MAX
            if self.num_edges == self.num_points - 1:
                self.components = self.component_union_find.components()
                return self.components.shape[0]

        # After having joined everything in the union find data
        # structure we need to go through and determine the components
        # of each point for easy lookup.
        #
        # Have done that we then go through and set the component
        # of each node, as this provides fast pruning in later
        # tree traversals.
        for n in range(self.tree.data.shape[0]):
            self.component_of_point[n] = self.component_union_find.find(n)

        for n in range(self.tree.node_data.shape[0] - 1, -1, -1):
            node_info = self.node_data[n]
            # Case 1:
            #    If the node is a leaf we need to check that every point
            #    in the node is of the same component
            if node_info.is_leaf:
                current_component = self.component_of_point[
                    self.idx_array[node_info.idx_start]]
                for i in range(node_info.idx_start + 1, node_info.idx_end):
                    p = self.idx_array[i]
                    if self.component_of_point[p] != current_component:
                        break
                else:
                    self.component_of_node[n] = current_component
            # Case 2:
            #    If the node is not a leaf we only need to check
            #    that both child nodes are in the same component
            else:
                child1 = 2 * n + 1
                child2 = 2 * n + 2
                if (self.component_of_node[child1] ==
                        self.component_of_node[child2]):
                    self.component_of_node[n] = self.component_of_node[child1]

        # Since we're working with mutual reachability distance we often have
        # ties or near ties; because of that we can benefit by not resetting
        # the bounds unless we get stuck (don't join any components). Thus
        # we check for that, and only reset bounds in the case where we have
        # the same number of components as we did going in. This doesn't
        # produce a true min spanning tree, but only and approximation
        # Thus only do this if the caller is willing to accept such
        if self.approx_min_span_tree:
            last_num_components = self.components.shape[0]
            self.components = self.component_union_find.components()

            if self.components.shape[0] == last_num_components:
                # Reset bounds
                for n in range(self.num_nodes):
                    self.bounds_arr[n] = <np.double_t> DBL_MAX
        else:
            self.components = self.component_union_find.components()

            for n in range(self.num_nodes):
                self.bounds_arr[n] = <np.double_t> DBL_MAX

        return self.components.shape[0]

    cdef int dual_tree_traversal(self, np.intp_t node1,
                                 np.intp_t node2) except -1 nogil:
        """Perform a dual tree traversal, pruning wherever possible, to find
        the nearest neighbor not in the same component for each component.
        This is akin to a standard dual tree NN search, but we also prune
        whenever all points in query and reference nodes are in the same
        component."""

        cdef np.intp_t[::1] point_indices1, point_indices2

        cdef np.intp_t i
        cdef np.intp_t j

        cdef np.intp_t p
        cdef np.intp_t q

        cdef np.intp_t parent
        cdef np.intp_t child1
        cdef np.intp_t child2

        cdef double node_dist

        cdef NodeData_t node1_info = self.node_data[node1]
        cdef NodeData_t node2_info = self.node_data[node2]
        cdef NodeData_t parent_info
        cdef NodeData_t left_info
        cdef NodeData_t right_info

        cdef np.intp_t component1
        cdef np.intp_t component2

        cdef np.double_t *raw_data = (<np.double_t *> &self._raw_data[0, 0])
        cdef np.double_t d

        cdef np.double_t mr_dist

        cdef np.double_t new_bound
        cdef np.double_t new_upper_bound
        cdef np.double_t new_lower_bound
        cdef np.double_t bound_max
        cdef np.double_t bound_min

        cdef np.intp_t left
        cdef np.intp_t right
        cdef np.double_t left_dist
        cdef np.double_t right_dist

        # Compute the distance between the query and reference nodes
        node_dist = kdtree_min_rdist_dual(self.dist,
                                          node1, node2, self.node_bounds,
                                          self.num_features)

        # If the distance between the nodes is less than the current bound for
        # the query and the nodes are not in the same component continue;
        # otherwise we get to prune this branch and return early.
        if node_dist < self.bounds_ptr[node1]:
            if (self.component_of_node_ptr[node1] ==
                self.component_of_node_ptr[node2] and
                    self.component_of_node_ptr[node1] >= 0):
                return 0
        else:
            return 0

        # Case 1: Both nodes are leaves
        #       for each pair of points in node1 x node2 we need
        #       to compute the distance and see if it better than
        #       the current nearest neighbor for the component of
        #       the point in the query node.
        #
        #       We get to take some shortcuts:
        #           - if the core distance for a point is larger than
        #             the distance to the nearst neighbor of the
        #             component of the point ... then we can't get
        #             a better mutual reachability distance and we
        #             can skip computing anything for that point
        #           - if the points are in the same component we
        #             don't have to compute the distance.
        #
        #       We also have some catches:
        #           - we need to compute mutual reachability distance
        #             not just the ordinary distance; this involves
        #             fiddling with core distances.
        #           - We need to scale distances according to alpha,
        #             but don't want to lose performance in the case
        #             that alpha is 1.0.
        #
        #       Finally we can compute new bounds for the query node
        #       based on the distances found here, so do that and
        #       propagate the results up the tree.
        if node1_info.is_leaf and node2_info.is_leaf:

            new_upper_bound = 0.0
            new_lower_bound = DBL_MAX

            point_indices1 = self.idx_array[node1_info.idx_start:
                                            node1_info.idx_end]
            point_indices2 = self.idx_array[node2_info.idx_start:
                                            node2_info.idx_end]

            for i in range(point_indices1.shape[0]):

                p = point_indices1[i]
                component1 = self.component_of_point_ptr[p]

                if (self.core_distance_ptr[p] >
                        self.candidate_distance_ptr[component1]):
                    continue

                for j in range(point_indices2.shape[0]):

                    q = point_indices2[j]
                    component2 = self.component_of_point_ptr[q]

                    if (self.core_distance_ptr[q] >
                            self.candidate_distance_ptr[component1]):
                        continue

                    if component1 != component2:

                        d = self.dist.rdist(&raw_data[self.num_features * p],
                                            &raw_data[self.num_features * q],
                                            self.num_features)

                        # mr_dist = max(distances[i, j],
                        #               self.core_distance_ptr[p],
                        #               self.core_distance_ptr[q])
                        if self.alpha != 1.0:
                            mr_dist = max(d / self.alpha,
                                          self.core_distance_ptr[p],
                                          self.core_distance_ptr[q])
                        else:
                            mr_dist = max(d, self.core_distance_ptr[p],
                                          self.core_distance_ptr[q])
                        if mr_dist < self.candidate_distance_ptr[component1]:
                            self.candidate_distance_ptr[component1] = mr_dist
                            self.candidate_neighbor_ptr[component1] = q
                            self.candidate_point_ptr[component1] = p

                new_upper_bound = max(new_upper_bound,
                                      self.candidate_distance_ptr[component1])
                new_lower_bound = min(new_lower_bound,
                                      self.candidate_distance_ptr[component1])

            # Compute new bounds for the query node, and
            # then propagate the results of that computation
            # up the tree.
            new_bound = min(new_upper_bound,
                            new_lower_bound + 2 * self.dist._dist_to_rdist(node1_info.radius))
            # new_bound = new_upper_bound
            if new_bound < self.bounds_ptr[node1]:
                self.bounds_ptr[node1] = new_bound

                # Propagate bounds up the tree
                while node1 > 0:
                    parent = (node1 - 1) // 2
                    left = 2 * parent + 1
                    right = 2 * parent + 2

                    parent_info = self.node_data[parent]
                    left_info = self.node_data[left]
                    right_info = self.node_data[right]

                    new_bound = max(self.bounds_ptr[left],
                                    self.bounds_ptr[right])

                    if new_bound < self.bounds_ptr[parent]:
                        self.bounds_ptr[parent] = new_bound
                        node1 = parent
                    else:
                        break

        # Case 2a: The query node is a leaf, or is smaller than
        #          the reference node.
        #
        #       We descend in the reference tree. We first
        #       compute distances between nodes to determine
        #       whether we should prioritise the left or
        #       right branch in the reference tree.
        elif node1_info.is_leaf or (not node2_info.is_leaf and
                                    node2_info.radius > node1_info.radius):

            left = 2 * node2 + 1
            right = 2 * node2 + 2

            node2_info = self.node_data[left]

            left_dist = kdtree_min_rdist_dual(self.dist,
                                              node1, left,
                                              self.node_bounds,
                                              self.num_features)

            node2_info = self.node_data[right]

            right_dist = kdtree_min_rdist_dual(self.dist,
                                               node1, right,
                                               self.node_bounds,
                                               self.num_features)

            if left_dist < right_dist:
                self.dual_tree_traversal(node1, left)
                self.dual_tree_traversal(node1, right)
            else:
                self.dual_tree_traversal(node1, right)
                self.dual_tree_traversal(node1, left)

        # Case 2b: The reference node is a leaf, or is smaller than
        #          the query node.
        #
        #       We descend in the query tree. We first
        #       compute distances between nodes to determine
        #       whether we should prioritise the left or
        #       right branch in the query tree.
        else:
            left = 2 * node1 + 1
            right = 2 * node1 + 2

            node1_info = self.node_data[left]

            left_dist = kdtree_min_rdist_dual(self.dist,
                                              left, node2,
                                              self.node_bounds,
                                              self.num_features)

            node1_info = self.node_data[right]

            right_dist = kdtree_min_rdist_dual(self.dist,
                                               right, node2,
                                               self.node_bounds,
                                               self.num_features)

            if left_dist < right_dist:
                self.dual_tree_traversal(left, node2)
                self.dual_tree_traversal(right, node2)
            else:
                self.dual_tree_traversal(right, node2)
                self.dual_tree_traversal(left, node2)

        return 0

    def spanning_tree(self):
        """Compute the minimum spanning tree of the data held by
        the tree passed in at construction"""

        # cdef np.intp_t num_components
        # cdef np.intp_t num_nodes

        num_components = self.tree.data.shape[0]
        num_nodes = self.tree.node_data.shape[0]
        iteration = 0
        while num_components > 1:
            self.dual_tree_traversal(0, 0)
            num_components = self.update_components()

        return self.edges


cdef class BallTreeBoruvkaAlgorithm (object):
    """A Dual Tree Boruvka Algorithm implemented for the sklearn
    BallTree space tree implementation.

    Parameters
    ----------

    tree : BallTree
        The ball-tree to run Dual Tree Boruvka over.

    min_samples : int, optional (default=5)
        The min_samples parameter of HDBSCAN used to
        determine core distances.

    metric : string, optional (default='euclidean')
        The metric used to compute distances for the tree

    leaf_size : int, optional (default=20)
        The Boruvka algorithm benefits from a smaller leaf size than
        standard kd-tree nearest neighbor searches. The tree passed in
        is used for a kNN search for core distance. A second tree is
        constructed with a smaller leaf size for Boruvka; this is that
        leaf size.

    alpha : float, optional (default=1.0)
        The alpha distance scaling parameter as per Robust Single Linkage.

    approx_min_span_tree : bool (default False)
        Take shortcuts and only approximate the min spanning tree.
        This is considerably faster but does not return a true
        minimal spanning tree.

    n_jobs : int, optional (default=4)
        The number of parallel jobs used to compute core distances.

    **kwargs :
        Keyword args passed to the metric.
    """

    cdef object tree
    cdef object core_dist_tree
    cdef dist_metrics.DistanceMetric dist
    cdef np.ndarray _data
    cdef np.double_t[:, ::1] _raw_data
    cdef np.double_t alpha
    cdef np.int8_t approx_min_span_tree
    cdef np.intp_t n_jobs
    cdef np.intp_t min_samples
    cdef np.intp_t num_points
    cdef np.intp_t num_nodes
    cdef np.intp_t num_features

    cdef public np.double_t[::1] core_distance
    cdef public np.double_t[::1] bounds
    cdef public np.intp_t[::1] component_of_point
    cdef public np.intp_t[::1] component_of_node
    cdef public np.intp_t[::1] candidate_neighbor
    cdef public np.intp_t[::1] candidate_point
    cdef public np.double_t[::1] candidate_distance
    cdef public np.double_t[:, ::1] centroid_distances
    cdef public np.intp_t[::1] idx_array
    cdef public NodeData_t[::1] node_data
    cdef BoruvkaUnionFind component_union_find
    cdef np.ndarray edges
    cdef np.intp_t num_edges

    cdef np.intp_t *component_of_point_ptr
    cdef np.intp_t *component_of_node_ptr
    cdef np.double_t *candidate_distance_ptr
    cdef np.intp_t *candidate_neighbor_ptr
    cdef np.intp_t *candidate_point_ptr
    cdef np.double_t *core_distance_ptr
    cdef np.double_t *bounds_ptr

    cdef np.ndarray components
    cdef public np.ndarray core_distance_arr
    cdef public np.ndarray neighbor_arr
    cdef np.ndarray bounds_arr
    cdef np.ndarray _centroid_distances_arr
    cdef np.ndarray component_of_point_arr
    cdef np.ndarray component_of_node_arr
    cdef np.ndarray candidate_point_arr
    cdef np.ndarray candidate_neighbor_arr
    cdef np.ndarray candidate_distance_arr

    def __init__(self, tree, min_samples=5, metric='euclidean',
                 alpha=1.0, leaf_size=20, approx_min_span_tree=False, n_jobs=4,
                 **kwargs):

        self.core_dist_tree = tree
        self.tree = BallTree(tree.data, metric=metric, leaf_size=leaf_size,
                             **kwargs)
        self._data = np.array(self.tree.data)
        self._raw_data = self.tree.data
        self.min_samples = min_samples
        self.alpha = alpha
        self.approx_min_span_tree = approx_min_span_tree
        self.n_jobs = n_jobs

        self.num_points = self.tree.data.shape[0]
        self.num_features = self.tree.data.shape[1]
        self.num_nodes = self.tree.node_data.shape[0]

        self.dist = dist_metrics.DistanceMetric.get_metric(metric, **kwargs)

        self.components = np.arange(self.num_points)
        self.bounds_arr = np.empty(self.num_nodes, np.double)
        self.component_of_point_arr = np.empty(self.num_points, dtype=np.intp)
        self.component_of_node_arr = np.empty(self.num_nodes, dtype=np.intp)
        self.candidate_neighbor_arr = np.empty(self.num_points, dtype=np.intp)
        self.candidate_point_arr = np.empty(self.num_points, dtype=np.intp)
        self.candidate_distance_arr = np.empty(self.num_points,
                                               dtype=np.double)
        self.component_union_find = BoruvkaUnionFind(self.num_points)

        self.edges = np.empty((self.num_points - 1, 3))
        self.num_edges = 0

        self.idx_array = self.tree.idx_array
        self.node_data = self.tree.node_data

        self.bounds = (<np.double_t[:self.num_nodes:1]> (<np.double_t *>
                                                         self.bounds_arr.data))
        self.component_of_point = (<np.intp_t[:self.num_points:1]> (
            <np.intp_t *> self.component_of_point_arr.data))
        self.component_of_node = (<np.intp_t[:self.num_nodes:1]> (
            <np.intp_t *> self.component_of_node_arr.data))
        self.candidate_neighbor = (<np.intp_t[:self.num_points:1]> (
            <np.intp_t *> self.candidate_neighbor_arr.data))
        self.candidate_point = (<np.intp_t[:self.num_points:1]> (
            <np.intp_t *> self.candidate_point_arr.data))
        self.candidate_distance = (<np.double_t[:self.num_points:1]> (
            <np.double_t *> self.candidate_distance_arr.data))

        self._centroid_distances_arr = self.dist.pairwise(
            self.tree.node_bounds[0])
        self.centroid_distances = (
            <np.double_t[:self.num_nodes,
                         :self.num_nodes:1]> (
                             <np.double_t *> self._centroid_distances_arr.data))

        self._initialize_components()
        self._compute_bounds()

        # Set up fast pointer access to arrays
        self.component_of_point_ptr = <np.intp_t *> &self.component_of_point[0]
        self.component_of_node_ptr = <np.intp_t *> &self.component_of_node[0]
        self.candidate_distance_ptr = <np.double_t *> &self.candidate_distance[0]
        self.candidate_neighbor_ptr = <np.intp_t *> &self.candidate_neighbor[0]
        self.candidate_point_ptr = <np.intp_t *> &self.candidate_point[0]
        self.core_distance_ptr = <np.double_t *> &self.core_distance[0]
        self.bounds_ptr = <np.double_t *> &self.bounds[0]

    cdef _compute_bounds(self):
        """Initialize core distances"""

        cdef np.intp_t n
        cdef np.intp_t i
        cdef np.intp_t m

        cdef np.ndarray[np.double_t, ndim=2] knn_dist
        cdef np.ndarray[np.intp_t, ndim=2] knn_indices

        if self.tree.data.shape[0] > 16384 and self.n_jobs > 1:
            split_cnt = self.num_points // self.n_jobs
            datasets = []
            for i in range(self.n_jobs):
                if i == self.n_jobs - 1:
                    datasets.append(np.asarray(self.tree.data[i*split_cnt:]))
                else:
                    datasets.append(np.asarray(self.tree.data[i*split_cnt:(i+1)*split_cnt]))

            knn_data = Parallel(n_jobs=self.n_jobs, max_nbytes=None)(
                delayed(_core_dist_query)
                (self.core_dist_tree, points,
                 self.min_samples + 1)
                for points in datasets)
            knn_dist = np.vstack([x[0] for x in knn_data])
            knn_indices = np.vstack([x[1] for x in knn_data])
        else:
            knn_dist, knn_indices = self.core_dist_tree.query(
                self.tree.data,
                k=self.min_samples + 1,
                dualtree=True,
                breadth_first=True)

        self.neighbor_arr = knn_indices[:, 1:]
        self.core_distance_arr = knn_dist[:, self.min_samples].copy()
        self.core_distance = (<np.double_t[:self.num_points:1]> (
            <np.double_t *> self.core_distance_arr.data))

        # Since we already computed NN distances for the min_samples closest
        # points we can use this to do the first round of boruvka -- we won't
        # get every point due to core_distance/mutual reachability distance
        # issues, but we'll get quite a few, and they are the hard ones to get,
        # so fill in any we can and then run update components.
        for n in range(self.num_points):
            for i in range(0, self.min_samples + 1):
                m = knn_indices[n, i]
                if n == m:
                    continue
                if self.core_distance[m] <= self.core_distance[n]:
                    self.candidate_point[n] = n
                    self.candidate_neighbor[n] = m
                    self.candidate_distance[n] = self.core_distance[n]
                    break

        self.update_components()

        for n in range(self.num_nodes):
            self.bounds_arr[n] = <np.double_t> DBL_MAX

    cdef _initialize_components(self):
        """Initialize components of the min spanning tree (eventually there
        is only one component; initially each point is its own component)"""

        cdef np.intp_t n

        for n in range(self.num_points):
            self.component_of_point[n] = n
            self.candidate_neighbor[n] = -1
            self.candidate_point[n] = -1
            self.candidate_distance[n] = DBL_MAX

        for n in range(self.num_nodes):
            self.component_of_node[n] = -(n+1)

    cdef update_components(self):
        """Having found the nearest neighbor not in the same component for
        each current component (via tree traversal), run through adding
        edges to the min spanning tree and recomputing components via
        union find."""

        cdef np.intp_t source
        cdef np.intp_t sink
        cdef np.intp_t c
        cdef np.intp_t component
        cdef np.intp_t n
        cdef np.intp_t i
        cdef np.intp_t p
        cdef np.intp_t current_component
        cdef np.intp_t current_source_component
        cdef np.intp_t current_sink_component
        cdef np.intp_t child1
        cdef np.intp_t child2

        cdef NodeData_t node_info

        # For each component there should be a:
        #   - candidate point (a point in the component)
        #   - candiate neighbor (the point to join with)
        #   - candidate_distance (the distance from point to neighbor)
        #
        # We will go through and and an edge to the edge list
        # for each of these, and the union the two points
        # together in the union find structure

        for c in range(self.components.shape[0]):
            component = self.components[c]
            source = self.candidate_point[component]
            sink = self.candidate_neighbor[component]
            if source == -1 or sink == -1:
                continue
                # raise ValueError('Source or sink of edge is not defined!')
            current_source_component = self.component_union_find.find(source)
            current_sink_component = self.component_union_find.find(sink)
            if current_source_component == current_sink_component:
                self.candidate_point[component] = -1
                self.candidate_neighbor[component] = -1
                self.candidate_distance[component] = DBL_MAX
                continue
            self.edges[self.num_edges, 0] = source
            self.edges[self.num_edges, 1] = sink
            self.edges[self.num_edges, 2] = self.candidate_distance[component]
            self.num_edges += 1

            self.component_union_find.union_(source, sink)

            self.candidate_distance[component] = DBL_MAX
            if self.num_edges == self.num_points - 1:
                self.components = self.component_union_find.components()
                return self.components.shape[0]

        # After having joined everything in the union find data
        # structure we need to go through and determine the components
        # of each point for easy lookup.
        #
        # Have done that we then go through and set the component
        # of each node, as this provides fast pruning in later
        # tree traversals.
        for n in range(self.tree.data.shape[0]):
            self.component_of_point[n] = self.component_union_find.find(n)

        for n in range(self.tree.node_data.shape[0] - 1, -1, -1):
            node_info = self.node_data[n]
            # Case 1:
            #    If the node is a leaf we need to check that every point
            #    in the node is of the same component
            if node_info.is_leaf:
                current_component = self.component_of_point[self.idx_array[
                    node_info.idx_start]]
                for i in range(node_info.idx_start + 1, node_info.idx_end):
                    p = self.idx_array[i]
                    if self.component_of_point[p] != current_component:
                        break
                else:
                    self.component_of_node[n] = current_component
            # Case 2:
            #    If the node is not a leaf we only need to check
            #    that both child nodes are in the same component
            else:
                child1 = 2 * n + 1
                child2 = 2 * n + 2
                if self.component_of_node[child1] == self.component_of_node[child2]:
                    self.component_of_node[n] = self.component_of_node[child1]

        # Since we're working with mutual reachability distance we often have
        # ties or near ties; because of that we can benefit by not resetting the
        # bounds unless we get stuck (don't join any components). Thus
        # we check for that, and only reset bounds in the case where we have
        # the same number of components as we did going in. This doesn't
        # produce a true min spanning tree, but only and approximation
        # Thus only do this if the caller is willing to accept such
        if self.approx_min_span_tree:
            last_num_components = self.components.shape[0]
            self.components = self.component_union_find.components()

            if self.components.shape[0] == last_num_components:
                # Reset bounds
                for n in range(self.num_nodes):
                    self.bounds_arr[n] = <np.double_t> DBL_MAX
        else:
            self.components = self.component_union_find.components()

            for n in range(self.num_nodes):
                self.bounds_arr[n] = <np.double_t> DBL_MAX

        return self.components.shape[0]

    cdef int dual_tree_traversal(self, np.intp_t node1,
                                 np.intp_t node2) except -1:
        """Perform a dual tree traversal, pruning wherever possible, to find
        the nearest neighbor not in the same component for each component.
        This is akin to a standard dual tree NN search, but we also prune
        whenever all points in query and reference nodes are in the same
        component."""

        cdef np.intp_t[::1] point_indices1, point_indices2

        cdef np.intp_t i
        cdef np.intp_t j

        cdef np.intp_t p
        cdef np.intp_t q

        cdef np.intp_t parent
        cdef np.intp_t child1
        cdef np.intp_t child2

        cdef double node_dist

        cdef NodeData_t node1_info = self.node_data[node1]
        cdef NodeData_t node2_info = self.node_data[node2]
        cdef NodeData_t parent_info
        cdef NodeData_t left_info
        cdef NodeData_t right_info

        cdef np.intp_t component1
        cdef np.intp_t component2

        cdef np.double_t *raw_data = (<np.double_t *> &self._raw_data[0, 0])
        cdef np.double_t d

        cdef np.double_t mr_dist

        cdef np.double_t new_bound
        cdef np.double_t new_upper_bound
        cdef np.double_t new_lower_bound
        cdef np.double_t bound_max
        cdef np.double_t bound_min

        cdef np.intp_t left
        cdef np.intp_t right
        cdef np.double_t left_dist
        cdef np.double_t right_dist

        node_dist = balltree_min_dist_dual(node1_info.radius,
                                           node2_info.radius,
                                           node1, node2,
                                           self.centroid_distances)

        # If the distance between the nodes is less than the current bound for
        # the query and the nodes are not in the same component continue;
        # otherwise we get to prune this branch and return early.
        if node_dist < self.bounds_ptr[node1]:
            if self.component_of_node_ptr[node1] == self.component_of_node_ptr[
                    node2] and self.component_of_node_ptr[node1] >= 0:
                return 0
        else:
            return 0

        # Case 1: Both nodes are leaves
        #       for each pair of points in node1 x node2 we need
        #       to compute the distance and see if it better than
        #       the current nearest neighbor for the component of
        #       the point in the query node.
        #
        #       We get to take some shortcuts:
        #           - if the core distance for a point is larger than
        #             the distance to the nearst neighbor of the
        #             component of the point ... then we can't get
        #             a better mutual reachability distance and we
        #             can skip computing anything for that point
        #           - if the points are in the same component we
        #             don't have to compute the distance.
        #
        #       We also have some catches:
        #           - we need to compute mutual reachability distance
        #             not just the ordinary distance; this involves
        #             fiddling with core distances.
        #           - We need to scale distances according to alpha,
        #             but don't want to lose performance in the case
        #             that alpha is 1.0.
        #
        #       Finally we can compute new bounds for the query node
        #       based on the distances found here, so do that and
        #       propagate the results up the tree.
        if node1_info.is_leaf and node2_info.is_leaf:

            new_upper_bound = 0.0
            new_lower_bound = DBL_MAX

            point_indices1 = self.idx_array[node1_info.idx_start:
                                            node1_info.idx_end]
            point_indices2 = self.idx_array[node2_info.idx_start:
                                            node2_info.idx_end]

            for i in range(point_indices1.shape[0]):

                p = point_indices1[i]
                component1 = self.component_of_point_ptr[p]

                if self.core_distance_ptr[p] > self.candidate_distance_ptr[
                        component1]:
                    continue

                for j in range(point_indices2.shape[0]):

                    q = point_indices2[j]
                    component2 = self.component_of_point_ptr[q]

                    if self.core_distance_ptr[q] > self.candidate_distance_ptr[
                            component1]:
                        continue

                    if component1 != component2:

                        d = self.dist.dist(&raw_data[self.num_features * p],
                                           &raw_data[self.num_features * q],
                                           self.num_features) * self.alpha

                        if self.alpha != 1.0:
                            mr_dist = max(d / self.alpha,
                                          self.core_distance_ptr[p],
                                          self.core_distance_ptr[q])
                        else:
                            mr_dist = max(d, self.core_distance_ptr[p],
                                          self.core_distance_ptr[q])

                        if mr_dist < self.candidate_distance_ptr[component1]:
                            self.candidate_distance_ptr[component1] = mr_dist
                            self.candidate_neighbor_ptr[component1] = q
                            self.candidate_point_ptr[component1] = p

                new_upper_bound = max(new_upper_bound,
                                      self.candidate_distance_ptr[component1])
                new_lower_bound = min(new_lower_bound,
                                      self.candidate_distance_ptr[component1])

            # Compute new bounds for the query node, and
            # then propagate the results of that computation
            # up the tree.
            new_bound = min(new_upper_bound,
                            new_lower_bound + 2 * node1_info.radius)
            if new_bound < self.bounds_ptr[node1]:
                self.bounds_ptr[node1] = new_bound

                # Propagate bounds up the tree
                while node1 > 0:
                    parent = (node1 - 1) // 2
                    left = 2 * parent + 1
                    right = 2 * parent + 2

                    parent_info = self.node_data[parent]
                    left_info = self.node_data[left]
                    right_info = self.node_data[right]

                    bound_max = max(self.bounds_ptr[left],
                                    self.bounds_ptr[right])
                    bound_min = min(self.bounds_ptr[left] + 2 *
                                    (parent_info.radius - left_info.radius),
                                    self.bounds_ptr[right] + 2 *
                                    (parent_info.radius - right_info.radius))

                    if bound_min > 0:
                        new_bound = min(bound_max, bound_min)
                    else:
                        new_bound = bound_max

                    if new_bound < self.bounds_ptr[parent]:
                        self.bounds_ptr[parent] = new_bound
                        node1 = parent
                    else:
                        break

        # Case 2a: The query node is a leaf, or is smaller than
        #          the reference node.
        #
        #       We descend in the reference tree. We first
        #       compute distances between nodes to determine
        #       whether we should prioritise the left or
        #       right branch in the reference tree.
        elif node1_info.is_leaf or (not node2_info.is_leaf and
                                    node2_info.radius > node1_info.radius):

            left = 2 * node2 + 1
            right = 2 * node2 + 2

            node2_info = self.node_data[left]

            left_dist = balltree_min_dist_dual(node1_info.radius,
                                               node2_info.radius,
                                               node1, left,
                                               self.centroid_distances)

            node2_info = self.node_data[right]

            right_dist = balltree_min_dist_dual(node1_info.radius,
                                                node2_info.radius,
                                                node1, right,
                                                self.centroid_distances)

            if left_dist < right_dist:
                self.dual_tree_traversal(node1, left)
                self.dual_tree_traversal(node1, right)
            else:
                self.dual_tree_traversal(node1, right)
                self.dual_tree_traversal(node1, left)

        # Case 2b: The reference node is a leaf, or is smaller than
        #          the query node.
        #
        #       We descend in the query tree. We first
        #       compute distances between nodes to determine
        #       whether we should prioritise the left or
        #       right branch in the query tree.
        else:
            left = 2 * node1 + 1
            right = 2 * node1 + 2

            node1_info = self.node_data[left]

            left_dist = balltree_min_dist_dual(node1_info.radius,
                                               node2_info.radius,
                                               left, node2,
                                               self.centroid_distances)

            node1_info = self.node_data[right]

            right_dist = balltree_min_dist_dual(node1_info.radius,
                                                node2_info.radius,
                                                right, node2,
                                                self.centroid_distances)

            if left_dist < right_dist:
                self.dual_tree_traversal(left, node2)
                self.dual_tree_traversal(right, node2)
            else:
                self.dual_tree_traversal(right, node2)
                self.dual_tree_traversal(left, node2)

        return 0

    cpdef spanning_tree(self):
        """Compute the minimum spanning tree of the data held by
        the tree passed in at construction"""

        cdef np.intp_t num_components
        cdef np.intp_t num_nodes

        num_components = self.tree.data.shape[0]
        num_nodes = self.tree.node_data.shape[0]
        while num_components > 1:
            self.dual_tree_traversal(0, 0)
            num_components = self.update_components()

        return self.edges


cdef class CoverTreeBoruvkaAlgorithm (object):
    """A Dual Tree Boruvka Algorithm implemented for the custom Cython CoverTree.
    """

    cdef object tree
    cdef object cover_tree_query_algorithm
    cdef object _precomputed_neighbors
    cdef dist_metrics.DistanceMetric dist
    cdef np.ndarray _data
    cdef np.double_t[:, ::1] _raw_data
    cdef np.double_t alpha
    cdef np.int8_t approx_min_span_tree
    cdef np.intp_t n_jobs
    cdef np.intp_t min_samples
    cdef np.intp_t num_points
    cdef np.intp_t num_features

    cdef public np.double_t[::1] core_distance
    cdef public np.double_t[::1] bounds
    cdef public np.intp_t[::1] component_of_point
    cdef public np.intp_t[::1] component_of_node
    cdef public np.intp_t[::1] candidate_neighbor
    cdef public np.intp_t[::1] candidate_point
    cdef public np.double_t[::1] candidate_distance
    cdef BoruvkaUnionFind component_union_find
    cdef np.ndarray edges
    cdef np.intp_t num_edges

    # Flattened tree representation arrays
    cdef np.intp_t num_nodes
    cdef public np.intp_t[::1] node_point_index
    cdef public np.intp_t[::1] node_level
    cdef public np.double_t[::1] node_max_dist
    cdef public np.intp_t[::1] node_num_children
    cdef public np.intp_t[::1] node_children_start
    cdef public np.intp_t[::1] node_parent
    cdef public np.int8_t[::1] node_is_leaf
    cdef public np.intp_t[::1] children_val
    cdef public np.double_t[::1] node_max_core_dist
    cdef public np.intp_t[::1] node_dstart
    cdef public np.intp_t[::1] node_dend
    cdef public np.intp_t[::1] node_ndc
    cdef public np.intp_t[::1] subpts
    cdef bint is_euclidean
    cdef int _metric_id  # 0=euclidean, 1=manhattan, 2=chebyshev

    # Fast pointers
    cdef np.intp_t *component_of_point_ptr
    cdef np.intp_t *component_of_node_ptr
    cdef np.double_t *candidate_distance_ptr
    cdef np.intp_t *candidate_neighbor_ptr
    cdef np.intp_t *candidate_point_ptr
    cdef np.double_t *core_distance_ptr
    cdef np.double_t *bounds_ptr
    cdef np.double_t *raw_data_ptr
    cdef np.intp_t *children_val_ptr

    cdef np.ndarray components
    cdef public np.ndarray core_distance_arr
    cdef public np.ndarray neighbor_arr
    cdef np.ndarray bounds_arr
    cdef np.ndarray component_of_point_arr
    cdef np.ndarray component_of_node_arr
    cdef np.ndarray candidate_point_arr
    cdef np.ndarray candidate_neighbor_arr
    cdef np.ndarray candidate_distance_arr

    # backing arrays for flattened structure
    cdef np.ndarray node_point_index_arr
    cdef np.ndarray node_level_arr
    cdef np.ndarray node_max_dist_arr
    cdef np.ndarray node_num_children_arr
    cdef np.ndarray node_children_start_arr
    cdef np.ndarray node_parent_arr
    cdef np.ndarray node_is_leaf_arr
    cdef np.ndarray children_val_arr
    cdef np.ndarray node_max_core_dist_arr
    cdef np.ndarray node_dstart_arr
    cdef np.ndarray node_dend_arr
    cdef np.ndarray node_ndc_arr
    cdef np.ndarray subpts_arr

    def __init__(self, tree, min_samples=5, metric='euclidean',
                 alpha=1.0, approx_min_span_tree=False, n_jobs=4,
                 neighbors=None,
                 cover_tree_query_algorithm="dual_tree",
                 **kwargs):
        self.tree = tree
        self.cover_tree_query_algorithm = cover_tree_query_algorithm
        self._precomputed_neighbors = neighbors
        self._data = np.ascontiguousarray(self.tree.data_arr, dtype=np.float64)
        self._raw_data = self._data
        self.min_samples = min_samples
        self.alpha = alpha
        self.approx_min_span_tree = approx_min_span_tree
        self.n_jobs = n_jobs

        self.num_points = self._data.shape[0]
        self.num_features = self._data.shape[1]

        self.dist = dist_metrics.DistanceMetric.get_metric(metric, **kwargs)
        self.is_euclidean = (metric == 'euclidean')
        if metric == 'euclidean':
            self._metric_id = 0
        elif metric == 'manhattan':
            self._metric_id = 1
        elif metric == 'chebyshev':
            self._metric_id = 2
        else:
            self._metric_id = 0  # fallback to euclidean

        self.components = np.arange(self.num_points)

        # Build flattened cover tree structure
        self._flatten_tree()

        self.bounds_arr = np.empty(self.num_nodes, np.double)
        self.component_of_point_arr = np.empty(self.num_points, dtype=np.intp)
        self.component_of_node_arr = np.empty(self.num_nodes, dtype=np.intp)
        self.candidate_neighbor_arr = np.empty(self.num_points, dtype=np.intp)
        self.candidate_point_arr = np.empty(self.num_points, dtype=np.intp)
        self.candidate_distance_arr = np.empty(self.num_points, dtype=np.double)
        self.component_union_find = BoruvkaUnionFind(self.num_points)

        self.edges = np.empty((self.num_points - 1, 3))
        self.num_edges = 0

        self.bounds = (<np.double_t[:self.num_nodes:1]> (<np.double_t *> self.bounds_arr.data))
        self.component_of_point = (<np.intp_t[:self.num_points:1]> (<np.intp_t *> self.component_of_point_arr.data))
        self.component_of_node = (<np.intp_t[:self.num_nodes:1]> (<np.intp_t *> self.component_of_node_arr.data))
        self.candidate_neighbor = (<np.intp_t[:self.num_points:1]> (<np.intp_t *> self.candidate_neighbor_arr.data))
        self.candidate_point = (<np.intp_t[:self.num_points:1]> (<np.intp_t *> self.candidate_point_arr.data))
        self.candidate_distance = (<np.double_t[:self.num_points:1]> (<np.double_t *> self.candidate_distance_arr.data))

        # Set up fast pointer access to arrays
        self.component_of_point_ptr = <np.intp_t *> &self.component_of_point[0]
        self.component_of_node_ptr = <np.intp_t *> &self.component_of_node[0]
        self.candidate_distance_ptr = <np.double_t *> &self.candidate_distance[0]
        self.candidate_neighbor_ptr = <np.intp_t *> &self.candidate_neighbor[0]
        self.candidate_point_ptr = <np.intp_t *> &self.candidate_point[0]
        self.bounds_ptr = <np.double_t *> &self.bounds[0]
        self.raw_data_ptr = <np.double_t *> &self._raw_data[0, 0]
        self.children_val_ptr = <np.intp_t *> &self.children_val[0]

        self._initialize_components()
        self._compute_bounds()

        self.core_distance_ptr = <np.double_t *> &self.core_distance[0]

    cdef _collect_flat_nodes(self, CoverTreeNode node, list flat_list):
        if node._is_leaf():
            flat_list.append((node, False))
            return

        flat_list.append((node, False))
        flat_list.append((node, True)) # synthetic leaf

        cdef CoverTreeNode ch
        cdef Py_ssize_t i, n = node._n_children()
        for i in range(n):
            ch = node._child(i)
            self._collect_flat_nodes(ch, flat_list)

    cdef _flatten_tree(self):
        cdef list flat_list = []
        if self.tree.root is not None:
            self._collect_flat_nodes(self.tree.root, flat_list)

        cdef np.intp_t num_nodes = len(flat_list)
        self.num_nodes = num_nodes

        self.node_point_index_arr = np.empty(num_nodes, dtype=np.intp)
        self.node_level_arr = np.empty(num_nodes, dtype=np.intp)
        self.node_max_dist_arr = np.empty(num_nodes, dtype=np.double)
        self.node_num_children_arr = np.empty(num_nodes, dtype=np.intp)
        self.node_children_start_arr = np.empty(num_nodes, dtype=np.intp)
        self.node_parent_arr = np.empty(num_nodes, dtype=np.intp)
        self.node_is_leaf_arr = np.empty(num_nodes, dtype=np.int8)
        self.node_max_core_dist_arr = np.zeros(num_nodes, dtype=np.double)

        self.node_point_index = (<np.intp_t[:num_nodes:1]> (<np.intp_t *> self.node_point_index_arr.data))
        self.node_level = (<np.intp_t[:num_nodes:1]> (<np.intp_t *> self.node_level_arr.data))
        self.node_max_dist = (<np.double_t[:num_nodes:1]> (<np.double_t *> self.node_max_dist_arr.data))
        self.node_num_children = (<np.intp_t[:num_nodes:1]> (<np.intp_t *> self.node_num_children_arr.data))
        self.node_children_start = (<np.intp_t[:num_nodes:1]> (<np.intp_t *> self.node_children_start_arr.data))
        self.node_parent = (<np.intp_t[:num_nodes:1]> (<np.intp_t *> self.node_parent_arr.data))
        self.node_is_leaf = (<np.int8_t[:num_nodes:1]> (<np.int8_t *> self.node_is_leaf_arr.data))
        self.node_max_core_dist = (<np.double_t[:num_nodes:1]> (<np.double_t *> self.node_max_core_dist_arr.data))

        cdef dict node_to_id = {}
        cdef np.intp_t idx
        cdef CoverTreeNode node
        cdef bint is_synthetic

        for idx in range(num_nodes):
            node, is_synthetic = flat_list[idx]
            node_to_id[(id(node), is_synthetic)] = idx

        cdef list children_lists = [[] for _ in range(num_nodes)]

        for idx in range(num_nodes):
            self.node_parent[idx] = -1

        cdef CoverTreeNode child_node
        cdef np.intp_t child_id
        for idx in range(num_nodes):
            node, is_synthetic = flat_list[idx]
            if is_synthetic:
                self.node_point_index[idx] = node.point_index
                self.node_level[idx] = node.level - 1
                self.node_max_dist[idx] = 0.0
                self.node_is_leaf[idx] = 1

                self.node_parent[idx] = idx - 1
                children_lists[idx - 1].append(idx)
            else:
                self.node_point_index[idx] = node.point_index
                self.node_level[idx] = node.level
                self.node_max_dist[idx] = node.max_dist

                if node._is_leaf():
                    self.node_is_leaf[idx] = 1
                else:
                    self.node_is_leaf[idx] = 0
                    for i in range(node._n_children()):
                        child_node = node._child(i)
                        child_id = node_to_id[(id(child_node), False)]
                        children_lists[idx].append(child_id)
                        self.node_parent[child_id] = idx

        cdef list children_flat_list = []
        for idx in range(num_nodes):
            ch_list = children_lists[idx]
            self.node_num_children[idx] = len(ch_list)
            if len(ch_list) > 0:
                self.node_children_start[idx] = len(children_flat_list)
                children_flat_list.extend(ch_list)
            else:
                self.node_children_start[idx] = -1

        cdef np.intp_t total_children = len(children_flat_list)
        self.children_val_arr = np.empty(total_children, dtype=np.intp)
        self.children_val = (<np.intp_t[:total_children:1]> (<np.intp_t *> self.children_val_arr.data))
        for idx in range(total_children):
            self.children_val[idx] = children_flat_list[idx]

        # --- Build descendant tracking arrays (for exact-bound tightening) ---
        # DFS post-order to collect all descendant point indices per node.
        cdef list subpts_list = []
        cdef np.ndarray[np.intp_t, ndim=1] dstart_tmp = np.empty(num_nodes, dtype=np.intp)
        cdef np.ndarray[np.intp_t, ndim=1] dend_tmp = np.empty(num_nodes, dtype=np.intp)
        cdef np.ndarray[np.intp_t, ndim=1] ndc_tmp = np.empty(num_nodes, dtype=np.intp)
        cdef np.intp_t n_id, ds, de, ch_id_2, num_ch_2, start_2

        # Process in reverse (bottom-up) — leaves first, parents later
        # But we need subpts in DFS order. Use a simple DFS stack approach.
        cdef list dfs_stack = [0]  # start from root (node 0)
        cdef list dfs_order = []
        while len(dfs_stack) > 0:
            n_id = dfs_stack.pop()
            dfs_order.append(n_id)
            num_ch_2 = self.node_num_children[n_id]
            if num_ch_2 > 0:
                start_2 = self.node_children_start[n_id]
                # Push children in reverse order so leftmost is processed first
                for i in range(num_ch_2 - 1, -1, -1):
                    dfs_stack.append(self.children_val[start_2 + i])

        # Now walk dfs_order, collecting subpts
        for i in range(len(dfs_order)):
            n_id = dfs_order[i]
            ds = len(subpts_list)
            subpts_list.append(self.node_point_index[n_id])
            # For leaves, descendants = just this point
            if self.node_is_leaf[n_id]:
                de = len(subpts_list)
            else:
                # For internal nodes, descendants include self + all children's descendants
                # We'll fix dend in a bottom-up pass after collecting
                de = -1  # placeholder
            dstart_tmp[n_id] = ds
            dend_tmp[n_id] = de

        # Bottom-up pass to fix dend for internal nodes
        for i in range(len(dfs_order) - 1, -1, -1):
            n_id = dfs_order[i]
            if dend_tmp[n_id] == -1:
                # dend = max(dend of all children)
                num_ch_2 = self.node_num_children[n_id]
                start_2 = self.node_children_start[n_id]
                de = dstart_tmp[n_id] + 1  # at least our own point
                for j in range(num_ch_2):
                    ch_id_2 = self.children_val[start_2 + j]
                    if dend_tmp[ch_id_2] > de:
                        de = dend_tmp[ch_id_2]
                dend_tmp[n_id] = de
            ndc_tmp[n_id] = dend_tmp[n_id] - dstart_tmp[n_id]

        self.subpts_arr = np.array(subpts_list, dtype=np.intp)
        cdef np.intp_t total_subpts = len(subpts_list)
        self.subpts = (<np.intp_t[:total_subpts:1]> (<np.intp_t *> self.subpts_arr.data))
        self.node_dstart_arr = dstart_tmp
        self.node_dend_arr = dend_tmp
        self.node_ndc_arr = ndc_tmp
        self.node_dstart = (<np.intp_t[:num_nodes:1]> (<np.intp_t *> self.node_dstart_arr.data))
        self.node_dend = (<np.intp_t[:num_nodes:1]> (<np.intp_t *> self.node_dend_arr.data))
        self.node_ndc = (<np.intp_t[:num_nodes:1]> (<np.intp_t *> self.node_ndc_arr.data))

    cdef _compute_bounds(self):
        cdef np.intp_t n, i, m
        cdef np.intp_t p, num_ch, start, child_id
        cdef double val

        cdef np.ndarray[np.intp_t, ndim=2] knn_indices
        cdef np.ndarray[np.double_t, ndim=2] knn_dist

        if self._precomputed_neighbors is not None:
            knn_indices = np.ascontiguousarray(self._precomputed_neighbors[0][:, :self.min_samples], dtype=np.intp)
            knn_dist = np.ascontiguousarray(self._precomputed_neighbors[1][:, :self.min_samples], dtype=np.double)
        else:
            knn_indices, knn_dist = self.tree.find_all_k_nearest_neighbors(k=self.min_samples, algorithm=self.cover_tree_query_algorithm)

        self.neighbor_arr = knn_indices
        self.core_distance_arr = knn_dist[:, self.min_samples - 1].copy()
        self.core_distance = (<np.double_t[:self.num_points:1]> (
            <np.double_t *> self.core_distance_arr.data))

        for n in range(self.num_points):
            for i in range(self.min_samples):
                m = knn_indices[n, i]
                if n == m:
                    continue
                if self.core_distance[m] <= self.core_distance[n]:
                    self.candidate_point[n] = n
                    self.candidate_neighbor[n] = m
                    self.candidate_distance[n] = self.core_distance[n]
                    break

        self.update_components()

        # Compute node_max_core_dist bottom-up
        for n in range(self.num_nodes - 1, -1, -1):
            p = self.node_point_index[n]
            val = self.core_distance[p]
            num_ch = self.node_num_children[n]
            if num_ch > 0:
                start = self.node_children_start[n]
                for i in range(num_ch):
                    child_id = self.children_val_ptr[start + i]
                    if self.node_max_core_dist[child_id] > val:
                        val = self.node_max_core_dist[child_id]
            self.node_max_core_dist[n] = val

        for n in range(self.num_nodes):
            self.bounds_arr[n] = <np.double_t> DBL_MAX

    cdef _initialize_components(self):
        cdef np.intp_t n
        for n in range(self.num_points):
            self.component_of_point[n] = n
            self.candidate_neighbor[n] = -1
            self.candidate_point[n] = -1
            self.candidate_distance[n] = DBL_MAX

        for n in range(self.num_nodes):
            self.component_of_node[n] = -(n+1)

    cdef int update_components(self) except -1:
        cdef np.intp_t source
        cdef np.intp_t sink
        cdef np.intp_t c
        cdef np.intp_t component
        cdef np.intp_t n
        cdef np.intp_t i
        cdef np.intp_t p
        cdef np.intp_t current_component
        cdef np.intp_t current_source_component
        cdef np.intp_t current_sink_component
        cdef np.intp_t child_id
        cdef np.intp_t start, num_ch

        for c in range(self.components.shape[0]):
            component = self.components[c]
            source = self.candidate_point[component]
            sink = self.candidate_neighbor[component]
            if source == -1 or sink == -1:
                continue

            current_source_component = self.component_union_find.find(source)
            current_sink_component = self.component_union_find.find(sink)
            if current_source_component == current_sink_component:
                self.candidate_point[component] = -1
                self.candidate_neighbor[component] = -1
                self.candidate_distance[component] = DBL_MAX
                continue

            self.edges[self.num_edges, 0] = source
            self.edges[self.num_edges, 1] = sink
            self.edges[self.num_edges, 2] = self.candidate_distance[component]
            self.num_edges += 1

            self.component_union_find.union_(source, sink)

            self.candidate_distance[component] = DBL_MAX
            if self.num_edges == self.num_points - 1:
                self.components = self.component_union_find.components()
                return self.components.shape[0]

        for n in range(self.num_points):
            self.component_of_point[n] = self.component_union_find.find(n)

        # Update component_of_node bottom-up
        for n in range(self.num_nodes - 1, -1, -1):
            if self.node_is_leaf[n]:
                self.component_of_node[n] = self.component_of_point[self.node_point_index[n]]
            else:
                current_component = self.component_of_point[self.node_point_index[n]]
                num_ch = self.node_num_children[n]
                start = self.node_children_start[n]
                for i in range(num_ch):
                    child_id = self.children_val_ptr[start + i]
                    if self.component_of_node[child_id] != current_component:
                        self.component_of_node[n] = -1
                        break
                else:
                    self.component_of_node[n] = current_component

        if self.approx_min_span_tree:
            last_num_components = self.components.shape[0]
            self.components = self.component_union_find.components()
            if self.components.shape[0] == last_num_components:
                for n in range(self.num_nodes):
                    self.bounds[n] = <np.double_t> DBL_MAX
        else:
            self.components = self.component_union_find.components()
            for n in range(self.num_nodes):
                self.bounds[n] = <np.double_t> DBL_MAX

        return self.components.shape[0]

    cdef BoruvkaCtx _build_ctx(self):
        cdef BoruvkaCtx x
        x.data = self.raw_data_ptr
        x.nfeat = self.num_features
        x.C = <np.intp_t*> &self.node_point_index[0]
        x.R = <np.double_t*> &self.node_max_dist[0]
        x.cstart = <np.intp_t*> &self.node_children_start[0]
        x.cnum = <np.intp_t*> &self.node_num_children[0]
        x.cval = self.children_val_ptr
        x.lvl = <np.intp_t*> &self.node_level[0]
        x.is_leaf = <np.int8_t*> &self.node_is_leaf[0]
        x.par = <np.intp_t*> &self.node_parent[0]
        x.comp_of_point = self.component_of_point_ptr
        x.comp_of_node = self.component_of_node_ptr
        x.bounds = self.bounds_ptr
        x.cand_dist = self.candidate_distance_ptr
        x.cand_neighbor = self.candidate_neighbor_ptr
        x.cand_point = self.candidate_point_ptr
        x.core_dist = self.core_distance_ptr
        x.alpha = self.alpha
        x.dstart = <np.intp_t*> &self.node_dstart[0]
        x.dend = <np.intp_t*> &self.node_dend[0]
        x.ndc = <np.intp_t*> &self.node_ndc[0]
        x.subpts = <np.intp_t*> &self.subpts[0]
        return x

    cpdef spanning_tree(self):
        cdef np.intp_t num_components
        cdef BoruvkaCtx ctx
        num_components = self.num_points
        while num_components > 1:
            ctx = self._build_ctx()
            if self._metric_id == 0:
                _boruvka_dual_eucl(&ctx, 0, 0, False, False, 0.0)
            elif self._metric_id == 1:
                _boruvka_dual_manh(&ctx, 0, 0, False, False, 0.0)
            else:
                _boruvka_dual_cheb(&ctx, 0, 0, False, False, 0.0)
            num_components = self.update_components()

        return self.edges


# ===================================================================
# Fast Dual-Tree Boruvka Traversals (Free Functions)
# ===================================================================

cdef inline void _propagate_bounds_up(BoruvkaCtx* x, np.intp_t start_node) noexcept nogil:
    cdef np.intp_t curr_node = start_node
    cdef np.intp_t parent_node = x.par[curr_node]
    cdef double max_ch_bound
    cdef np.intp_t ch_start, ch_num, ch_idx, c_id
    
    while parent_node != -1:
        max_ch_bound = 0.0
        ch_start = x.cstart[parent_node]
        ch_num = x.cnum[parent_node]
        for ch_idx in range(ch_num):
            c_id = x.cval[ch_start + ch_idx]
            if x.bounds[c_id] > max_ch_bound:
                max_ch_bound = x.bounds[c_id]
        
        if max_ch_bound < x.bounds[parent_node]:
            x.bounds[parent_node] = max_ch_bound
            curr_node = parent_node
            parent_node = x.par[curr_node]
        else:
            break


cdef void _boruvka_dual_eucl(BoruvkaCtx* x, np.intp_t nq, np.intp_t nr, 
                             bint q_only, bint r_only, double dpiv) noexcept nogil:
    cdef double q_max = 0.0 if q_only else x.R[nq]
    cdef double r_max = 0.0 if r_only else x.R[nr]
    
    cdef double dmin = dpiv - q_max - r_max
    if dmin < 0.0: 
        dmin = 0.0
        
    cdef np.intp_t p = x.C[nq]
    cdef np.intp_t q = x.C[nr]
    
    # --- Boruvka Pruning Bound ---
    cdef double b_nq = x.bounds[nq]
    cdef double b_exact, v
    cdef np.intp_t i
    cdef np.intp_t p_sub, comp_sub
    
    if not q_only and x.ndc[nq] <= 64:
        b_exact = 0.0
        for i in range(x.dstart[nq], x.dend[nq]):
            p_sub = x.subpts[i]
            comp_sub = x.comp_of_point[p_sub]
            v = x.cand_dist[comp_sub]
            if v > b_exact:
                b_exact = v
        if b_exact < b_nq:
            b_nq = b_exact
            
    if dmin >= b_nq:
        return
        
    # --- Component prune ---
    if x.comp_of_node[nq] == x.comp_of_node[nr] and x.comp_of_node[nq] >= 0:
        return
        
    cdef bint q_has_children = (not q_only) and (x.cnum[nq] > 0)
    cdef bint r_has_children = (not r_only) and (x.cnum[nr] > 0)
    
    # --- Base Case: Both are leaves ---
    cdef np.intp_t comp1, comp2
    cdef double mr_dist
    if not q_has_children and not r_has_children:
        if p == q: return
        
        comp1 = x.comp_of_point[p]
        comp2 = x.comp_of_point[q]
        if comp1 == comp2: return
        
        if x.core_dist[p] > x.cand_dist[comp1]: return
        if x.core_dist[q] > x.cand_dist[comp1]: return 
        
        mr_dist = dpiv
        if x.alpha != 1.0:
            mr_dist = mr_dist / x.alpha
        if x.core_dist[p] > mr_dist: mr_dist = x.core_dist[p]
        if x.core_dist[q] > mr_dist: mr_dist = x.core_dist[q]
        
        if mr_dist < x.cand_dist[comp1]:
            x.cand_dist[comp1] = mr_dist
            x.cand_neighbor[comp1] = q
            x.cand_point[comp1] = p
            
        if mr_dist < x.cand_dist[comp2]:
            x.cand_dist[comp2] = mr_dist
            x.cand_neighbor[comp2] = p
            x.cand_point[comp2] = q
            
        if x.cand_dist[comp1] < x.bounds[nq]:
            x.bounds[nq] = x.cand_dist[comp1]
            _propagate_bounds_up(x, nq)
        return

    # --- Descent Decision ---
    cdef bint descend_r
    if not q_has_children:
        descend_r = True
    elif not r_has_children:
        descend_r = False
    elif x.lvl[nq] > x.lvl[nr]:
        descend_r = False
    elif x.lvl[nr] > x.lvl[nq]:
        descend_r = True
    else:
        descend_r = (r_max > q_max)
        
    cdef np.intp_t n, ce
    cdef ChildData cebuf[128]
    cdef ChildData* cd = cebuf
    cdef bint alloc = False
    cdef const double* qp
    
    if descend_r:
        _boruvka_dual_eucl(x, nq, nr, q_only, True, dpiv)
        n = x.cnum[nr]
        if n > 0:
            if n > 128:
                cd = <ChildData*>malloc(n * sizeof(ChildData))
                alloc = True
            qp = x.data + p * x.nfeat
            for i in range(n):
                ce = x.cval[x.cstart[nr] + i]
                cd[i].dpiv = euclidean_avx2(qp, (x.data + (x.C[ce]) * x.nfeat), x.nfeat)
                cd[i].d = cd[i].dpiv - q_max - x.R[ce]
                cd[i].idx = ce
            std_sort(cd, cd + n)
            for i in range(n):
                _boruvka_dual_eucl(x, nq, cd[i].idx, q_only, False, cd[i].dpiv)
    else:
        _boruvka_dual_eucl(x, nq, nr, True, r_only, dpiv)
        n = x.cnum[nq]
        if n > 0:
            if n > 128:
                cd = <ChildData*>malloc(n * sizeof(ChildData))
                alloc = True
            qp = x.data + q * x.nfeat
            for i in range(n):
                ce = x.cval[x.cstart[nq] + i]
                cd[i].dpiv = euclidean_avx2((x.data + (x.C[ce]) * x.nfeat), qp, x.nfeat)
                cd[i].d = cd[i].dpiv - x.R[ce] - r_max
                cd[i].idx = ce
            std_sort(cd, cd + n)
            for i in range(n):
                _boruvka_dual_eucl(x, cd[i].idx, nr, False, r_only, cd[i].dpiv)
                
    if alloc:
        free(cd)


cdef void _boruvka_dual_manh(BoruvkaCtx* x, np.intp_t nq, np.intp_t nr, 
                             bint q_only, bint r_only, double dpiv) noexcept nogil:
    cdef double q_max = 0.0 if q_only else x.R[nq]
    cdef double r_max = 0.0 if r_only else x.R[nr]
    
    cdef double dmin = dpiv - q_max - r_max
    if dmin < 0.0: 
        dmin = 0.0
        
    cdef np.intp_t p = x.C[nq]
    cdef np.intp_t q = x.C[nr]
    
    cdef double b_nq = x.bounds[nq]
    cdef double b_exact, v
    cdef np.intp_t i
    cdef np.intp_t p_sub, comp_sub
    
    if not q_only and x.ndc[nq] <= 64:
        b_exact = 0.0
        for i in range(x.dstart[nq], x.dend[nq]):
            p_sub = x.subpts[i]
            comp_sub = x.comp_of_point[p_sub]
            v = x.cand_dist[comp_sub]
            if v > b_exact:
                b_exact = v
        if b_exact < b_nq:
            b_nq = b_exact
            
    if dmin >= b_nq:
        return
        
    if x.comp_of_node[nq] == x.comp_of_node[nr] and x.comp_of_node[nq] >= 0:
        return
        
    cdef bint q_has_children = (not q_only) and (x.cnum[nq] > 0)
    cdef bint r_has_children = (not r_only) and (x.cnum[nr] > 0)
    
    cdef np.intp_t comp1, comp2
    cdef double mr_dist
    if not q_has_children and not r_has_children:
        if p == q: return
        
        comp1 = x.comp_of_point[p]
        comp2 = x.comp_of_point[q]
        if comp1 == comp2: return
        
        if x.core_dist[p] > x.cand_dist[comp1]: return
        if x.core_dist[q] > x.cand_dist[comp1]: return 
        
        mr_dist = dpiv
        if x.alpha != 1.0:
            mr_dist = mr_dist / x.alpha
        if x.core_dist[p] > mr_dist: mr_dist = x.core_dist[p]
        if x.core_dist[q] > mr_dist: mr_dist = x.core_dist[q]
        
        if mr_dist < x.cand_dist[comp1]:
            x.cand_dist[comp1] = mr_dist
            x.cand_neighbor[comp1] = q
            x.cand_point[comp1] = p
            
        if mr_dist < x.cand_dist[comp2]:
            x.cand_dist[comp2] = mr_dist
            x.cand_neighbor[comp2] = p
            x.cand_point[comp2] = q
            
        if x.cand_dist[comp1] < x.bounds[nq]:
            x.bounds[nq] = x.cand_dist[comp1]
            _propagate_bounds_up(x, nq)
        return

    cdef bint descend_r
    if not q_has_children:
        descend_r = True
    elif not r_has_children:
        descend_r = False
    elif x.lvl[nq] > x.lvl[nr]:
        descend_r = False
    elif x.lvl[nr] > x.lvl[nq]:
        descend_r = True
    else:
        descend_r = (r_max > q_max)
        
    cdef np.intp_t n, ce
    cdef ChildData cebuf[128]
    cdef ChildData* cd = cebuf
    cdef bint alloc = False
    cdef const double* qp
    
    if descend_r:
        _boruvka_dual_manh(x, nq, nr, q_only, True, dpiv)
        n = x.cnum[nr]
        if n > 0:
            if n > 128:
                cd = <ChildData*>malloc(n * sizeof(ChildData))
                alloc = True
            qp = x.data + p * x.nfeat
            for i in range(n):
                ce = x.cval[x.cstart[nr] + i]
                cd[i].dpiv = manhattan_avx2(qp, (x.data + (x.C[ce]) * x.nfeat), x.nfeat)
                cd[i].d = cd[i].dpiv - q_max - x.R[ce]
                cd[i].idx = ce
            std_sort(cd, cd + n)
            for i in range(n):
                _boruvka_dual_manh(x, nq, cd[i].idx, q_only, False, cd[i].dpiv)
    else:
        _boruvka_dual_manh(x, nq, nr, True, r_only, dpiv)
        n = x.cnum[nq]
        if n > 0:
            if n > 128:
                cd = <ChildData*>malloc(n * sizeof(ChildData))
                alloc = True
            qp = x.data + q * x.nfeat
            for i in range(n):
                ce = x.cval[x.cstart[nq] + i]
                cd[i].dpiv = manhattan_avx2((x.data + (x.C[ce]) * x.nfeat), qp, x.nfeat)
                cd[i].d = cd[i].dpiv - x.R[ce] - r_max
                cd[i].idx = ce
            std_sort(cd, cd + n)
            for i in range(n):
                _boruvka_dual_manh(x, cd[i].idx, nr, False, r_only, cd[i].dpiv)
                
    if alloc:
        free(cd)


cdef void _boruvka_dual_cheb(BoruvkaCtx* x, np.intp_t nq, np.intp_t nr, 
                             bint q_only, bint r_only, double dpiv) noexcept nogil:
    cdef double q_max = 0.0 if q_only else x.R[nq]
    cdef double r_max = 0.0 if r_only else x.R[nr]
    
    cdef double dmin = dpiv - q_max - r_max
    if dmin < 0.0: 
        dmin = 0.0
        
    cdef np.intp_t p = x.C[nq]
    cdef np.intp_t q = x.C[nr]
    
    cdef double b_nq = x.bounds[nq]
    cdef double b_exact, v
    cdef np.intp_t i
    cdef np.intp_t p_sub, comp_sub
    
    if not q_only and x.ndc[nq] <= 64:
        b_exact = 0.0
        for i in range(x.dstart[nq], x.dend[nq]):
            p_sub = x.subpts[i]
            comp_sub = x.comp_of_point[p_sub]
            v = x.cand_dist[comp_sub]
            if v > b_exact:
                b_exact = v
        if b_exact < b_nq:
            b_nq = b_exact
            
    if dmin >= b_nq:
        return
        
    if x.comp_of_node[nq] == x.comp_of_node[nr] and x.comp_of_node[nq] >= 0:
        return
        
    cdef bint q_has_children = (not q_only) and (x.cnum[nq] > 0)
    cdef bint r_has_children = (not r_only) and (x.cnum[nr] > 0)
    
    cdef np.intp_t comp1, comp2
    cdef double mr_dist
    if not q_has_children and not r_has_children:
        if p == q: return
        
        comp1 = x.comp_of_point[p]
        comp2 = x.comp_of_point[q]
        if comp1 == comp2: return
        
        if x.core_dist[p] > x.cand_dist[comp1]: return
        if x.core_dist[q] > x.cand_dist[comp1]: return 
        
        mr_dist = dpiv
        if x.alpha != 1.0:
            mr_dist = mr_dist / x.alpha
        if x.core_dist[p] > mr_dist: mr_dist = x.core_dist[p]
        if x.core_dist[q] > mr_dist: mr_dist = x.core_dist[q]
        
        if mr_dist < x.cand_dist[comp1]:
            x.cand_dist[comp1] = mr_dist
            x.cand_neighbor[comp1] = q
            x.cand_point[comp1] = p
            
        if mr_dist < x.cand_dist[comp2]:
            x.cand_dist[comp2] = mr_dist
            x.cand_neighbor[comp2] = p
            x.cand_point[comp2] = q
            
        if x.cand_dist[comp1] < x.bounds[nq]:
            x.bounds[nq] = x.cand_dist[comp1]
            _propagate_bounds_up(x, nq)
        return

    cdef bint descend_r
    if not q_has_children:
        descend_r = True
    elif not r_has_children:
        descend_r = False
    elif x.lvl[nq] > x.lvl[nr]:
        descend_r = False
    elif x.lvl[nr] > x.lvl[nq]:
        descend_r = True
    else:
        descend_r = (r_max > q_max)
        
    cdef np.intp_t n, ce
    cdef ChildData cebuf[128]
    cdef ChildData* cd = cebuf
    cdef bint alloc = False
    cdef const double* qp
    
    if descend_r:
        _boruvka_dual_cheb(x, nq, nr, q_only, True, dpiv)
        n = x.cnum[nr]
        if n > 0:
            if n > 128:
                cd = <ChildData*>malloc(n * sizeof(ChildData))
                alloc = True
            qp = x.data + p * x.nfeat
            for i in range(n):
                ce = x.cval[x.cstart[nr] + i]
                cd[i].dpiv = chebyshev_avx2(qp, (x.data + (x.C[ce]) * x.nfeat), x.nfeat)
                cd[i].d = cd[i].dpiv - q_max - x.R[ce]
                cd[i].idx = ce
            std_sort(cd, cd + n)
            for i in range(n):
                _boruvka_dual_cheb(x, nq, cd[i].idx, q_only, False, cd[i].dpiv)
    else:
        _boruvka_dual_cheb(x, nq, nr, True, r_only, dpiv)
        n = x.cnum[nq]
        if n > 0:
            if n > 128:
                cd = <ChildData*>malloc(n * sizeof(ChildData))
                alloc = True
            qp = x.data + q * x.nfeat
            for i in range(n):
                ce = x.cval[x.cstart[nq] + i]
                cd[i].dpiv = chebyshev_avx2((x.data + (x.C[ce]) * x.nfeat), qp, x.nfeat)
                cd[i].d = cd[i].dpiv - x.R[ce] - r_max
                cd[i].idx = ce
            std_sort(cd, cd + n)
            for i in range(n):
                _boruvka_dual_cheb(x, cd[i].idx, nr, False, r_only, cd[i].dpiv)
                
    if alloc:
        free(cd)
