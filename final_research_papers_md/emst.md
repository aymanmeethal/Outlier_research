## Page 1

Fast Euclidean Minimum Spanning Tree: Algorithm,
Analysis, and Applications
William B. March Parikshit Ram Alexander G. Gray
School of Computational Science & Engineering, Georgia Institute of Technology
266 Ferst Dr., Atlanta, GA 30332
{march@, p.ram@, agray@cc.} gatech.edu
ABSTRACT
The Euclidean Minimum Spanning Tree problem has appli-
cations in a wide range of ﬁelds, and many eﬃcient algo-
rithms have been developed to solve it. We present a new,
fast, general EMST algorithm, motivated by the clustering
and analysis of astronomical data. Large-scale astronomical
surveys, including the Sloan Digital Sky Survey, and large
simulations of the early universe, such as the Millennium
Simulation, can contain millions of points and ﬁll terabytes
of storage. Traditional EMST methods scale quadratically,
and more advanced methods lack rigorous runtime guaran-
tees. We present a new dual-tree algorithm for eﬃciently
computing the EMST, use adaptive algorithm analysis to
prove the tightest (and possibly optimal) runtime bound for
the EMST problem to-date, and demonstrate the scalability
of our method on astronomical data sets.
Categories and Subject Descriptors
F.2.0 [Analysis of Algorithms and Problem Complex-
ity]: General; I.5.3 [Clustering]: Algorithms
General Terms
Algorithms, Theory
Keywords
Adaptive Algorithm Analysis, Euclidean Minimum Span-
ning Trees
1. INTRODUCTION
We present a new algorithm for the fundamental and widely
applied Euclidean Minimum Spanning Tree (EMST) prob-
lem. Given a set of points S in Rd, our goal is to ﬁnd
the lowest weight spanning tree in the complete graph onS
with edge weights given by the Euclidean distances between
points. With references in the literature as early as 1926, the
MST problem is one of the oldest and most thoroughly stud-
ied problems in computational geometry [36]. In addition to
Permission to make digital or hard copies of all or part of this work for
personal or classroom use is granted w ithout fee provided that copies are
not made or distributed for proﬁt or c ommercial advantage and that copies
bear this notice and the full citation on the ﬁrst page. To copy otherwise, to
republish, to post on servers or to redist ribute to lists, requires prior speciﬁc
permission and/or a fee.
KDD’10,July 25–28, 2010, Washington, DC, USA.
Copyright 2010 ACM 978-1-4503-0055-1/10/07 ...$10.00.
this long-standing theoretical and algorithmic interest, the
MST is useful for many practical data analysis problems.
Many optimization problems can be posed as the search for
the MST in a network [36]. The MST is also used as an
approximation for the traveling salesman problem [24], in
document clustering [48], analysis of gene expression data
[15], wireless network connectivity [46], percolation analyses
[8], and modeling of turbulent ﬂows [44], among other areas.
These problems are commonly solved in the Euclidean set-
ting. In this case, the computational bottleneck in both tra-
ditional MST algorithms like Kruskal’s [28] and Prim’s [37]
and more advanced methods is ﬁnding the nearest neigh-
bor of components in a spanning forest. We propose a new
method to overcome this obstacle and demonstrate its the-
oretical and experimental superiority.
In particular, we are interested in using the EMST to
compute hierarchical clusterings [20, 53]. One such cluster-
ing is obtained by deleting all edges longer than a speciﬁed
cutoﬀ in the MST, generating a clustering through the re-
maining connected components. By varying the scale of the
cutoﬀ, this generates a hierarchical clustering. In the clus-
tering literature, this is often referred to as a single-linkage
clustering and is frequently represented by a dendrogram.
While the single-linkage clustering is very simple and can
be sub-optimal for many applications, it can form the basis
of more insightful clusterings. The single linkage clustering
can be pruned to obtain more useful astronomical results
[4]. MST’s also form the inner loop for methods to identify
non-parametric clusters in noisy data [49]. Furthermore,
theoretically optimal clusterings can be obtained eﬃciently
from the single-linkage clustering [3].
In astronomy, EMST-based clustering is used to analyze
deep-space surveys and simulations of the early universe.
Each level of single-linkage clustering is known as a friend-
of-friends clustering [40, 2]. The EMST is used to identify
dark matter haloes in simulations, which are believed to be
crucial to galaxy formation [29]. Clustering is also applied
to sky surveys to identify the super-large scale structure of
the universe, which sheds light on the conditions of the early
universe and the mechanisms of galaxy formation [4].
The volume of data produced in the astronomy commu-
nity has grown explosively in recent years. Recent large
surveys include the Las Campanas Redshift Survey (26,418
objects) [42], the 6dF Galaxy Survey (125,071 galaxies) [25],
the 2dF Galaxy Redshift Survey (382,323 objects) [13], and
the Sloan Digital Sky Survey (over 230 million objects) [52].
In addition, our understanding of cosmology has beneﬁt-
ted from large-scale simulations of the formation of galaxies
603

## Page 2

and conditions in the early universe. For example, the Mil-
lennium Simulation [43] contains over 1 billion points and
produces terabytes of output. The analysis of the current
structure of the universe as revealed in the large sky surveys
and comparison to the predictions of theories in simulations
are the keys to understanding the origins of the cosmos and
validating new models, including veriﬁcation of dark mat-
ter and dark energy. This in turn requires the ability to
compute minimum spanning trees quickly and accurately
for very large data from a variety of distributions.
Adaptive Analysis. Traditional approaches to algo-
rithm analysis use the running time for the worst possible
input as an upper bound for the running time of all in-
stances. This often leads to overly pessimistic bounds due
to a few pathological inputs. Adaptive analysis seeks to
improve these results by considering properties of the in-
puts in the analysis. By bounding the runtime in terms of
these properties, one can obtain tighter and more informa-
tive bounds. Adaptive analysis has been successfully applied
to many fundamental problems including searching in lists
[6], merging arrays [14], sorting [16], and the convex hull
problem [27]. Despite these successes, the diﬃculty of char-
acterizing the inputs in relation to the problem has limited
the number of applications.
Our Contribution. We present a new Euclidean mini-
mum spanning tree algorithm, DualTreeBoruvka.U s i n g
the dual-tree algorithmic framework [22], we can eﬃciently
compute the shortest edge between components in a span-
ning forest, thus overcoming the bottleneck of most EMST
methods. We show:
• The ﬁrst application of adaptive algorithm anal-
ysis to the EMST problem in order to achieve
tighter and more precise runtime bounds to-date.
• The asymptotically fastest EMST runtime:
O(N log Nα (N)) ≈ O(N log N)
where α(N) is related to the functional inverse of Ack-
ermann’s function and α(10
80) ≤ 4. Our analysis, un-
like some previous work, accounts for complexity of
tracking connected components in a partial MST and
reduces the diﬀerence between upper and lower bounds
t oaf a c t o ro fα(N).
• The fastest experimental results compared to the
previous state-of-the art, the GeoMST2 algorithm [31]
and Bentley and Friedman’skd-tree-based method [5],
on a range of synthetic and natural data sets, including
both high- and low-dimensional data and data from
astronomical surveys and simulations.
Paper Outline. We review MST algorithms, both gen-
eral and Euclidean, and their runtime bounds in section 2.
In section 3, we deﬁne certain inherent properties of a dataset
that are necessary to characterize the diﬃculty of computing
the MST. In section 4, we describe the DualTreeBoru-
vka algorithm and bound the running time of the cover-
tree-based version in section 5. In section 6, we compare
our algorithm to several competing methods with empirical
timings for synthetic data and astronomical surveys, and we
conclude in section 7.
2. RELATED WORK
Many MST algorithms rely on Tarjan’s blue rule [45],
which says the minimum weight edge across any edge cut
is in the minimum spanning tree. This allows us to greedily
form cuts in the graph and add the minimum weight edge
across each. Algorithms using this rule include Kruskal’s [28]
and Prim’s [37], which requireO(m log n)a n dO(m+nlog n)
time, respectively, on a graph with n points and m edges.
Both algorithms maintain one or more components in span-
ning forest and use the cut between one component of the
forest and the rest of the graph, adding the edges found in
this way one at a time.
Boruvka’s Algorithm. In this work, we focus on the
earliest known minimum spanning tree algorithm, Bor˚uvka’s
algorithm, which dates from 1926. See [32] for a transla-
tion and commentary on Boruvka’s original papers. As in
Kruskal’s algorithm, a minimum spanning forest is main-
tained throughout the algorithm. Kruskal’s algorithm adds
the minimum weight edge between any two components of
the forest at each step, thus requiring N − 1 steps to com-
plete. Bor˚uvka’s algorithm ﬁnds the minimum weight edge
incident with each component, and adds all such edges, thus
requiring at most log N steps and a total running time of
O(m log n). We deﬁne the nearest neighbor pair of a com-
ponent C as the pair of points q ∈ C,r ̸∈C that minimizes
d(q,r ). Finding the nearest neighbor pair for each compo-
nent and adding the edges ( p,q ) to the forest is called a
Boruvka step. Boruvka’s algorithm then consists of forming
an initial spanning forest with each point as a component
and iteratively applying Boruvka steps until all components
are joined.
General MST Algorithms. More recently, sophisti-
cated algorithms have been developed for the MST problem
on general graphs. Fredman & Tarjan [17] showed a bound
of O(m log
∗ n), which was soon improved toO(m log log∗ m)
[19]. Yao further improved the bound toO(m log logn) [50].
Chazelle showed O(mα log α), where α(m, n) is a functional
inverse of Ackermann’s function [11]. Chazelle [12] and Pet-
tie [34] improved this toO(mα). The current tightest bound,
due to Pettie & Ramachandran [35] in 2002, isO(T ∗(m,n)),
where T ∗ is bounded from below by Ω( m)a n da b o v eb y
O(m · α). All these general algorithms are insuﬃcient for
large, metric problems because they depend linearly on the
number of edges. In the Euclidean case, the edge set con-
sists of all pairs of points. Therefore, linear scaling in m
corresponds to quadratic scaling in the number of points,
and thus we need to consider other approaches.
Euclidean MST Algorithms. Shamos & Hoey [41] ap-
plied the Voronoi diagram to constructing the MST in the
Euclidean plane. The Voronoi diagram can be constructed
in O(N log N)t i m ef o rN points and contains O(N)e d g e s .
Since the MST is a subset of the edges in the dual of the
Voronoi diagram, the MST can be found inO(N log N)t i m e
using one of the algorithms above. This bound worsens to
O(N
2 log N) in three or more dimensions, fundamentally
limiting this method to two dimensional cases. Preparata
and Shamos [36] give a lower bound for the EMST problem
of Ω(N log N), which is the tightest known lower bound.
Bentley and Friedman [5] developed an EMST algorithm
using kd-tree-based nearest neighbor searches to ﬁnd the
next edge to add in Prim’s algorithm. While their method
lacks a formally rigorous bound, they estimate that it re-
quires O(N log N) time for most distributions of points. An
604

## Page 3

alternate implementation of this approach is given in [33]. In
1982, Yao gave a bound of O(N 2−a(k)(log N)1−a(k))w h e r e
a(k)=2 −(k+1) for points in a k-dimensional metric space,
along with a O((N log N)1.8) bound for points in three di-
mensions [51]. Agarwal et al. (1991) related the running
time to the bichromatic closest pair (BCP) problem. Given
a set of red and a set of blue points, the bichromatic closest
pair is the red point r and blue point b such that d(r, b)i s
minimized. They showed a bound of O(Fd(N,N )l o gd(N)),
where Fd(N,M ) is the time to solve the BCP problem with
N blue and M red points in d dimensions [1].
WSPD-based Methods. Callahan & Kosaraju’s Well-
Separated Pair Decomposition (WSPD) [10] forms the basis
of the most recent EMST algorithms. The WSPD is deﬁned
as a set of pairs of nodes in a space-partitioning tree such
that for each pair of points ( p,q ), we have p ∈ P,q ∈ Q
for exactly one pair of nodes ( P,Q ), and the the nodes in
any pair are farther apart than the diameter of either node.
It can be shown that the WSPD has O(N) pairs of nodes,
and that the MST is a subset of the edges formed between
the closest pair of points in each pair of nodes. In [9], the
authors use the WSPD to improve Agarwal and coworker’s
1991 bound to O(F
d(N,N )l o gN). Their algorithm uses the
WSPD-based nearest neighbor algorithm to compute neigh-
bors of components for Boruvka’s algorithm. The method
identiﬁes a list of pairs in the WSPD, for which bichromatic
closest pair computations are performed to ﬁnd edges of the
MST. This algorithm is superﬁcially similar to our method,
but only locates neighbors for small components in each
iteration. It also requires bookkeeping and connectedness
queries which are not factored into the analysis, and no ex-
perimental results are shown.
Narasimhan et al. [31] implement a variant of this method,
which they attribute to [9]. In this algorithm, GeoMST,
they compute the BCP for each pair in the WSPD, then
apply Kruskal’s algorithm to the resulting edge set. They
improve this method by postponing and avoiding some BCP
computations and refer to the resulting algorithm as Ge-
oMST2. This method can be successfully applied to point
sets of any dimensionality; however, the constant in the
O(N) size of the WSPD grows exponentially in the dimen-
sion and is often very large in practice. The authors ar-
gue that the algorithm has an expectedO(N log N) running
time, but do not prove this rigorously. They also demon-
strate favorable running times on several data sets.
These algorithms are the most sophisticated methods for
the EMST problem in terms of both theoretical analysis and
practical performance. The runtime bound in terms of the
bichromatic closest pairs problem is the tightest available
given optimistic runtimes for bichromatic closest pairs, but
it is incomplete without bounding F
d. Bentley and Fried-
man’s kd-tree-based method and the tree- and WSPD-based
GeoMST2 are the most practically viable algorithms. We
return to these methods in our experimental analysis.
3. PROPERTIES OF THE DATA
We now consider the problem of computing the EMST in
relation to properties of the data. We present three objective
parameters, independent of any algorithm and argue that
these parameters capture diﬃculties in computing the MST.
Expansion Constant. The expansion constant, due to
Karger and Ruhl [26], bounds the maximum increase in the
density of points as a function of the distance from any point,
and was used in adaptive analysis of nearest neighbors in
previous work [7, 38].
Deﬁnition 1. Let S be a set of points in a metric space
(X,d ). Let B
S(p, r)= {q ∈ S : d(p,q ) ≤ r}. Then, the
expansion constant c of S is deﬁned as the smallest c ≥ 2
such that for all p ∈ X and all r> 0
|BS(p,2r)|≤ c|BS(p, r)| (1)
While the expansion constant depends only on the pair-
wise distances between points, the MST has a“higher-order”
structure. In other words, the MST depends on distances
between clusters of points in addition to distances between
the individual points. Since the expansion constant does not
capture this structure, we deﬁne two new parameters: the
cluster expansion constant and linkage expansion constant .
Boruvka Clustering. We ﬁrst require a deﬁnition of
clusters. Independently of how they are computed, succes-
sive Boruvka steps deﬁne a hierarchical clustering of the
data. We can therefore deﬁne and use the Boruvka clus-
tering without reference to any method for computing it.
Deﬁnition 2. Given a point set S,t h eBoruvka clustering
at level i, D
i, is the clustering obtained from applying a
single Boruvka step to the clustering Di−1. D1 consists of
each point as its own cluster.
Cluster Expansion Constant. Given the Boruvka clus-
tering, we deﬁne the new expansion constants. Let Bc
i (q,r )
be the set of all components Cp with a point p ∈ Cp such
that d(q,p ) ≤ r.U s i n g t h i scomponent-wise bal l, we deﬁne
the cluster expansion constant .
Deﬁnition 3. The cluster expansion constant is the small-
est real number cp such that
|Bc
i (q, 2r)|≤ cp|Bc
i (q,r )| (2)
for all points q ∈ S,d i s t a n c e sr> 0, and each level of the
Boruvka clustering Di.
Linkage Expansion Constant. Let C1 and C2 be two
clusters in the Boruvka clustering at leveli and let S1 ⊆ C1
and S2 ⊆ C2.L e t Bl
i(S1,S 2,r )b et h es e to fa l lp a i r s(p, q)
such that p ∈ S1, q ∈ S2,a n dd(p, q) ≤ r.
Deﬁnition 4. The linkage expansion constant is the small-
est real number cl such that
|Bl
i(S1,S 2,2r)|≤ cl|Bl
i(S1,S 2,r )| (3)
for all levels of the Boruvka clustering Di,c l u s t e r sC1 and
C2 at level i, subsets S1 ⊆ C1,S 2 ⊆ C2, and distances r> 0.
Intuition for New Parameters. The time to com-
pute the EMST for any algorithm is ultimately governed
by the number of distance computations needed to distin-
guish edges that belong in the MST from those that do not.
If the incorrect edges can be excluded from consideration
with few computations, then it may be possible to compute
the MST eﬃciently. On the other hand, if there are very
many possible nearest neighbors of a given component, it
may be impossible to avoid computing the distances to all
such neighbors to ﬁnd the nearest.
One possible case where the correct MST edge may be
diﬃcult to identify is given in Figure 1(a). SinceQ is nearly
605

## Page 4

(a) Large expansion
constant.
(b) Large cluster expansion
constant.
(c) Large linkage expansion
constant.
Figure 1: Cases illustrating expansion constants.
equidistant from the points inR, there are many edges with
nearly the same length as the edge in the MST. In this case,
the expansion constant must be at least as large as the num-
ber of points in R.
Figure 1(b) shows an analogous possibility. Here, the
MST must have an edge from the component Q to one of
the components in the ring R. As before, the possible edges
have nearly the same length, and it may be diﬃcult to ﬁnd
the shortest edge. However, the expansion constant may
still be small relative to the number of points. IfQ contains
|R|/c points, then it is possible for the expansion constant
to be bounded by c,e v e ni fR has O(N) points. The cluster
expansion constant is large in this case, so it captures this
possible source of diﬃculty in computing the MST.
Figure 1(c) shows another case where ﬁnding the correct
edges of the MST is diﬃcult. There are many possible
nearest neighbor pairs, and therefore many possible near-
est neighbor edges, between Q and R. As in Figure 1(b),
the expansion constant may still be small. Since this set
has only two components, the cluster expansion constant is
small as well. Here, the linkage expansion constant is large,
capturing the diﬃculty of identifying the MST edge.
As we contended above, the EMST depends on distances
between groups of points as well as the pairwise distances.
We also argued that the expansion constant alone is insuﬃ-
cient to quantify the amount of computation needed to iden-
tify edges in the MST, thus motivating the need for further
parameters to understand the behavior of any MST algo-
rithm. We now turn to the deﬁnition and adaptive analysis
of our new algorithm, DualTreeBoruvka,a n ds h o wt h a t
the combination of all three types of expansion constant does
contain enough information about the data to obtain a more
precise analysis of the EMST problem.
4. DUAL-TREE BORUVKA ALGORITHM
The running time of Bor˚uvka’s algorithm depends on an
eﬃcient method to ﬁnd the nearest neighbor pair of each
component. Here, we describe a method to compute all
nearest neighbor pairs simultaneously by amortizing some
computations across diﬀerent points. This allows us to im-
plement Boruvka’s algorithm more eﬃciently than previous
methods.
Dual-Tree Algorithms. Dual-tree algorithms are a com-
putational framework that has been applied to many prob-
lems in computational statistics, physics, and machine learn-
ing. These algorithms are the overall fastest known methods
for many problems, including all nearest neighbors [22], ker-
nel density estimation [23], mean shift [47], kernel discrimi-
nant analysis [39], andn-point correlation functions [22, 30].
For concreteness, consider the all nearest neighbors prob-
lem: we are given a query set Q and a reference set R of
points in Euclidean space, each ofO(N) size. The goal is to
ﬁnd, for each point q ∈ Q,t h ep o i n tr ∈ R such that d(q,r )
is minimized. A brute-force solution to this problem con-
sists of two nested “for” loops which compute all pairwise
distances and requires O(N
2)t i m e . W ec a ni m p r o v eo n
this algorithm with a space partitioning tree (e.g. akd-tree)
built on the set of references. For each query, we descend the
tree, expanding reference nodes closer to the query ﬁrst. We
store the smallest distance d(q,r ) found so far at each stage
of the algorithm, which provides an upper bound on the true
nearest neighbor distance. Given this upper bound, we can
prune nodes in the tree that are far enough away to not
contain the true nearest neighbor, thus reducing the total
number of distance computations. This single-tree method,
described in [18], requires roughly O(N log N)t i m e .
A dual-tree method further improvest h i sb yc o n s t r u c t i n g
another tree on Q. We consider both a query and reference
node, and expand both. When the upper bounds allow, we
can then prune a distant reference node for an entire node
of queries with a single distance computation. This delivers
tremendous speedups in practice and has been shown to re-
quire O(N) time after tree construction with a cover tree [7].
We extend this idea to eﬃciently ﬁnd the nearest neighbor
pair for each component in a spanning forest.
New Algorithm. Our new algorithm,DualTreeBoru-
vka, uses a dual-tree method to ﬁnd the nearest neighbor
pair for each component. Algorithm 1 gives the description
of the outer loop. The subroutine UpdateTree handles the
propagation of any bounds up and down the tree and resets
the upper bounds d(C
q) to inﬁnity. We also make use of a
disjoint set data structure [45] to store the connected com-
ponents at each stage of the algorithm. Our algorithm is
independent of the particular space partitioning tree used.
In this paper, we present experimental results on two instan-
tiations of the algorithm. Algorithm 2 uses a kd-tree, and
algorithm 3 uses the cover tree[7].
For the remainder of this work, we assume that we are
given a set S of N points in Rd.F u r t h e r m o r e , w e m a k e
the standard assumption that all pairwise distances between
points are unique. We make use of the following notation:
• q ∼ r : q and r belong to the same component of the
spanning forest.
• R⊿ ◁Q: all points in nodeR are in the same component
as all points in nodeQ. Similarly, r⊿ ◁qin a cover tree
606

## Page 5

![EMST Page 5 (Algorithm 1 and 2)](file:///E:/Research_paper/Implementation/Outlier_research/tirth/research_paper/emst_page_5.png)

Algorithm 1 Dual-Tree Bor ˚uvka (Tree root q)
E = ∅
while |E| <N − 1 do
3: FindComponentNeighbors(q,q,e )
E ← E ∪ e
UpdateTree(q)
6: end while
denotes that all descendants of r are connected to all
descendants of q.
• Cq : the component of the forest containing q
• d(Cq): distance to current nearest neighbor of compo-
nent Cq (initialized to ∞).
• e(Cq): edge from Cq to its candidate nearest neighbor
• d(Q,R ): the minimum distance between the bounding
boxes of nodes Q and R
DualTreeBoruvka on a kd-tree. The kd-tree [36] is a
binary space-partitioning tree which maintains a bounding
box for all the points in each node. The root consists of
the entire set. Children are fo rmed recursively by splitting
the parent’s bounding box along the midpoint of its largest
dimension and partitioning the points on either side.
In the kd-tree version of DualTreeBoruvka,e a c hn o d e
Q maintains an upper bound d(Q)=m a x q∈Q d(Cq)a n d
records whether all the points belong to the same component
of the spanning forest. A node where all points belong to the
same component is referred to asfully connected.W i t h t h e s e
records, we can prune when the distance between the query
and reference is larger than d(Q)o rw h e na l lt h ep o i n t si n
Q and R belong to the same component.
Theorem 4.1. The FindComponentNeighbors routine
in Algorithm 2 returns the correct nearest neighbor pairs.
Proof. The algorithm can only prune in two ways. If Q
and R are fully connected, then no edges ( q,r )w i t hq ∈ Q
and r ∈ R can be nearest neighbor pairs. The distance-based
prune only occurs when for all q ∈ Q, d(Cq) <d (Q,R ).
Therefore, all components with points in Q must have a
candidate neighbor closer than any point in R, which again
implies that no edge ( q,r ) can be a nearest neighbor pair.
So, for each q ∈ Q, the correct Boruvka neighbor r of the
component Cq cannot be pruned and must be found in the
base case.
DualTreeBoruvka on a Cover Tree. A cover tree is
a data structure introduced by Beygelzimer et al. [7] for
practically and theoretically eﬃcient nearest-neighbor com-
putations. In previous work, a proof of linear running time
for the dual-tree all nearest neighbor algorithm used cover
trees [38]. Here, we give a brief overview of the properties
of a cover tree used in this paper.
A cover tree consists of a set of nested sets C
i,e a c ha ta
scale i. A node in the cover tree consists of a single point
and links to the node’s children. The root is a single point
at level ∞. As we descend the tree, the scale decreases, until
C−∞ contains the entire set of points. For convenience, we
index nodes in the cover tree with the node’s point and use
pi to denote the node indexed by p at level i of the tree.
Algorithm 2 FindComponentNeighbors (kd-tree node
Q, kd-tree node R,E d g es e te)
if Q⊿ ◁R then
return
3: else if d(Q,R ) >d (Q) then
return
else if Q and R are leaves then
6: for all q ∈ Q,r ∈ R,r ̸∼q do
if d(q,r ) <d (Cq) then
d(Cq)= d(q,r ),e (Cq)=( q,r )
9: end if
end for
d(Q)=m a xq∈Q d(Cq)
12: else
FindComponentNeighbors(Q.left,R.left, e )
FindComponentNeighbors(Q.right,R.left, e )
15: FindComponentNeighbors(Q. left,R. ri gh t,e)
FindComponentNeighbors(Q.right,R.right,e )
d(Q)=m a x{d(Q.left),d (Q.right)}
18: end if
As in [7], we consider two representations of a cover tree.
Conceptually, an algorithm descends from the root C∞ to
the set of all points at level C−∞, touching every level in
between. Each point in level Ci has itself as a child in level
Ci−1 along with any other children. We refer to this idea
o ft h et r e ea st h eimplicit representation and make use of it
in the algorithm description and proof. The explicit repre-
sentation allows us to use the cover tree in practice. In the
implicit representation, there are many levels where a node
has only itself as a child. To create the explicit represen-
tation, we combine all such nodes. Therefore, a node is a
single point, and contains pointers to all its children. The
explicit representation has O(N) nodes [7].
A cover tree has the following invariant properties:
1. Nesting: C
i ⊆ Ci−1
2. Covering: For every p ∈ Ci−1,t h e r ee x i s t saq ∈ Ci
such thatd(p,q ) ≤ 2i and exactly one suchq is a parent
of p. Note that this implies that ifp′is any descendant
of a point p ∈ Ci,t h e nd(p, p′) ≤ 2i+1.
3. Separation: For all p, q ∈ Ci, d(p,q ) > 2i.
The cover tree version of FindComponentNeighbors
(Algorithm 3) follows the all nearest neighbor pseudocode
given in [38]. The reference set Ri contains all points at
level i that may have a nearest neighbor of a descendant of
qj as one of their descendants. Therefore, points are pruned
from Ri−1 in line 12 only when they are too distant to pro-
vide a neighbor. All descendants of qj are within 2j+1 of qj
and all descendants of points in R are within 2i of a point
in R by the covering invariant. Therefore, any point out-
side the bound in line 12 cannot be a nearest neighbor for
descendants of q
j.
Theorem 4.2. The FindComponentNeighbors routine
in Algorithm 3 returns the correct nearest neighbor pair.
Proof. For a query qj being considered at level j,t h e
algorithm must guarantee that it ﬁnds the nearest neighbor
pair both for the componentCq and for all componentsCq′ ,
where q′ is a descendant of qj. Pruning a fully-connected
node can never delete the true nearest neighbor pair.
607

## Page 6

![EMST Page 6 (Algorithm 3)](file:///E:/Research_paper/Implementation/Outlier_research/tirth/research_paper/emst_page_6.png)

Algorithm 3 FindComponentNeighbors (Cover tree
node qj, Reference Set Ri,E d g es e te)
if i = −∞ then
// base case
3: for all q that are descendants of qj and r ∈ Ri with
r ̸∼q do
if d(q,r ) <d (Cq) then
d(Cq)= d(q,r ),e (Cq)=( q,r )
6: end if
end for
else if j<i then
9: // reference descend
R = {r ∈ Children(r′): r′∈ Ri and r ̸⊿◁ qj }
d =m i n
8
><
>:
d(Cq), min
r∈R
r∼qj
{d(qj,r )+2 i}, min
r∈R
r̸∼qj
{d(qj,r )}
9
>=
>;
12: Ri−1 = {r ∈ R : d(qj,r ) ≤ d +2 i +2 j+2 }
d(Cq)= d
FindComponentNeighbors(qj,R i−1,e )
15: else
// query descend
for all pj−1 ∈ Children(qj) do
18: FindComponentNeighbors(pj−1,R i,e )
end for
end if
We then consider distance-based pruning. As before, we
use the nearest neighbor of the component Cq that the al-
gorithm has seen up to this point in the execution. This
candidate neighbor can be either a previously found nearest
neighbor of another point in Cq (in which case d = d(Cq)),
ap o i n tr ∈ R (d = d(qj,r )), or an inferred descendant of a
connected point r (d = d(qj,r )+2 i). If qj ∼ r but qj ̸⊿◁ r,
then r must have a descendantr′that is not connected toqj.
By the covering invariant, d(qj,r ′) ≤ d(qj,r )+2 i.T h e r e -
fore, d is a valid upper bound for Cq. Since the distance
between any point in R and any descendant is bounded by
2i, any ancestor of the true nearest neighbor of qj must be
within d+2 i, so the algorithm can never prune the ancestor
of this neighbor.
We must also show thatd is a valid bound for any descen-
dant q′of q.I f q and q′are in the same component, then this
is clearly true, since bounds are shared across components.
Otherwise, q is a candidate neighbor for q′ and d(q,q ′) ≤
2j+1. Therefore, we can be sure that d(Cq′ ) ≤ 2j+1.L e t
r′ be the correct neighbor for q′,a n dl e tr be the ancestor
of r′ in R. Then, d(qj,r ) ≤ d(qj,q ′)+ d(q′,r ′)+ d(r′,r ) ≤
2j+1 +2 j+1 +2 i =2 j+2 +2 i. Therefore, the distance prune
cannot remove the neighbor of any descendant of q.
5. RUNTIME ANAL YSIS
In this section, we prove our main theoretical result:
Theorem 5.1. For a set S of N points in a metric space
with expansion constant c, cluster expansion constant cp,
and linkage expansion constant cl,t h e DualTreeBoruvka
algorithm using a cover tree requires
O(max{c6,c 2
pc2
l
}· c10N log Nα (N))
time (where α(N) is deﬁned below).
Proof. Since each Bor˚uvka step reduces the number of
components in the spanning forest by a factor of at least two,
the entire algorithm requires at most log N iterations. The
construction of the cover tree takesO(N log N)t i m e( p r o v e d
in [7]) and only needs to be done once as a preprocessing
step. Bookkeeping and cleanup in the tree in between calls
to FindComponentNeighbors requires a single depth-ﬁrst
traversal, which takes O(N)t i m e .
Adding edges requires at mostO(N) Union operations on
the disjoint-set structure, each of which requires O(α(N))
time, with α(N) deﬁned as follows. Let A
k(j)= A(j+1)
k−1 (j)
and let A0(j)= j + 1. Then, deﬁne
α(N)=m i n{k : Ak(1) ≥ N } (4)
Therefore, in order to complete the proof, we only need to
show that the FindComponentNeighbors subroutine on
a cover tree requires O(Nα (N)) time.
We ﬁrst require two lemmas about cover trees, proven in
[7]. Both lemmas assume the cover tree is built on a set of
N points in a metric space with expansion constant c.
Lemma 5.2. (Width Bound) The number of children of
any node in the cover tree is bounded by c4.
Lemma 5.3. (Depth Bound) The maximum depth in the
tree of any point in the explicit representation is O(c2 log N).
We now apply our adaptive analysis to bounding the run-
time of FindComponentNeighbors.
Theorem 5.4. Under the assumptions of Thm. 5.1, the
FindComponentNeighbors algorithm on a cover tree (Al-
gorithm 3) ﬁnds the nearest neighbor of each component in
time bounded by:
O
`
N + c4N +m a x{c6,c 2
pc2
l
}· Nα (N)
+m a x{c6,c 2
p
c2
l
}· c10 log Nα (N)
´
Proof. We show that the amount of work done in each
line of the algorithm during the entire execution is at most
O(maxi |Ri|Nα (N)). We complete the proof by showing
maxi |Ri| depends only on c, cp,a n dcl.
Base Case. The base case (lines 1 through 7) is executed
at most once for each explicit query node. Each base case
requires maxi |Ri| Find operations, each of which requires
O(α(N)) time, so this step takesO(maxi |Ri|·Nα (N)) time.
Query Descends. Each query node in the explicit repre-
sentation is expanded at most once (line 18), so this step
requires O(N) time overall.
Reference Descends. On the other hand, a reference node
may be expanded more than once. When a query node is
expanded, its reference cover set R
i needs to be duplicated
for each child of the query. By the width bound, this cre-
ates at most c4 duplications. Therefore, the total number of
reference nodes considered in Line 12 is O(c4N).
At each level, |R|≤ c4 maxi |Ri|. Since the maximum
depth of a node is O(c2 log N) (depth bound), the num-
ber of nodes considered in Line 14 is O(c6 maxi |Ri|log N).
Considering possible duplication across queries, the total
number of calls to Line 14 is at mostO(c
10 maxi |Ri|log N).
Computing d in each reference descend involves checking the
connectedness of qj and r,w h i c hr e q u i r e sO(α(N)) time, for
a total running time of O(c10 maxi |Ri|log Nα (N)).
608

## Page 7

Bounding |Ri|. For a given query qj and reference cover
set Ri, we compute the upper bound distance d. Then,
Ri−1 = {r ∈ R : d(qj,r ) ≤ d +2 i +2 j+2 }.S i n c ej<i in
this part of the algorithm, and since the query and reference
trees are identical,j = i−1. Therefore, B(qj,d +2i+2j+2)=
B(qj,d +2 i+1 +2 i).
Consider two cases: ﬁrst let d ≤ 2i+2. Then, as in [7],
we bound number of balls of radius 2i−2 that can be packed
into B(qj,d +2 i+1)b y :
|B(qj,d +2 i+1 +2 i +2 i−2)|
≤| B(p, 2(d +2 i+1 +2 i)+2 i−2)|
≤| B(p, 2i+4)|
≤ c6|B(p, 2i−2)|
Each ball of radius 2i−2 can contain at most one point in
Ci−1 by the separation invariant. Therefore, the number of
points in B(qj,d +2 i+1 +2 i) ∩ Ci−1 ⊆ Ri−1 is at most c6.
Consider the other case where d> 2i+2. Without loss
of generality, assume that we have computed k previous it-
erations. First note that all points within B(qj,d − 2i+1)
must be connected to qj. Otherwise, let q′ be a point in
B(qj,d − 2i+1) that is not connected to qj. Then, q′ has
a grandparent q′′at level Ci−1 such that d(q′,q ′′) ≤ 2i.
Therefore,
d(qj,q ′′) ≤ d(qj,q ′)+ d(q′,q ′′) <d − 2i+1 +2 i = d − 2i
Therefore, d(qj,q ′′)+2 i <d and qj ̸⊿◁ q′′, which contradicts
the deﬁnition of d in line 11.
The number of components that qj may have to search is
bounded by
|Bc
p(qj,d +2 i+1 +2 i)|≤| Bc
k(qj,2d)|
≤ c2
p|Bc
k(qj,d /2)|
≤ c2
p
|Bc
k(qj,d − 2i+1)|
As noted above, all points withind−2i+1 of qj are connected
to qj, so the only component in Bc
k(qj,d − 2i+1)i s Cq.
We now bound the number of points within a component
that qj may have to consider. Let Cr be a component dis-
tinct from Cq.L e tL(qj) denote the set of all leaves that are
descendants of qj.L e td′=m i nq∈L(qj ),r∈Cr d(q,r ). Then,
|Bl
k(Cq ∩ L(qj),C r,d +2 i+1 +2 i)|
≤| Bl
k(Cq ∩ L(qj),C r,4(d − 2i+1))|
≤ c2
l
|Bl
k(Cq ∩ L(qj),C r,(d − 2i+1)|
≤ c2
l
|Bl
k(Cq ∩ L(qj),C r,d ′)|
By the above argument, there can be at most one pair in
Bl
k(Cq ∩L(qj),C r,d ′). Therefore, there are at mostc2
l points
in Cr contained in B(qj,d +2 i+1 +2 i). In the worst case,
each of these points is at level Ci−1 o ft h et r e ea n dm u s t
be considered in Ri−1. There are at most c2
p components
Cr that can contribute points, so the maximum number of
points in Ri−1 is c2
p
c2
l .
Combining these cases, we have maxi |Ri|≤ max{c6,c 2
pc2
l }.
Therefore, the running time is:
O
`
N + c4N +m a x{c6,c 2
pc2
l
}· Nα (N)
+m a x{c6,c 2
p
c2
l
}· c10 log Nα (N)
´
which completes the proof.
Theorem 5.4 shows that each call to FindComponent-
Neighbors requires at most O(Nα (N) time. By combin-
ing this with the observation above that DualTreeBoru-
vka requires at most logN calls to FindComponentNeigh-
bors, we arrive at the runtime stated in Thm. 5.1, namely
O(N log Nα (N)) ≈ O(N log N)
6. IMPLEMENTATION & EXPERIMENTS
Algorithms Implemented. We present results for kd-
tree-based and cover-tree-based DualTreeBoruvka.F o r
comparsion, we implemented the other fast EMST methods
mentioned in section 2. Speciﬁcally, we compare against the
single-fragment EMST algorithm from Bentley and Fried-
man [5], which is an implementation of Prim’s algorithm.
The algorithm uses a single-tree algorithm on a kd-tree to
ﬁnd the next edge to add at each step. We also show results
for the WSPD-based algorithm GeoMST2 [31], described
above. Finally, we compare against a na¨ıve implementation
of Boruvka’s algorithm in which nearest neighbor pairs are
computed by iterating over all pairs of points.
Datasets. The experiments here are on four datasets:
one synthetic and three sets of astronomy data. The syn-
thetic data are drawn from a mixture of ten evenly weighted
Gaussians placed uniformly at random in the unit cube in
three dimensions. Figure 2(a) compares timing results on
these data. Figure 2(b) shows runtimes on four dimensional
samples of spectral data from the Sloan Digital Sky Sur-
vey. Table 1 has results for two other astronomy datasets:
a 40,000 point, 3,840-dimensional set of color spectra from
the SDSS, and a million point, 3 dimensional set of (x,y, z)
coordinates from a galaxy-formation simulation.
Implementation Details. We implemented all algo-
rithms in the FASTlib C++ library [21]. The code was
compiled with gcc version 4.1.2 with the -O2 ﬂag. All ex-
periments were performed on a 3.0 GHz Intel Xeon processor
with 8GB of RAM running Linux.
Results. We attempted to run all the algorithms on all
the sets of data. However, the na¨ıve experiments were lim-
ited by time, since the brute-force algorithm scales quadrat-
ically. Thus results are missing for the larger sets. The Ge-
oMST2 algorithm is limited by available memory. Although
the WSPD containsO(N) pairs of nodes, the constant factor
can be very large. The constant in the O(N) analysis scales
exponentially with the dimension [10], so the storage bottle-
neck becomes tighter with higher-dimensional data. Missing
timings for GeoMST2 indicate that the available memory
was exceeded. In our experiments, the Bentley-Friedman
algorithm is more eﬃcient than either of these.
In both the synthetic data (Figure 2(a)) and the SDSS
data (Figure 2(b)), DualTreeBoruvka on a kd-tree is the
fastest method, by a factor of 2.8 and 4.6 over the Bentley-
Freidman method, respectively. On both ﬁgures, we plot the
slope of the predicted N log N performance, scaled to align
with the timings for our method.
609

## Page 8

10
3
10
4
10
5
10
6
10
710
−2
10
−1
10
0
10
1
10
2
10
3
10
4
10
5
Number of points
Time (s)
DTB (kd−tree)
DTB (cover tree)
GeoMST2
NaiveBoruvka
Bentley−Friedman
N log N
(a) Three-dimensional data generated from a
mixture of gaussians.
10
3
10
4
10
5
10
6
10
710
−2
10
−1
10
0
10
1
10
2
10
3
10
4
10
5
Number of points
Time (s)
DTB (kd−tree)
DTB (cover tree)
GeoMST2
Naive Boruvka
Bentley−Friedman
N log N
(b) Four-dimensional SDSS spectra.
Figure 2: EMST computation times on log-log scale.
All timings are in seconds.
N
 dim
 DTB kd
 DTB cover
 BF [5]
40,000
 3840
 45825.18
 15791.37
 45780.43
1,000,000
 3
 17.39
 333.45
 42.54
Table 1: Comparison of DualTreeBoruvka and
Bentley-Friedman timings. Timings are in seconds.
Our results also consider dimensionality of the data. In
the three- and four-dimensional data given in ﬁgure 2, the
kd-tree based DualTreeBoruvka is fastest. Unlike most
EMST algorithms, our method can also eﬃciently handle
high-dimensional data, as shown in table 1. For the high-
dimensional SDSS data, the two methods using kd-trees re-
quire roughly the same time. DualTreeBoruvka on a
cover tree, however, is faster by a factor of 2.9.
7. CONCLUSION
We presented a new algorithm for the EMST problem,
DualTreeBoruvka. W ea l s op r e s e n tt h eﬁ r s ta d a p t i v e
analysis of this long-standing problem. Combining these,
we obtain the tightest runtime bound to-date for computing
the EMST - O(N log Nα (N)) ≈ O(N log N)-w h i c hi ss e p -
arated from the best lower bound only by the overwhelm-
ingly slowly-growing function α(N) ≈ O(1). We leave for
future work whether our bound is optimal or if a rigorous
O(N log N) algorithm can be shown. Our analysis is also the
ﬁrst to avoid explicit (and exponential) dependence on the
dimension of the input. We demonstrate the practical utility
of our method for astronomical problems with experiments
on data from the Sloan Digital Sky Survey and simulations
of galaxy formulation. Comparison against algorithms in the
literature shows our method to be the considerably faster on
these sets. These experiments also support our theoretical
analysis and demonstrate the applicability of our algorithm
to both low- and high-dimensional data.
8. ACKNOWLEDGMENTS
The authors would like to thank Dongryeol Lee and Ryan
Riegel for helpful comments on the proof.
9. REFERENCES
[1] P. K. Agarwal et al. Euclidean minimum spanning
trees and bichromatic closest pairs. Discrete Comput.
Geom., 6(5):407–422, 1991.
[ 2 ] G .J .B a b ua n dE .D .F e i g e l s o n .Astrostatistics.
Chapman & Hall/CRC, 1996.
[3] M. Balcan, A. Blum, and S. Vempala. A
discriminative framework for clustering via similarity
functions. In Symposium on Theory of Computing ,
pages 671–680. ACM, 2008.
[4] J. D. Barrow, S. P. Bhavsar, and D. H. Sonoda.
Minimal spanning trees, ﬁlaments and galaxy
clustering. MNRAS, 216:17–35, Sept. 1985.
[5] J. Bentley and J. Friedman. Fast Algorithms for
Constructing Minimal Spanning Trees in Coordinate
Spaces. IEEE T. Comput. , 27:97–105, 1978.
[6] J. Bentley and A. Yao. An almost optimal algorithm
for unbounded searching. Inform. Process. Lett.,
5(3):82–87, 1976.
[7] A. Beygelzimer, S. Kakade, and J. Langford. Cover
Trees for Nearest Neighbor. 23rd International
Conference on Machine learning , pages 97–104, 2006.
[8] S. P. Bhavsar and R. J. Splinter. The superiority of
the minimal spanning tree in percolation analyses of
cosmological data sets. MNRAS, 282:1461–1466, 1996.
[9] P. Callahan and S. Kosaraju. Faster algorithms for
some geometric graph problems in higher dimensions.
In Fourth annual ACM-SIAM Symposium on Discrete
Algorithms, pages 291–300, 1993.
[10] P. B. Callahan and S. R. Kosaraju. A Decomposition
of Multidimensional Point Sets with Applications to
k-Nearest-Neighbors and n-body Potential Fields. J.
ACM, 62(1):67–90, 1995.
[11] B. Chazelle. A faster deterministic algorithm for
minimum spanning trees. In Symposium on
Foundations of Computer Science , pages 22–31, 1997.
[12] B. Chazelle. A minimum spanning tree algorithm with
inverse-ackermann type complexity.J. ACM,
47(6):1028–1047, 2000.
[13] M. Colless et al. The 2dF Galaxy Redshift Survey:
spectra and redshifts. MNRAS, 328:1039–1063, 2001.
[14] E. Demaine, A. L´opez-Ortiz, and J. Munro. Adaptive
set intersections, unions, and diﬀerences. In SODA,
pages 743–752, 2000.
[15] M. B. Eisen et al. Cluster analysis and display of
genome-wide expression patterns. PNAS,
95(25):14863–14868, 1998.
610

## Page 9

[16] V. Estivill-Castro and D. Wood. A survey of adaptive
sorting algorithms. ACM Comput. Surv. ,
24(4):441–476, 1992.
[17] M. Fredman and R. Tarjan. Fibonacci heaps and their
uses in improved network optimization algorithms. J.
ACM, 34(3):596–615, 1987.
[18] J. H. Friedman, J. L. Bentley, and R. A. Finkel. An
Algorithm for Finding Best Matches in Logarithmic
Expected Time. ACM Trans. Math. Softw. ,
3(3):209–226, 1977.
[19] H. Gabow et al. Eﬃcient algorithms for ﬁnding
minimum spanning trees in undirected and directed
graphs. Combinatorica, 6(2):109–122, 1986.
[20] J. C. Gower and G. J. S. Ross. Minimum spanning
trees and single linkage cluster analysis. Applied
Statistics, 18(1):54–64, 1969.
[21] A. Gray et al. Mlpack, 2008.
http://mloss.org/software/view/152/.
[22] A. Gray and A. W. Moore. N-body problems in
statistical learning. In Advances in Neural Information
Processing Systems 13, 2001.
[23] A. G. Gray and A. W. Moore. Rapid Evaluation of
Multiple Density Models. In The Ninth Conference on
Artiﬁcial Intelligence and Statistics , 2003.
[24] M. Held and R. M. Karp. The traveling-salesman
problem and minimum spanning trees. Operations
Research, 18(6):1138–1162, 1970.
[25] D. H. Jones et al. The 6dF Galaxy Survey: samples,
observational techniques and the ﬁrst data release.
MNRAS, 355:747–763, 2004.
[26] D. R. Karger and M. Ruhl. Finding Nearest Neighbors
in Growth-Restricted Metrics. ACM Symposium on
Theory of Computing , pages 741–750, 2002.
[27] D. G. Kirkpatrick and R. Seidel. The ultimate planar
convex hull alorithm? SIAM J. Comput. ,
15(1):287–299, 1986.
[28] J. B. Kruskal. On the shortest spanning subtree of a
graph and the traveling salesman problem. Proc. Am.
Math. Soc., 7:48–50, 1956.
[29] C. Lacey and S. Cole. Merger rates in hierarchical
models of galaxy formation. II- Comparison with
N-body simulations. MNRAS, 271(3):676–692, 1994.
[30] A. Moore et al. Fast Algorithms and Eﬃcient
Statistics: n-point Correlation Functions. In
Proceedings of MPA/MPE/ESO Conference Mining
the Sky, 2000.
[31] G. Narasimhan, M. Zachariasen, and J. Zhu.
Experiments with computing geometric minimum
spanning trees. In Proceedings of ALENEX’00, pages
183–196, 2000.
[32] J. Nesetril. Otakar Boruvka on minimum spanning
tree problem Translation of both the 1926 papers,
comments, history. Discrete Math., 233:3–36, 2001.
[33] O. Nevalainen, J. Ernvall, and J. Katajainen. Finding
minimal spanning trees in a Euclidean coordinate
space. BIT Numerical Mathematics , 21(1):46–54, 1981.
[34] S. Pettie. Finding Minimum Spanning Trees in
O(mα(m, n)) Time. Technical report, University of
Texas at Austin, Austin, TX, USA, 1999.
[35] S. Pettie and V. Ramachandran. An optimal minimum
spanning tree algorithm. J. ACM, 49(1):16–34, 2002.
[36] F. P. Preparata and M. I. Shamos. Computational
Geometry. Springer-Verlag, New York, 1985.
[37] R. C. Prim. Shortest connection networks and some
generalizations. Bell Sys. Tech. J.
, 36:1389–1401, 1957.
[38] P. Ram et al. Linear time algorithms for pairwise
statistical problems. In Advances in Neural
Information Processing Systems 23 , 2009.
[39] R. Riegel, A. Gray, and G. Richards. Massive-Scale
Kernel Discriminant Analysis: Mining for Quasars. In
SIAM International Conference on Data Mining , 2008.
[40] S. Schmeja and R. S. Klessen. Evolving structures of
star-forming clusters. AAP, 449:151–159, 2006.
[41] M. Shamos and D. Hoey. Closest-point problems. In
16th Annual Symposium on Foundations of Computer
Science, pages 151–162, 1975.
[42] S. Shectman et al. The Las Campanas Redshift
Survey. Astrophys. J., 470, 1996.
[43] V. Springel et al. Simulations of the formation,
evolution and clustering of galaxies and quasars.
Nature, 435(7042):629–636, 2005.
[44] S. Subramaniam and S. B. Pope. A mixing model for
turbulent reactive ﬂows based on euclidean minimum
spanning trees. Combust. Flame, 115(4):487–514, 1998.
[45] R. Tarjan. Data Structures and Network Algorithms .
Society for industrial and Applied Mathematics, 1988.
[46] P. J. Wan et al. Minimum-energy broadcast routing in
static ad hoc wireless networks. In IEEE Infocom,
2001.
[47] P. Wang et al. Fast Mean Shift with Accurate and
Stable Convergence. In The Eleventh Workshop on
Artiﬁcial Intelligence and Statistics , 2007.
[48] P. Willett. Recent trends in hierarchic document
clustering: a critical review. Inf. Process. Manage.,
24(5):577–597, 1988.
[49] W.-K. Wong and A. Moore. Eﬃcient algorithms for
non-parametric clustering with clutter. In Proceedings
of the 34th Interface Symposium , 2002.
[50] A. Yao. An O(|E| log log|V |) algorithm for ﬁnding
minimum spanning trees. Inf. Process. Lett., 4:21–23,
1975.
[51] A. Yao. On constructing minimum spanning trees in
k-dimensional spaces and related problems. SIAM J.
Comput., 11(4):721–736, 1982.
[52] D. York et al. The Sloan Digital Sky Survey: Technical
Summary. Astronomical Journal, 120:1579–1587, 2000.
[53] C. Zahn. Graph-theoretical methods for detecting and
describing gestalt clusters. IEEE Trans. Comput. ,
20(1):68–86, 1971.
611
