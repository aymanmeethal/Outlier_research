# Accelerated Hierarchical Density Clustering

**Authors:** Leland McInnes, John Healy  
**Date:** May 25, 2017  
**ArXiv:** arXiv:1705.07321v2 [stat.ML]  

---

## Table of Contents
- [Accelerated Hierarchical Density Clustering](#accelerated-hierarchical-density-clustering)
  - [Table of Contents](#table-of-contents)
  - [Abstract](#abstract)
  - [1 Introduction](#1-introduction)
  - [2 HDBSCAN\* Explained Three Ways](#2-hdbscan-explained-three-ways)
    - [2.1 Statistically Motivated HDBSCAN\*](#21-statistically-motivated-hdbscan)
    - [2.2 Computationally Motivated HDBSCAN\*](#22-computationally-motivated-hdbscan)
    - [2.3 Topologically Motivated HDBSCAN\*](#23-topologically-motivated-hdbscan)
  - [3 Accelerating HDBSCAN\*](#3-accelerating-hdbscan)

---

Accelerated Hierarchical Density Clustering

Leland McInnes and John Healy

May 25, 2017


## Abstract

We present an accelerated algorithm for hierarchical density based
clustering. Our new algorithm improves upon HDBSCAN*, which itself
provided a significant qualitative improvement over the popular DBSCAN
algorithm. The accelerated HDBSCAN* algorithm provides comparable
performance to DBSCAN, while supporting variable density clusters, and
eliminating the need for the difficult to tune distance scale parameter ϵ.
This makes accelerated HDBSCAN* the default choice for density based
clustering.


## 1 Introduction

Clustering is the attempt to group data in a way that meets with human intuition. Unfortunately, our intuitive ideas of what makes a 'cluster' are poorly
defined and highly context sensitive [26]. This results in a plethora of clustering
algorithms each of which matches a slightly different intuitive notion of what a
natural grouping is.
Despite the uncertainty underlying the clustering process it continues to be
used in a multitude of scientific domains. The fundamental problem of finding
groupings is pervasive and results, however poor, are still important and informative. It is used in diverse fields such as molecular dynamics [40], airplane
flight path analysis [60], crystallography [52], and social analytics [29], among
many others.
While clustering has many uses to many people, our particular focus is on
clustering for the purpose of exploratory data analysis. By exploratory data
analysis we mean the process of looking for "interesting patterns" in a data set,
primarily with the goal of generating new hypotheses or research questions about
the data set in question. This necessitates minimal parameter selection and few
apriori assumptions about the data.
In this use case, it is highly desirable
that solutions have informative failure modes. Specifically, when data is poorly
clustered or does not contain clusters, it is necessary to have some indication of
this from the clustering algorithm itself.
Many traditional clustering algorithms are poorly suited to exploratory data
analysis tasks. In particular, most clustering algorithms suffer from the prob-

lems of difficult parameter selection, insufficient robustness to noise in the data,
and distributional assumptions about the clusters themselves.
Many algorithms require the selection of the number of clusters, either explicitly, or implicitly through proxy parameters. In the majority of use cases
we have encountered, selecting the number of clusters is very difficult apriori.
Methods to determine the number of clusters such as the elbow method and
silhouette method are often subjective and can be hard to apply in practice.
Ultimately these methods all hinge on the clustering quality measure chosen;
these are diverse and often highly related with particular clustering algorithms
[26].
Many practitioners fail to distinguish between partitioning and clustering to
the point where the terms are now often used interchangeably. By clustering we
specifically mean finding subsets of the data which group "naturally", without
necessarily assigning a cluster for all points. Partitioning, on the other hand,
requires that every data point be associated with a particular cluster. In the
presence of noise the partitioning approach can be problematic. Even without
noise, if clear clusters are not present, partitioning will simply return a poor
solution.


> **Figure 1: A qualitative comparison of some candidate clustering algorithms on
synthetic data. Colors indicate cluster membership (grey denotes noise). We
advocate density based clustering methods when performing exploratory data
analysis as they require fewer assumptions about the data distribution, and
can refuse to cluster points. Unclustered "noise" points for both DBSCAN and
HDBSCAN* are depicted in gray. The above clustering results represent the
result of a qualitative hand tuned search for optimal parameters.1**

1See
https://github.com/lmcinnes/hdbscan_paper/blob/master/Qualitative%
20clustering%20results.ipynb for code used to generate these plots

Distributional assumptions on the data are difficult to make in exploratory
data analysis. As a result we examine density based clustering since it has few
implicit assumptions about the distribution of clusters within the data. Among
density based clustering techniques DBSCAN [19] is attractive in that it is efficient and is robust to the presence of noise within data. Its primary difficulties
include parameter selection and the handling of variable density clusters. In [6]
and [7] Campello, et al. propose the HDBSCAN* algorithm which addresses
both of these problems, but its major difficulty is that it sacrifices performance
to do so.
In Figure 1 we compare three candidate clustering algorithms: K-Means,
DBSCAN, and HDBSCAN*. The archetypal clustering algorithm, K-Means,
suffers from all three of the problems mentioned previously: requiring the selection of the number of clusters; partitioning the data, and hence assigning noise
to clusters; and the implicit assumption that clusters have Gaussian distributions. In comparison, being a density based approach, DBSCAN only suffers
from the difficulty of parameter selection. Finally HDBSCAN* resolves many
of the difficulties in parameter selection by requiring only a small set of intuitive
and fairly robust parameters.
Section 2 introduces the HDBSCAN* algorithm. We provide three different descriptions of the algorithm: the first description follows Chauduri et al.
[11], [12] and Stuetzle et al. [53], [54], viewing the algorithm as a statistically
motivated extension of Single Linkage clustering; the second description follows
Campello et al.
[6], [7], viewing the algorithm as a natural hierarchical extension of the popular DBSCAN algorithm; the third, novel, description is in
terms of techniques from topological data analysis [8]. All three descriptions
are valid, and collecting them here serves to bring these diverse fields together.
Both the statistical and computational descriptions of HDBSCAN* have been
published before (though little comparison has been drawn). We believe the
topological description is a significant new contribution of this paper, and offers
the opportunity to bring new and powerful mathematical tools to bear on the
problem.
The major contribution of this paper is section 3, which describes a new
algorithm for computing HDBSCAN* clustering results. This new algorithm,
building on the work of March et al. [36] and Curtin et al. [14], [15], offers
significant improvements in average case asymptotic performance.
In section 4 we compare the performance of our new HDBSCAN* algorithm
against other clustering algorithms. In particular, we demonstrate the asymptotic performance improvement over the reference HDBSCAN* algorithm, and
show our new algorithm provides HDBSCAN* with comparable asymptotic performance to DBSCAN, one of the fastest extant clustering algorithms.


## 2 HDBSCAN* Explained Three Ways

Algorithms like HDBSCAN* lie at the convergence of several lines of research
from different fields. To highlight this convergence we will describe the HDB-

SCAN* algorithm from three different perspectives: from a statistically motivated point of view; with a computationally motivated mindset; and in a
topologically motivated framework. Through this repetition we hope to both
provide a sound introduction to how the algorithm works, and to place it in a
richer context of ideas. We also hope that explanations that are less familiar
will become easier to follow by analogy to explanations closer to the reader's
field of expertise. Finally, we hope to bring together disparate fields of research
that are attacking the same problem and arriving at nearly the same solution,
and unify their approaches.


### 2.1 Statistically Motivated HDBSCAN*

A statistically oriented view of density clustering begins with the assumption
that there exists some unknown density function from which the observed data
is drawn. From the density function f, defined on a metric space (X, d), one
can construct a hierarchical cluster structure, where a cluster is a connected
subset of an f-level set {x in(X, d) | f(x) >=λ}. As λ >=0 varies these f-level
sets nest in such a way as to construct an infinite tree, which is referred to as
the cluster tree (see figure 2 for an example). Each cluster is a branch of this
tree, extending over the range of λ values for which it is distinct. The goal of a
clustering algorithm is to suitably approximate the cluster tree, converging to
it in the limit of infinite observed data points.


> **Figure 2: The cluster tree (red) induced by a density function (blue).**

This idea dates back at least to Hartigan [24], and has become an increasingly
popular way to frame the clustering problem; see [49], [50], [53], [54] and [57]
for examples. Our description of HDBSCAN* in these terms follows Chaudhuri
et al. [11], [12] and their description of Robust Single Linkage.
The motivation for the approach is based on Hartigan's work on consistency
results for single linkage clustering [24].
Hartigan's results while impressive,
only apply to one dimensional data. The commonly cited drawback of single
linkage clustering is that it is not robust to noise and suffers from chaining effects
(spurious points merging clusters prematurely) [38], [61]. Wishart proposed a
heuristic algorithm as a potential solution to this in [61]. The Robust Single

Linkage algorithm [11], [12] extends Wishart's basic approach, and provides
suitable theoretical underpinnings.
The Robust Single Linkage algorithm assumes that the data set

X = {X1, X2, . . . , XN}

is sampled from an unknown density f on some metric space (X, d). We then
define B(Xi, ε) to be the open ball of radius ε in (X, d). The algorithm takes
two inputs, k and α. For each Xi inX define

rk(Xi) = inf{ε | B(Xi, ε) contains k points}.

For each ε >=0 define a graph Gε with vertices {Xi inX | rk(Xi) <=ε} and an
edge (Xi, Xj) if d(Xi, Xj) <=αε. Define the clusters at level ε of the tree to be
the connected components of Gε.
In [11] and [12] Chaudhuri et al. provide a number of results on the consistency and convergence of this algorithm in Euclidean space (Rd) for k ∼d log N
with
√

2 <=α <=2. Eldridge et al. [18] provide even stronger consistency results
by introducing stricter notions of consistency. This provides a sound statistical
basis for the approach.
A remaining issue with this algorithm is that the resulting cluster tree with
N leaves is highly complex, making analysis difficult for large data set sizes.
This is, of course, an issue faced by many hierarchical clustering algorithms.
Several authors, including Stuetzle et al. [53], [54], and Chaudhuri et al. [12]
have proposed approaches to pruning the cluster tree to simplify presentation
and analysis. While Chaudhuri et al. provide consistency guarantees for their
approach, we find the required parameters to be less intuitive, and harder to
tune. We therefore will follow the "runt pruning" algorithm of Stuetzle [53].
Tree simplification begins with the introduction of a new parameter m, the
minimum cluster size. Any branch of the cluster tree that represents a cluster
of less than m points is pruned out of the tree, and we record the ε value of
the split, defining it as the ε value when the points of the pruned branch left
the parent branch. That is, for each branch Ci of the cluster tree there is an
associated set of points {Xi1, Xi2, . . . , Xit} ⊆X, and for each point Xiℓin
{Xi1, Xi2, . . . , Xit} there exists a value εℓfor which the point Xiℓis deemed to
have left the cluster (including because the cluster Ci split, or because it was
removed).
The resulting pruned tree has many fewer branches, and hence fewer leaves.
Furthermore, each remaining branch has a record of the points remaining in
the branch at each ε value for which the branch exists.
The result is a far
simpler tree of clusters, amenable to further analysis, but still containing rich
information about the actual cluster structures at a point-wise level.
Finally, it is often desirable to extract a flat clustering - selecting a set of
non-overlapping clusters from the tree. For hierarchical cluster schemes this
often takes the form of choosing a "cut level" (in our case a choice of ε) and
using the clustering at that level of the tree. When we wish to consider variable

density clusters, the cut level varies through the tree, and thus we must choose
a different approach to selecting a flat clustering.
Notionally our goal is to determine the clusters that persist over the largest
ranges of distance scales. To do this we require a measure of the persistence
of a cluster. To make this concrete we refer again to Hartigan [23], and also
to M¨uller and Sawitzki [41], for the notion of excess of mass. Given a density
function f, let C be a subset of the domain of f, and define the excess of mass
of C at a level λ to be

E(C, λ) =
Z

Cλ
(f(x) -λ)dx,

where Cλ = {x inC | f(x) >=λ}. Given a cluster tree for f, we can define
the excess of mass of a cluster Ci that exists at level λCi of the cluster tree as
follows: Let λmin(Ci) be the minimal λ value for the branch associated to Ci in
the cluster tree. Then define the excess of mass of Ci to be

E(Ci) =
Z

Ci
(f(x) -λmin(Ci))dx.

Next we follow [6] in defining the relative excess of mass for a cluster Ci. First
we define λmax(Ci) to be the maximal lambda value for which Ci exists as a
distinct cluster (i.e. before it splits into sub-clusters in the cluster tree). Then
the relative excess of mass is

ER(Ci) =
Z

Ci
(min(f(x), λmax(Ci)) -λmin(Ci)dx.

Alternatively, if Ci1, Ci2, . . . , Cik are the children of Ci in the cluster tree then

ER(Ci) = E(Ci) -

k
X

j=1
E(Cij).

That is, the relative excess of mass of a cluster is the total mass of the cluster
not including the mass of any descendant clusters in the cluster tree. We see
this demonstrated in figure 3 with the shaded areas indicating the excess of
mass of the each for clusters from the cluster tree.
We can translate these notions to the empirical pruned tree described above.
The pruned tree can be used to construct a discrete density function ranging
over data points. In order to do this we require two things. Firstly, a density
associated to each data point. This is simply the inverse of the ε value at which
the point left the tree (this was the data we recorded in addition to pruning
branches of the tree). Secondly, we need an ordering on the data points such
that the cluster tree of the density function is isomorphic to the pruned tree.
This is simply a matter of sorting the points via a depth first search of the
pruned tree (making use of the per point ε values to order data points within a
branch of the cluster tree). Explicitly we have an empirical density

ˆf(Xj) =
1
εXj

(a)
(b)


> **Figure 3: Relative excess of mass for the cluster tree from figure 2. In (a) we
label the clusters, and (b) depicts the relative excess of mass as shaded areas,
using different colours for each clusters relative excess of mass.**

where εXj is the ε value at which we recorded the point Xj leaving the tree.
Further we have a cluster tree associated with ˆf isomorphic to the pruned tree
and we can define λmin(Ci) for any cluster Ci in the pruned tree accordingly.
This allows us to compute excess of mass for ˆf and any cluster Ci from the
pruned tree as
E(Ci) =
X

XjinCi
( ˆf(Xj) -λmin(Ci))

and consequently we have a persistence score provided by the relative excess of
mass. That is, given cluster Ci having children Ci1, Ci2, . . . , Cik, we define the
persistence score

σ(Ci) = E(Ci) -

k
X

j=1
E(Cij).

The optimal flat clustering can then be described as the solution to a constrained optimization problem. If the set of clusters is {C1, C2, . . . , Cn} then we
wish to select I ⊆{1, 2, . . . , n} to maximize
X

iinI
σ(Ci)

subject to the constraint that, for all i, j inI with i ̸= j, we have

Ci ∩Cj = ∅.

That is, we wish to maximize the total persistence score over chosen clusters,
subject to the constraint that clusters must not overlap. This constrained optimization problem is can be solved in a straightforward manner [7].


### 2.2 Computationally Motivated HDBSCAN*

HDBSCAN* can be thought of as a natural extension of the popular DBSCAN
algorithm. We begin, following [6] and [7], by describing a modified version of
DBSCAN, denoted DBSCAN*, that will make the relationship clearer. This
algorithm is an adaptation of standard DBSCAN which removes the notion of
border points. Removing border points provides clarity and improves consistency with the statistical interpretation of clustering in section 2.1. DBSCAN*
takes two parameters, ε and k, where ε is a distance scale, and k is a density
threshold expressed in terms of a minimum number of points. Extending to
HDBSCAN* can be conceptually considered as searching over all ε values for
DBSCAN* to find the clusters that persist for many values of ε. This selection
of clusters, which persist over many distance scales, provides the benefits of not
only eliminating the need to select the ε parameter but also of dealing with
the problem of variable density clustering, something which classical DBSCAN
struggles with.
We will describe DBSCAN* in the same terms used by Campello, et al. [6].
Again we will be working with a set of X = {X1, X2, . . . , XN} of data points in
a metric space (X, d).
A point Xi is called a core point with respect to ε and k if its ε-neighbourhood
contains at least k many points, i.e. if |B(Xi, ε) ∩X| >=k. That is, the open
ball of radius ε contains at at least k many points from X.
Two core points Xi and Xj are ε-reachable
with respect to ε and k if
Xi inB(Xj, ε) and Xj inB(Xi, ε). That is, they are both core points with
respect to k, and are both contained within each others ε-neighbourhood. Two
core points Xi and Xj are density-connected with respect to ε and k if they are
directly or transitively ε-reachable.
A cluster C, with respect to ε and k, is a non-empty maximal subset of
X such that every pair of points in C is density-connected. This definition of
cluster results in the DBSCAN* algorithm.
To extend the algorithm to get HDBSCAN* we need to build a hierarchy
of DBSCAN* clusterings for varying ε values.
The key to doing this is to
redefine how we measure distance between points in X. For a given fixed value
k, we define a new distance metric derived from the metric d, called the mutual
reachability distance, as follows. For any point Xi we define the core-distance of
Xi, denoted κ(Xi) to be the distance to the kth nearest neighbor of Xi; then,
given points Xi and Xj we define

dmreach(Xi, Xj) =

(
max{κ(Xi), κ(Xj), d(Xj, Xj)}
Xi ̸= Xj
0
Xi = Xj
.

It is straightforward to show that this is indeed a metric on X.
We can
then apply standard Single Linkage Clustering [51] to the discrete metric space
(X, dmreach) to obtain a hierarchical clustering of X. The clusters at level ε
of this hierarchical clustering are precisely the clusters obtained by DBSCAN*
for the parameter choices k and ε; in this sense we have derived a hierarchical
DBSCAN* clustering.

The goal of a density based algorithm, such as DBSCAN, is to find areas of
the greatest density. To do this we need to shift from the notion of distance to
a notion of density. An efficient estimate of the local density at a point can be
provided by the reciprocal of the distance to its kth nearest neighbor. This is
simply the inverse of the core-distance of that point. With this in mind we will
work in terms of varying density instead of varying distance by constructing our
cluster tree with respect to λ = 1

ε and consider the λ value at which cluster
splits occur.
The next step in the algorithm is to produce a condensed tree that simplifies
the hierarchy. For this we introduce a new parameter m which will denote the
minimum cluster size that will be accepted. We process the tree from the root
downward. At each cluster split we consider the child clusters. Any child cluster
containing fewer than m points is considered a spurious split, and we denote
those points as "falling out of the parent cluster" at the given λ value. If only
one child cluster contains more than m points we consider it the continuation
of the parent, persisting the parent cluster's label/identity to it. If more than a
single child cluster contains more than m points then we consider the split to be
a "true" split. In this fashion we arrive at a tree with a much smaller number
of clusters which "shrink" in size as they persist over increasing λ values of the
tree. One can consider this a form of smoothing of the tree.
We can now define the stability of a cluster to be the sum of the range of λ
values for points in a cluster. Explicitly, we define λmax,Ci(Xj) to be the λ value
at which the point Xj falls out of the cluster Ci (either as an individual point,
or as a cluster split in the condensed tree). Similarly we define λmin,Ci(Xj) as
the minimum lambda value for which Xj is present in Ci. Then the stability of
the cluster Ci is defined as

σ(Ci) =
X

XjinCi
(λmax,Ci(Xj) -λmin,Ci(Xj)) .

The optimal flat clustering can then be described as the solution to a constrained optimization problem. If the set of clusters is {C1, C2, . . . , Cn} then we
wish to select I ⊆{1, 2, . . . , n} to maximize
X

iinI
σ(Ci)

subject to the constraint that, for all i, j inI with i ̸= j, we have

Ci ∩Cj = ∅

That is, we wish to maximize the total persistence score over chosen clusters,
subject to the constraint that clusters must not overlap.
We should note that while this explanation is the most compact of the three,
it is also the least formal, and most heuristically motivated.


### 2.3 Topologically Motivated HDBSCAN*

Topological data analysis [8], [59], [63] is a suite of techniques bringing the
powerful tool of topology to bear on data analysis problems.
Recently the
techniques of topological data analysis have been brought to bear on clustering
problems [9], [10], [13], [49], [50]. A number of insights can be gained by looking
at HDBSCAN* through the lens of topological data analysis.
The primary technique employed in topological data analysis is persistent
homology [17], [64].
Although our description of HDBSCAN* makes use of
persistent homology techniques, the full details of that subject are beyond the
scope of this paper. Please see [8] and [22] for a good introduction to the topic.
We will also make use of the language of sheaves. Again, details are beyond the
scope of this paper; see Ghrist [22], Mac Lane and Moerdijk [33] or Bredon [5]
for an introduction to sheaves.
Persistent homology for analysis of "point cloud data" begins with the assumption we are presented with a set of data points X living in a metric space
(X, d). One can then construct a simplicial complex from this data. The standard approaches to this are the ˇCech complex construction and the Vietoris-Rips
complex construction. Both approaches make use of a scale parameter ε and
open balls of radius ε centered at a point Xi, denoted B(Xi, ε) = {x inX |
d(Xi, x) < ε}. The ˇCech complex Cε is constructed by taking all elements of
X as 0-dimensional simplices, and adding an n-dimensional simplex spanning
Xi1, Xi2, . . . Xin if the intersection B(Xi1, ε)∩B(Xi2, ε)∩· · ·∩B(Xin, ε) is nonempty. While the ˇCech complex has nice topological properties, it is often too
computationally expensive to work with directly. The Vietoris-Rips complex Vε
is constructed by, again, taking all elements of X as 0-dimensional simplices,
but adding an n-dimensional simplex spanning Xi1, Xi2, . . . Xin if all pairwise
intersections B(Xij, ε) ∩B(Xik, ε) for 1 <=j <=k <=n are non-empty.
A family of simplicial complexes that have a natural "nested" structure,
such as {Vϵ}ϵ>=0, are called filtered simplicial complexes.
There is a natural
homology theory on filtered simplicial complexes, called persistent homology
[17] [64]. If we consider the 0-th homology, which computes groups with rank
equal to the number of connected components of a topological space, we see
that the persistent homology of the Vietoris-Rips complex associated to a point
cloud provides a computation very similar to that of single-linkage clustering.
As in the case of Robust Single Linkage we seek to make such a computation
more robust to noise. Ultimately this falls to the method of construction of a
simplicial complex from the point cloud data, and the metric of the space in
which it resides. The goal is to make use of information about density in this
construction. Intuitively, for both Vietoris-Rips and ˇCech complexes, higher
dimensional simplices occur in denser regions of the space.
Thus, the natural approach is to start with the Vietoris-Rips complex Vε and then remove
all simplices that are not faces of simplices of dimension k. This gives a two
parameter complex Wε,k where k provides a density threshold. Unfortunately
this approach, much like the ˇCech complex, is too computationally expensive
to construct for all but trivial cases. Other alternative, but similar, approaches

are proposed in [37] and [38], however we will follow Lesnick and Wright [31] for
a computationally tractable density-sensitive simplicial complex construction.
We begin with some notation.
Given a simplicial complex A, define the
n-skeleton of A, denoted skn(A), to be the sub-complex of A containing all
simplices of A of dimension less than or equal to n. Thus the 1-skeleton of a
complex can be viewed as a graph, and the 0-skeleton as a discrete set of points.
We define the Lesnick complex Lε,k as follows.
Let Vε be the Vietoris-Rips
complex associated to X and define a graph Gε,k to be the subgraph of the
1-skeleton sk1(Vε) induced by the vertices with degree at least k. The Lesnick
complex Lε,k of X is the maximal simplicial complex having 1-skeleton Gε,k. For
a fixed choice of k we now have a filtered simplicial complex based on the family
of complexes {Lε,k}ε>0, and so we can apply standard persistent homology.
To extend this topological approach to the full HDBSCAN* algorithm however we will take a slightly different approach to that described above.
We
draw upon the same fundamental ideas and intuitions, but use the language of
sheaves. Intuitively a sheaf is a set that "varies continuously" over a topological
space; thus each open set of the topological space has a set of sections that lie
above it. See [22] or [33] for further details.
Consider the set of non-negative reals R>=0 = {x inR | x >=0} with the
following topology: for each non-negative real x define an open set ˚x = {y in
R>=0 | y >=x} and take the topology formed by all such sets. Now define a sheaf
F over R>=0 by defining

F(˚x) = {sk0(C) : C inΠ0(Lx,k)},
(1)

where Π0(Lx,k) is the set of connected components of the simplicial complex.
That is, for an open set associated to the non-negative real x we associate the set
of 0-skeletons of connected components of the Lesnick complex Lx,k associated
to X. Since Π0 is a functor, the maps from the filtered complex Lx,k ,→Ly,k
for x <=y naturally induce restriction maps resx,y : F(˚x) →F(˚y). Verification
that this is a sheaf is straightforward given the nested nature of the topology.
The sheaf is the structure we will use to capture persistence information; it
can be seen as similar to a tree of clusters. While the specific sheaf described
here is equivalent to a tree, the sheaf formalism allows the description of similar
structures that cannot be described by trees. We now wish to condense the
sheaf with regard to a parameter m denoting the minimum cluster size. To do
this we first consider the subsheaf G defined by

G (˚x) = {s inF(˚x) | |s| >=m}.
(2)

This definition creates a simpler object by removing any sections that contain
fewer than m data points. Next we need to identify clusters from the sheaf.
Since clusters must persist over a range distance scales (the x in Lx,k) we must
identify sections from different open sets. This can be viewed as the construction
of an equivalence relation across the set of all sections in the sheaf

S =
[

xinR>=0
G (˚x).

We define the equivalence relation as follows: given sections s inG (˚x) and
s′ inG (˚y) where (without loss of generality) x <=y, we say s is equivalent to s′

(denoted as s ∼s′) if and only if res-1
x,y(s′) = {s} and for all z with x <=z <=y we
have |res-1
z,y(s′)| = 1. That is, we consider sections at different distance scales
equivalent if the section at the smaller distance scale is the only section that
restricts to the section at the larger distance scale, and this remains true for all
intervening distance scales.
A cluster can then be identified with an equivalence class of sections under
this equivalence relation. Such clusters necessarily overlap on the data points
which they cover. If we wish to obtain a flat clustering we need to be able to
score and compare clusters. We can score clusters in terms of their persistence
over distance scales. Let [s] be a cluster, and let st inS be the element of S
in the equivalence class [s] that lies in G (˚t), or the empty set if there is no
representative of the equivalence class [s] in G (˚t). Define a function ˆs(t) = |st|,
and then define the persistence score σ of [s] to be

σ([s]) =
Z infinity

ˆs(t)

t2 dt.
(3)

The inclusion of the
1
t2 term provides the equivalent transformation to the shift
from ε to λ = 1

ε and ensures that this definition of σ computes the same values
as the definitions given in sections 2.1 and 2.2.
To compare clusters for overlap it is necessary to be able to talk about the
data points 'in' a cluster. While the set of data points that make up a section is
well defined, a cluster formed as an equivalence class of sections over different
open sets has no natural assignment of data points to it. Instead we will define
the points of a cluster [s] to be the union of points in the sections within the
equivalence class; thus we have a 'points' function p acting on clusters as

p([s]) =

infinity
[

t=0
st.

The optimal flat clustering can then be described as the solution to a constrained
optimization problem. If the set of clusters is {[s1], [s2], . . . , [sn]} then we wish
to select I ⊆{1, 2, . . . , n} to maximize
X

iinI
σ([si])

subject to the constraint that, for all i, j inI with i ̸= j, we have

p([si]) ∩p([sj]) = ∅

That is, we wish to maximize the total persistence score over chosen clusters,
subject to the constraint that clusters must not overlap.
This is a complete description of the HDBSCAN* algorithm in topological
terms.

One of the major advantages of viewing HDBSCAN* through this lens is
that it allows for generalisations that were not previously possible to describe.
For example one could consider a new algorithm computing persistence across
both ε and k simultaneously via techniques of multidimensional persistent homology, and making use of the more general structure of sheaves instead of
trees. Such an approach provides a concrete realization of the techniques initially described in [9]. This would provide a new clustering algorithm, Persistent
Density Clustering [25], that is nearly parameter free.


## 3 Accelerating HDBSCAN*

As described in [6] and [7] the HDBSCAN* algorithm on N data points has
O(N 2) run-time.
To be competitive with other high performance clustering
algorithms a sub-quadratic run-time is required, with an O(N log N) run-time
strongly preferred. The run-time analysis of HDBSCAN* in [7] identified three
steps having O(N 2) time complexity: the computation of core-distances (and
mutual reachability distances); the computation of a minimum spanning tree
(MST) used for single linkage computation; and the tree condensing. We propose to improve each of these steps, and in so doing, approach an average case
complexity that grows approximately proportionally to N log N.
One of the most common techniques for asymptotic performance improvement in the face of pairwise statistical problems (in our case pairwise distance
computations) are space tree algorithms [47]. Indeed, these techniques are the
basis for the impressive asymptotic performance of the DBSCAN and Mean
Shift clustering algorithms, and are even used to accelerate some versions of
K-Means. These techniques can also be applied to HDBSCAN* whenever the
input data is provided as points in some metric space.
The computation of core-distances is a query for the kth nearest neighbor of
each point in the input data set. The use of space tree algorithms for efficient
nearest neighbor computations is well established. In particular kd-trees [2] in
euclidean space, and ball-trees [44] or cover trees [3] for generic metric spaces,
provide fast asymptotic performance for nearest neighbor computation. Strict
asymptotic run-time bounds for such algorithms are often complicated by properties of the data set. For example, cover tree nearest neighbor computation
is dependent upon the expansion constant of the data, and the performance
of kd-trees and ball-trees are similarly dependent upon the data distribution.
However, an all points nearest neighbor query algorithm for cover trees with
"linear" run-time complexity O(c16N), where c is the expansion constant for
the cover tree, is presented by Ram et al. [47]. Claims of empirical run-time
complexity of approximately O(N log N) for kd-trees and ball-trees are also
common. While explicitly stating a run-time complexity for the core-distance
computation is difficult, we feel confident in stating that, except for carefully
constructed pathological examples, we can achieve sub-quadratic complexity.
With core-distance computation improved, the next challenge is the efficient
computation of single linkage clustering using mutual reachability distance. In

[7], Campello et al. use Prim's algorithm [46] to compute a minimum spanning
tree of the complete graph with edges weighted by the mutual reachability distance. Campello et al. then sort the edges, and use that data to construct the
single linkage tree. Such an approach is similar to the SLINK algorithm [42],
[51] which essentially uses a modified version of Prim's algorithm (that does
not explicitly compute an MST). For the purposes of computing a MST, Prim's
is among the fastest available algorithms, however it is targeted toward graphs
where the number of edges is some small multiple of the number of vertices,
rather than complete graphs with O(|V |2) edges. In particular, if we have extra
information about the vertices of the graph, other algorithms such as Borůvka's
algorithm [4] become more appealing. This is because if vertices are points in
some metric space and edge weights are distances, Borůvka's algorithm resembles a series of repeated all points nearest neighbor queries.
In [36] March et al. make use of this observation and describe the DualTree Borůvka algorithm for computing minimum spanning trees of points in a
metric space. Given points X in (X, d), they provide an algorithm to compute
a minimum spanning tree of the weighted complete graph with vertices X and
edges (Xi, Xj) with weight d(Xi, Xj), where Xi, Xj inX. The algorithm makes
explicit use of space trees to provide impressive asymptotic performance. In
particular, if cover trees are used, March et al. prove a run-time complexity
of O(max{c6, c2
p, c2
l }c10N log Nα(N)), where c, cp, and cl are data dependent
constants and α is the inverse Ackermann function [1]. Here we provide a (minor) adaptation of the algorithm to compute a MST of the mutual reachability
distances, resulting in a computation with sub-quadratic complexity.
In describing the algorithm we follow the approach of Curtin et al. in [15]
where they provide a version of March's algorithm adapted to a generic space
partitioning tree framework.
We begin with the introduction of notation to
allow for easier statements of required algorithms.
For our purposes, a space tree on a data set X ⊂(X, d) is a rooted tree with
the following properties:

• Each node holds a number of points (possibly zero), has a single parent
and has some number of children (possibly zero);

• each Xi inX is contained in at least one node of the tree;

• each node of the tree has an associated convex subset of (X, d) that contains all the points in the node, and the convex subsets associated with
all of its children.

Notationally we will use a number of short form conventions to make discussions
of points, children, descendants, and distances between nodes more convenient.
Again, following Curtin et al. we will use the following notation:

• The set of child nodes of a node Ni will be denoted C (Ni) or simply Ci
if the context allows.

• The parent node of a node Ni will be denoted U (Ni).

• The set of points held in a node Ni will be denoted P(Ni) or simply Pi
if the context allows.

• The convex subset of (X, d) associated to a node Ni will be denoted S (Ni)
or simply Si if the context allows.

• The set of descendant nodes of a node Ni, denoted by Dn(Ni) or Dn
i , is
the set of nodes C (Ni) ∪C (C (Ni)) ∪. . . .

• The set of descendant points of a node Ni, denoted Dp(Ni) or Dp
i , is the
set of points {p | p inDn(Ni) ∪P(Ni)}.

• The minimum distance between two nodes Ni and Nj, denoted dmin(Ni, Nj)
is defined as min{d(pi, pj) | pi inDp
i , pj inDp
j }.

• The maximum child distance of a node Ni, denoted ρ(Ni) is maximum
distance from the centroid of S (Ni) to any point in Ni.

• The maximum descendant distance of a node Ni, denoted λ(Ni) is the
maximum distance from the centroid of S (Ni) to any descendant point
of Ni.

In general, the minimum distance between nodes can be bounded below statically without having to compute all the point to point distances. For example, in kd-trees we have dmin(Ni, Nj) bounded below by the minimum distance
between Si and Sj which can be computed at the time of tree construction
without computing any point to point distances. Other types of space trees
offer similar methods to bound node distances.
In [15] Curtin et al. provide a generic algorithm from which specific dual
tree algorithms can be constructed.
This provides a simple breakdown of a
dual tree algorithm into core constituent parts, which the authors of this paper
found particularly helpful in understanding March's algorithm. We therefore
work within the same general framework here.
Dual tree algorithms make use of two different space trees, a query tree Tq
and a reference tree Tr. Curtin et al. breaks dual tree algorithms into three
components. The first component is a pruning dual tree traversal. This is a
method of traversing a query and reference tree pair, pruning branches along
the way. At each stage of such a pruning traversal we apply two procedures:
the first, called Score, determines whether a branch is to be pruned (and
potentially prioritises child branches); the second, called BaseCase, performs
some algorithm specific operation on the pair of nodes at that stage of the
traversal.
A simple approach to a dual tree traversal is a depth first traversal with
no prioritisation of child nodes to explore. Algorithm 1 describes such an approach. In practice, one may want a more finely tailored traversal algorithm,
with concomitant complexity of description, but for our explanatory purposes,
this simple traversal is sufficient.
Given a traversal algorithm, the specifics of March's Dual Tree Borůvka
algorithm now falls to the BaseCase and Score procedures.
To explicate


```text
Algorithm 1 Depth First Dual Tree Traversal
```

procedure DepthFirstTraversal(Nq, Nr)
if Score(Nq, Nr) = infinitythen
return
for all pq inPq, pr inPr do
BaseCase(pq, pr)
for all Nqc inCq, Nqr inCr do
DepthFirstTraversal(Nqc, Nrc)

these we begin by describing Borůvka's original algorithm, and then explain
how we reconstruct it within a dual tree framework.
The general idea for Borůvka's algorithm (Algorithm 2) is to build a forest,
adding minimum weight edges to connect trees in iterative rounds. Borůvka's
algorithm starts with a weighted graph G, and initializes a forest T to have the
vertices of G, and no edges. Each pass of Borůvka's algorithm finds minimum
weight edges that span distinct connected components of T, and then adds
those edges to T. As the algorithm proceeds, T has larger but fewer connected
components. The algorithm terminates when the forest T is a single connected
component, and thus a tree.


```text
Algorithm 2 Classical Borůvka's algorithm
```

procedure MST(G = (V, E))
T ←(V, ∅)
▷Initialize a graph T with vertices from G and no edges
while T has more than one connected component do
for all components C of T do
S ←∅
for all vertices v in C do
D ←{a inE | a meets v and is not wholly contained in C}
e ←minimum weight edge in D
S ←S ∪{e}
e ←minimum weight edge in S
Add e to the graph T

To convert Borůvka's algorithm to a dual tree algorithm employing the spatial nature of the data, we make use of the space trees to find the nearest
neighbors in a different component of the current forest for each point in the
dataset. We then compile this information together to update the forest, and
then reapply the nearest neighbor search.
Notationally we are building a forest F with connected components Fi. At
initialization F has no edges, and there are N connected components. At each
pass of the algorithm we will add edges to F and update the list of connected
components accordingly.
To keep track of state during processing, a number of associative arrays are

required. First we require a mapping from points to the connected component
of F in which they currently reside. We denote this F and define F(p) to be
the component Fi which contains the point p. During the tree traversal we keep
track of the nearest candidate point for each component with an associative
array N such that N(Fi) is the candidate point (not in component Fi) nearest
to component Fi found so far. To keep track of which point in the component
Fi is closest to the candidate point we use an associative array P such that
P(Fi) is the point in component Fi nearest to N(Fi). Finally we keep track of
the distance to a nearest neighbor for each component through an associative
array D such that D(Fi) is the distance between N(Fi) and P(Fi).
To perform passes of the algorithm we need to use a modified nearest neighbor approach that looks for the nearest neighbor in a different component. Since
we are searching for the "nearest neighbors" of the reference points each time,
the query tree and reference tree are the same. After such an all-points nearest
neighbor style tree search we can collate the results found for N, P and D and
use that to update the forest, and the associative array F. This allows us to
reset N, P and D and make another pass with the same nearest neighbor style
search. Each pass reduces the number of connected components in F until we
have a minimal spanning tree.
With this is mind, the BaseCase (algorithm 3) needs to find points in
different components that have a shorter distance separating them than the
current value stored for the component under consideration. If such a pair is
found we update N, P and D accordingly.


```text
Algorithm 3 Borůvka's algorithm base case
```

procedure BaseCase(pq, pr)
if pq = pr then
return
if F(pq) ̸= F(pr) and d(pq, pr) < D(F(pq)) then
D(F(pq)) ←d(pq, pr)
N(F(pq)) ←pr
P(F(pq)) ←pq

The benefit of the tree based approach is that we are able to prune branches
from our tree search which we know will not yield useful results.
Since our
queries are closely related to nearest neighbor queries we can make use of similar bounding approaches. The simplest such bound will prune the node pair
(Nq, Nr) if and only if the minimal distance between the nodes dmin(Nq, Nr)
is greater than the maximum of the nearest neighbor distances found so far for
any point in Dp
q . That is, if the closest any point in the query node (or its
descendants) can be to any point in the reference node (or its descendants) is
greater than all the current query node nearest neighbors found, clearly we do
not need to descend any further.
In practice, with care and use of the triangle inequality, better bounds can
be derived. We refer the reader to [15] for the derivation, but note that we can

define a bound

B(Nq) = min
n
max{max
pinPq Dp, max
NcinCq B(Nc)},

min
pinPq

