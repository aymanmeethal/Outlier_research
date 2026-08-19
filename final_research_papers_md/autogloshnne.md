# Revisiting Global Local Outlier Scores based on Hierarchies for Clarity and Parameter-free Use

**Authors:** Shukurillo Makhammadjonov, Kayumov Abduaziz, Karimov Azamatjon, Ji Sun Shin  
**Affiliation:** Sejong University & New Uzbekistan University  
**Conference / Journal:** IEEE Conference Publication (2024/2025)  

---

## Table of Contents
- [Revisiting Global Local Outlier Scores based on Hierarchies for Clarity and Parameter-free Use](#revisiting-global-local-outlier-scores-based-on-hierarchies-for-clarity-and-parameter-free-use)
  - [Table of Contents](#table-of-contents)
  - [I. INTRODUCTION](#i-introduction)
  - [II. BACKGROUND](#ii-background)
    - [A. DBSCAN](#a-dbscan)
    - [B. HDBSCAN](#b-hdbscan)
    - [C. GLOSH](#c-glosh)
  - [III. VARIATIONS IN GLOSH IMPLEMENTATIONS](#iii-variations-in-glosh-implementations)
    - [A. Underestimation in Python HDBSCAN library](#a-underestimation-in-python-hdbscan-library)
    - [B. Overestimation in R library](#b-overestimation-in-r-library)
    - [C. Order inconsistency in Rust and Java libraries](#c-order-inconsistency-in-rust-and-java-libraries)
  - [IV. DISCUSSION OF THE AUTO-GLOSH ALGORITHM](#iv-discussion-of-the-auto-glosh-algorithm)
    - [A. Corrections to Auto-GLOSH](#a-corrections-to-auto-glosh)
  - [V. OUR PROPOSED METHOD: AUTO-GLOSH-NNE](#v-our-proposed-method-auto-glosh-nne)
    - [A. Natural Nearest Neighbor \& Natural Neighbor Eigenvalue](#a-natural-nearest-neighbor--natural-neighbor-eigenvalue)
    - [B. Auto-GLOSH-NNE in comparison to Auto-GLOSH](#b-auto-glosh-nne-in-comparison-to-auto-glosh)
    - [C. Complexity Analysis](#c-complexity-analysis)
  - [VI. EXPERIMENTS](#vi-experiments)
    - [A. Auto-GLOSH](#a-auto-glosh)
    - [B. Auto-GLOSH-NNE](#b-auto-glosh-nne)
  - [VII. CONCLUSION](#vii-conclusion)
    - [ACKNOWLEDGMENT](#acknowledgment)
  - [References](#references)
  - [.69](#69)
  - [.77](#77)
  - [.54](#54)
  - [.62](#62)
  - [.92](#92)
  - [1](#1)
  - [1](#1-1)
  - [1](#1-2)
  - [.76](#76)
  - [.77](#77-1)
  - [.77](#77-2)
  - [.46](#46)

---

Revisiting Global Local Outlier Scores based on

Hierarchies for Clarity and Parameter-free Use

Shukurillo Makhammadjonov
Department of Big Data and Artificial Intelligence,

Master of Business and Administration

Sejong University
Seoul, South Korea
m.shukurillo2002@gmail.com

Kayumov Abduaziz
Department of Computer and Information Security,
and Convergence Engineering for Intelligent Drone

Sejong University
Seoul, South Korea
Department of Computer Science

New Uzbekistan University

Tashkent, Uzbekistan
kayumovabduaziz@gmail.com

Karimov Azamatjon
Department of Computer and Information Security,
and Convergence Engineering for Intelligent Drone

Sejong University
Seoul, South Korea
a karimov2001@mail.ru

Ji Sun Shin
Department of Computer and Information Security,
and Convergence Engineering for Intelligent Drone

Sejong University
Seoul, South Korea

jsshin@sejong.ac.kr

Abstract---Global-Local Outlier Scores based on Hierarchies
(GLOSH) is a state-of-the-art unsupervised outlier detection
method, integrated into the widely used HDBSCAN* clustering
library. Despite its popularity across a variety of applications,
well-known implementations of GLOSH contain errors in score
computation. Furthermore, GLOSH is not entirely parameterfree, as it requires the specification of the mpts parameter.
To address this, the Auto-GLOSH framework was introduced,
which attempts to automatically select the optimal mpts value
by evaluating GLOSH scores across a user-provided range of
mpts values. However, in its experiments Auto-GLOSH relied
on flawed GLOSH score computations from the underlying
library. Additionally, the algorithm uses the elbow method for
parameter selection, which may not be reliable depending on
the characteristics of the dataset. To address the limitations
of Auto-GLOSH, we first analyze and correct the underlying
implementation errors in the GLOSH libraries, and then propose
a novel method for automatic parameter selection: Auto-GLOSHNNE, which leverages a Natural Neighbor Eigenvalue (NNE).
We evaluated the effectiveness of both Auto-GLOSH and AutoGLOSH-NNE using the Precision@n metric across multiple
benchmark datasets, and confirmed that the proposed method
gives competitive results to Auto-GLOSH, while having the
advantage of being completely parameter-free and avoiding the
calculation of GLOSH scores for a range of mpts values.

Index Terms---Parameter-free Outlier Detection, Clustering,
HDBSCAN, Natural Nearest Neighbors.


## I. INTRODUCTION

As the volume of data continues to grow rapidly, the
importance of effective outlier detection methods has become
increasingly critical. For an object to be considered an outlier,
it must exhibit a significant deviation from its surrounding
data points and occur infrequently within the dataset. Outlier

detection has practical applications across numerous domains.
For example, detecting anomalous transactions can reveal
financial fraud [1], [2], while identifying abnormal activity in
a network can aid in intrusion detection [3], [4]. Recognizing
irregularities in electricity usage can lead to consumption
optimization [5], and analyzing traffic anomalies is critical for
effective urban traffic management and planning [6]. Among
outlier detection methods, Global-Local Outlier Scores based
on Hierarchies (GLOSH) [7], [8] has gained popularity due to
its efficiency, unsupervised nature, and ease of use [9], [10].

GLOSH is an unsupervised outlier detection method that
uses hierarchical density based clustering to compute outlier
scores. The computation is done first by constructing a hierarchical clustering of a given dataset. Then, each point's
density is compared to the densest region of the cluster in the
dataset that joins first during the bottom-to-top traversal of the
hierarchy. Although the advantages of the GLOSH algorithm
are clear [9], this algorithm is not parameter free, as it requires
the user to specify the mpts value. To address this issue,
Automatic parameter selection using GLOSH (Auto-GLOSH)
was proposed in [11]. Auto-GLOSH is unsupervised algorithm
that leverages the range of GLOSH scores across different
mpts, to select the mpts parameter for GLOSH.

Even though the definition of the GLOSH algorithm has
been clearly stated [7], [8], many well-known libraries have
failed to successfully implement it. For example, the popular Python HDBSCAN library produces an underestimation
when calculating GLOSH scores, by incorrectly comparing
the density of a point to the non-densest region of the cluster
to which the point belongs. Unlike the Python library, the R

2025 IEEE International Conference on Big Data (Big Data)

979-8-3315-9447-3/25/$31.00 ©2025 IEEE
2943

2025 IEEE International Conference on Big Data (BigData) | 979-8-3315-9447-3/25/$31.00 ©2025 IEEE | DOI: 10.1109/BIGDATA66926.2025.11401521

Authorized licensed use limited to: Somaiya University. Downloaded on June 14,2026 at 13:37:33 UTC from IEEE Xplore.  Restrictions apply.

implementation overestimates GLOSH scores by incorrectly
comparing the density of a point to the densest region while
ignoring the minimum cluster size constraint. And more subtle
errors have been discovered in Rust and Java implementations
involving order inconsistency, where a point has an identical
distance to several clusters; instead of merging all clusters
and the point and then calculating the GLOSH score, they
randomly assign the point to one of the clusters.

While the simplicity and easy-to-use features of Python
HDBSCAN make it attractive for researchers to apply it
in their own applications, its misinterpretation and incorrect implementation of GLOSH scores have also propagated
to downstream application tasks that rely on it as part of
their analysis. This has led to incorrect research conclusions,
including in flight monitoring [12], cell therapy [13], the
automated classification of radio galaxies [14], and maritime
traffic anomaly detection [15].

For these reasons, we conducted a detailed analysis of AutoGLOSH and determined that it relied on the Python HDBSCAN library for computing GLOSH scores in experiments.
We highlighted key issues arising from this implementation,
particularly with the use of GLOSH profiles for parameter
selection. In response, and in contrast to Auto-GLOSH, we
propose a fully parameter-free method which does not require
the user to define a range for mpts. Our method, AutoGLOSH-NNE, automatically determines this parameter using
the Natural Neighbor Eigenvalue, enabling effective and autonomous outlier analysis.

This paper is organized as follows. Section II provides a
formal overview of HDBSCAN and GLOSH, including key
definitions and notations. In Section III, we discuss wellknown implementations of GLOSH and their various ways
of assigning outlier scores. Then the Auto-GLOSH algorithm
is discussed in Section IV, including our corrections to it. Section V describes our proposed method for automatic parameter
selection for GLOSH. Experimental results are discussed in
Section VI. Finally, Section VII concludes the paper.


## II. BACKGROUND

This section formally defines density-based clustering [16],
hierarchical density-based clustering, and its outlier detection
algorithm [8] that are relevant to our work. Table I summarizes
the notations used throughout the paper.


### A. DBSCAN

Density-based Spatial Clustering of Applications with Noise
(DBSCAN) [16] is a renowned algorithm used for discovering
arbitrarily shaped clusters based on density in multidimensional vector spaces. Given a dataset of n feature vectors,
X = [x1, . . . , xn], DBSCAN groups nearby points into clusters according to their local density, based on two user-defined
parameters: the neighborhood radius ϵ and the minimum
number of points mpts. The core concepts of DBSCAN are
defined as follows:


> **TABLE I: Notations**

Notation
Description

mpts

HDBSCAN's density parameter, a minimum number of
points required to form a dense region.

mclSize

HDBSCAN's cluster size parameter, a minimum number of
points required to form a cluster.

d(x, x′)
Euclidean distance between points x and x′.

cd(x)
The core distance value of point x, represents
Euclidean distance to its mpts-th nearest neighbor.

dm(x, x′)
The weight of an edge (x, x′), represents the mutual
reachability distance between points x and x′.

Nϵ(x)
An ϵ-neighborhood set of point x, contains pointers to
the points located within ϵ distance from x.

Nmpts(x)
A neighborhood set of point x, contains pointers to
the nearest mpts points to x.

Rmpts(x)
A set of points that consider x as one of their
nearest neighbors
Γmpts(x)
Glosh score of a point x at a given mpts (Formula 3)
Sk
Sequence of GLOSH scores, computed using mpts = k
∆(Sk, Sk+1)
Pearson dissimilarity score between consecutive GLOSH score sequences
Rmmax
Outlier rank dissimilarity profile


> **Definition II.1 (Core and noise points). A point xi is a core
point if at least mpts points lie within its ϵ-neighborhood;
otherwise, it is considered a noise point.**


> **Definition II.2 (ϵ-Reachable). Two points xi and xj are
ϵ-reachable if the distance between them is less than ϵ:
d(xi, xj) <=ϵ | xi inNϵ(xj) | xj inNϵ(xi).**


> **Definition II.3 (Density-connected). Two points xi and xj
are density-connected if there exists a chain of ϵ-reachable
core points linking them.**


> **Definition II.4 (Cluster). A cluster C ⊆X is a maximal set
of density-connected points.**

The clustering algorithm additionally identifies border
points as those that are not core points themselves but fall
within the ϵ-neighborhood of a core point, marking the boundary of a cluster.


### B. HDBSCAN

Selecting an appropriate value for ϵ in DBSCAN often
requires trying multiple values and relying on user judgment
to determine what best fits the data, and this becomes especially challenging when working with higher-dimensional
data. This problem brings us to Hierarchical Density-Based
Spatial Clustering of Applications with Noise (HDBSCAN)
[7], [8] that extends DBSCAN by eliminating the need to
predefine a fixed neighborhood radius ϵ. HDBSCAN estimates
point density using core distances (mpts nearest neighbor
distances) and computes similarities in a transformed space
by mutually considering core distances when computing the
similarity between points.


> **Definition II.5 (Core distance). The core distance of point x,
cd(x), is the distance between x and its mpts-nearest neighbor:**

cd(x) = max{d(x, x′) | x′ inNmpts(x)}
(1)


> **Definition II.6 (Mutual reachability distance). The mutual
reachability distance between points x and x′ is defined as:**

dm(x, x′) = max{cd(x), cd(x′), d(x, x′)}
(2)


> **Definition II.7 (Mutual reachability graph). The mutual
reachability graph, denoted by G, is a complete undirected
graph for the point set X where the nodes represent the points
in X and the weights of all pairwise edges correspond to the
mutual reachability distances between pairs of points.**

The mutual reachability distance acts as a smoothing function over raw distance measurements, helping to mitigate
the chaining effect commonly observed in single linkage
clustering by incorporating local density information through
core distances. The minimum spanning tree (MST) on the
mutual reachability graph is computed to capture local density
variations by effectively separating sparse from dense regions,
with core distances acting as a smoothing factor. HDBSCAN
forms clusters by condensing the MST, iteratively removing
edges in decreasing order while ensuring that each resulting
connected component of the MST satisfies the minimum size
constraint mclSize. Although the original implementation uses
Prim's algorithm [17], Boruvka's algorithm with index structures has been proposed for subquadratic MST computation
in HDBSCAN [18].


> **Figure 1a visualizes HDBSCAN's clustering hierarchy,
which is obtained using the MST of a 2D toy dataset, with
mpts = mclSize = 5 (where, unlike DBSCAN, there is no
predefined ϵ parameter). Figure 1b presents the corresponding
hierarchy in the form of a dendrogram, illustrating how
clusters form as the density level increases.**


### C. GLOSH

An outlier is an observation that deviates so much from
other observations as to arouse suspicion that it was generated
by a different mechanism [19]. In HDBSCAN, this deviation
is measured by comparing the local density of a point to the
densest region of the nearest cluster in the hierarchy, prior
to the point being treated as noise. Formally, the degree of
outlierness for a data point x can be measured using the
clustering hierarchy of HDBSCAN [8], through the GlobalLocal Outlier Score from Hierarchies (GLOSH):


> **Definition II.8 (GLOSH). Let C be the first cluster that point
x joins in the hierarchy at radius ϵ(x), and let ϵmin(C) 1 denote
the smallest radius at which cluster C or any of its descendant
subclusters still exist in the hierarchy. Then, the outlier score
of point x is defined as:**

Γ(x) = 1 -ϵmin(C)

ϵ(x)
(3)

For the sake of demonstration, let us calculate the outlier
scores for points s and t using the dendrogram shown in
Figure 1. The point t joins its nearest cluster, Root cluster,

1While the extended version [8] employed ϵmax(C), we followed [7] and
used ϵmin(C) for clarity, as ϵmin(C) corresponds to the smallest radius at
which cluster C forms.

at a distance threshold of ϵ(t) = 3.61. To identify the densest
region within cluster Root, we perform a top-down traversal
of the hierarchy, inspecting its subclusters: A, B, and C.
The densest cluster of these child clusters is A formed at
ϵmin(A) = 1.41. Computing the outlier score for point t as:

Γ(t) = 1 -1.41

3.61 ≈0.61
(4)

This value indicates that point t exhibits a significant deviation in density relative to the densest region of its nearest
cluster, thereby supporting its classification as a global outlier.
Similarly, to compute the GLOSH score for point s, we first
identify the radius at which it joins its nearest cluster, Root,
which occurs at ϵ(s) = 3.00. We then traverse the hierarchy
from top to bottom to locate the densest cluster for ϵ <=3.0,
which also corresponds to ϵmin(Root) = 1.41. Then the outlier
score of point s is given by:

Γ(s) = 1 -1.41

3.00 ≈0.53
(5)

This result suggests that point s is also an outlier, but to a
lesser extent than point t, which can also be observed visually
in Figure 1.


## III. VARIATIONS IN GLOSH IMPLEMENTATIONS

understanding. To see this, we analyzed the following most
commonly adopted open-source implementations of GLOSH
in different frameworks: Python [18], R [20], Java [21], and
Rust [22] using the same example dataset shown in Fig.
1. Our analysis revealed several key issues: underestimation,
overestimation, and order inconsistency.


### A. Underestimation in Python HDBSCAN library

Let us once again refer to the GLOSH outlier score presented in Definition II.8, specifically the italicized explanation.
GLOSH defines the outlierness of a point x by considering
the first cluster C that it joins at ϵ(x), and the densest radius
ϵmin(C) at which C or any of its descendant clusters still exist.
This allows the method to incorporate both global density information and the local density around point x. However, this
consideration of descendant clusters when assigning outlier
scores is omitted in the widely used Python implementation
[18] 2. The library assigns ϵmin(C) based on the nearest cluster
in the sparsest region, which leads to an incorrect estimation.
As a result, outlier scores are often underestimated.

For example, after point t connects to cluster Root at
ϵ(t) = 3.61, as illustrated in Fig. 1, the Python HDBSCAN
implementation incorrectly treats ϵmin(Root) = 3.0, which is
the density level at Root, as split, thus ignoring its child clusters. This results in the following (underestimated) GLOSH
score:

Γ(t) = 1 -3.00

3.61 ≈0.17
(6)

2https://pypi.org/project/hdbscan/0.8.40/

(a)
(b)


> **Fig. 1: Visualization of HDBSCAN clustering results on a 2D toy dataset for mpts = mclSize = 5: (a) the mutual reachability
minimum spanning tree (MST) highlighting the emergence of three clusters at different density levels: Cluster A (blue), Cluster
B (green), and Cluster C (red), with gray edges denote the MST edges labeled with their mutual reachability distances, (b) the
corresponding hierarchical clustering structure (dendrogram), illustrating how cluster assignments evolve as the density level
increases.**


### B. Overestimation in R library

We observe an opposite effect in the R package implementation of GLOSH [20], where outlier scores tend to be
overestimated due to the lack of consideration for the mclSize
parameter.3. When computing the GLOSH score for a point t,
the package fails to correctly identify the appropriate cluster.
Referring to Fig. 1, points c and d are joined at ϵ = 1.
However, they do not form a valid cluster because they do not
satisfy the minimum cluster size requirement of mclSize = 5.
Despite this, the R package incorrectly considers this group to
be a valid dense region and assigns its ϵ as ϵmin(Root) = 1.00,
treating it as the reference density for computing t's score. This
incorrect selection leads to an overestimated GLOSH score for
point t:

Γ(t) = 1 -
1
3.61 = 0.72
(7)


### C. Order inconsistency in Rust and Java libraries

A final issue concerns implementation inconsistencies in
the Java [21]4 and Rust [22]5 packages, specifically related
to order inconsistency during hierarchy construction. In cases
where ties (i.e., equally weighted MST edges) occur, these
implementations may incorrectly prioritize merging individual
points before merging clusters. This misordering causes points
to be attached to child clusters instead of correctly forming

3https://github.com/mhahsler/dbscan/releases/tag/dbscan 1.2.2
4https://elki-project.github.io/releases/release0.8.0/javadoc/index.html
5https://crates.io/crates/petal-clustering/0.12.0

parent clusters, resulting in inaccurate outlier scores, as illustrated by the inconsistencies shown in Fig. 1.

We can observe this issue by calculating the GLOSH score
for point s. In Fig. 1, point s joins clusters B or C at the same
ϵ = 3.00. On the other hand, the edge (h, j) merges clusters A
and B at the same density level. In a correct implementation,
point s together with clusters A and B and C should form the
root cluster Root, and the score of point s should be computed
relative to the densest region of Root. However, both Rust
and Java implementations, instead of forming Root, arbitrarily
assign point s to one of the clusters, skipping the proper merge
due to ties. As a result, the densest region is misidentified, and
the GLOSH score is incorrectly estimated:

Γ(s) = 1 -2.00

3.00 = 0.33
(8)

To resolve this issue, tie-breaking during MST traversal
should prioritize cluster-to-cluster merges over point-to-cluster
merges. Points should only be merged when no clusterto-cluster ties remain, ensuring the hierarchy maintains the
correct structural order.


## IV. DISCUSSION OF THE AUTO-GLOSH ALGORITHM

Because of GLOSH's sensitivity to the choice of the parameter mpts [23], Auto-GLOSH was introduced to automatically
determine an optimal or near-optimal value, denoted as m*

pts.
The method evaluates GLOSH scores, Γ(xi), over a consecutive range of mpts values, starting at 2 and extending up to a
user-defined maximum mmax. Although the choice of mmax
is left to the user, the authors of Auto-GLOSH recommend
values below 100 [11].

(a)
(b)
(c)


> **Fig. 2: Illustration of the Auto-GLOSH procedure: (a) Banana dataset visualization, (b) GLOSH profiles for outliers (red) and
inliers (gray), and (c) identification of the elbow point in the ORD profile.**

For each data point xi, the computed scores are aggregated
into a sequence referred to as the GLOSH-Profile, denoted by
PΓmmax. Formally,

PΓmmax(xi) =





Γ2(xi)
Γ3(xi)

...
Γmmax(xi)



.
(9)

The intuition behind Auto-GLOSH is that the "best" mpts
is located at the point where the profiles begin to change
at similar rates. Figure 2a shows the banana dataset and its
corresponding GLOSH profiles (Fig. 2b) as an example.

To capture these rate changes quantitatively, Auto-GLOSH
computes the Pearson dissimilarity score, ∆, between sorted
GLOSH score sequences, Sk and Sk+1, corresponding to
consecutive values of k = mpts:

∆(Sk, Sk+1) = 1 -
Cov(Sk, Sk+1)
p

Var(Sk)Var(Sk+1)

,
(10)

where Cov(Sk, Sk+1) denotes the covariance between Sk
and Sk+1, while Var(Sk) and Var(Sk+1) are their respective
variances.

The sequence of dissimilarity values obtained across all
consecutive pairs forms the Outlier Rank Dissimilarity (ORD)
profile, Rmmax, defined as:

Rmmax(x) =





∆(S2, S3)
∆(S3, S4)

...
∆(Smmax-1, Smmax)



.
(11)

Finally, Auto-GLOSH selects the optimal parameter m*

pts
by identifying the "elbow" point of the ORD profile. This
"elbow" corresponds to the value with the largest orthogonal
distance from the line connecting the highest and lowest
dissimilarity scores (see Fig. 2c). Intuitively, this point reflects

the transition where the GLOSH profiles stop fluctuating
sharply and begin to change more consistently.


### A. Corrections to Auto-GLOSH

After reproducing the GLOSH profiles from the original
Auto-GLOSH work [11], we concluded that the Python HDBSCAN library was used for GLOSH score computation. To
show the discrepancy between using Python HDBSCAN and
our corrected method in Auto-GLOSH in greater detail, we
conducted the following analysis.

First, we reproduced the GLOSH profiles using the spreader
dataset (Fig. 3) with the Python HDBSCAN library. However,
the resulting profiles (Fig. 4a) did not exhibit the same characteristics reported in the original study, indicating inconsistencies caused by an incorrect implementation of the GLOSH
score computation. They suggested that the optimal mpts
value corresponds to the "elbow" point in the GLOSH-ORD
profile, where GLOSH scores begin to change at a consistent
rate. Presumably, Auto-GLOSH assumes a unique "elbow" in
ORD-Profiles as illustrated in Figure 2c. However, as can be
seen in Figure 4a, the outliers' scores behave inconsistently
across the range of mpts values. This also results in an ORDProfile with several spikes, which can be seen in Figure 4b.
In this case, finding an "elbow" point is not meaningful: there
are several similar "elbow" regions at different mpts values.
To further substantiate our claim, we visualized the dataset and
highlighted the top 20 outliers identified at the selected mpts
value, as shown in Fig. 3a. As illustrated, many of these points
are incorrectly classified as outliers. Unlike Auto-GLOSH with
the Python HDBSCAN implementation, Auto-GLOSH with
our corrected GLOSH computation produces the expected
behavior (Figures 4c 4d), correctly identifying the outliers as
shown in Figure 3b. But there is still a possibility to have an
ORD-Profile with several spikes. In general, overreliance on
the elbow method to choose the best parameters for clusteringbased downstream tasks is discouraged [24].

(a)
(b)


> **Fig. 3: Visualizations of the Spreader dataset with outliers identified at mpts = 80 (Fig. 3a) and at mpts = 11 (Fig. 3b).**

(a)
(b)

(c)
(d)


> **Fig. 4: Demonstration of inconsistent outlier scores. Fig. (a)
and Fig. (c) display GLOSH profiles where outlier profiles
are shown in red and blue, respectively, and inlier profiles
are shown in gray. Figures (a) and (b) were generated using
the Python HDBSCAN package used in Auto-GLOSH [11],
while Figures (c) and (d) show the corrected GLOSH profiles
computed using the corresponding implementation.**


## V. OUR PROPOSED METHOD: AUTO-GLOSH-NNE

We propose a fully automatic approach to select the "best"
mpts value for GLOSH algorithm, based on a Natural Neighbor Eigenvalue, called Auto-GLOSH-NNE.

Auto-GLOSH-NNE consists of two main components:
1) Calculating the NNE Value:

Given a dataset X, we first analyze it using the Natural
Neighbor algorithm (see Algorithm 1), which yields the
Natural Neighbor Eigenvalue (NNE), λ. Further details
can be found in Section V-A .
2) Calculating GLOSH Scores:

The GLOSH algorithm requires a hyperparameter mpts.
In our approach, we use the computed λ value as the
mpts parameter for GLOSH score computation.


### A. Natural Nearest Neighbor & Natural Neighbor Eigenvalue

Highly inspired by the concept of mutual relationships
in human society, the Natural Neighbor (NN) method was
introduced in [25]. The NN method effectively determines
the neighborhood structure in a dataset without requiring any
hyperparameters.

The method operates by comparing the similarity between
all pairs of data points xi and xj in a dataset X. A commonly
used similarity measure is the Euclidean distance between the
points xi and xj.

Let findN(xi, r) denote the function that returns the rth nearest neighbor of point xi. Then, the set of r-nearest
neighbors across the dataset, denoted as Nr, is defined as:

Nr =

n
[

i=1

findN(xi, r)
(12)


```text
Algorithm 1 NaN-Searching Algorithm
```

Require: X: the dataset
Ensure: λ

1: Initialize: r = 1, nb(i) = 0, count(1) = |X|

2: while true do
3:
for each data point x inX do
4:
Find the r-th neighbor y of x
5:
nb(y) = nb(y) + 1
6:
end for
7:
nbr = nb

8:
count(r) = length(find(nbr = 0))
9:
if count(r) = 0 or count(r) == count(r -1) then
10:
break
11:
end if
12:
r = r + 1
13: end while

14: λ = r
15: return λ

The value of r is determined by incrementally searching
until the Stable Searching State is reached. This state is defined
as follows: for every point xi in the dataset, there exists a
distinct point xj such that xj is among the r-nearest neighbors
of xi, and vice versa. Formally, the Stable Searching State is
satisfied when:

∀xi ∃xj ̸= xi inX, xi inNr(xj) ∧xj inNr

The search begins with r = 1 and increases iteratively until
this condition holds.

The smallest such value of r that satisfies the Stable Searching State is referred to as the Natural Neighbor Eigenvalue
(NNE), denoted by λ. The found λ value is used as mpts in
calculating GLOSH scores.


### B. Auto-GLOSH-NNE in comparison to Auto-GLOSH

The Auto-GLOSH algorithm uses ORD-Profile to find the
"elbow" point, m*

pts, and uses this point as the mpts parameter for the GLOSH algorithm. But ORD-Profile might have
several spikes (see Fig. 4b) which leads to similar Elbowmaxdistances but at different mpts. In this case, identification
of a meaningful "elbow" point may not be possible. In
contrast, Auto-GLOSH-NNE is not based on ORD-Profile
and thus eliminates the potential drawback of the elbow
method, which is discussed above. Even though Auto-GLOSH
removes the need to manually specify a single mpts value
for the GLOSH algorithm, it still requires the user to define
a range [2, . . . , mmax]. In contrast, Auto-GLOSH-NNE is
entirely parameter-free.


### C. Complexity Analysis

Auto-GLOSH is an automatic parameter selection algorithm, which has time complexity dominated by CORESG algorithm's time complexity. CORE-SG time complexity consists of constructing CORE-SG graph which has a

time complexity of O(n2) and querying MSTs for a given
range of [2, . . . , mmax], which has the time complexity of
O(m2

maxn log n). Thus the total time complexity is equal to
O(n2) + O(m2

maxn log n), upper bounded by O(n2). On the
other hand, our proposed algorithm, Auto-GLOSH-NNE, is
upper bounded by the NNE-Search Algorithm 1, which has the
time complexity of O(λn2). As λ ≪mmax in most practical
cases [26], the NNE-Search time complexity can be viewed as
O(n2), giving us a similar time complexity to Auto-GLOSH.
Further, this can be reduced to O(n log n) by estimating λ,
which means Auto-GLOSH-NNE has a theoretical advantage
for automatic parameter selection.


## VI. EXPERIMENTS

Baseline algorithms. We performed experiments using
three variants of the Auto-GLOSH algorithm. The first is
the original implementation based on the Python HDBSCAN
library [18], called Auto-GLOSH [11], which suffers from
inaccurate outlier scoring due to the reliance on incorrect
GLOSH values produced by the library. The second, AutoGLOSH-Corrected, uses corrected GLOSH scores obtained
from a properly constructed cluster hierarchy that respects
minimum cluster size constraints and correct merge ordering.
The third, Auto-GLOSH-NNE, is our proposed approach
based on a Natural Neighbor Eigenvalue [25] for automatic
outlier analysis using GLOSH.

Experimental setup. The experiments were run on a machine with Ubuntu 24.04 LTS, 32 GB RAM, and a 13th Gen
Intel® CoreTM i9-13900KF processor (24 cores, 32 threads,
800 MHz to 5.8 GHz). All three variants of Auto-GLOSH
were executed using Python 3.12.3. The original Auto-GLOSH
relies on the HDBSCAN library (version 0.8.40). We implemented Auto-GLOSH-Corrected, which uses the same Python
environment but replaces the GLOSH scoring component with
our corrected Rust implementation of GLOSH. Finally, AutoGLOSH-NNE was also implemented using Python 3.12.3.

Datasets. We used all of the benchmark datasets provided
in the original Auto-GLOSH study [11], obtained from their
open-source repository6. The datasets are categorized into two
groups: training and test; we used only the test datasets for our
evaluation. Each dataset is further divided into four categories
based on the type of outliers: Global, Clumps, Local, and
Mixed. A summary of these datasets is presented in Table II.
Each dataset includes binary ground-truth labels indicating
whether a data point is an outlier or a non-outlier.

All datasets were used in their original form without any
preprocessing or modification to ensure consistency with prior
work. Additionally, we used a synthetic dataset generated
using the spreader technique [27] for visualization purposes,
as illustrated in Figure 3.


### A. Auto-GLOSH

The Precision@n metric was used to evaluate the performance of the GLOSH scores. It measures the proportion of

6https://github.com/NeuralClassifier/ParameterFree-HDBSCAN-Outlier-D
etection/tree/main/datasets


> **TABLE II: Datasets**

Dataset
N
dimension
No. of outliers
Spreader
1000
2
20
MVTec-AD zipper
118
1001
29
HEPATITIS
24
20
4
LETTER
480
33
32
PIMA
231
9
74
STAMPS
102
10
11
VERTEBRAL
72
7
11
VOWELS
437
13
10
WDBC
111
31
3
WINE
39
14
4
WPBC
60
34
16
YEAST
446
9
159
BREASTW
205
10
75
CARDIO
550
22
47
CARDIOGRAPHY
635
22
126
20news 3
185
769
7

true outliers among the top n data points ranked by their
outlier scores, where n corresponds to the total number of
ground-truth outliers in the dataset. First we tried to reproduce
P@n scores reported in Table 2 of [11] using the AutoGLOSH source code and calculating GLOSH scores using
the Python HDBSCAN library. However, we obtained lower
results than the results in the original paper. Then we tried
to reproduce P@n scores using the Auto-GLOSH-Corrected
method. Even though we got better P@n scores with AutoGLOSH-Corrected compared to Auto-GLOSH, we still were
not able to achieve the results reported in [11]. All of the
experiment results are summarized in Table III.


### B. Auto-GLOSH-NNE

Using Auto-GLOSH-NNE, we computed P@n scores across
the datasets listed in Table II. Since Auto-GLOSH-NNE
requires no parameter tuning, it was applied directly without
modification. For Auto-GLOSH-Corrected and Reproduced
Auto-GLOSH, we followed the default parameter settings
recommended in [11]. The results of our experiments are
summarized in Table III. For each outlier type category, the
highest scores were highlighted in bold and assigned one
winner count. Our proposed method consistently outperformed
others in Global outlier detection. Overall, Auto-GLOSHNNE and Auto-GLOSH-Corrected achieved 50 and 49 winner counts, respectively, while the reproduced Auto-GLOSH
performed significantly worse with only 40 winner counts.
Although our method achieved slightly better results than
Auto-GLOSH-Corrected, it eliminates reliance on the "elbow"
method and thereby avoids instability caused by multiple
spikes in the ORD profile. In addition, Auto-GLOSH-NNE
offers a theoretical time-complexity advantage over AutoGLOSH. Most importantly, its parameter-free nature makes
it particularly suitable for applications where little or no prior
knowledge about the dataset is available.


## VII. CONCLUSION

In this work, we identified and reported errors in the
GLOSH score computations across four widely used implementations of the HDBSCAN* library. We further demonstrated the impact of these errors through a toy dataset hierarchy, providing a clear and intuitive illustration of their effects.
In addition, we highlighted the incorrect use of the Python
HDBSCAN library in the experiments of the Auto-GLOSH
algorithm, which undermines the validity of its reported results. We re-implemented Auto-GLOSH using our corrected
GLOSH computation, referred to as Auto-GLOSH-Corrected.
We also identified limitations of Auto-GLOSH's reliance on
the "elbow" method for parameter estimation, which is prone
to instability and inconsistency.

Finally, to address these issues, we proposed a novel approach based on the Natural Neighbor Eigenvalue (NNE)
for parameter estimation, termed Auto-GLOSH-NNE. Our
experimental results show that Auto-GLOSH-NNE achieves
performance competitive with that of Auto-GLOSH-Corrected.
Unlike Auto-GLOSH, the proposed method entirely eliminates
the reliance on the "elbow" method and requires no userdefined parameters. In addition, Auto-GLOSH-NNE offers
a theoretical time-complexity advantage over Auto-GLOSH.
Considering these benefits, Auto-GLOSH-NNE is a highly
practical and robust approach, making it suitable for broader
adoption.


### ACKNOWLEDGMENT

This work was supported by the National Research Foundation of Korea (NRF) funded by the Ministry of Education
under Grant 2020R1A6A1A03038540, and by the Technology Innovation Program (or Industrial Strategic Technology
Development Program)(RS-2025-08742968, General Artificial
Intelligence (AI) cybersecurity system based on quantum
security and blockchain) funded by the Ministry of Trade,
Industry and Energy (MOTIE, Korea).


## References

[1] U. Porwal and S. Mukund, "Credit card fraud detection in e-commerce:

An outlier detection approach," arXiv preprint arXiv:1811.02196, 2018.
[2] E. Ngai, Y. Hu, Y. Wong, Y. Chen, and X. Sun, "The application of

data mining techniques in financial fraud detection: A classification
framework and an academic review of literature," Decision Support
Systems,
vol.
50,
no.
3,
pp.
559-569,
2011,
on
quantitative
methods
for
detection
of
financial
fraud.
[Online].
Available:
https://www.sciencedirect.com/science/article/pii/S0167923610001302
[3] J. Jabez and B. Muthukumar, "Intrusion detection system (ids): Anomaly

detection using outlier detection approach," Procedia Computer Science,
vol. 48, pp. 338-346, 2015.
[4] J. Zhang and M. Zulkernine, "Anomaly based network intrusion detec-

tion with unsupervised outlier detection," in 2006 IEEE International
Conference on Communications, vol. 5.
IEEE, 2006, pp. 2388-2393.
[5] S. M. Kaddour and M. Lehsaini, "Electricity consumption data analysis

using various outlier detection methods," International Journal of Software Science and Computational Intelligence (IJSSCI), vol. 13, no. 3,
pp. 12-27, 2021.
[6] Y. Djenouri, A. Zimek, and M. Chiarandini, "Outlier detection in urban

traffic flow distributions," in 2018 IEEE international conference on data
mining (ICDM).
IEEE, 2018, pp. 935-940.

Dataset
Auto-GLOSH
Reproduced Auto-GLOSH
Auto-GLOSH-Corrected
Auto-GLOSH-NNE
G
C
L
M
G
C
L
M
G
C
L
M
G
C
L
M
MVTec-AD zipper
1.0
1.0
1.0
1.0
0.67
0.67
1.0
0.41
1.0
1.0
1.0
0.28
1.0
1.0
1.0
0.41
HEPATITIS
1.0
1.0
1.0
1.0
1.0
1.0
1.0
0.25
1.0
1.0
1.0
0.25
1.0
1.0
1.0
0.25
LETTER
1.0
1.0
0.9
1.0
1.0
1.0
0.83
0.12
1.0
1.0
0.83
0.06
1.0
0.0
0.75
0.0
PIMA
1.0
1.0
0.86
1.0
1.0
1.0
1.0
0.49
1.0
1.0
1.0
0.5
1.0
1.0
1.0
0.31
STAMPS
1.0
1.0
0.35
1.0
1.0
0.33
0.33
0.27
1.0
1.0
0.33
0.27
1.0
1.0
0.33
0.18
VERTEBRAL
0.9
1.0
0.7
0.95
0.5
0.0
0.5
0.27
0.5
0.5
0.5
0.18
1.0
1.0
1.0
0.27
VOWELS
1.0
1.0
0.88
1.0
1.0
1.0
1.0
0.0
1.0
1.0
1.0
0.0
1.0
1.0
1.0
0.0
WDBC
1.0
1.0
0.66
0.96
0.25
0.75
1.0
0.0
0.25
0.75
1.0
0.0
1.0
1.0
1.0
0.0
WINE
1.0
1.0
1.0
1.0
1.0
1.0
0.0
0.25
1.0
1.0
0.0
0.25
1.0
1.0
0.0
0.25
WPBC
1.0
1.0
0.8
1.0
1.0
0.5
1.0
0.25
1.0
0.5
1.0
0.25
1.0
1.0
1.0
0.31
YEAST
1.0
0.42
0.87
0.76
1.0
0.1
0.1
0.29
1.0
0.2
0.1
0.33
1.0
0.2
0.1
0.36
BREASTW
1.0
1.0
0.22
1.0
0.25
0.25
0.25
0.65
0.25
0.25
0.0
0.67
1.0
0.0
0.0
0.45
CARDIO
1.0
0.79
0.87
0.92
1.0
0.76
0.82
0.45
1.0
0.76
0.82
0.45
1.0
0.82
0.82
0.17
CARDIOTOCOGRAPHY
1.0
1.0
0.89
1.0
1.0
1.0
0.81
0.31
1.0
1.0
0.81
0.33
1.0
0.0
0.81
0.27
20news 3
1.0
1.0
0.95
0.98
1.0
1.0
1.0
0.0
1.0
1.0
1.0
0.0
1.0
1.0
1.0
0.0
Anisotropic
1
1
.69
-
1
1
.77
-
1
1
.54
-
1
0
.62
-
Banana
1
1
.92
-
1
.92
1
-
1
.92
1
-
1
.92
1
-
Circular
1
1
.76
-
1
1
.77
-
1
1
.77
-
.95
1
.46
-
* Winner Count *
-
40
49
50


> **TABLE III: Results for Auto-GLOSH from the original paper (not reproducible in our experiments), Auto-GLOSH-Reproduced,
Auto-GLOSH-CORRECTED, and Auto-GLOSH-NNE. Here, G, C, L, and M correspond to the Global, Clumps, Local, and
Mixed outlier types, respectively. The best results within each outlier type category are highlighted in bold. * Winner Count
* indicates the number of times when a method achieved highest P@n score.**

[7] R. J. G. B. Campello, D. Moulavi, and J. Sander, "Density-based

clustering based on hierarchical density estimates," in Advances in
Knowledge Discovery and Data Mining, J. Pei, V. S. Tseng, L. Cao,
H. Motoda, and G. Xu, Eds.
Berlin, Heidelberg: Springer Berlin
Heidelberg, 2013, pp. 160-172.
[8] R. J. Campello, D. Moulavi, A. Zimek, and J. Sander, "Hierarchical

density estimates for data clustering, visualization, and outlier detection,"
ACM Transactions on Knowledge Discovery from Data (TKDD), vol. 10,
no. 1, pp. 1-51, 2015.
[9] B. V. S´anchez Vinces, E. Schubert, A. Zimek, and R. L. Cordeiro,

"A comparative evaluation of clustering-based outlier detection," Data
Mining and Knowledge Discovery, vol. 39, no. 2, p. 13, 2025.
[10] K. Abduaziz, S. Makhammadjanov, and J. S. Shin, "Minimal and

simplified analysis of hierarchical density based spatial clustering," IEEE
Access, pp. 1-1, 2025.
[11] K. Ghosh, M. C. Naldi, J. Sander, and E. Choo, "Unsupervised

parameter-free outlier detection using hdbscan* outlier profiles," in 2024
IEEE International Conference on Big Data (BigData).
IEEE, 2024,
pp. 7021-7030.
[12] A. Fern´andez, D. Martınez, P. Hern´andez, S. Crist´obal, F. Schwaiger,

J. M. Nunez, and J. M. Ruiz, "Flight data monitoring (fdm) unknown
hazards detection during approach phase using clustering techniques
and autoencoders," Proceedings of the Ninth SESAR Innovation Days,
Athens, Greece, pp. 2-5, 2019.
[13] R. Q. Chen, B. Joffe, P. C. Costa, C. Filan, B. Wang, S. Balakirsky,

F. Robles, K. Roy, and J. Li, "Real-time semantic segmentation and
anomaly detection of functional images for cell therapy manufacturing,"
Cytotherapy, vol. 25, no. 12, pp. 1361-1369, 2023.
[14] K. Ntwaetsile and J. E. Geach, "Rapid sorting of radio galaxy morphol-

ogy using haralick features," Monthly Notices of the Royal Astronomical
Society, vol. 502, no. 3, pp. 3417-3425, 2021.
[15] M. Goodarzi and M. Shaabani, "Maritime traffic anomaly detection from

spatio-temporal ais data," in The Second of International Conference on
Management and Fuzzy Systems (ICMFS Series), 2019.
[16] M. Ester, H.-P. Kriegel, J. Sander, and X. Xu, "A density-based al-

gorithm for discovering clusters in large spatial databases with noise,"
in Proceedings of the Second International Conference on Knowledge
Discovery and Data Mining, ser. KDD'96.
AAAI Press, 1996, p.
226-231.
[17] R. C. Prim, "Shortest connection networks and some generalizations,"

The Bell System Technical Journal, vol. 36, no. 6, pp. 1389-1401, 1957.
[18] L. McInnes and J. Healy, "Accelerated hierarchical density based cluster-

ing," in 2017 IEEE International Conference on Data Mining Workshops
(ICDMW), 2017, pp. 33-42.
[19] D. M. Hawkins, Identification of outliers.
Springer, 1980, vol. 11.

[20] M. Hahsler, M. Piekenbrock, and D. Doran, "dbscan: Fast density-based

clustering with R," Journal of Statistical Software, vol. 91, no. 1, pp.
1-30, 2019.
[21] E. Schubert, "Automatic indexing for similarity search in elki," in Inter-

national Conference on Similarity Search and Applications.
Springer,
2022, pp. 205-213.
[22] Petabi, "petal-clustering: A collection of clustering algorithms for the

rust ecosystem." https://github.com/petabi/petal-clustering, 2024,
accessed: 2025-04-12.
[23] A. C. A. Neto, J. Sander, R. J. Campello, and M. A. Nascimento, "Effi-

cient computation and visualization of multiple density-based clustering
hierarchies," IEEE Transactions on Knowledge and Data Engineering,
vol. 33, no. 8, pp. 3075-3089, 2019.
[24] E. Schubert, "Stop using the elbow criterion for k-means and

how to choose the number of clusters instead," SIGKDD Explor.
Newsl., vol. 25, no. 1, p. 36-42, Jul. 2023. [Online]. Available:
https://doi.org/10.1145/3606274.3606278
[25] Q. Zhu, J. Feng, and J. Huang, "Natural neighbor: A self-adaptive

neighborhood method without parameter k," Pattern recognition letters,
vol. 80, pp. 30-36, 2016.
[26] H. Guan, L. Zhao, X. Dong, and C. Chen, "Extended natural neighbor-

hood for smote and its variants in imbalanced classification," Engineering Applications of Artificial Intelligence, vol. 124, p. 106570, 2023.
[27] J. Gan and Y. Tao, "Dynamic density based clustering," in Proceedings

of the 2017 ACM international conference on management of data, 2017,
pp. 1493-1507.
