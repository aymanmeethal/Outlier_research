## Page 1

arXiv:1304.4327v1  [cs.DS]  16 Apr 2013
Tree-Independent Dual-Tree Algorithms
Ryan R. Curtin rcurtin@cc.gatech.edu
William B. March march@gatech.edu
Parikshit Ram p.ram@gatech.edu
David V. Anderson anderson@gatech.edu
Alexander G. Gray agray@cc.gatech.edu
Charles L. Isbell, Jr. isbell@cc.gatech.edu
Georgia Institute of Technology, 266 Ferst Drive NW, Atlanta, GA 3 0332 USA
Abstract
Dual-tree algorithms are a widely used class
of branch-and-bound algorithms. Unfortu-
nately, developing dual-tree algorithms for
use with diﬀerent trees and problems is often
complex and burdensome. We introduce a
four-part logical split: the tree, the traversal,
the point-to-point base case, and the pruning
rule. We provide a meta-algorithm which al-
lows development of dual-tree algorithms in
a tree-independent manner and easy exten-
sion to entirely new types of trees. Repre-
sentations are provided for ﬁve common al-
gorithms; for k-nearest neighbor search, this
leads to a novel, tighter pruning bound. The
meta-algorithm also allows straightforward
extensions to massively parallel settings.
1. Introduction
In large-scale machine learning applications, algorith-
mic scalability is paramount. Hence, much study has
been put into fast algorithms for machine learning
tasks. One commonly-used approach is to build trees
on data and then use branch-and-bound algorithms to
minimize runtime. A popular example of a branch-
and-bound algorithm is the use of the trees for near-
est neighbor search, pioneered by Bentley (
1975), and
subsequently modiﬁed to use two trees (“dual-tree”)
(
Gray & Moore , 2001). Later, an optimized tree struc-
ture, the cover tree, was designed ( Beygelzimer et al. ,
2006), giving provably linear scaling in the number of
queries ( Ram et al. , 2009)—a signiﬁcant improvement
over the quadratically-scaling brute-force algorithm.
Asymptotic speed gains as dramatic as described
above are common for dual-tree branch-and-bound al-
gorithms. These types of algorithms can be applied
to a class of problems referred to as ‘ n-body prob-
lems’ (
Gray & Moore , 2001). The n-point correla-
Proceedings of the 30 th International Conference on Ma-
chine Learning , Atlanta, Georgia, USA, 2013. JMLR:
W&CP volume 28. Copyright 2013 by the author(s).
tion, important in astrophysics, is an n-body problem
and can be solved quickly with trees ( March et al. ,
2012). In addition, Euclidean minimum spanning
trees can be found quickly using tree-based algorithms
(
March et al. , 2010). Other dual-tree algorithms
include kernel density estimation ( Gray & Moore ,
2003a), mean shift ( Wang et al. , 2007), Gaussian sum-
mation ( Lee & Gray , 2006), kernel density estima-
tion, fast singular value decomposition ( Holmes et al. ,
2008), range search, furthest-neighbor search, and
many others.
The dual-tree algorithms referenced above are each
quite similar, but no formal connections between the
algorithms have been established. The types of trees
used to solve each problem may diﬀer, and in addition,
the manner in which the trees are traversed can diﬀer
(depending on the problem or the tree). In practice,
a researcher may have to implement entirely separate
algorithms to solve the same problems with diﬀerent
trees; this is time-consuming and makes it diﬃcult to
explore the properties of tree types that make them
more suited for particular problems. Worse yet, par-
allel dual-tree algorithms are diﬃcult to develop and
appear to be far more complex than serial implemen-
tations; yet, both solve the same problem. We make
these contributions to address these shortcomings:
• A representation of dual-tree algorithms as
four separate components : a space tree, a
traversal, a base case, and a pruning rule.
• A meta-algorithm that produces dual-tree al-
gorithms, given those four separate components.
• Base cases and pruning rules for a variety of
dual-tree algorithms , which can be used with
any space tree and any traversal.
• A theoretical framework , used to prove the
correctness of these meta-algorithms and develop
a new, tighter bound for k-nearest neighbor
search.
• Implications of our representation, including easy
creation of large-scale distributed dual-tree
algorithms via our meta-algorithm.

## Page 2

Tree-Independent Dual-Tree Algorithms
2. Overview of Meta-Algorithm
In other works, dual-tree algorithms are described as
standalone algorithms that operate on a query dataset
Sq and a reference dataset Sr. By observing common-
alities in these algorithms, we propose the following
logical split of any dual-tree algorithm into four parts:
• A space tree (a type of data structure).
• A pruning dual-tree traversal , which visits nodes
in two space trees, and is parameterized by a
BaseCase() and a Score() function.
• A BaseCase() function that deﬁnes the action to
take on a combination of points.
• A Score() function that determines if a subtree
should be visited during the traversal.
We can use this to deﬁne a meta-algorithm:
Given a type of space tree, a pruning dual-
tree traversal, a BaseCase() function, and
a Score() function, use the pruning dual-
tree traversal with the given BaseCase() and
Score() functions on two space trees Tq
(built on Sq) and Tr (built on Sr).
In Sections
3 and 4, space trees, traversals, and related
quantities are rigorously deﬁned. Then, Sections 5–8
deﬁne BaseCase() and Score() for various dual-tree
algorithms. Section 9 discusses implications and future
possibilities, including large-scale parallelism.
3. Space Trees
To develop a framework for understanding dual-tree
algorithms, we must introduce some terminology.
Deﬁnition 1. A space tree on a dataset S∈ℜ N ×D
is an undirected, connected, acyclic, rooted simple
graph with the following properties:
• Each node (or vertex), holds a number of points
(possibly zero) and is connected to one parent node
and a number of child nodes (possibly zero).
• There is one node in every space tree with no par-
ent; this is the root node of the tree.
• Each point in S is contained in at least one node
of the tree.
• Each node N of the tree has a convex subset of
ℜD that contains each of the points in that node
as well as the convex subsets represented by each
child of the node.
Notationally, we use the following conventions:
Nd :{x4}Nc :{x2}
Nr :{x1, x3}
Np :{x1, x5}
(a) Abstract representation.
Sr
Sp
x1
x2
x3
x4
x5
(b) ℜ2 representation.
Figure 1. An example space tree.
• The set of child nodes of a node Ni is denoted
C (Ni) or Ci.
• The set of points held in a node Ni is denoted
P(Ni) or Pi.
• The convex subset represented by node Ni is de-
noted S (Ni) or Si.
• The set of descendant nodes of a node Ni, de-
noted D n(Ni) or D n
i , is the set of nodes C (Ni)∪
C (C (Ni))∪ . . . .
• The set of descendant points of a node Ni, de-
noted D p(Ni) or D p
i , is the set of points { p : p∈
D n(Ni)∪ P(Ni)}.
• The parent of a node Ni is denoted Par( Ni).
An abstract representation of an example space tree on
a ﬁve-point dataset in ℜ2 is shown in Figure
1(a). In
this illustration, Nr is the root node of the tree; it has
no parent and it contains the points x3 and x1 (that is,
Pr ={x1, x5}. The node Np contains points x1 and
x5 and has children Nc and Nd (which each have no
children and contain points x2 and x4, respectively).
In Figure 1(b), the points in the tree and the subsets
Sr (darker rectangle) and Sp (lighter rectangle) are
plotted. Sc ={x2} and Sd ={x4} are not labeled.
Deﬁnition 2. The minimum distance between two
nodes Ni and Nj is deﬁned as
dmin(Ni, Nj) = min
{
∥pi− pj∥∀ pi∈ D p
i , pj∈ D p
j
}
.
Deﬁnition 3. The maximum distance between two
nodes Ni and Nj is deﬁned as
dmax(Ni, Nj) = max
{
∥pi− pj∥∀ pi∈ D p
i , pj∈ D p
j
}
.
Deﬁnition 4. The maximum child distance of a
node Ni is deﬁned as the maximum distance between
the centroid Ci of Si and each point in Pi:
ρ(Ni) = max
p∈Pi
∥Ci− p∥.

## Page 3

![Tree Independent Page 3](file:///E:/Research_paper/Implementation/Outlier_research/tirth/research_paper/tree_independent_page_3.png)

Tree-Independent Dual-Tree Algorithms
Deﬁnition 5. The maximum descendant dis-
tance of a node Ni is deﬁned as the maximum dis-
tance between the centroid Ci of Si and points in D p
i :
λ(Ni) = max
p∈D p
i
∥Ci− p∥.
It is straightforward to show that kd-trees, octrees,
metric trees, ball trees, cover trees ( Beygelzimer et al. ,
2006), R-trees, and vantage-point trees all satisfy
the conditions of a space tree. The quantities
dmin(Nq, Nr), dmax(Nq, Nr), λ(Ni), and ρ(Ni) are
easily derived (or bounded, which in many cases is
suﬃcient) for each of these types of trees.
For a kd-tree, dmin(Ni, Nj) is bounded below by the
minimum distance between Si and Sj; dmax(Ni, Nj)
is bounded above similarly by the maximum distance
between Si and Sj. Both ρ(Ni) and λ(Ni) are
bounded above by dmax(Ci, Ni).
For the cover tree (
Beygelzimer et al. , 2006), each
node Ni contains only one point pi and has ‘scale’
si. dmin(Ni, Nj) is bounded below by d(pi, pj)−
2si+1− 2sj +1 and dmax(Ni, Nj) is bounded above by
d(pi, pj) + 2si+1 + 2sj +1. Because pi is the centroid of
Si, ρ(Ni) = 0. λ(Ni) is simply 2 si+1.
4. Tree Traversals
In general, the nodes of each space tree can be tra-
versed in a number of ways. However, there have been
no attempts to formalize tree traversal. Therefore, we
introduce several deﬁnitions which will be useful later.
Deﬁnition 6. A single-tree traversal is a process
that, given a space tree, will visit each node in that
tree once and perform a computation on any points
contained within the node that is being visited.
As an example, the standard depth-ﬁrst traversal or
breadth-ﬁrst traversal are single-tree traversals. From
a programming perspective, the computation in the
single-tree traversal can be implemented with a sim-
ple callback BaseCase(point) function. This allows
the computation to be entirely independent of the
single-tree traversal itself. As an example, a simple
single-tree algorithm to count the number of points
in a given tree would increment a counter variable
each time BaseCase(point) was called. However, this
concept by itself is not very useful; without pruning
branches, no computations can be avoided.
Deﬁnition 7. A pruning single-tree traversal is a
process that, given a space tree, will visit nodes in the
tree and perform a computation to assign a score to
that node. If the score is above some bound, the node
is “pruned” and none of its descendants will be visited;
otherwise, a computation is performed on any points
Algorithm 1 DepthFirstTraversal(Nq, Nr).
if Score(Nq, Nr) =∞ then return
for each pq∈ Pq, pr∈ Pr do
BaseCase(pq, pr)
for each Nqc∈ Cq, Nrc∈ Cr do
DepthFirstTraversal(Nqc, Nrc)
contained within that node. If no nodes are pruned,
then the traversal will visit each node in the tree once.
Clearly, a pruning single-tree traversal that does not
prune any nodes is a single-tree traversal. A prun-
ing single-tree traversal can be implemented with two
callbacks: BaseCase(point) and Score(node). This
allows both the point-to-point computation and the
scoring to be entirely independent of the traversal.
Thus, single-tree branch-and-bound algorithms can be
expressed in a tree-independent manner. Extensions
to the dual-tree case are given below.
Deﬁnition 8. A dual-tree traversal is a process
that, given two space trees Tq (query tree) and Tr
(reference tree), will visit every combination of nodes
(Nq, Nr) once, where Nq ∈ Tq and Nr ∈ Tr. At
each visit (Nq, Nr), a computation is performed be-
tween each point in Nq and each point in Nr.
Deﬁnition 9. A pruning dual-tree traversal is a
process which, given two space trees Tq (query tree)
and Tr (reference tree), will visit combinations of
nodes (Nq, Nr) such that Nq∈ Tq and Nr∈ Tr no
more than once, and perform a computation to assign
a score to that combination. If the score is above some
bound, the combination is pruned and no combinations
(Nqc, Nrc) such that Nqc∈ D n
q and Nrc∈ D n
r ) will be
visited; otherwise, a computation is performed between
each point in Nq and each point in Nr.
Similar to the pruning single-tree traversal, a prun-
ing dual-tree algorithm can use two callback functions
BaseCase(pq, pr) and Score(Nq, Nr). An exam-
ple implementation of a depth-ﬁrst pruning dual-tree
traversal is given in Algorithm
1. The traversal is
started on the root of the Tq and the root of Tr.
Algorithm 1 provides only one example of a commonly-
used pruning dual-tree traversal. Other possibilities
not explicitly documented here include breadth-ﬁrst
traversals and the unique cover tree dual-tree traversal
described by Beygelzimer et al. (
2006), which can be
adapted to the generic space tree case.
The rest of this work is devoted to using these concepts
to represent existing dual-tree algorithms in the four
parts described in Section
2.

## Page 4

![Tree Independent Page 4](file:///E:/Research_paper/Implementation/Outlier_research/tirth/research_paper/tree_independent_page_4.png)

Tree-Independent Dual-Tree Algorithms
5. k-Nearest Neighbor Search
k-nearest neighbor search is a well-studied problem
with a plethora of algorithms and results. The prob-
lem can be stated as follows:
Given a query dataset Sq∈ℜ n×d, a reference dataset
Sr∈ℜ m×d, and an integer k : 0 < k < m , for each
point pq∈ Sq, ﬁnd the k nearest neighbors in Sr and
their distances from pq. The list of nearest neighbors
for a point pq can be referred to as Npq and the dis-
tances to nearest neighbors for pq can be referred to
as Dpq . Thus, the k-th nearest neighbor to point pq is
Npq [k] and Dpq [k] =∥pq− Npq [k]∥.
This can be solved using a brute-force approach: com-
pare every possible point combination and store the
k smallest distance results for each pq. However, this
scales poorly – O(nm); hence the importance of fast
algorithms to solve the problem. Many existing al-
gorithms employ tree-based branch-and-bound strate-
gies (
Beygelzimer et al. , 2006; Cover & Hart , 1967;
Friedman et al. , 1977; Fukunaga & Narendra , 1975;
Gray & Moore , 2001; Ram et al. , 2009).
We unify all of these branch-and-bound strategies by
deﬁning methods BaseCase(pq, pr) and Score(Nq,
Nr) for use with a pruning dual-tree traversal.
At the initialization of the tree traversal, the lists Npq
and Dpq are empty lists for each query point pq. After
the traversal is complete, for a query point pq, the
set{Npq [1], ..., Npq [k]} is the ordered set of k nearest
neighbors of the point pq, and each Dpq [i] = ∥pq−
Npq [i]∥. If we assume that Dpq [i] = ∞ if i is greater
than the length of Dpq , we can formulate BaseCase()
as given in Algorithm
21.
With the base case established, only the pruning rule
remains. A valid pruning rule will, for a given query
node Nq and reference node Nr, prune the reference
subtree rooted at Nr if and only if it is known that
there are no points in D p
r that are in the set of k nearest
neighbors of any points in D p
q . Thus, at any point in
the traversal, we can prune the combination ( Nq, Nr)
if and only if dmin(Nq, Nr)≥ B1(Nq), where
B1(Nq) = max
p∈D p
q
Dp[k].
Now, we can describe this bound recursively. This
is important for implementation; a recursive function
1 In practice, k-nearest-neighbors is often run with iden-
tical reference and query sets. In that situation it may be
useful to modify this implementation of BaseCase() so that
a point does not return itself as the nearest neighbor (with
distance 0).
Algorithm 2 k-nearest-neighbors BaseCase()
Input: query point pq, reference point pr, list of k
nearest candidate points Npq and k candidate dis-
tances Dpq (both ordered by ascending distance)
Output: distance d between pq and pr
d←∥ pq− pr∥
if d < D pq [k] and BaseCase(pq, pr) not yet called
then
insert d into ordered list Dpq and truncate list to
length k
insert pr into Npq such that Npq is ordered by
distance and truncate list to length k
return d
can cache previous calculations for large speedups.
B1(Nq) = max
{
max
p∈Pq
Dp[k], max
p∈D p
q ,p̸∈Pq
Dp[k]
}
= max
{
max
p∈Pq
Dp[k], max
Nc∈Cq
{max
p∈D p
c
Dp[k]}
}
= max
{
max
p∈Pq
Dp[k], max
Nc∈Cq
B1(Nc)
}
Suppose we have, at some point in the traversal, two
points p0, p1∈ D p
q for some node Nq, with Dp0[k] =∞
and Dp1 [k] < ∞. This means there exist k points
{p1
r, . . . , pk
r} in Sr such that d(p1, pi
r)≤ Dp1 [k] for i =
{1, . . . , k}. Because p0, p1∈ D p
q , we can apply the tri-
angle inequality to see that d(p0, p1)≤ 2λ(Nq). There-
fore, d(p0, pi
r)≤ Dp1 [k] + 2 λ(Nq) for i ={1, . . . , k}.
Using this observation we can construct an alternate
bound function B2(Nq):
B2(Nq) = min
p∈D p
q
Dp[k] + 2λ(Nq)
which can, like B1(Nq), be rearranged to provide a
recursive deﬁnition. In addition, if p0∈ Pq and p1∈
D p
q , we can bound d(p0, p1) more tightly with ρ(Nq) +
λ(Nq) instead of 2 λ(Nq). These observations yield
B2(Nq) = min
{
min
p∈Pq
(Dp[k] + ρ(Nq) + λ(Nq)),
min
Nc∈Cq
(B2(Nc) + 2(λ(Nq)− λ(Nc))
}
.
Both B1(Nq) and B2(Nr) provide valid pruning rules.
We can combine both to get a tighter pruning rule
by taking the tighter of the two bounds. In addi-
tion, B1(Nq) ≥ B1(Nc) and B2(Nq) ≥ B2(Nc) for
all Nc ∈ Cq. Therefore, we can prune ( Nq, Nr) if
dmin(Nq, Nr)≥ min{B1(Par(Nq)), B2(Par(Nq))}.

## Page 5

![Tree Independent Page 5](file:///E:/Research_paper/Implementation/Outlier_research/tirth/research_paper/tree_independent_page_5.png)

Tree-Independent Dual-Tree Algorithms
Algorithm 3 k-nearest-neighbors Score()
Input: query node Nq, reference node Nr
Output: a score for the node combination
(Nq, Nr), or∞ if the combination should be pruned
if dmin(Nq, Nr) < B (Nq) then
return dmin(Nq, Nr)
return ∞
These observations are combined for a better bound:
B(Nq) = min
{
max
{
max
p∈Pq
Dp[k], max
Nc∈Cq
B(Nc)
}
,
min
p∈Pq
(
Dp[k] + ρ(Nq) + λ(Nq)
)
,
min
Nc∈Cq
(
B(Nc) + 2
(
λ(Nq)− λ(Nc)
))
B(Par(Nq))
}
.
As a result of this bound function being expressed re-
cursively, previous bounds can be cached and used to
calculate the bound B(Nq) quickly. We can use this
to structure Score() as given in Algorithm
3.
Applying the meta-algorithm in Section 2 with
any tree type and any pruning dual-tree traversal
gives a correct implementation of k-nearest neighbor
search. Proving the correctness is straightforward;
ﬁrst, a (non-pruning) dual-tree traversal which uses
BaseCase() as given in Algorithm
2 will give correct
results for any space tree. Then, we already know that
B(Nq) is a bounding function that, at any point in
the traversal, will not prune any subtrees which could
contain better nearest neighbor candidates than the
current candidates. Thus, the true nearest neighbors
for each query point will always be visited, and the
results will be correct.
We now show that this algorithm is a generalization
of the standard kd-tree k-NN search, which uses a
pruning dual-tree depth-ﬁrst traversal. The archety-
pal algorithm for all-nearest neighbor search ( k-nearest
neighbor search with k = 1) given for kd-trees in Alex
Gray’s Ph.D. thesis (
2003) is shown here in Algorithm
4 with converted notation. δnn
q is the bound for a node
Nq and is initialized to ∞; Dpq represents the nearest
distance for a query point pq, and Npq represents the
nearest neighbor for a query point pq. Nq.left repre-
sents the left child of Nq and is deﬁned to be Nq if Nq
has no children; Nq.right is similarly deﬁned.
The structure of the algorithm matches Algorithm 1;
it is a dual-tree depth-ﬁrst recursion. Because this is
Algorithm 4 AllNN(Nq, Nr) (Gray, 2003)
if dmin(Nq, Nr)≥ δnn
q , then return
if Nq is leaf and Nr is leaf then
for each pq∈ Pq, pr∈ Pr do
dqr←∥ pq− pr∥.
if dqr < D pq then Dpq = dqr; Npq = pr
if dqr < δ nn
q then δnn
q ← dqr
AllNN(Nq.left, closer-of( Nr.left, Nr.right))
AllNN(Nq.left, farther-of( Nr.left, Nr.right))
AllNN(Nq.right, closer-of( Nr.left, Nr.right))
AllNN(Nq.right, farther-of( Nr.left, Nr.right))
δnn
q = min(δnn
q , max(δnn
q.left, δnn
q.right))
a depth-ﬁrst recursion, δnn
q =∞ for a node Nq if no
descendants of Nq have been recursed into. Otherwise,
δnn
q is the maximum of Dpq for all pq ∈ D p
q . That
is, δnn
q = B1(Nq). Thus, the comparison in the ﬁrst
line of Algorithm 4 is equivalent to Algorithm 3 with
B1(Nq) instead of B(Nq).
The ﬁrst two lines of the inside of the for each loop
(the base case) are equivalent to Algorithm 2 with k =
1. kd-trees only hold points in leaves; therefore, the
base case is called for all combinations of points in
each node combination, identically to the depth-ﬁrst
traverser (Algorithm
1).
A kd-tree is a space tree and the dual depth-ﬁrst re-
cursion is a pruning dual-tree traversal. Also, we
showed the equivalency of the pruning rule (that is,
the Score() function) and the equivalency of the base
case. So, it is clear that Algorithm
4 is produced using
our meta-algorithm with these parameters. In addi-
tion, because B(Nq) is always less than B1(Nq), Al-
gorithm
3 provides a tighter bound than the pruning
rule in Algorithm 4.
This algorithm is also a generalization of the standard
cover tree k-NN search (
Beygelzimer et al. , 2006).
The cover tree search is a pruning dual-tree traver-
sal where the query tree is traversed depth-ﬁrst while
the reference tree is simultaneously traversed breadth-
ﬁrst. The pruning rule (after simple adaptation to
the k-nearest-neighbor search problem instead of the
nearest-neighbor search problem) is equivalent to
dmin(Nq, Nr)≥ Dpq [k] + λ(Nq)
where pq is the point contained in Nq (remember, each
node of a cover tree contains one point). This is equiva-
lent to B2(Nq) because ρ(Nq) = 0 for cover trees. The
transformation from the algorithm given by Beygelz-
imer et al. (
2006) to our representation is made clear
in Appendix A (supplementary material) and in the
k-nearest neighbor search implementation of the C++

## Page 6

![Tree Independent Page 6](file:///E:/Research_paper/Implementation/Outlier_research/tirth/research_paper/tree_independent_page_6.png)

Tree-Independent Dual-Tree Algorithms
library MLPACK ( Curtin et al. , 2011); this is imple-
mented in terms of our meta-algorithm.
Speciﬁc algorithms for ball trees, metric trees, VP
trees, octrees, and other space trees are trivial to cre-
ate using the BaseCase() and Score() implementa-
tion given here (and in MLPACK). Note also that this
implementation will work in any metric space.
An extension to k-furthest neighbor search is straight-
forward. The bound function must be ‘inverted’ by
changing ‘max’ to ‘min’ (and vice versa); in addition,
the distances Dpq [i] must be initialized to 0 instead of
∞, and the lists D and N must be sorted by descend-
ing distance instead of ascending distance. Lastly, the
comparison d < D pq [k] must be changed to d > D pq [k].
With these simple changes, we have solved an entirely
diﬀerent problem using our meta-algorithm with very
little eﬀort. A k-furthest neighbor search using our
meta-algorithm for both kd-trees and cover trees is
also available in MLPACK.
6. Range Search
Range search is another popular neighbor searching
problem related to k-nearest neighbor search. In addi-
tion to being a fairly standard machine learning task,
it has numerous uses in applications such as databases
and geographic information systems (GIS). A treatise
on the history of the problem and solutions is given by
Agarwal & Erickson (
1999). The problem is:
Given query and reference datasets Sq, Sr and a range
[δ1, δ2], for each point pq ∈ Sq, ﬁnd all points in Sr
such that δ1 ≤ ∥pq− pr∥ ≤δ2. As with k-nearest
neighbor search, refer to the list of neighbors for each
query point pq as Npq and the corresponding distances
as Dpq . These lists are not sorted in any particular
order, and at initialization time, they are empty.
In diﬀerent settings, the problem of range search may
not be stated identically; however, our results are eas-
ily adaptable. A BaseCase() implementation is given
in Algorithm
5, and a Score() implementation is given
in Algorithm 6. The only bounds to consider are
[δ1, δ2], so no complex bound handling is necessary.
While range search is sometimes mentioned in the con-
text of dual-tree algorithms (
Gray & Moore , 2001),
the focus is usually on k-nearest neighbor search.
As a result, we cannot ﬁnd any explicitly published
dual-tree algorithms to generalize; however, a single-
tree algorithm was proposed by Bentley and Fried-
man (
1979). Thus, the BaseCase() and Score() pro-
posed here can be used with our meta-algorithm to
produce entirely novel range search implementations;
MLPACK has kd-tree and cover tree implementations.
Algorithm 5 Range search BaseCase().
Input: query point pq, reference point pr, neighbor
list Npq , distance list Dpq
Output: distance d between pq and pr
d←∥ pq− pr∥
if δ1≤ d≤ δ2 and BaseCase(pq, pr) not yet called
then
Npq← Npq∪{ pr}
Dpq← Dpq∪{ d}
return d
Algorithm 6 Range search Score().
Input: query node Nq, reference node Nr
Output: a score for ( Nq, Nr), or ∞ if the combi-
nation should be pruned
if δ1≤ dmin(Nq, Nr)≤ δ2 then
return dmin(Nq, Nr)
return ∞
7. Bor ˚ uvka’s Algorithm
Finding a Euclidean minimum spanning tree has
been a relevant problem since Bor˚ uvka’s algorithm
was proposed in 1926. Recently, a dual-tree version
of Bor˚ uvka’s algorithm was developed (
March et al. ,
2010) for kd-trees and cover trees. We unify these two
algorithms and generalize to other types of space tree
by formulating BaseCase() and Score() functions.
For a dataset Sr∈ℜ N ×D, Bor˚ uvka’s algorithm con-
nects each point to its nearest neighbor, giving many
‘components’. For each component c, the nearest
point in Sr to any point of c that is not part of
c is found. The points are connected, combining
those components. This process repeats until only one
component—the minimum spanning tree—remains.
During the algorithm, we maintain a list F made up
of i components Fi :{Ei, Vi} where Ei is the list of
edges and Vi is the list of vertices in the component
Fi (these are points in Sr). Each point in Sr belongs
to only one Fi. At initialization, |F| =|Sr| and Fi =
{∅,{pi}} for i ={1, . . . ,|Sr|}, where pi is the i’th point
in Sr. For p∈ Sr we deﬁne F (p) = Fi if Fi is the
component containing p. During the algorithm, we
maintain N (Fi) as the candidate nearest neighbor of
component Fi and pc(Fi) as the point in component
Fi nearest to N (Fi). Then, D(Fi) =∥pc(Fi)−N (Fi)∥.
Remember that F (N (Fi))̸= Fi.
To run Bor˚ uvka’s algorithm with a space treeTr built
on the set of points Sr, a pruning dual-tree traversal is
run with BaseCase() as Algorithm
7, Score() as Al-
gorithm 8, Tr as both of the trees, and F as initialized

## Page 7

![Tree Independent Page 7](file:///E:/Research_paper/Implementation/Outlier_research/tirth/research_paper/tree_independent_page_7.png)

Tree-Independent Dual-Tree Algorithms
Algorithm 7 Bor˚ uvka’s algorithmBaseCase().
Input: query point pq, reference point pr, nearest
candidate point N (F (pq)) and distance D(F (pq))
Output: distance d between pq and pr
if pq = pr then
return 0
if F (pq)̸= F (pr) and∥pq− pr∥ < D (F (pq)) then
D(F (pq))←∥ pq− pr∥
N (F (pq))← pr; pc(F (pq))← pq
return ∥pq− pr∥
Algorithm 8 Bor˚ uvka’s algorithmScore().
Input: query node Nq, reference node Nr
Output: a score for the node combination
(Nq, Nr), or∞ if the combination should be pruned
if dmin(Nq, Nr) < B (Nq) then
if F (pq) = F (pr)∀pq∈ D p
q , pr∈ D p
r then
return ∞
return dmin(Nq, Nr)
return ∞
before. Note that Score() uses B(Nq) from Section 5
with k = 1. Upon traversal completion, we have a list
N (Fi) of nearest neighbors of each component Fi. The
edge ( N (Fi), pc(Fi)) is added to Fi for each Fi. Then,
any components in F with shared edges are merged
into a new list F ′ where|F ′| <|F|. The pruning dual-
tree traversal is then run again with F = F ′ and the
traversal-merge process repeats until |F| = 1. When
|F| = 1, then F1 is the minimum spanning tree of Sr.
To prove the correctness of the meta-algorithm, see
Theorem 4.1 in March et al. (
2010). That proof can
be adapted from kd-trees to general space trees. Our
representation is a generalization of their algorithms;
our meta-algorithm to produces their kd-tree and cover
tree implementations with a tighter distance bound
B(Nq). Our meta-algorithm produces a provably cor-
rect dual-tree algorithm with any type of space tree.
8. Kernel Density Estimation
Much work has been produced regarding the use
of dual-tree algorithms for kernel density estimation
(KDE), including by Gray & Moore (
2001; 2003b) and
later by Lee et al. ( 2006; 2008). KDE is an important
machine learning problem with a vast range of applica-
tions, such as signal processing to econometrics. The
problem is, given query and reference sets Sq, Sr, to es-
timate a probability density fq at each point pq∈ Sq
using each point pr ∈ Sr and a kernel function Kh.
The exact probability density at a point pq is the sum
of K(∥pq− pr∥) for all pr∈ Sr.
In general, the kernel function is some zero-centered
probability density function, such as a Gaussian. This
means that when ∥pq− pr∥ is very large, the contri-
bution of K to fq is very small. Therefore, we can
approximate small values using a dual-tree algorithm
to avoid unnecessary computation; this is the idea set
forth by Gray & Moore (
2001). Because K is a func-
tion which is decreasing with distance, the maximum
diﬀerence between K values for a given combination
(Nq, Nr) can be bounded above with
BK(Nq, Nr) = K(dmin(Nq, Nr))− K(dmax(Nq, Nr)).
The algorithm takes a parameter ǫ; when BK(Nq, Nr)
is less than ǫ/|Sr|, the kernel values are approximated
using the kernel value of the centroid Cr of the refer-
ence node. The division by |Sr| ensures that the total
approximation error is bounded above by ǫ. The base
case on pq and pr merely needs to add K(∥pq− pr∥) to
the existing density estimate fq. When the algorithm
is initialized, fq = 0 for all query points. BaseCase()
is Algorithm
10 and Score() is Algorithm 9.
Again we emphasize the ﬂexibility of our meta-
algorithm. To our knowledge cover trees, octrees, and
ball trees have never been used to perform KDE in
this manner. Our meta-algorithm can produce these
implementations with ease.
9. Discussions
We have now shown ﬁve separate algorithms for which
we have taken existing dual-tree algorithms and con-
structed a BaseCase() and Score() function that can
be used with any space tree and any dual-tree traver-
sal. Single-tree extensions of these four methods are
straightforward simpliﬁcations.
Algorithm 9 KDE Score(Nq, Nr).
Input: query node Nq, reference node Nr
Output: a score for ( Nq, Nr) or∞ if the combina-
tion should be pruned
if BK(Nq, Nr)≥ ǫ
|Sr| then
for each pq∈ D p
q do
fq← fq +|D p
r|K(∥pq− Cr∥)
return ∞
return dmin(Nq, Nr)
Algorithm 10 KDE BaseCase(pq, pr).
Input: query point pq, reference point pr, density
estimate fq
Output: distance between pq and pr
if BaseCase(pq, pr) already called then return
fq← fq + Kh(∥pq− pr∥)
return ∥pq− pr∥

## Page 8

Tree-Independent Dual-Tree Algorithms
This modular way of viewing tree-based algorithms
has several useful immediate applications. The ﬁrst
is implementation. Given a tree implementation and
a dual-tree traversal implementation, all that is re-
quired is BaseCase() and Score() functions. Thus,
code reuse can be maximized, and new algorithms can
be implemented simply by writing two new functions.
More importantly, the code is now modular. MLPACK
(
Curtin et al. , 2011), written in C++, uses templates
for this. One example is the DualTreeBoruvka class,
which implements the meta-algorithm discussed in
Section
7, and has the following arguments:
template<typename MetricType,
typename TreeType,
typename TraversalType>
class DualTreeBoruvka;
This means that any class satisfying the constraints
of the TreeType template parameter can be de-
signed without any consideration or knowledge of
the DualTreeBoruvka class or of the TraversalType
class; it is entirely independent . Then, assuming a
TreeType and TraversalType without bugs, the dual-
tree Bor˚ uvka’s algorithm is guaranteed to work. An
immediate example of the advantage of this is that
cover trees were implemented for MLPACK for use
with k-nearest neighbor search. This cover tree imple-
mentation could, without any additional work, be used
with DualTreeBoruvka—which was never an intended
goal during the cover tree implementation but still a
particularly valuable result!
Of course, the utility of these abstractions are not lim-
ited implementation details. Each of the papers cited
in the previous sections describe algorithms in terms
of one speciﬁc tree structure. March et al. (
2010)
discuss implementations of Bor˚ uvka’s Algorithm on
both kd-trees and cover trees and give algorithms for
both. Each algorithm given is quite diﬀerent and it
is not easy to see their similarities. Using our meta-
algorithm, any of these tree-based algorithms can be
expressed with less eﬀort—especially for more complex
trees like the cover tree—and in a more general sense.
In addition, correctness proofs for our algorithms tend
to be quite simple. The proofs for each algorithm here
can be given in two simple sub-proofs: (1) prove the
correctness of BaseCase() when no prunes are made,
and (2) prove that Score() does not prune any sub-
trees which the correctness of the results depends on.
The logical split of base case, pruning rule, tree type,
and traversal can also be advantageous. A strong ex-
ample of this is the function B(Nq) devised in Section
5, which is a novel, tighter bound. When not consider-
ing a particular tree, the path to a superior algorithm
can often be simpler (as in that case).
9.1. Parallelism
Nowhere in this paper has parallelism been discussed
in any detail. In fact, all of the given algorithms seem
to be suited to serial implementation. However, the
pruning dual-tree traversal is entirely separate from
the rest of the dual-tree algorithm; therefore, a par-
allel pruning dual-tree traversal can be used without
modifying the rest of the algorithm.
For instance, consider k-nearest neighbor search. Most
large-scale parallel implementations of k-NN do not
use space trees but instead techniques like LSH for
fast (but inexact) search. To our knowledge, no freely
available software exists that implements distributed
dual-tree k-nearest neighbor search.
As a simple (and not necessarily eﬃcient) proof-of-
concept idea for a distributed traversal, suppose we
have t2 machines and a “master” machine for some
t > 0. Then, for a query tree Tq and a reference tree
Tr, we can split Tq into t subtrees and one “master
tree” Tqm. The reference tree Tr is split the same
way. Each possible combination of query and reference
subtrees is stored on one of the t2 machines, and the
master trees are stored on the master machine. The
lists D and N can be stored on the master machine
and can be updated or queried by other machines.
The traversal starts at the roots of the query tree
and reference tree and proceeds serially on the mas-
ter. When a combination in two subtrees is reached,
Score() and BaseCase() are performed on the ma-
chine containing those two subtrees and that subtree
traversal continues in parallel. This idea satisﬁes the
conditions of a pruning dual-tree traversal; thus, we
can use it to make any dual-tree algorithm parallel.
Recently, a distributed dual-tree algorithm was devel-
oped for kernel summation (
Lee et al. , 2012); this work
could be adapted to a generalized distributed pruning
dual-tree traversal for use with our meta-algorithm.
10. Conclusion
We have proposed a tree-independent representation
of dual-tree algorithms and a meta-algorithm which
can be used to create these algorithms. A dual-tree
algorithm is represented as four parts: a space tree,
a pruning dual-tree traversal, a BaseCase() function,
and a Score() function. We applied this representa-
tion to generalize and extend ﬁve example dual-tree
algorithms to diﬀerent types of trees and traversals.
During this process, we also devised a novel bound for
k-nearest neighbor search that is tighter than existing
bounds. Importantly, this abstraction can be applied
to help approach the problem of parallel dual-tree al-
gorithms, which currently is not well researched.

## Page 9

Tree-Independent Dual-Tree Algorithms
References
Agarwal, Pankaj K, Erickson, Jeﬀ, et al. Geomet-
ric range searching and its relatives. Contemporary
Mathematics, 223:1–56, 1999.
Bentley, J.L. Multidimensional binary search trees
used for associative searching. Communications of
the ACM , 18(9):509–517, 1975.
Bentley, Jon Louis and Friedman, Jerome H. Data
structures for range searching. ACM Computing
Surveys (CSUR) , 11(4):397–409, 1979.
Beygelzimer, A., Kakade, S., and Langford, J. Cover
trees for nearest neighbor. In Proceedings of the
23rd International Conference on Machine Learning
(ICML ’06), volume 23, pp. 97, 2006.
Cover, T. and Hart, P. Nearest neighbor pattern clas-
siﬁcation. Information Theory, IEEE Transactions
on, 13(1):21–27, 1967.
Curtin, Ryan R., Cline, James R., Slagle, Neil P.,
Amidon, Matthew L., and Gray, Alexander G. ML-
PACK: A Scalable C++ Machine Learning Library.
In BigLearning: Algorithms, Systems, and Tools for
Learning at Scale , 2011.
Friedman, J.H., Bentley, J.L., and Finkel, R.A. An
algorithm for ﬁnding best matches in logarithmic
expected time. ACM Transactions on Mathematical
Software (TOMS) , 3(3):209–226, 1977.
Fukunaga, K. and Narendra, P.M. A branch and
bound algorithm for computing k-nearest neighbors.
Computers, IEEE Transactions on , 100(7):750–753,
1975.
Gray, A. and Moore, A. Rapid evaluation of multiple
density models. In Advances in Neural Information
Processing Systems 16 (NIPS 2003) , volume 2003 of
NIPS ’03, 2003a.
Gray, A.G. Bringing Tractability to Generalized N-
Body Problems in Statistical and Scientiﬁc Com-
putation. PhD thesis, Carnegie Mellon University,
2003.
Gray, Alexander G. and Moore, Andrew W. ‘N-Body’
problems in Statistical Learning. In Advances in
Neural Information Processing Systems 14 (NIPS
2001), volume 4, pp. 521–527. Citeseer, 2001. URL
http://citeseerx.ist.psu.edu/viewdoc/summary?doi=10.1.1.28.7138.
Gray, Alexander G. and Moore, Andrew W. Nonpara-
metric density estimation: Toward computational
tractability. In SIAM International Conference on
Data Mining (SDM) . Citeseer, 2003b.
Holmes, Michael P., Gray, Alexander G., and Isbell Jr.,
Charles L. Quic-svd: Fast svd using cosine trees.
Advances in Neural Information Processing Systems
(NIPS), 21, 2008.
Lee, Dongryeol and Gray, Alexander. Faster gaussian
summation: Theory and experiment. In In Pro-
ceedings of the Twenty-second Conference on Un-
certainty in Artiﬁcial Intelligence (UAI) , 2006.
Lee, Dongryeol and Gray, Alexander. Fast high-
dimensional kernel summations using the monte
carlo multipole method. Advances in Neural Infor-
mation Processing Systems (NIPS) , 21, 2008.
Lee, Dongryeol, Gray, Alexander, and Moore, An-
drew. Dual-tree fast gauss transforms. In Weiss,
Y., Sch¨ olkopf, B., and Platt, J. (eds.), Advances in
Neural Information Processing Systems 18 , pp. 747–
754. MIT Press, Cambridge, MA, 2006.
Lee, Dongryeol, Vuduc, Richard, and Gray, Alexan-
der G. A distributed kernel summation framework
for general-dimension machine learning. In SIAM
International Conference on Data Mining , volume
2012, pp. 5, 2012.
March, W.B., Connolly, A.J., and Gray, A.G. Fast al-
gorithms for comprehensive n-point correlation esti-
mates. In Proceedings of the 18th ACM SIGKDD in-
ternational conference on Knowledge discovery and
data mining , pp. 1478–1486. ACM, 2012.
March, William B., Ram, Parikshit, and Gray, Alexan-
der G. Fast Euclidean minimum spanning tree: al-
gorithm, analysis, and applications. In Proceedings
of the 16th ACM SIGKDD International Conference
on Knowledge Discovery and Data Mining , KDD
’10, pp. 603–612, 2010.
Ram, P., Lee, D., March, W., and Gray, A. Linear-
time algorithms for pairwise statistical problems.
Advances in Neural Information Processing Systems
22 (NIPS 2009) , 23, 2009.
Wang, P., Lee, D., Gray, A., and Rehg, J. Fast mean
shift with accurate and stable convergence. In Work-
shop on Artiﬁcial Intelligence and Statistics (AIS-
TATS), 2007.
