# An Algorithm for Finding Best Matches in Logarithmic Expected Time

**Authors:** Jerome H. Friedman, Jon Louis Bentley, Raphael Ari Finkel  
**Affiliation:** Stanford Linear Accelerator Center, University of North Carolina at Chapel Hill, Stanford University  
**Publication:** ACM Transactions on Mathematical Software (TOMS), Vol. 3, No. 3, pages 209–226 (September 1977)  
**DOI:** 10.1145/355744.355745  

---

## Table of Contents
- [An Algorithm for Finding Best Matches in Logarithmic Expected Time](#an-algorithm-for-finding-best-matches-in-logarithmic-expected-time)
  - [Table of Contents](#table-of-contents)
  - [1. The Best Match or Nearest Neighbor Problem](#1-the-best-match-or-nearest-neighbor-problem)
  - [2. Structures Used for Associative Searching](#2-structures-used-for-associative-searching)
  - [3. Definition of the k-d Tree](#3-definition-of-the-k-d-tree)
  - [4. The Search Algorithm](#4-the-search-algorithm)
  - [5. The Optimized k-d Tree](#5-the-optimized-k-d-tree)
  - [6. Analysis of Performance](#6-analysis-of-performance)
  - [7. Dissimilarity Measures](#7-dissimilarity-measures)
  - [I](#i)
  - [8. Simulation Results](#8-simulation-results)
  - [~ \\9 /](#-9-)
    - [8.2. Number of Best Matches](#82-number-of-best-matches)
    - [8.2. Number of Best Matches](#82-number-of-best-matches-1)
  - [9. Implementation](#9-implementation)
  - [4](#4)
  - [2](#2)
  - [10. Comparison with Other Methods](#10-comparison-with-other-methods)
- [I000 m](#i000-m)
  - [11. Implementation on Secondary Storage](#11-implementation-on-secondary-storage)
  - [Appendix I](#appendix-i)
  - [Appendix I](#appendix-i-1)
    - [Acknowledgment](#acknowledgment)
  - [References](#references)

---

An Algorithm fQr Finding Best 
in Logarithmic Expected Time

Stanford Linear Accelerator Center

JON LOUIS BENTLEY

University of North Carolina at Chapel Hill

and

RAPHAEL ARI FINKEL

Stanford University

Matches

An algorithm and data structure are presented for searching a file containing N records, ea
described by k real valued keys, for the m closest matches or nearest neighbors to a giv
query record. The computation required to organize the file is proportional to kN log N. T
expected number of records examined in each search is independent of the file size. The e
pected computation to perform each search is proportional to log N. Empirical evidence su
gests that, except for very small files, this algorithm is considerably faster than other method

Key Words and Phrases. best matches, nearest neighbors, file searching, computation
geometry, associative searching, search trees, multidimensional searching 
CR Categories: 3.74, 4.34, 5.25


## 1. The Best Match or Nearest Neighbor Problem

The best match or nearest neighbor problem applies to data files that store recor
with several real valued keys or attributes. The problem is to find those recor
in the file most similar to a query record according to some dissimilarity or distan
measure. Formally, given a file of N records (each of which is described by lc re
valued attributes) and a dissimilarity measure D, find the m records closest to
query record (possibly not in the file) with specified attribute values. 
A data file, for example, might contain information on all cities with post offic
Associated with each city is its longitude and latitude. If a letter is addressed 
a town without a post office, the closest town that has a post office might be chos
as the destination.

Copyright O 1977, Association for Computing Machinery, Inc. General permission to repu
lish, but not for profit, all or part of this material is granted provided that ACM's copyrig
notice is given and that reference is made to the publication, to its date of issue, and to t
fact that reprinting privileges were granted by permission of the Association for Computi
Machinery. 
This work was supported in part by the U.S. Energy Research and Development Administr
tion under Contract E(043)515. 
Authors' addresses : J.H. Frmdman, Stanford Linear Accelerator Center, Stanford Universi
Stanford, CA 94305; J L. Bentley, Department of Computer Science, University of Nor
Carohna at Chapel Hill, Chapel Hill, N C 27514; R.A. Fmkel, Department of Computer Scien
Stanford University, Stanford, CA 94305.

ACYL Transactions on Mathematical Software, Vol. 3, No 3, September 1977, Pages 209-2

210 
• 
J.H. Friedman, J. L. Bentley, and R. A. Finkel

The solution to this problem is of use in many applications. Information retrieval 
might involve searching a catalog for those items most similar to a given query 
item; each item in the file would be cataloged by numerical attributes that describe 
its characteristics. Classification decisions can be made by selecting prototype 
features from each category and finding which of these prototypes is closest to the 
record to be classified. Multivariate density estimation can be performed by calculating the volume about a given point containing the closest m neighbors.


## 2. Structures Used for Associative Searching

One straightforward technique for solving the best match or nearest neighbor problem is the cell method. The It-dimensional key space is divided into small identically 
sized cells. A spiral search of the cells from any query record will find the best 
matches of that record. Although this procedure minimizes the number of records 
examined, it is extremely costly in space and time, especially when the dimensionality of the space is large. 
Burkhard and Keller [2] and later Fukunaga and Narendra [6] described heuristic 
strategies based on clustering techniques. These strategies use the triangle inequality to eliminate some of the records from consideration while searching the 
file. Although no calculations of expected performance are presented, simulation 
experiments indicate that these techniques permit a substantial fraction of the 
records to be eliminated from consideration. 
Friedman et al. [4] describe another strategy for solving the nearest neighbor 
problem. It involves forming a projection of the records onto one or more keys, 
keeping a linear list on those keys, and searching only those records that match 
closely enough on one of the keys. The method is applicable to a wide variety of 
dissimilarity measures and does not require that they satisfy the triangle inequality. 
They were able to show that the expected computation required to search the file 
with this method is proportional to kmVkN ~-~tk. 
Rivest [10] shows the "optimality of an algorithm due to Elias which deals with 
binary keys. That is, each key takes on only two values; the distance function 
applied is the Hamming distance. 
Shamos [11] employs the Voroni diagram (a general structure for searching the 
plane) to the best match problem for the special case of two keys per record (two 
dimensions) and Euclidean distance measure. He presents two algorithms. One 
can search for best matches in worst case O[(log N) 2] time after a file organization 
that requires storage proportional to N and computation proportional to N log N. 
The other algorithm can perform the search in worst case O[log N] time after a 
file organization that requires both storage and computation proportional to N 2. 
Unfortunately these methods have not yet been generalized to higher dimensionalities or more general dissimilarity measures. 
Finkel and Bentley [3] describe a tree structure, called the quad tree, for the storage of composite keys. It is a generalization of the binary tree for storing data on 
single keys. Bentley [1] develops a different generalization of the same one-dimensional structure; it is termed the k-d tree. Bentley suggests that k-d trees could be 
applied to the best match problem. 
This paper introduces an optimized k-d tree algorithm for the problem of finding

ACM TransacLlons on Mathematmal Software, ¥ol 3, No 3, September 1977.

best matches. This data structure is very effective in partitioning the records in 
the file so that the average number of record examinations ~ involved in searching 
the file for best matches is quite small. This method can be applied with a wide 
variety of dissimilarity measures and does not require that they obey the triangle 
inequality. The storage required for file organization is proportional to N, while 
computation is proportional to kN log N. For large files, the expected number of 
record examinations required for the search is shown to be independent of the tile 
size, N. The time spent in descending the tree during the search is proportional 
to log N, so that the expected time required to search for best matches with this 
method is proportional to log N.


## 3. Definition of the k-d Tree

The k-d tree is a generaIization of the simple binary tree used for sorting and searching. The k-d tree is a binary tree in which each node represents a subtile of the 
records in the file and a partitioning of that subtile. The root of the tree represents 
the entire file. Each nonterminal node has two sons or successor nodes. These successor nodes represent the two subfiles defined by the partitioning. The terminal 
nodes represent mutually exclusive small subsets of the data records, which collectively form a partition of the record space. These terminal subsets of records 
are called buckets. 
In the case of one-dimensional searching, a record is represented by a single 
key and a partition is defined by some value of that key. All records in a subtile 
with key values less than or equal to the partition value belong to the left son, 
while those with a larger value belong to the right son. The key variable thus becomes a discriminator for assigning records to the two subffies. 
In k dimensions, a record is represented by k keys. Any one of these can serve 
as the discriminator for partitioning the subtile represented by a particular node 
in the tree; that is, the discriminating key number can range from 1 to k. The 
original k-d tree proposed by Bentley [1] chooses the discriminator for each node 
on the basis of its level in the tree; the discriminator for each level is obtained by 
cycling through the keys in order. That is, D = L mod k -t- 1, where D is the discriminating key number for level L and the root node is defined to be at level zero. 
The partition values are chosen to be random key values in each particular subtile. 
This paper deals with choosing both the discriminator and partition value for 
each subtile, as well as the bucket size, to minimize the expected cost of searching 
for nearest neighbors. This process yields what is termed an optimized k-d tree.


## 4. The Search Algorithm

The k-d tree data structure provides an efficient mechanism for examining only 
those records closest to the query record, thereby greatly reducing the computation 
required to find the best matches. 
The search algorithm is most easily described as a recursive procedure. The argu-

1 A record examination involves fetching the record keys from memory, ealeulating the dissimilarity to the query record, comparing it with the dissimilarity to the ruth closest record so 
far encountered, and, if necessary, updating the list of m closest records.

212 
• 
J.H. Friedman, J. L. Bentley, and R. A. Finkel

ment to the procedure is the node under investigation. The first invocation passes 
the root of the tree as this argument. The domain of that node is available as a 
global array, that is, the geometric boundaries that delimit the subtile represented 
by the node. The domain of the root node is defined to be plus and minus infinity 
on all keys. These geometric boundaries are determined by the partitions defined 
at the nodes above it in the tree. At each node, the partition not only divides the 
current subtile, but it also defines a lower or an upper limit on the value of the 
discriminator key for each record in the two new subfiles. The accrual of these 
limits in the ancestors of any node defines a cell in the multidimensional recordkey space containing its subtile. The volume of this cell is smaller for subfiles defined by nodes deeper in the tree. If the node under investigation is terminal, then 
all the records in the bucket are examined. A list of the m closest records so far 
encountered and their dissimilarity to the query record is always maintained as a 
priority queue during the search. Whenever a record is examined and found to 
be closer than the most distant member of this list, the list is updated. If the node 
under investigation is not terminal, the recursive procedure is called for the node 
representing the subtile on the same side of the partition as the query record. 
When control returns, a test is made to determine if it is necessary to consider the 
records on the side of the partition opposite the query record. It is necessary to 
consider that subtile only if the geometric boundaries delimiting those records 
overlap the ball centered at the query record with radius equal to the dissimilarity 
to the ruth closest record so far encountered. This is referred to as the "boundsoverlap-ball" test. If the bounds-overlap-ball test fails, then none of the records 
on the opposite side of the partition can be among the m records closest to the 
query record. If the bounds do overlap the ball, then the records of that subtree 
must be considered and the procedure is called recursively for the node representing that subtile. A "ball-within-bounds" test is made before returning to determine 
if it is necessary to continue the search. This test determines whether the ball is 
entirely within the geometric domain of the node. If so, the current list of m best 
matches is correct for the entire file and no more records need be examined. The 
bounds-overlap-ball and ball-within-bounds tests are described in Appendix I. 
Appendix II contains a detailed description of the complete search algorithm using 
an algorithmic notation.


## 5. The Optimized k-d Tree

The goal of the optimization is to minimize the expected number of records examined 
with the search algorithm. The parameters to be adjusted are the discriminating 
key number and partition value at each nonterminal node and the number of 
records contained in each terminal bucket.

The solution to the optimization will in general depend upon the distribution of 
query records in the record key space. Usually one has no knowledge of this distribution in advance of the queries. Thus we seek a procedure that is independent of 
the distribution of queries and only uses information contained in the tile records. 
Such a procedure will be seen to be good for all possible query distributions but will 
not be optimal for any particular one.

A second restriction is that the solution values for discriminating key number and

An Algorithm for Finding Best Matches 
• 
213

partition value at any particular node depend only on the subtile represented by 
that node. This restriction is necessary so that we can define the k-d tree recursively, 
avoiding a general binary tree optimization. Such an optimization is known to be 
NP-complete [7] and thus very likely of nonpolynomial time complexity. 
Under these two restrictions, we can provide a prescription for choosing the 
discriminating key and partition value at each nonterminal node. The information 
provided to the search algorithm by the partitioning is the location of the partition 
and the identities of those records that lie on either side. It is well known that 
information provided to a binary choice is maximal when the two alternatives 
were equally likely. Thus each record should have had equal probability of being 
on either side of the partition. This criterion dictates that we locate the partition 
at the median of the marginal distribution of key values, irrespective of which key 
is chosen for the discriminator. 
The search algorithm can exclude searching the subtile on the side of the partition opposite the query record if the partition does not intersect the current m-nearest-neighbor ball, that is, if the distance to the partition is greater than the radius 
of the ball. By definition the radius is the same along all key coordinates. Thus 
the probability of the partition intersecting the ball is least (averaged over all 
possible query locations) for that key which exhibited the greatest spread or range 
in values before the partitioning. 
The prescription for optimizing the lc-d tree, then, is to choose at every nonterminal node the key with the largest spread in values as the discriminator and to choose 
the median of the discriminator key values as the partition. The optimum number 
of records for each terminal bucket is developed in the next section on analysis of 
performance. Appendix III presents an algorithm that builds an optimized lc-d 
tree according to this prescription.


## 6. Analysis of Performance

The storage required for tile organization is proportional to the file size N. The 
discriminating key number and partition value must be stored for each nonterminal 
node of the k-d tree. 2 The number of nonterminal nodes is IN~b1 - 
1 where b is 
the number of records in each terminal bucket. 
The computation required to build the k-d tree is easily derived. At each level 
of the tree, the entire set of key values must be scanned. This requires computation proportional to kN. The depth of the tree is log N; so the total computation 
to build the tree is proportional to kN log N. [Here we are solving the recurrence 
relation T~ = 2T~12 -t- kN, which is well known to have the solution TN = O(kN 
log N).] 
The expected time performance of the search is not so easily derived. It is most 
easily discussed in a geometric framework. Let X~ = [X~(1), X~(2),..., X~(k)] 
represent the set of key values for the zth record in the file. If the value of each 
key is plotted along a coordinate axis, then the set of key values for a record represents a point in a coordinate space of k dimensions. The entire tile is a collection of

Since the k-d tree is a complete binary tree, it xs not necessary to store pointers to the sons 
of each nonterminal node [8]

214 
• 
J.H. Friedman, J. L. Bentley, and R. A. Finkel

such points in k-dimensional coordinate space. The query record can similarly be 
represented as a point Xq in this space. The best match problem is then to find the 
m points closest to the query point in this space by the given dissimilarity measure. 
The performance of the algorithm may depend upon the total number of records 
in the file N, the dimensionality (number of keys) k, the number of nearest neighbors sought m, the number of records in the terminal buckets b, the dissimilarity 
measure D(X, Y) employed, and the distribution p(X) of the file records in the 
record key space. 
Let S~(Xq) be the smallest ball in the coordinate space centered at Xq that 
exactly contains the m points closest to Xq. That is,

Sm(Xq) -- {X ] D(X, Xq) _< D(Xq, Xm)}, 
(1)

where Xm is the ruth nearest neighbor to Xq. The volume vm(Xq) of this region is

v°,(x~) = f 
dX, 
(2) 
J8 m(Xq)

and the probability content of this region um(Xq) is defined as

um(x ) - f 
p(x) dX, 
with 
0 _< um(Xq) _< 1. 
(3) 
4~ m(Xq)

It can be shown [5] that the probability distribution of u~(Xq) follows a beta distribution B(m, N) ; that is,

p(um) = [N/(m - 1)!(N - m)!][u~]~-l[1 - u~] ~-m 
(4)

independently of the probability density function of the points p(X) or the dissimilarity measure D(X, Y). The expected value of this distribution is

E[um] -- 
ump[um] du,~ = m/(N + 1). 
(5)

These results state that any compact volume enclosing exactly m points has probability content m/(N -t- 1) on the average. 
To proceed further, we assume that the file size N is large enough that S,~(Xq) 
is small and thus the probability distribution p(X) is approximately eonstant 
within the region S~(Xq). In this ease, we can approximate eq. (3) by

u,,(Xq) ~ p(Xq)v~(Xq), 
(6) 
and from eq. (5)

E[v~(Xq)] --~ [m/(N + 1)][1/p(Xq)]. 
(7)

Here p(Xq) is the probability density averaged over the small region Sm(Xq). 
Note that it can never be zero. 
Consider now the effect of the optimized k-d tree partitioning algorithm described 
in the previous section. Choosing the median insures that each bucket will contain 
very nearly b records, where b is the maximum bucket size. Choosing the key with 
the largest spread in values at each node ensures that the geometric shape of these 
buckets will be reasonably compact. In fact the expected shape of these buckets is 
hypercubical with edge length equal to the kth root of the volume of the space

ACM Tran~aetlons on Mathematical Software, Vol 3, No 3, September 1977.

An Algorithm for Finding Best Matches 
• 
215

occupied by the bucket. The edges are parallel to the coordinate axes. The effect 
of the optimized k-d tree partitioning, then, is to divide the coordinate space into 
approximately hypercubical subregions, each containing very nearly the same 
number of records. From eq. (7) we have that the expected volume of such a bucket 
is 
E[vb(Xb)] ~ [b/(N + 1)](1/~(Xb)] 
(8)

where Xb is a point that locates the bucket in the coordinate space. 
Consider now the smallest k-dimensional hypercube with edges parallel to the 
coordinate axes that completely contains the region S~(Xq). The volume of this 
hypercube V~(Xq) is proportional to v~(Xq), with proportionality constant G(k), 
depending on the dissimilarity measure and the dimensionality [9]. That is,

V~(Xq) 
= G(k)vm(Xq), 
(9a)

E[V~(Xq)] = [m/(N + 1)]G(k)/p(Xq). 
(9b)

In order to calculate the average number of buckets examined by the k-d tree 
searching algorithm described above, it is necessary to calculate the average 
number of buckets Z overlapped by the region S~(Xq). This number will be bounded 
from above by the average number of buckets L overlapped by the smallest hypercube that contains S~(Xq). This average number is

L = [e,~(Xq)/eb(Xq) -{- 1] k. 
(10)

Here em(Xq) is the edge length of the hypercube containing Sm(Xq) and eb(Xq) 
is the edge length of the hypercubical buckets in the neighborhood. The edge length 
of a hypercube is the kth root of its volume; from eqs. (10), (9), and (8), we have

7 <: L = {[(m/b)G(k)] 11k + 1} k 
(11)

as an upper bound on the average number of buckets overlapped by the constant 
radius ball Sm(Xq). The number of records in each bucket is b; so an upper bound 
on the average number of records examined /~ is

[~ ~ bL -- b{[(m/b)G(k)] l~k + 1} k. 
(12)

Two important results follow from this expression. First, m~nimizing it with 
respect to b yields the result b = 1; to minimize the (upper bound on the) number 
of records examined, the terminal buckets should each contain one record. With 
this provision, eq. (12) becomes

/~ _~ {[mG(k)] lj~ + 1} k. 
(13)

The second important result is that the expected number of records examined is 
independent of the file size N and the probability distribution of the key values 
p(X) in the record key space. 
Although derived here in a somewhat obtuse fashion, these results can be easily 
understood intuitively. If the goal is to minimize the accumulated coverage of all 
the buckets overlapped by any region, then the partitioning should be as fine as 
possible. This is accomplished by making each bucket as small as possible. 
The independence of the number of overlapped buckets on file size and distribution of key values is a direct consequence of the prescription for optimizing k-d

216 
• 
J.H. Friedman, J. L. Bentley, and R. A. Finkel

trees. This prescription partitions the k-dimensional record space so that each 
terminal bucket has the same properties as the region S~(Xq) containing the m 
best matches. Namely, each contains a fixed number of records (b and m, respectively), and their geometrical shapes are reasonably compact. As a result, the dependence of the bucket volumes on total file size and distribution of key values is 
identical to that for the region S,~(Xq) containing the m best matches. As the file 
size or the local key density increases, the bucket volumes and the volume containing the m best matches shrink at exactly the same rate, leaving the number of 
overlapped buckets Z constant. 
The constancy of the number of records examined as file size increases implies 
that the time required to search for best matches is logarithmic in file size. The k-d 
tree is a balanced binary tree. Thus the time required to descend from the root to 
the terminal buckets is logarithmic in the number of nodes, which is directly proportional to the file size N. The amount of backtracking in the tree is proportional 
to 7, which we have demonstrated to be independent of N. Thus the expected search 
time for the m best matches to a prespecified query record is proportional to log N.


## 7. Dissimilarity Measures

The derivations of the preceding section make no explicit assumptions concerning 
the particular dissimilarity measure D(X, Y) employed. There are, however, some 
implicit assumptions that are now discussed. 
A dissimilarity measure is defined as 
) 
D(X, Y) -- F 
f,[X(i), Y(i)] , 
(14)

{fl}~=l are required to satisfy the basic 
where the k -t- 1 arbitrary functions F and 
properties of symmetry

f~(x,y) -- f~(y,x), 
1 < i< k, 
(15a)

and monotonw~ty

F(x) >_ F(y) 
if x > y 
(15b)

f~(x,z) >_f~(x,y) 
if~ or ~, 
1 <, < k. 
(15c) 
kx>_v>__z)

Y)I,=I are called the coordinate distance functions; they deThe k functions {f~(x, 
k 
fine the one-dimensional distance along each coordinate. Since the spread in coordinate values is defined to be the average distance from the center, the ith coordinate 
distance function should be used to estimate the spread in the ith key values 
during the construction of the optimized k-d tree. (These coordinate distance 
functions also appear in the bounds-overlap-ball and ball-within-bounds tests 
described in Appendix I.) To this extent, the construction of the k-d tree depends 
upon the particular dissimilarity measure employed. It is not necessary that exactly 
these functions be used in building the k-d tree. The purpose of the spread estimation is to order the key numbers. Any set of functions that yields the same ordering 
as the coordinate distance functions will serve just as well. For example, if the 
coordinate distance functions are all identical, that is, f,(x, y) = f(x, y) for 1 <

An Algorithm for Finding Best Matches 
• 
217

i _< k, then the linear function ](x, y) = Ix -- y[ can be used to estimate the 
spread in key values. 
The properties of the dissimilarity measure enter into this algorithm directly 
through the bounds-overlap-ball and ball-within-bounds tests (see Appendix I). 
These tests require only two properties of a dissimilarity measure. First, the dissimilarity between two points D(X, Y), must be nondecreasing with increasing 
linear distance IX(i) - 
Y(i) ] along any coordinate. Second, a partial dissimilarity based on any subset of the coordinates must be less than or equal to the 
actual dissimilarity based on the full coordinate set. The form required for a dissimilarity measure by eq. (14), together with the restrictions of eq. (15), is sufficient to guarantee both of these properties. 
A dissimilarity measure is said to be a metric distance if, in addition to symmetry 
and monotonieity [eq. (14)-(15c)], it obeys the triangle inequality

D(X, Y) + D(Y, Z) > D(X, Z). 
(16)

The most common metric distances are the vector space p-norms 
f,]1I,. 
Dr(X, Y) = [_,=--i IX(i)- 
Y(i) 
(17)

Of these, the most commonly used are as follows, p = 1: taxicab or city block 
distance; p = 2: Euclidean distance; p = ~ : maximum coordinate distance. That 
is, 
Doo(X, Y) = 
max IX(i) - Y(i) I. 
(18)

Since the separate coordinate distance functions are identical for these distances, 
the linear distance function ](x, y) = I x - y] can be used to estimate the key 
spreads for building the k-d tree? For the special case of the p = ~ distance [eq. 
(18)], the geometric constant G(£) [eqs. (9a) and (13)] is unity, and the inequality 
of eq. (13) becomes an equality. For this particular distance, we can therefore 
calculate the expected number of records examined (instead of an upper bound on 
the expected number) as a function of the number of best matches m and number 
of keys k: 
/~=(m, £) = (m 1/k q- 1) k. 
(19)

Note that for m = 1, R~(1, k) = 2 k. The number of buckets overlapped by a 
ball of constant volume decreases with increasing p; so the p = m result serves as a 
lower bound for all vector space p-norms. 
There is an assumption implicit in the results of the previous section: the search 
algorithm examines the buckets in optimal order, that is, in order of increasing 
dissimilarity from the query record. It is not clear how close the k-d tree search 
algorithm comes to this ideal. Since this inefficiency is purely geometrical, it can 
be absorbed into the geometric constant G(k) in eqs. (12) and (13), leaving the 
general conclusions unchanged. However, to the extent that this inefficiency does

a The spread of values along each key can be estimated by calculating the trimmed variance of 
the key values. The trimming ensures that the estimate is robust against extreme outlying 
values.

218 
• 
J.H. Friedman, J. L. Bentley, and R. A. Finkel

w 
Z

hi

0~ 
rl0 
W

0 
n,- 
W 
,-n

w

W

10 3

10 2

I0 j

I 
I 
I 
I 
~ 
I 
- 
8192 Records 
¢,,,O~-,N~,'/o/

o 
Euchdeon Metric 
o./" 
El 
/-

I 
I 
I 
2 
4 
6 
8 
I0 
NUMBER OF KEYS (dmnensJonaldy)


> **Fig. 1. Variation of the average number of records examined 
with dimensionality (number of keys per record) for 
constant file size. Results are shown for the Euclidean 
(p = 2) and p = co metrics. The solid line is the 
prediction of eq. (19) for the p = co metric.**

exist, eq. (19) is overly optimistic (because it assumes G(k) = 1), and thus eq. 
(19) represents a lower bound even for the p = ~ distance.


## 8. Simulation Results

Several simulations were performed to gain insight into the performance of the 
algorithm and to compare it to the performance predicted by eq. (19). The results 
are presented in Figures 1 and 2. For each simulation a file of 8192 sets of record 
keys was generated from a normal distribution with unit dispersion matrix. A 
similar set of 2000 query record keys was generated, and the number of record 
examinations required to find the m best matches was averaged over these 2000 
queries. The statistical uncertainty of these averages is quite small, being around 
2 percent in the worst cases. 
Figure 1 shows how the average number of record examinations required to find 
the best match (m = 1) varies with dimensionality (number of keys per record). 
Results are shown both for the p = 2 (Euclidean) and the p = ~ vector space 
norms. The solid line represents eq. (19), which predicts the expected number for 
the p - 
~ metric (/~ = 2k). 
The behavior of the algorithm corresponds closely to that discussed in the previous section. For low dimensionality (k g 6), the p = ~ results strongly exhibit 
the 2 k dependence. These simulation results indicate that, at least for m = 1, 
the k-d tree search algorithm is not far from optimal. For those dimensionalities 
(k g 6) where N = 8192 appears to be big enough for the validity of the large 
file assumption, 4 the simulation results for p = ~ lie no more than 20 percent above 
that predicted by eq. (19).

4 Asymptotic behavior can be determined empirically by observing the rate of increase of the 
average number of records examined with increasing file size. 'This is illustrated in Figure 5.

An Algorithm for Finding Best Matches 
• 
219

w 
_z 
=< 6o 
x w 
cn 50 
tm 
no o 40

n- u_ 50 
0

~ 2o

w 
< 0 
nw

I 
I 
I 
I 
I 
fl

Two 
Keys per Record 
8192 Records

o 
Euchdean Metric 
/ 
_ o p=cO Metric 
~ \9 / 
-

] 
I 
I 
I 
I 
5 
I0 
15 
20 
25


### 8.2. Number of Best Matches

c) 
w z 
~< 200 
x 
w 
co 
r~ 
150 
nO 
o 
w 
nu_ I00 
0 
rr 
w 
m 
5O 
D 
Z 
W 
(.9 
< 
0 
c¢* 
w

I 
I 
I 
I 
I 
Four Keys per Record 
o 
8192 Records 
m

o Euchdean Metric 
o p=¢o Metric

o 
~
.
~
~
 
-

1 
I 
I 
I 
I 
5 
I0 
15 
20 
25 
NUMBER OF BEST MATCHES

(b)

t~ 
w 
z 
,

~< 600 
x 
w 
oo 
o n~ 
o 400

fY 
b_ 
0

w 
200 
G3 
:E

Z

w 
(.9 
< 
0 
n~ 
W 
>

I 
I 
I 
I 
I 
S~x Keys per Record 
o

8192 Records

o Euchdeon Metric 
o p=oo Metric 
\9 Y

t 
I 
I 
I 
5 
I0 
15 
20


### 8.2. Number of Best Matches

(c)


> **Fig. 2. Variation of the average number of records examined with number of 
best matches sought for several dimensionalities. Results are shown 
for the Euclidean (p = 2) and p = ~ metrics. The solid lines 
are the predictions of eq. (19) for the p = 
~ metric.**

The Euclidean distance results shown in Figure 1 confirm that the performance 
of the algorithm for lower p-norms is not as good as for p = oo. The increase in 
expected number of records examined is not severe, but becomes more pronounced 
for the higher dimensionalities. If a distance is to be chosen mainly for rapid calculation, then the p = ~ distance is a good choice. 
Figure 2 shows how the number of records examined depends on the number of 
best matches sought. The average number of record examinations required to find 
the corresponding number of best matches for both the Euclidean and p = 
norms is displayed along with the prediction provided by eq. (19) (solid line). 
The average number of records examined rises with increasing number of best 
matches slightly more slowly than linearly. One would intuitively expect the increase to be linear since the expected volume of the m-nearest-neighbor ball grows

220 
• 
J.H. Friedman, J. L Bentley, and R. A. Finkel

linearly with m. The average number of overlapped cells therefore should increase 
similarly. This is approximately borne out by the results shown. Figure 2 also 
shows that the effect of the nonoptimality of the search algorithm becomes more 
pronounced for a larger number of best matches. If it is assumed that 8192 records 
is large enough that the large file assumption is valid even for m = 25 in four 
dimensions, then Figure 2(a) shows that the inefficiency is 18 percent for m = 1 
and 50 percent for m = 25.


## 9. Implementation

The above discussion has centered on the expected number of records examined as 
the sole criterion for performance evaluation of the algorithm. This has the advantage that evaluation is independent of the details of implementation and the 
computer upon which the algorithm is executed. Although the computational 
requirements of the algorithm are strongly related to the number of records examined, there are other considerations as well. These considerations include the 
computation required to build the k-d tree and the overhead computation required 
to search the tree. 
The computation required to build the k-d tree is proportional to kN log N, as 
previously stated. This is illustrated empirically in Figure 3, where the actual 
computation 5 per record needed to build the tree is shown as a function of the 
total number of records for several values of k. 
The overhead required to search the tree is dominated by the bounds-overlapball calculation. This calculation must be performed at each nonterminal node 
visited in the search. As described in Appendix I, it involves calculating the dissimilarity from the query record to the closest boundary of the subtile under consideration. The coordinate distances are compared one key at a time; if the boundary 
is far from the test point, the subtile can be excluded quickly on the basis of only a 
few keys. If, on the other hand, the boundary is close to the test point, then it 
may be necessary to examine most or all of the keys. If the bounds do in fact overlap the ball, then all keys are included and the test becomes as expensive as a full 
dissimilarity calculation. This suggests that if a subtile is very likely to overlap 
the ball, it should simply be investigated and the bounds-overlap-ball calculation 
omitted. This situation is most likely to occur near the bottom of the tree where 
the file records are closest to the query record. Therefore it may be profitable to 
increase the bucket sizes even at the expense of increasing the number of record 
comparisons. 
With one record per bucket, a bounds-overlap-ball calculation must be made for 
each file record close to the query record near the bottom of the tree. With several 
records per bucket, a bounds-overlap-ball calculation need only be performed once 
for each bucket. Since the records in a bucket are relatively close together, it is 
very likely that if one of them passes the test, most or all will pass. It is then more 
computationally efficient to have larger bucket sizes even though this increases 
the number of records examined.

5All simulations were performed on an IBM 370/168 computer. All programs were coded in 
Fortran IV and compiled with the IBM Fortran H (extended) compiler with optimization 
level 2.

An Algorithm for Finding Best Matches 
• 
221

0 
(..) 
~ o

uJ 
J ,i-08

n,,- ~o6

zoo4

0 
C) ~o2

J 
J 
N 
0

Ij 
I 
I 
I 
I1111 
I 
I 
I 
I 
I llllJ 
Euchdeon Metric 
- 2 Two Keys per Record 
4 Four Keys per Record 
- 8 Etght Keys per Record 
8

8 
8 
4 
4 
- 
4 
4 
2 
2 
4 
2 
4 
2 
- 
2 
2 
2

IJ 
I 
I 
I 
IIIIll 
I 
I 
I 
IIt11~ 
102 
105 
104

i

8_

4-

i

TOTAL NUMBER OF RECORDS IN FILE 
Fig 3. Computation per file record required to bmld the #-d 
tree as a function of total file size for several 
dimensionalities.

6O 
>-

D 50 
o

(:1. 
2 3o 
0 
~ 2o 
03 
J 
-A

1 
I 
I 
I 
I 
II1~ 
I 
I 
I 
Euchdean Metric

2 Two Keys per Record (xlO) 
8 E~ght Keys per Record

8 
8 
8 
8

2 
2 
2 
2 
2 
2

II 
I 
I 
I 
I 
I 
IIII 
I 
I 
I 
5 
I0 
50 
NUMBER OF RECORDS PER BUCKET


> **Fig. 4. Comput~tioa required for the best match search us a 
function of terminal bucket size.**

This speculation is confirmed in Figure 4. Here the computation required for 
finding best matches is shown for various bucket sizes. Increasing the bucket size 
from one record per bucket considerably improves the performance of the search. 
This improvement is approximately constant for bucket sizes from 4 to 32. 
Although Figure 4 shows results for only a few situations, other simulations 
(not shown) verify that this behavior is completely independent of dimensionality 
k, number of best matches m, and number of file records N.


## 10. Comparison with Other Methods

The only previous method with verified expected performance for various dimensionalities, number of best matches, and number of file records is the sorting al-

222 
• 
J.H. 
Friedman, 
J. L. Bentley, and R. A. Finkel

w

30 I' 
' ' ''"u 
' 
, , ,,,,u 
,I 300 <~ 
[ ! 
2 /140i 
| 
Euc,,dea. Me,r,¢ 
/ 
' 
~ 25h 
Four Keys per Record 
? 
q 250 x 
0 
.
.
.
.
.
.
.
.
.
.
 
,-I 
N 
| o S~t,ng Algor,thm 
/ 
/ 
~ l'5I~v 
~ 
: 
:/~t/ 
130~ 
O 20}- °k-dTree Alg°nthm 
// 
-~2OO ~ 
' 
~ 
/*Ave. RecordsExem,ned 
/ 
/ 
~" 
,,.o r

o. 1t,0  
o= = 
° 
o:r 
 
1: 
IO 2 
IO 3 
IO 4 
~ 
500 I000 
5000 IOOOO ' 
n--

TOTAL 
NUMBER OF RECORDS IN FILE 
TOTAL NUMBER OF RECORDS IN FILE 
(a)

Euchdeon Metric 
>- 250 
E~ght Keys per Record 
o 
o S0rtmg Algordhm 
/ 
200 
o k-d Tree Algordhm 
/

o. 150

o 
I00

~ 50

I 
I I I IIfll 
500 
IO00 
5000 IOO00 
TOTAL NUMBER OF RECORDS IN FILE

(c)

(b)

f3 
3000 z w

< 
2500

2000 ,?, 
Q/ 
1500 u. 
o n,,- 
bJ 
I000 m 
== 
z 
500 
[d

o 
<>

Fig 5. Computat]on required for best match searching as a function of total file

size for both the sorting and k-d tree algorithms at several dimensionalities.

Also shown m the variation of the average number of records

examined with total file size. TerminM buckets of 16

records were used with the k-d tree algorithm.

gorithm of Friedman et al. [4]. This algorithm has been shown to yield a considerable improvement over the brute force method (linear search over all the records 
in the file) for a wide variety of situations. Figure 5 shows the computation (CPU 
milliseconds per query) required by this sorting algorithm and the k-d tree algorithm (using buckets of 16 records) for increasing file size. Also shown is the 
average number of records examined under the k-d tree method. The rate of increase of this average with increasing file size indicates how near it is to the asymptotic limit where the large file assumption is valid. The results in Figure 5 show that 
in two dimensions near-asymptotic behavior occurs even for files as small as 128 
records. In four dimensions, the asymptotic limit appears reasonably close for file 
sizes greater than 2000. In eight dimensions, the limit is not near for files of 16000 
records. Even for this case, however, the increase in average number of records 
examined with file size is only slightly faster than logarithmic.

An Algorithm for Finding Best Matches 
• 
223

The logarithmic behavior of the overall computation as the tile size increases is 
illustrated for the k-d tree algorithm in Figure 5, except that for eight dimensions 
the increase is slightly faster. 6 Comparison of Figure 3 with Figure 5 shows that the 
preprocessing computation involved in building the tree is not excessive. The fraction of computation spent on preprocessing decreases with increasing dimensionality. When the number of query records is the same as the number of file records, 
preprocessing represents about 25 percent of the total computation for two dimensions, while for eight dimensions that fraction is between 3 and 5 percent. 
The computation required by the sorting algorithm has been shown [4] to be 
proportional to kml/~Nl-1/k. Although this is much worse than log N, the sorting 
algorithm introduces very little overhead; so for very small files, it is faster than 
the k-d tree algorithm. For larger files, however, the k-d tree algorithm is seen to 
have a clear computational advantage, especially for higher dimensions. 7


## 11. Implementation on Secondary Storage

Efficient operation of the k-d tree algorithm does not require tha~ all of the terminal 
buckets reside in fast memory. During the preprocessing, these data can be arranged on an external storage device so that records in the same bucket are stored 
together. Buckets close together in the tree can be stored similarly. Since the 
search algorithm examines a small number of buckets on the average, there will be 
few accesses to the external storage for each query. 8 For extremely large files, it is 
not even necessary that the entire k-d tree reside in fast memory. Only the top 
levels of the tree need to be in fast memory; the lower levels can be stored on an 
external device under an arrangement that keeps nonterminal nodes close to their

sons.


## Appendix I

This appendix describes algorithms for the bounds-overlap-ball and ball-withinbounds tests discussed in the text. 
The purpose of the bounds-overlap-ball test is to determine whether the geometric boundaries delimiting a subtile of records overlap a ball centered at the 
query record with radius r equal to the dissimilarity to the ruth closest record so 
far encountered. That is, r = D(X~, Xq) where Xq is the query record and X,,, 
is the ruth best match so far encountered in the search. The technique employed 
is to find the smallest dissimilarity between the bounded region and the query

e The behavior for eight dimensions will, of course, become logarithmic for large enough file 
sizes. 
7 The comparison in Figure 5 is for the best match (m = 1) since this is the most common 
application. The increase in computation for larger m grows as m uk for the sorting algorithm, 
while for the k-d tree algorithm it grows nearly linearly with m Thus, for large numbers of 
best matches, the crossover file size at which the performance of the two algorithms is comparable will increase. 
s Inspection of Figure 5 shows that for bucket size of 16 records, the average number of buckets 
accessed is 1.56, 6 25, and 75 0 for two, four, and eight dimensions, respectively, for a total file 
size of 16000 records. Increasing the bucket size to 32 records (not shown) reduces the average 
number of accesses for eight dimensions to 44 0 while increasing the total computation required 
for the search by only 8 percent.

224 
• 
J.H. Friedman, J. L. Bentley, and R. A. Finkel

record. If this dissimilarity is greater than r, then the subtile can be eliminated 
from consideration. This minimal dissimilarity is determined as follows: if the 
query record's jth key is within the bounds for the jth coordinate of the geometric 
domain, then the jth partial distance is set to zero; otherwise it is set to the coordinate distance fj [eqs. (14, 15)] by which the key falls outside the domain in that 
coordinate. If any of these coordinate distances is greater than the radius of the 
neighborhood, then there is no overlap between the domain and the neighborhood. 
If the sum of coordinate distances exceeds F-l(r) [eq. (14)], there is no overlap. 
The test can terminate with failure as soon as the partial sum of coordinate distances 
exceeds F-~(r). In the special case of the p = oo vector space norm, this technique 
reduces to testing whether any of the distances is greater than the radius and, 
if so, failing. 
The ball-within-bounds test is simpler. Here the coordinate distance from the 
query record to the closer boundary along each key is in turn compared to the 
radius r. The test fails as soon as one of these coordinate distances is less than the 
radius. The test succeeds if all of these coordinate distances are greater than the 
radius. 
Descriptions of these tests in an algorithmic notation are presented in Appendix 
II.


## Appendix I

This appendix presents the k-d tree search algorithm in an algorithmic notation.

"key values of the query record" 
"pr~omty queue of the m closest d~stances encountered at any phase of the 
search. PQD[1] is the d~stance to the mth nearest neighbor so far encountered" 
PQR[I:m], 
"priomty queue of the record numbers of the corresponding m best matches 
encountered at any phase of the search" 
B+[l:k], 
"coordinate upper bounds" 
B_[l:k], 
"coordinate lower bounds" 
discriminator [1:I], "d~scmminator at each k-d tree node" 
partition [1 :I], 
"part~twn value at each k-d tree node" 
"I ~s the number of internal nodes" 
"initialize" PQD[I:m] ¢-- :¢ ; B+[l:k] ¢- ~; B_[l:k] ~- -- ¢¢; 
"search" 
SEARCH(root); 
procedure SEARCH (node); 
begin 
local p, d, temp; 
if node is terminal 
then begin 
<examine records in bucket(node), updating PQD , PQR > , 
if BALL WITHIN BOUNDS then done else return 
end; 
d ~-- discriminator[node]; p +- part~hon[node]; 
"recurswe call on closer son" 
if Xq[d] <_ p 
then begin 
temp ~-- B+[d]; B+[d] e- p; 
SEARCH(leftson(node)); B+[d] ~-- temp; 
end

global 
X~[l:k], 
PQD[I:m],

lse begin 
temp ~ B_[d]; B_[d] ~-- p; 
SEARCH (rightson(node) ) ; B-[d] ~-- temp ; 
end; 
recursive call on farther son, if necessary" 
f Xq[d] < p 
hen begin 
temp *- B_[d]; B_[d] *- p; 
if BOUNDS OVERLAP BALL then SEARCH (rightson (node)); 
B_[d] (-- temp; 
end 
lse begin 
temp (-- B+[d]; B+[d] ~-- p; 
if BOUNDS OVERLAP BALL then SEARCH(lefgson(node)); 
B+[d] ~- temp; 
end; 
see if we should return or terminate" 
f BALL WITHIN BOUNDS then done else return; 
nd; 
ical procedure BALL WITHIN BOUNDS; 
egin 
ocal d; 
or d ¢- 1 step 1 until k do 
if COORDINATE DISTANCE(d, Xq[d], B_[d]) _< PQD[1] 
or COORDINATE DISTANCE(d, X~[d], B+[d]) g PQD[1]. 
then return (false); 
eturn (true); 
nd; 
ical procedure BOUNDS OVERLAP BALL; 
egin 
ocal sum, d; 
um ¢-- O; 
or d ~- 1 step 1 until ~ do 
if Xq[d] ~ B_[d] 
then begin "lower than low boundary" 
sum ~-- sum + COORDINATE DISTANCE(d, Xq[d], B_[d]); 
if DISSIM(sum) > PQD[1] then return (true); 
end 
else if Xq[d] > B+[d] 
then begin "higher than high boundary" 
sum ~- sum + COORDINATE DISTANCE(d, Xq[d], B+[d]); 
if DISSIM(sum) > PQD[1] then return (true); 
end; 
eturn (false); 
nd;

The procedures DISSIM(x) and COORDINATE DISTANCE(j, x, y) are the 
ctions F(x) and f3(x, y) that appear in the definition of the dissimilarity measure 
. (14)].

PENDIX III

s appendix presents a description in an algorithmic notation of the procedure 
constructing an optimized k-d tree for best match file searching.

~- BUILD TREE(entire file); 
de procedure BUILD TREE(file);

226 
• 
J.H. Friedman, J. L. Bentley, and R. A. Finkel

begin 
local j, d, maxspread, p; 
if EIZE(subfile) <: b then return(MAKE TERMINAL(file)) ; 
maxspread ~-- 0; 
for j (-- 1 step 1 until k do "find coordinate with greatest spread" 
if ~gPREADEST(j, file) > maxspread 
then begin 
maxspread ¢- EPREADEST(j, file); 
d~--3; 
end; 
end; 
p *- MEDIAN(d, file); 
return MAKE NONTERMINAL(d, p, BUILDTREE (LEFT SUBFILE(d, p,file) ), BUILDTREE (RIGHTSUBFILE(d, p, file)) ; 
end;

The procedure SPREADEST(3 , subtile) returns the estimated jth key value 
spread for the records in the subtile represented by the node, using the jth coordinate distance function. The procedure MEDIAN(j, subtile) returns the median 
of the jth key values. MAKE TERMINAL and MAKE NONTERMINAL are 
procedures that store their parameters as values of a node in the k-d tree and 
return a pointer to that node.


### Acknowledgment

Hine, C.T. Zahn, and J.E. Zolnowsky.


## References

1. BEeTLE:e, J.L. Multidimensional binary search trees used for associative searching. 
Comm. ACM 18, 9 (Sept. 1975), 509-517. 
2. BURKHARV, W.A., A~D KELLm~, R M. Some approaches to best match file searching. 
Comm. ACM 16, 4 (April 1973), 230-236. 
3. F~NKEL, R.A., AND BENTLEY, J.L. Quad trees--a data structure for retrmval on composite 
keys. Aeta lnformatica 4, 1 (1974), 1-9. 
4. FRIEDMAN, J.H., BAS~ETT, F., AND SHUSTEK, L.J. An algorithm for finding nearest neighbors. IEEE Trans. Comptrs C-2~ (1975), 1000-1006. 
5. FU~UNAGA, K., AND HOSTETLER, L.D Optimization of k-nearest neighbor density estimates. 1EEE Trans. Inform Theory IT-19 (1973), 320-326. 
6. FUKUNAGA, K., AND NARENDRA, P.M. A branch and bound algorithm for computing 
k-nearest neighbors. IEEE Trans. Comptrs. C-2~ (1975), 750-753. 
7. HYAYIL, L., Am) RZVEST, R.L. Constructing optimal binary decision trees is NP-complete. 
Information Processing Letters 5, (May 1976), 15-17. 
8. KNUTH, D.E. The Art of Computer Programming, Vol. 1, Addison-Wesley, Reading, Mass., 
1969, p. 401. 
9. PIZER, S.M. Numerical Computing and Mathematical Analys~s, Science Research Associates, Chicago, Ill., 1975, p. 88, eq. 87. 
I0. RIVEST, R. On the optimality of Elias' algorithm for performing best match searches. 
Information Processing 74, North-Holland Pub. Co., Amsterdam, 1974, pp. 678-681. 
11. S~AMOS, M.I. Geometric Complexity. Conf. Rec. Seventh Annual ACM Syrup. on Theory 
of Comptng, Albuquerque, N.Mex., May 1975, 224-233.

Received March 1975; revised August 1976
