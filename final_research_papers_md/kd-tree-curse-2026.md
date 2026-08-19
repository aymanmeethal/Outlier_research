# Performance Bounds for Nearest Neighbor Search with k-d Trees

**Authors:** Marco Bazzani, Sanjoy Dasgupta  
**Publication:** arXiv:2605.11313 [cs.DS] (2026)  

---

## Table of Contents
- [Abstract](#abstract)
- [1. Introduction](#1-introduction)
- [2. Background and Notation](#2-background-and-notation)
- [3. Defeatist Search](#3-defeatist-search)
- [4. Comprehensive Search](#4-comprehensive-search)
  - [4.1. Uniform Distribution](#41-uniform-distribution)
  - [4.2. Non-uniform Distributions with Bounded Aspect Ratio](#42-non-uniform-distributions-with-bounded-aspect-ratio)
  - [4.3. General Continuous Distributions](#43-general-continuous-distributions)
- [5. Discussion and Related Work](#5-discussion-and-related-work)
- [References](#references)

---


## Abstract

The k-d tree is one of the oldest and most widely used data structures for nearest neighbor search. It partitions

Euclidean space into axis-aligned rectangular cells. There are two standard ways to find the nearest neighbor to a

query in a k-d tree. Defeatist search returns the closest data point in the query's cell, while comprehensive search

also searches other cells as needed to guarantee it finds the nearest neighbor. Both strategies are commonly believed to perform poorly in high dimensions, but there have been few theoretical results explaining this. We prove

non-asymptotic bounds on the runtime of comprehensive search and the accuracy of defeatist search. Under mild

distributional assumptions, when the dimension d is at least polylogarithmic in the number of data points, defeatist

search is no more likely to return the nearest neighbor than random guessing, and comprehensive search visits every

cell with high probability. We also show that on uniform data, with high probability, comprehensive search visits at

most 2O(d) cells when each cell contains at least logarithmically many data points, and defeatist search returns the

nearest neighbor when each cell additionally contains at least 2O(d log d) data points. Finally, for arbitrary absolutely

continuous distributions, we upper bound the expected distance between the query and the point returned by defeatist

search.

1

Introduction

The k-d tree, introduced by Bentley [2], is one of the oldest and most widely used data structures for nearest neighbor

search [1, 7, 10, 13]. Given n points in Rd, a k-d tree is built by recursively partitioning space along coordinate axes

(Figure 1). At each node, one coordinate is selected and the data is split at the median value along that coordinate,

so that half of the data points are on each side of the split. Splitting continues until each cell contains fewer than

2n0 points, where n0 is a parameter called the minimum leaf size. In practice, n0 is usually chosen to be a constant

(for instance, the popular scikit-learn implementation uses a default of 40 [11]) or growing polylogarithmically in the

number of data points. Common strategies for choosing the split coordinate include round-robin cycling, selecting the

coordinate along which the data has maximum variance or range, and random selection. We study the original roundrobin variant. The result of this procedure can be viewed either as a tree data structure (Figure 1) or as a hierarchical

partition of Euclidean space into rectangular cells (Figure 2).

*The authors are grateful to the National Science Foundation for funding under grant CCF-2217058.

†University of Washington, mbazzani@cs.washington.edu.

‡University of California San Diego, dasgupta@eng.ucsd.edu.

arXiv:2605.11313v1  [cs.DS]  11 May 2026

function BUILD TREE(S, n0, l)

if |S| < 2n0 then

return S

d ←ambient dimension of S

α ←(l mod d) + 1

s ←median{pα : p inS}

rule(x) ←(xα <=s)

left ←BUILD TREE({p inS : rule(p) = true}, n0, l + 1)

right ←BUILD TREE({p inS : rule(p) = false}, n0, l + 1)

return (rule, left, right)


> **Figure 1: Procedure for building a k-d tree with minimum leaf size n0 from a set of data points S. Invoked with l = 0.**

×

q


> **Figure 2: A k-d tree partitioning of [0, 1]2 with leaf size n0 = 2. The dots are data points, the cross marks a query**

point q. The nearest neighbor to q lies in an adjacent cell. The first split is black, the next level of splits is blue, and

the last is orange.

There are two standard ways to use a k-d tree for nearest neighbor search. The first is defeatist search (Figure 3),

which finds the cell that the query q lands in and returns the closest point there. This requires at most 2n0 distance

computations, but the true nearest neighbor to q may lie in a different cell. For example, this occurs in Figure 2.

Comprehensive search (Figure 4) addresses this by backtracking: whenever a sibling cell intersects the ball centered

at q with radius equal to the distance of the closest point found so far, that sibling is searched as well. This guarantees

that the nearest neighbor is found, but may require many more distance computations.

function DEFEATIST SEARCH(node, q)

if node is a leaf then

return

arg min

pinpoints(node)

∥p -q∥

if rule(node)(q) then

return DEFEATIST SEARCH(left(node), q)

else

return DEFEATIST SEARCH(right(node), q)


> **Figure 3: Defeatist search procedure for the nearest neighbor to a query point q in a k-d tree. Invoked with node set to**

the root of the tree.

function COMPREHENSIVE SEARCH(node, q, best)

if node is a leaf then

return

arg min

pinpoints(node)∪{best}

∥p -q∥

if rule(node)(q) then

(first, second) ←(left(node), right(node))

else

(first, second) ←(right(node), left(node))

best ←COMPREHENSIVE SEARCH(first, q, best)

if cell(second) intersects B∥q-best∥(q) then

best ←COMPREHENSIVE SEARCH(second, q, best)

return best


> **Figure 4: Comprehensive search procedure for the nearest neighbor to a query point q in a k-d tree. Invoked with node**

set to the root of the tree and best = null.

It has long been empirically observed that k-d trees perform poorly on high dimensional data [8,12,14]. Despite

this empirical evidence, the theoretical picture has remained incomplete. In this paper we prove non-asymptotic

bounds on the performance of defeatist and comprehensive search as a function of d and n. Specifically, we prove two

lower bounds for k-d trees constructed from n data points in d dimensions with leaf size n0. For absolutely continuous

product distributions on [0, 1]d with marginal density bounded below, defeatist search returns the nearest neighbor with

probability at most O(n0/n) once d inΩ(log3 n). (Theorem 2). For absolutely continuous distributions on [0, 1]d with

bounded density, comprehensive search visits every leaf cell with high probability for d inΩ(log n) (Theorem 1).

We also prove complementary upper bounds for uniform data on [0, 1]d. Defeatist search returns the nearest

neighbor with high probability when n0 is at least dO(d) and n0 inΩ(log n) (Theorem 6). Comprehensive search

visits at most 2O(d) cells with high probability when n0 = Ω(log n) (Theorem 4). Our upper bounds apply only to

uniform data, which is a limitation. However, uniform data is not a setting where k-d trees perform unusually well.

Our lower bounds are strongest on uniform data, and Example 1 in Section 3 where k-d trees perform well in high

dimensions is highly non-uniform. This suggests uniform data is in fact the worst case for k-d tree performance,

though it is also the easiest to analyze.

Finally, for general absolutely continuous distributions on [0, 1]d, we bound the expected diameter of the leaf cell

containing the query by O



d

