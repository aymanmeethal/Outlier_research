Pattern Recognition Letters 80 (2016) 30–36 

~~ms~~ spacoeneyeb<ncnh inp __ Contents lists available at ScienceDirect 

## ~~Pattern Recognition Letters~~ 

journal homepage: www.elsevier.com/locate/patrec 

## Natural neighbor: A self-adaptive neighborhood method without parameter K[✩] 

## Qingsheng Zhu[∗] , Ji Feng, Jinlong Huang 

_Chongqing Key Lab. of Software Theory and Technology, College of Computer Science, Chongqing University, Chongqing 400044, China_ 

a r t i c l e i n f o a b s t r a c t _Article history:_ K-nearest neighbor (KNN) and reverse k-nearest neighbor (RkNN) are two bases of many well-established Received 27 November 2015 and high-performance pattern-recognition techniques, but both of them are vulnerable to their parameter Available online 25 May 2016 choice. Essentially, the challenge is to detect the neighborhood of various data sets, while utterly igno- _Keywords:_ rant of the data characteristic. In this paper, a novel concept in terms of nearest neighbor is proposed Nearest neighbor and named natural neighbor (NaN). In contrast to KNN and RkNN, it is a scale-free neighbor, and it can Natural neighbor method reflect a better data characteristics. This article discusses the theoretical model and applications of natuClassification ral neighbor in a different field, and we demonstrate the improvement of the proposed neighborhood on Outlier detection both synthetic and real-world data sets. 

© 2016 Elsevier B.V. All rights reserved. 

## **1. Introduction** 

Over the last decade, nearest neighbor method has received considerable attention from the community of data mining and pattern recognition [1–3]. Traditionally, the definition of neighborhood plays an important role, a reasonable definition of neighborhood can effectually improve the performance. In spite of their simplicity, the k-nearest neighbors (KNN) and reverse k-nearest neighbor (RkNN) are demonstrated themselves to be the most useful and effective algorithms. And then a fundamental task that arises in KNN and RkNN is to determinate the optimum value of the parameter _k_ . 

The problem of choosing the optimum value of _k_ is one of the best studied problem in the area of nearest neighbor method since its birth. The best choice of _k_ depends upon the data. Generally, larger values of _k_ reduce the effect of noises on the classification, but make boundaries between classes less distinct. If the neighborhood is too large with respect to folds in manifold on which the data points lie, large values of _k_ may cause the short-circuit errors. Alternatively, small values of _k_ reduce the correlation of neighborhood, or separate the data points from the same class. 

In fact, determination of parameter _k_ is dependent on knowledge of researchers experience and lots of experiments. In order to solve this problem, a new term called Natural Neighbor (NaN) is presented in this paper. NaN method is inspired by the friendship 

of human society and could be regarded as belonging to the category of scale free nearest neighbor method. The proposed method makes three key contributions to the current state: 

1. Natural neighbor method can create an applicable neighborhood graph based on the local characteristics of various data sets. This neighborhood graph can identify the basic clusters in the data set, especially manifold clusters and noises. 

2. This method can provide a numeric result named Natural Neighbor Eigenvalue(NaNE) to replace the parameter _k_ in traditional KNN method, and the number of NaNE is dynamically chosen for different data sets. 

3. The natural neighbor number of each point is flexible, and this value is a dynamic number ranging from 0 to NaNE. The center point of the cluster has more neighbors, and the neighbor number of noise is equal to 0. 

## **2. Related work** 

## _2.1. K-nearest neighbor (KNN) method_ 

The concept of k-nearest neighbor (KNN) is a foundation scientific issue in various fields of application study. Its colorful history begins in 1951 with the pioneering work of Stevens [4], who point out that one point and its nearest neighbor can be considered as a subset, and gave an efficient algorithm for the general version of the problem. 

> ✩ This paper has been recommended for acceptance by Prof. F. Tortorella. 

> ∗ Corresponding author. Tel.: +86 023 65105660; fax: +86 023 65104570. _E-mail address:_ qszhu@cqu.edu.cn (Q. Zhu). 

**Definition 1** (Nearest Neighbor Search) **.** Give a set _X_ of points and a query point _q_ , the Nearest Neighbor Search problem is to find a 

http://dx.doi.org/10.1016/j.patrec.2016.05.007 

0167-8655/© 2016 Elsevier B.V. All rights reserved. 

_Q. Zhu et al. / Pattern Recognition Letters 80 (2016) 30–36_ 

31 

subset _NNs_ ( _q_ ) of _X_ defined as follows 

**==> picture [253 x 10] intentionally omitted <==**

Nowadays the improved algorithms based on the KNN method are widely used in a lot of research fields [5–7]. They increasing the KNN performance is obtained by the estimation of optimal _k_ parameter [8,9] or the forms of distance metrics [10,11]. 

## _2.2. Reverse k-nearest neighbor (RkNN) method_ 

One type of neighborhood that received attention is the concept of reverse k-nearest neighbor, and RkNN method appear in many practical situations such as decision support and resource management. 

**Definition 2** (Reverse Nearest Neighbor Search) **.** Give a set _X_ of points and a query point _q_ , the Reverse Nearest Neighbor Search problem is to find a subset _RNNs_ ( _q_ ) of _X_ defined as follows 

**==> picture [253 x 10] intentionally omitted <==**

Korn and Muthukrishnan [12] firstly do the fundamental research in 2000, and then the concept of reverse k-nearest neighbors (RkNN) search is purposed [13]. Recently, research achievements aim to find the reverse k-nearest neighbors quickly and exactly [14]. 

Additionally, analogous to KNN and RkNN, the mutual k-nearest neighbor (MkNN) capture the inter-connectivity of adjacent regions. Brito et al. firstly use the connectivity properties of mutual nearest neighborhood graphs [15], and recently it is effectively used in classification [16,17] and clustering [18]. MkNN method reduces the computational complexity for large data sets. However, parameter _k_ still exists, a bad _k_ may led to unsatisfactory results. 

case, and two people are friends if and only if each of them is mutually friendly to the other one. Therefore, some people may have friends, and some of them may not. It is dependent on the number of unilateral friends we choose. 

Case 3: thinking about a city in the real world, we can ride the problem more complex. In our daily life, it is impossible to calculate the number to distinguish between friendly and unfriendly clearly. Then, someone who is more friendly may has more friends. So in this case, everyone here has a ranking list of the others, in which the higher level means friendlier. With the help of the principles below, we can find the friendship of this city. Firstly, everyone must have one or more friends. Secondly, two people are friends if and only if each of them is mutually friendly to the other one. Thirdly, the friendship is found by searching the lists of all people from beginning to the end. Absolutely, if we search everyones whole lists, everyone will have at least one friend. But it is necessary only if there is one person whose name lies on the end of everyones lists. 

Case 4: the stranger. When there is a stranger in the city, his name must lie on the end of everyones lists because no one knows him. Thus we cannot find the real friendship of the city if we use the principles above. So the first principle must be modified. Let the city has the population of _n_ , and then one stranger comes into the city. It is known that without the stranger, the friendship is found when the list number increases to _r_ in case 3. It is clear that no one is friendly to the stranger until the list number increases to _n_ , and we only want the number increases to _r_ and stop, _r_ = _n_ is a wrong result. Thus, the new principle is: anyone who belongs to the city must have one or more friends; the stranger(s) can have no friend only if the others have one or more friends, and when the list number continue increase, the people who have no friends still have no friends. 

## **3. Natural neighbor** 

## _3.2. Natural neighbor method_ 

Neither KNN nor RkNN, the problem of parameter selection is not in a position to avoid. As several studies have revealed, the solution of this problem often relies on the estimation of datas characteristics, by means of determining local decision boundaries in which the shape of the neighborhood can be modified to be more elongated. In this literature, we present a new term, natural neighbor, not only to estimate the parameter _k_ , but also to explore a new way of nearest neighbor method without the parameter of _k_ . 

The natural neighbor method is inspired by the friendship of human society. 

## _3.1. Friendship of human society_ 

Friendship is a relationship of mutual affection between two or more people. It is a stronger form of interpersonal bond than an association. Friendship has been investigated in academic fields such as sociology, social psychology, anthropology, and philosophy. 

As we know, friendship is the most elementary relationships in our life. As human, everyone must have one or more friends. If you wish to get along well with others, you are required to be friendly, and it would be used to make more friends. 

Now we get two concepts, friendship and friendly. Case 1: considering a sample relationship in three people, named A, B and C. If A is friendly to B, B is friendly to A, C is friendly to A, we can only say that A and B are friends, A is a unilateral friend of C, but not a real friend of C. Thus the first friendship comes into being (A and B), and in contrast, we named the relationship between A and C unilateral friendship. 

Case 2: then we can take such problem bigger. There are many people here in the virtual society, and everyone owns some, maybe three, unilateral friends. Everyone is friendly to three people in this 

As mentioned, the natural neighbor method is inspired by the friendship of human society to find the optimal path to overcome the disadvantages in KNN and RkNN. Particularly, the natural neighbor method can effectively determinate the neighborhood in a data set without the given parameter _k_ and, meanwhile, calculate an approximate _k_ . 

The natural spirit of our method mainly manifests in three aspects: the neighborhood, the searching algorithm and the number of neighbors. Firstly, this neighborhood is inspired by the friendship of human society. Secondly, the searching algorithm can independently find the neighbor without human intervention. Thirdly, the process of determining the natural neighbor is a passive process, the number of all points neighbors is mutually independent, and it embodies the thought of nature. 

## _3.2.1. Concepts of natural neighbor method_ 

Given a set of data points _x_ 1 _, x_ 2 _, x_ 3 _, . . . , xn_ and some notion of similarity _sij_ between all pairs of data points _xi_ and _xj_ , the goal is to find the natural neighbors of the points in the data set. Particularly, the notion of similarity can be given as prior knowledge, or be calculated and stored in a distance matrix. One of the most popular choices to measure this distance is known as Euclidean. 

In what follows, we assume that _X_ is a set of points, _sij_ is the similarity between two points _xi_ and _xj_ . With the help of comparing the similarity, let _findKNN_ ( _xi_ , _r_ ) denote the function of KNN searching which return the rth nearest neighbor of point _xi_ , _KNNr_ ( _xi_ ) is a subset of _X_ , and it is defined as follow 

**==> picture [253 x 25] intentionally omitted <==**

_Q. Zhu et al. / Pattern Recognition Letters 80 (2016) 30–36_ 

32 

**Definition 3** (Stable Searching State) **.** The natural neighbor searching process reach Stable Searching State only if: 

**==> picture [252 x 24] intentionally omitted <==**

when the searching round _r_ increases from 1 to _λ_ . 

Here, RkNN method is used to restrict the KNN searching progress, and value of the searching round is close to the optimum value of KNN method. As same as the case of stranger in the previous subsection, the noise can significantly enlarge the value of searching round. Thus Stable Searching State is focus on the normal points, and the definition of noise is presented after the definition of Natural Neighbor. 

**Definition 4** (Natural Neighbor Eigenvalue) **.** When the algorithm reaching the Stable Searching State, Natural Neighbor Eigenvalue(NaNE) _λ_ is equal to the searching round _r_ . 

**==> picture [252 x 25] intentionally omitted <==**

**Definition 5** (Natural neighbor) **.** Natural neighbor of _xi_ is defined as follow 

**Algorithm 1** Natural neighbor algorithm. 

1: _r_ =1,flag=0, _NaN_  Edge_ = ∅ 

> 2: Create a _k_ -d tree T from data set X 3: ∀ _xi_ ∈ _X_ , _NaN_  Num(xi)_ =0 4: **while** flag==0 **do** 5: **for all** _xi_ ∈ _X_ **do** 6: _knnr(xi)_ = _f indKNN(xi, r, T )_ 7: _KNNr(xi)_ = _KNNr(xi)_ ∪ { _knnr(xi)_ } 8: **if** _xi_ ∈ _KNNr(knnr(xi))_ && { _knnr(xi), xi_ } ∈ _/ NaN_  Edge_ **then** 

> 9: _NaN_  Edge_ = _NaN_  Edge_ ∪ { _xi, knnr(xi)_ } 10: _NaN_  Num(xi)_ = _NaN_  Num(xi)_ +1 11: _NaN_  Num(knnr(xi))_ = _NaN_  Num(knnr(xi))_ + 1 

> 12: **end if** 13: **end for** 14: cnt=count( _NaN_  Num(xi)_ ==0) 

> 15: rep=repeat(cnt) 16: **if** _all(NaN_  Num(xi))_ = 0 ∥ _rep_ ≥[√] _r_ − _rep_ **then** 17: _flag_ = 1 

> 18: **end if** 19: _r_ = _r_ + 1 20: **end while** 21: _λ_ = _r_ − 1 22: Return: _λ_ , _NaN_  Edge_ , _NaN_  Num(xi)_ 

**==> picture [252 x 10] intentionally omitted <==**

Here, a significant difference between traditional neighbor and natural neighbor is the number of the neighbor. Thus, we may extract more interesting information from a data set by this natural way. 

**Definition 6** (Noise) **.** A data point belongs to noises only if all points except noises reach Stable Searching State and it cannot have only natural neighbor after ~~√~~ _λ_ more rounds. 

**Definition 7** (Natural Neighborhood Graph) **.** When the algorithm reaching the Stable Searching State, the neighborhood structure of the data set constitutes Natural Neighborhood Graph (NaNG). Each vertex _vi_ in this graph represents a data point _xi_ . Two vertexes _xi_ and _xj_ are connected if the data point _xi_ is a natural neighbor of _xj_ . 

The Natural Neighborhood Graph is a nice way of representing the relationship of the data set. In addition, the graph can have different forms depending on its applications, e.g., Weighted Natural Neighborhood Graph (WNaNG) in NaNE calculation and Maximum Neighborhood Graph (MNG) in outlier detection. 

## _3.2.2. Characteristics analysis of NaN method_ 

**Theorem 1** (The invariant property of the NaN) **.** _If xi is a natural neighbor of xj when the algorithm doesn’t reach the Searing Stable State, it is true that xi will be a natural neighbor of xj when the algorithm reaching the Searing Stable._ 

**==> picture [252 x 25] intentionally omitted <==**

## **Proof.** 

> _[r]_ 1. _KNNr(xi)_ =[�] _s_ =1[{] _[f][indKN][N][(][x] i[,][s][)]_[}][⇒] _[KNN][r][(][x] i[)]_[⊆] _[KNN] λ[(][x] i[)][,][r]_[≤] _[λ]_ 2. _xi_ ∈ _KNNr_ ( _xj_ )∧ _xj_ ∈ _KNNr_ ( _xi_ )⇒ _xi_ ∈ _KNNλ_ ( _xi_ )∧ _xj_ ∈ _KNNλ_ ( _xi_ ) 3. _xi_ ∈ _NN_ ( _xj_ )∧ _xj_ ∈ _NN_ ( _xi_ ) □ 

**Theorem 2** (The stability of Natural Neighbor Eigenvalue) **.** _Natural neighbor eigenvalue maintain its stability after repeated trials of the same data set._ 

The following is the description of natural neighbor algorithm. 

Here _λ_ is the value of NaNE, each element of set _NaN_  Edge_ is a set of edge which consists with two vertex(or one more vertex denote the weight of edge when WNaNG is used), _NaN_  Num(xi)_ is the record of neighbor number of each data _xi_ . Recall that, _findKNN_ ( _xi_ , _r_ , _T_ )denote the function of KNN searching which return the _r_ − _th_ nearest neighbor of point i, by using _k_ -d tree T. In Algorithm 1, function _count(NaN_  Num(xi)_ == 0 _)_ calculate the number of zero-natural-neighbor points, function _repeat_ ( _cnt_ ) calculate the repetition of variable _cnt_ . Here the Stable Searching State is determined by step 16. It is a slack rule, in order to avoid the destructive effect of noises in the data set. By the help of the functions _count(NaN_  Num(xi)_ == 0 _)_ and _repeat_ ( _cnt_ ), regardless of whether the noises exist, the algorithm can return the right result without the pre-processing step to denoise the data set. 

The time complexity of this algorithm is _O_ ( _n_ ∗ log _n_ ). Algorithm 1 first creates a _k_ -d tree of the data set, and the time complexity of this step is _O_ ( _n_ ∗ log _n_ ). After that, for each _r_ , the complexity of natural neighbor searching is _O_ ( _n_ ∗ log _n_ ), so the complexity of the rest steps is _O_ ( _λ_ ∗ _n_ ∗ log _n_ ). The value range of _λ_ must 2 ≤ _λ < n_ , it is generally 6 or 7, and for high-dimensional or irregular data sets, the _λ_ will be more than 20 but less than 30. 

## **Proof.** 

1. Assume that NaNE doesn’t maintain its stability, means that there exist at least two tests whose results are unequal. Let _X_ = { _x_ 1 _, x_ 2 _, x_ 3 _, . . . , xn_ } ∪ { _noises_ } is the data set, the two eigenvalues are _λ_ and _λ_[′] in test T and test T’, and _λ < λ_[′] . 

2. From algorithm 1 we can know that, during repeated trials of the same data set, the distance matrix maintain its stability. 

3. Let _t_ = _λ_[′] − 1 _,_ so _λ_ ≤ _t < λ_[′] . There is a point _xi_ ∈ _X_ and _numNaNr(xi)_[′] = 0 when _r_ = _t_ because _λ_[′] is a NaNE in test T’. 

4. Also _numNaNr_ ( _xi_ ) = 0 when _r_ = _t_ because _λ_ is a NaNE in test T and _λ_ ≤ _t_ . 

5. It follows that there is a point _xj_ in test T, and ( _xi_ ∈ _KNNr_ ( _xj_ ))∧( _xj_ ∈ _KNNr_ ( _xi_ )) . 

6. By step 2 we know that ∀ _xi_ ∈ _X_ , ∀ _r_ ∈ _N_ , _KNNr_ ( _xi_ ) is unchanged. 7. ( _xi_ ∈ _KNNr_ ( _xj_ ))∧( _xj_ ∈ _KNNr_ ( _xi_ ))in test T’ is also true, and thus _numNaNr_ ( _xi_ )[′] ≥ 1. 

8. By step 3 _numNaNr(xi)_[′] = 0 is true, which contradicts that _numNaNr_ ( _xi_ )[′] ≥ 1 in step 7 when _r_ = _t_ . 

9. assumption is invalid. □ 

_Q. Zhu et al. / Pattern Recognition Letters 80 (2016) 30–36_ 

33 

**Theorem 3** (The stability of Natural Neighbor Method) **.** _Natural neighbor method maintains its stability after repeated trials of the same data set._ 

**Proof.** We improve the argument from the previous proof, refining the induction step. ∀ _xi_ ∈ _X_ , ∀ _r_ ∈ _N_ , _KNNr_ ( _xi_ ) is unchanged, and also _λ_ is unchanged. When _r_ = _λ,_ ∀ _xi_ ∈ _X_ , _KNNr_ ( _xi_ ) is unchanged. It follows that ∀ _xi_ ∈ _X_ , _NNr_ ( _xi_ ) is unchanged. Hence, the natural neighborhood of each point, NaNE and NaNG maintains its stability. □ 

## _3.3. A fast Natural Neighbor Eigenvalue estimating algorithm_ 

From the beginning, we know that the choice of _k_ is essential in KNN method. In fact, _k_ can be regarded as one of the most important factors that can strongly influence the quality of the result. Natural Neighbor Eigenvalue can be used to help the traditional KNN method avoiding the problem of parameter selection. Thus a new algorithm is proposed to estimate the optimal _k_ effectively and exactly. 

**Definition 8** (Key vertex of Natural Neighborhood Graph) **.** Let _G_ = _(V, E)_ denote NaNG, _Vzero_ ( _r_ ) is a subset of _V_ and _Vzero(r)_ = { _x_ | _nb(x)_ == 0} _,_ means the set of vertexes which have no neighbor when the searching depth is _r_ . The vertexes set _Vkey_ = { _vkey_ | _vkey_ ∈ _Vzero(λ_ − 1 _)_ − _Vzero(λ)_ } is the set of all key vertexes. 

Note that the number of _Vkey_ : | _Vkey_ | ≥ 1 . Recall that Weighted Natural Neighborhood Graph (WNaNG) is a special form of NaNG which we mentioned previously. 

**Definition 9** (Weighted Natural Neighborhood Graph) **.** Weighted Natural Neighborhood Graph associates a weight with every edge in Natural Neighborhood Graph. the weight of each edge identified the searching round of two vertexes becomes natural neighbors. 

**Lema 1.** Let _Gweight_ = _(V, E)_ is WNaNG, _neighborSort(x, y)_ = _k_ denote _x_ is the kth nearest neighbor of _y_ , the weight of an edge ( _x_ , _y_ ) is defined as follows: 

## _weight(x, y)_ = max[ _neighborSort(x, y), neighborSort(y, x)_ ] 

Here weight(e) results in _λ_ if one of its vertex is a key vertex. Our goal is to design an effective algorithm to calculate NaNE of the data set, and the key vertex searching is an essential part of that. As we know, the weight of each key edge is equal to NaNE in WNaNG, and thus it is easy to calculate the eigenvalue if a point in the data set is found as a key vertex in WNaNG. 

The time complexity of this algorithm is _O_ ( _n_ ∗log _n_ ). Algorithm 2 firstly creates a _k_ -d tree of the data set, and the time complexity of this step is _O_ ( _n_ ∗log _n_ ). The complexity of step 3–11 in each circle is _O_ ( _zeroNum_ ∗log _n_ ), and _zeroNum_ begins with n and drops exponentially, so the complexity of all circles similar to _O_ ( _n_ ∗log _n_ ). The last steps aims at the vertexes without neighbor after steps 11, the number of them are too small after the exponentially drops, so their complexity can be ignored. 

## **4. Experimental evaluation** 

In general, the proposed NaN algorithm is not a stand-alone algorithm; it is always integrated with other application algorithm for different areas. So in this section, firstly we just show NaNG in some characteristic data sets. Secondly, we experimentally analyze the stability of NaN method. Thirdly, we performed a comparative study of NaN and other competing neighborhood construction algorithms for clustering and outlier detection. All algorithms and experiments run on Matlab R2010a. 

||**Algorithm** **2** Natural neighbor eigenvalue estimating algorithm.|**Algorithm** **2** Natural neighbor eigenvalue estimating algorithm.|**Algorithm** **2** Natural neighbor eigenvalue estimating algorithm.|**Algorithm** **2** Natural neighbor eigenvalue estimating algorithm.|
|---|---|---|---|---|
||1:|Create a _k_ -d tree T from data set X|||
||2:|Initial: _r_ = 1 , _zeroNum_ = _N_, _v_ _ertexW_ _ithoutNeighbor_ = _X_|||
||3: <br>4: <br>5:<br>6:|Find rth neighbor y of each point x in _v_ _ertexW_ _ithoutNeighbor_<br>by using _k_ -d tree T<br> **if** x belongs to y’s frst r neighbors **then**<br>_zeroNum_ = _zeroNum_ −1<br>Remove x and y from _v_ _ertexW_ _ithoutNeighbor_|||
||7:|**end** **if**|||
||8:|**if** _zeroNum_ is changed **then**|||
||9:|_r_ = _r_ + 1|||
||10:|Return to step 3|||
||11:|**end** **if**|||
||12:|**if** _zeroNum_  = 0 **then**|||
||13:|Find frst r neighbors { _y_ 1 _,_ _y_ 2 _,_ _._ _._ _._ _,_ _y_ _r_ } of|each point x in||
|||_v_ _ertexW_ _ithoutNeighbor_|||
||14:|_weight(x_ _)_ = _min_ _(weight(y_ _i_ _,_ _x_ _))_|||
||15:|Sort all unequal weights and let r=weight(1), _weight(_1_)_ _<_|||
|||_weight(_2_)_ _<_ · · ·_<_ _weight(k_ _)_ ( _k_ ≤_zeroNum_ + 1 )|||
||16:<br>17:|_λ_= _weight(i_ _)_ if _weight(i_ + 1_)_ −_weight(i_ _)_ ≤<br> **else** _λ_= _r_|�|_weight(i_ _)_|
||18:|**end** **if**|||
||19:|Return: _λ_|||



## _4.1. Natural Neighborhood Graph_ 

In order to show the characteristics of NaN method intuitively, the neighborhood graphs of NaN and KNN are presented. The graphs of four synthetic data sets (see in Fig. 1) are 2-dimensional, which makes the validation easier from just visualization. Train [19] distributes as four clusters of different size and various sharps with outliers. Flame [20] is generated as a large arrow and two noise. Compound [21] is composed of six different structures of clusters, where there are connected clusters, noise and embeddedcluster. Spiral and 3D-spiral [22] consists of three spiral clusters. Fig. 1 shows that the neighborhood graph of our method wins a higher performance on representing the relationship of the data set. 

It can be seen from Fig. 1 that NaNG can maintain the basic shape of the data, and present a reasonable natural neighbor eigenvalue and cluster result. Besides, the outliers in train are significantly identified, and there is no short-circuit error in spirals. The experimental results show that NaN method can provide a perfect neighborhood graph without any priori information about the data set. Traditional neighborhood graphs(KNN in Fig. 1(b) and (c)) can reach a same effect if they choose a good parameter under some circumstances, and sometimes their shortage is unavoidable. 

## _4.2. The stability of Natural Neighbor Eigenvalue_ 

Firstly, to perform the statistical test for the stability of natural neighbor eigenvalue, 200 uniform data sets with points number _N_ ranging from 500 to 1000 are generated. Fig. 2.a shows that the eigenvalue can maintain its stability in uniform distribution, the value is nearly equal to six. And then, to perform the statistical test for the stability of natural neighbor eigenvalue, 200 Gaussian data sets with _N_ ranging from 500 to 1000 are generated. Fig. 2.b shows that the eigenvalue can maintain its stability in Gaussian distribution, the value is nearly equal to eight. 

The result in Fig. 2 shows that: 

1. Whether or not the data scale is equal, the eigenvalue in uniform distribution has a great difference of which in Gaussian distribution. 

**==> picture [8 x 6] intentionally omitted <==**

**----- Start of picture text -----**<br>
34<br>**----- End of picture text -----**<br>


**==> picture [168 x 7] intentionally omitted <==**

**----- Start of picture text -----**<br>
Q. Zhu et al. / Pattern Recognition Letters 80 (2016) 30–36<br>**----- End of picture text -----**<br>


**==> picture [251 x 349] intentionally omitted <==**

**Fig. 1.** The neighborhood graph of NaN(no parameter) and KNN method. (a) The result of NaN method (include the eigenvalue and the neighborhood graph); (b) and (c): The results of KNN method for different numbers of parameter _k_ . From top to bottom the data sets are: Train, Flame, Compound Spiral and 3D-Spiral. 

**==> picture [217 x 98] intentionally omitted <==**

**----- Start of picture text -----**<br>
uniform distribution  Gaussian distribution<br>mean=6.472  var=1.316 mean=7.848  var=2.91765<br>8<br>10<br>6<br>4 5<br>2<br>0 0<br>500 600 700 800 9001000 500 600 700 800 9001000<br>data scale data scale<br>(a) uniform distribution (b) Gaussian distribution<br>mean value & Variance mean value & Variance<br>Natural Neighbor Eigenvalue Natural Neighbor Eigenvalue<br>**----- End of picture text -----**<br>


**Fig. 2.** Natural Neighbor Eigenvalue(mean value & Variance in 200 times), N ranging from 500 to 1000. (a) Uniform (Mean = 6.472, Var = 1.316). (b) Gaussian (Mean = 7.848, Var = 2.91765). 

2. Natural neighbor eigenvalue maintain its stability after repeated trials of the data set of different scale. 

These experimental results demonstrate the robustness of the proposed approach. 

## _4.3. KNN method based on Natural Neighbor Eigenvalue_ 

In this section, Natural Neighbor Eigenvalue(NaNE) is used to be the parameter of _k_ in traditional KNN method. To demonstrate the generality of our method, two basic application fields, namely, outlier detection and classification are used for performance comparisons. 

**==> picture [241 x 412] intentionally omitted <==**

**----- Start of picture text -----**<br>
1 LOF<br>30 k=NaNE INFLO<br>0.8<br>INS<br>20 0.6 k= ( N ) KNN<br>0.4<br>10<br>0.2<br>0<br>0<br>0 20 40 60 80<br>0 10 20 30 K<br>10 1<br>0.8 LOF<br>5 k=NaNE INFLO<br>0.6 INS<br>0 k= ( N ) KNN<br>0.4<br>−5 0.2<br>0<br>−10 0 20 40 60 80<br>−15 −10 −5 0 5 10 K<br>4 1 LOF<br>INFLO<br>3 0.8<br>k=NaNE INS<br>2 0.6 KNN<br>1 0.4<br>0.2 k= ( N )<br>0<br>0<br>−1 0 20 40 60 80<br>−1 0 1 2 3 4 K<br>12 1<br>k=NaNE<br>10 0.8 k= ( N )<br>8<br>0.6<br>6 LOF<br>0.4<br>INFLO<br>4<br>0.2 INS<br>2 KNN<br>0<br>0 0 20 40 60 80<br>0 5 10 K<br>(a) data sets (b) accuracy<br>accuracy<br>accuracy<br>accuracy<br>accuracy<br>**----- End of picture text -----**<br>


**Fig. 3.** Detection accuracies of the four detection methods over a range of _k_ values (0,80). The solid line indicates the accuracies of four methods when we use NaNE to be the parameter k, the broken line indicates ~~√~~ _N_ . 

Outlier detection: a comparative study based on four synthetic data sets [23] was conducted in order to show the effectiveness of the proposed method. The data sets were designed to consider the various cluster patterns, different degrees of cluster density, and different cluster sizes in order to evaluate different methods in a harsh testing environment. Fig. 3 shows the test data sets and the outlier detection results of four methods: KNN, LOF, INFLO and INS. Our method is significantly better than the choice of ~~√~~ _N_ in the four data sets. And more importantly, our method can offer a flexible parameter which is suited for every data set to achieve a high outlier detection accuracy. 

Classification: we have experimented with five data sets from the UCI machine learning data repository for the evaluation of the proposed method using 10-fold partitioning. Classification accuracy of the KNN method of our eigenvalue(NaNE) is compared with that of the KNN algorithm with _k_ = 1,3,5 [24] and _k_ =[√] _n_ [25]. In this paper, the Euclidean distance is used for performance comparisons. Classification accuracies and precisions are shown in Table 1. 

From Table 1, overall NaNE method achieves higher accuracy and precision when the Euclidean distance is considered. Our method wins in 3 out of 5 cases over the choice of _k_ = ~~√~~ _N_ . 

_Q. Zhu et al. / Pattern Recognition Letters 80 (2016) 30–36_ 

35 

**Table 1** 

Comparison of accuracy & precision of KNN parament selection with Euclidean distance. 

||Data sets|_k_ = 1|_k_ = 3|_k_ = 5|_k_ = ~~√~~<br>_n_|_k_ = _NaNE_|
|---|---|---|---|---|---|---|
|**Accuracy**|CANC.|91.633|92.476|92.970|93.145|93.656|
||VEHI.|64.935|62.151|56.850|65.891|63.676|
||SONA.|81.997|71.676|70.969|79.891|82.202|
||IONO.|86.639|84.815|88.311|84.853|87.793|
||IRIS|95.733|96.533|97.061|97.201|96.288|
|**Precision**|CANC.|91.505|92.307|92.888|93.139|93.664|
||VEHI.|64.197|64.237|60.324|59.008|64.696|
||SONA.|82.140|82.364|72.161|70.786|80.077|
||IONO.|88.868|89.128|87.620|81.649|87.316|
||IRIS|96.266|95.544|96.842|96.681|97.438|
|**Overall**||84.392|83.124|81.600|82.225|84.681|



**==> picture [245 x 113] intentionally omitted <==**

**----- Start of picture text -----**<br>
a b<br>BREAST TISSUE KNOWLEDGE<br>KNN 1<br>0.7 ENN KNN<br>NaNE 0.9 ENN<br>0.6 Na NE<br>0.8<br>0.5<br>0.4 0.7<br>0.3 0.6<br>0 20 40 0 50 100<br>k k<br>Accuracy Accuracy<br>**----- End of picture text -----**<br>


**Fig. 4.** Classification accuracies of KNN and ENN methods over a range of _k_ . The solid line indicates the accuracies of two method when we use NaNE to be the parameter _k_ . 

Particularly, the classification precision of the proposed method wins in 5 out of 5 cases over the choice of _k_ = √ _N_ . 

## _4.4. ENN method based on Natural Neighbor Eigenvalue_ 

Recently, based on MkNN method, Tang and He propose an Extended nearest neighbor (ENN) Method for classification which makes use of the two-way communication style [16]. Unlike the classic KNN rule which only considers the nearest neighbors of a test sample to make a classification decision, ENN method considers not only who are the nearest neighbors of the test sample, but also who consider the test sample as their nearest neighbors. We experiment with 15 data sets from the UCI machine learning data repository for the evaluation of the proposed method using 10-fold partitioning. We set a continuously changing _k_ in first two data sets, and choose the parameter _k_ similar to KNN classification experiment in the last data sets. 

Fig. 4 firstly demonstrates the effectiveness of the ENN method. Furthermore, it is clear that the parameter choice problem still exists in ENN, and our NaNE provides a good approach. Because of the inner relation between KNN and MkNN, both of them have the similar parameter selection problem, and NaNE can help MkNN based method choose the parameter _k_ without any priori knowledge. 

From Table 2, our method wins in 2 out of 13 cases over all other choices, and it is very close to the best one in most situations. Overall, NaNE method achieves the highest accuracy. This result demonstrates the universality of NaNE, and this characteristic exists in most nearest neighbor based methods. Therefore, we have the chance to innovate and solve those problems in KNN, RkNN and MkNN with our NaNE, or more NaN based method. 

**Table 2** Accuracy comparison of ENN parament selection. 

|Data sets|_k_ = 1|_k_ = 3|_k_ = 5|_k_ = ~~√~~<br>_n_|_k_ = _NaNE_|
|---|---|---|---|---|---|
|IRIS|96 .0 0 0|95 .333|94 .0 0 0|96 .0 0 0|95 .333|
|DIAB.|100 .0 0 0|100 .0 0 0|100 .0 0 0|100 .0 0 0|100 .0 0 0|
|ECOL.|73 .770|74 .091|77 .344|79 .768|77 .995|
|HABE.|69 .806|60 .677|68 .215|73 .763|71 .806|
|IONO.|80 .325|84 .024|86 .016|86 .0 0 0|80 .0 0 0|
|SONA.|43 .214|45 .095|40 .690|43 .643|42 .262|
|VEHI.|62 .294|63 .464|64 .525|60 .745|63 .700|
|WINE|69 .4 4 4|67 .320|68 .366|64 .477|68 .399|
|SEGE.|66 .667|65 .238|66 .667|65 .238|68 .095|
|CANC.|90 .695|91 .563|91 .917|92 .801|92 .976|
|LETT.|29 .975|30 .305|30 .195|22 .050|28 .580|
|LIBR.|33 .333|33 .111|30 .4 4 4|22 .222|33 .111|
|PAGE.|79 .787|73 .758|78 .910|88 .411|87 .114|
|**Overall**|68 .870|67 .998|69 .022|68 .855|69 .952|



## _4.5. An outlier detection algorithm based on natural neighbor_ 

Recently, a density-based algorithm for outlier detection based on natural neighbor is proposed [26]. It is a no-parametric algorithm with well-deserved adaptation for both synthetic data sets and real data sets. In that paper, Maximum Neighborhood Graph (MNG), a new form of NaNG is constructed for outlier mining and gains a good result. 

## **5. Conclusions** 

Inspired by the friendship of human society, in this work we present the natural neighbor method, NaN. In contrast to the traditional neighbor methods, NaN is parameter-free, and it finds multiple-valued neighbors of each data point by considering the characteristics of the data set. Our method can improve the performance in handling noise and manifold data. We present the effectivity of NaN method on the outlier detection and classification. It can also be used in other areas such as clustering, image segmentation, and face recognition, insteading of KNN method and win a better performance. 

Natural neighbor method is a new thinking about nearest neighbor method, further work should address the reduction of the complexity and incorporation of better application areas. 

## **Acknowledgments** 

This work was supported by the National Nature Science Foundation of China (No. 61272194 and No. 61073058) Natural Science Foundation Project of CQ CSTC (cstc2013jcyjA40049) and the Fundamental Research Funds for the Central Universities(106112013CDJZR180015). 

## **References** 

- [1] K.H. Ambert, A.M. Cohen, k-information gain scaled nearest neighbors: A novel approach to classifying protein-protein interaction-related documents., IEEE/ACM Trans. Comput. Biol. Bioinf. 9 (1) (2011) 305–310. 

- [2] B. McFee, C. Galleguillos, G. Lanckriet, Contextual object localization with multiple kernel nearest neighbor., IEEE Trans. Image Process. 20 (2) (2011) 570–585. 

- [3] G. Bhattacharya, K. Ghosh, A.S. Chowdhury, Outlier detection using neighborhood rank difference, Pattern Recognit. Lett. 60 (2015) 24–31. 

- [4] S.S. Stevens, S.S. Stevens, Mathematics, measurement, and psychophysics., S.S.Stevens Handbook of Experimental Psychology, 1951, pp. 1–49. 

- [5] J. Wang, P. Neskovic, L.N. Cooper, Improving nearest neighbor rule with a simple adaptive distance measure., Pattern Recognit. Lett. 28 (2) (2006) 43–46. 

- [6] S. Garcia, J. Derrac, J.R. Cano, F. Herrera, Prototype selection for nearest neighbor classification: taxonomy and empirical study, IEEE Trans. Pattern Anal. Mach. Intell. 34 (3) (2011) 417–435. 

- [7] F. Qian, K. Chiew, Q. He, H. Huang, Mining regional co-location patterns with knng, J. Intell. Inf. Syst. 42 (3) (2013) 485–505, doi:10.1007/ s10844-013-0280-5. 

_Q. Zhu et al. / Pattern Recognition Letters 80 (2016) 30–36_ 

36 

- [8] A.K. Ghosh, On optimum choice of k in nearest neighbor classification, Comput. Stat. Data Anal. 50 (11) (2006) 3113–3123. 

- [9] A.K. Ghosh, On nearest neighbor classification using adaptive choice of k, J. Comput. Graph. Stat. 16 (2) (2007) 482–502. 

- [10] C. Domeniconi, J. Peng, D. Gunopulos, Locally adaptive metric nearest neighbor classification, in: Proceedings of the IEEE Transaction on Pattern Analysis and Machine Intelligence, 2002, pp. 1281–1285. 

- [11] G. Bhattacharya, K. Ghosh, A.S. Chowdhury, An affinity-based new local distance function and similarity measure for KNN algorithm., Pattern Recognit. Lett. 33 (3) (2012) 356–363. 

- [12] F. Korn, S. Muthukrishnan, Influence sets based on reverse nearest neighbor queries., Sigmod Record 29 (2) (2000) 201–212. 

- [13] M.L. Yiu, N. Mamoulis, Reverse nearest neighbors search in ad hoc subspaces, IEEE Trans. Knowl. Data Eng. 19 (3) (2007) 412–426. 

- [14] WANG, CHAI, A pruning based continuous RKNN query algorithm for large k, Chin. J. Electr. 3 (2012) 523–527. 

- [15] M. Brito, E. Chvez, A. Quiroz, J. Yukich, Connectivity of the mutual k-nearest-neighbor graph in clustering and outlier detection, Stat. Probab. Lett. 35 (1) (1997) 33–42. 

- [16] B. Tang, H. He, Enn: Extended nearest neighbor method for pattern recognition [research frontier], IEEE Comput. Intell. Mag. 10 (3) (2015) 52–60. 

- [17] P. Shivakumara, A. Dutta, T.Q. Phan, C.L. Tan, U. Pal, A novel mutual nearest neighbor based symmetry for text frame classification in video, Pattern Recognit. 44 (8) (2011) 1671–1683. 

- [18] H. Huang, Y. Gao, K. Chiew, L. Chen, Q. He, Towards effective and efficient mining of arbitrary shaped clusters, in: ICDE, 2014, pp. 28–39. 

- [19] T. Inkaya, S. Kayalgil, N.E. zdemirel, An adaptive neighbourhood construction algorithm based on density and connectivity, Pattern Recognit. Lett. 52 (2015) 17–24. 

- [20] L. Fu, E. Medico, Flame, a novel fuzzy clustering method for the analysis of dna microarray data, Bmc Bioinf. 8 (1) (2007) 1–15. 

- [21] C.T. Zahn, Graph-theoretical methods for detecting and describing gestalt clusters, IEEE Trans. Comput. 20 (1) (1971) 68–86. 

- [22] H. Chang, D.-Y. Yeung, Robust path-based spectral clustering, Pattern Recognit. 41 (1) (2008) 191–203. 

- [23] J. Ha, S. Seok, J.S. Lee, Robust outlier detection using the instability factor, Knowl. Based Syst. 63 (3) (2014) 15–23. 

- [24] K. Kozak, M. Kozak, K. Stapor, Weighted k-nearest-neighbor techniques for high throughput screening data, Int. J. Biomed. Sci 1 (2006) 155–160. 

- [25] P. Mitra, C.A. Murthy, S.K. Pal, Unsupervised feature selection using feature similarity, IEEE Trans. Pattern Anal. Mach. Intell. 24 (3) (2002) 301–312. 

- [26] J. Huang, Q. Zhu, L. Yang, J. Feng, A non-parameter outlier detection algorithm based on natural neighbor, Knowl. Based Syst. 92 (2016) 71–77. 

