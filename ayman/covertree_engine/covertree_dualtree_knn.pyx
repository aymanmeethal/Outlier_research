# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
import numpy as np
cimport numpy as np
from libc.math cimport sqrt
from libc.stdlib cimport malloc, free
from cython.parallel cimport prange

cdef double INF = float("inf")


cdef struct Ctx:
    double* data
    Py_ssize_t nfeat
    Py_ssize_t* C
    double* R
    unsigned char* LF
    double* PCD
    Py_ssize_t* cstart
    Py_ssize_t* cnum
    Py_ssize_t* cval
    Py_ssize_t* lstart
    Py_ssize_t* lend
    Py_ssize_t* leafpts
    double* hd
    Py_ssize_t* hi
    Py_ssize_t* hs
    Py_ssize_t k
    double* bqv
    long* bqep
    long epoch


cdef inline double _eucl(const double* a, const double* b, Py_ssize_t d) noexcept nogil:
    cdef double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, t
    cdef Py_ssize_t i = 0, m = (d // 4) * 4
    while i < m:
        t = a[i] - b[i]; s0 = s0 + t * t
        t = a[i + 1] - b[i + 1]; s1 = s1 + t * t
        t = a[i + 2] - b[i + 2]; s2 = s2 + t * t
        t = a[i + 3] - b[i + 3]; s3 = s3 + t * t
        i = i + 4
    while i < d:
        t = a[i] - b[i]; s0 = s0 + t * t
        i = i + 1
    return sqrt(s0 + s1 + s2 + s3)


cdef inline void _sift_up(double* hd, Py_ssize_t* hi, Py_ssize_t pos) noexcept nogil:
    cdef Py_ssize_t parent, ti
    cdef double td
    while pos > 0:
        parent = (pos - 1) >> 1
        if hd[pos] > hd[parent]:
            td = hd[pos]; hd[pos] = hd[parent]; hd[parent] = td
            ti = hi[pos]; hi[pos] = hi[parent]; hi[parent] = ti
            pos = parent
        else:
            break


cdef inline void _sift_down(double* hd, Py_ssize_t* hi, Py_ssize_t size, Py_ssize_t pos) noexcept nogil:
    cdef Py_ssize_t child, rc, ti
    cdef double td
    while True:
        child = 2 * pos + 1
        if child >= size:
            break
        rc = child + 1
        if rc < size and hd[rc] > hd[child]:
            child = rc
        if hd[child] > hd[pos]:
            td = hd[pos]; hd[pos] = hd[child]; hd[child] = td
            ti = hi[pos]; hi[pos] = hi[child]; hi[child] = ti
            pos = child
        else:
            break


cdef inline void _push(double* hd, Py_ssize_t* hi, Py_ssize_t* size, Py_ssize_t k, double d, Py_ssize_t idx) noexcept nogil:
    if size[0] < k:
        hd[size[0]] = d; hi[size[0]] = idx; size[0] += 1
        _sift_up(hd, hi, size[0] - 1)
    elif d < hd[0]:
        hd[0] = d; hi[0] = idx
        _sift_down(hd, hi, size[0], 0)


cdef inline double _kth(Ctx* x, Py_ssize_t p) noexcept nogil:
    if x.hs[p] < x.k:
        return INF
    return x.hd[p * x.k]


cdef double _bq(Ctx* x, Py_ssize_t e) noexcept nogil:
    if x.bqep[e] == x.epoch:
        return x.bqv[e]
    cdef Py_ssize_t i, p
    cdef double v, mx = 0.0, mn = INF
    for i in range(x.lstart[e], x.lend[e]):
        p = x.leafpts[i]
        v = _kth(x, p)
        if v > mx:
            mx = v
        if v < mn:
            mn = v
    cdef double b = mn + 2.0 * x.R[e]
    if b > mx:
        b = mx
    x.bqep[e] = x.epoch
    x.bqv[e] = b
    return b


cdef void _dtt(Ctx* x, Py_ssize_t a, Py_ssize_t b, double dab) noexcept nogil:
    cdef double ra = x.R[a], rb = x.R[b]
    cdef double dmin = dab - ra - rb
    if dmin < 0:
        dmin = 0.0
    if dmin >= _bq(x, a):
        return
    cdef Py_ssize_t pa, pb
    if x.LF[a] and x.LF[b]:
        pa = x.C[a]; pb = x.C[b]
        if pa != pb:
            _push(x.hd + pa * x.k, x.hi + pa * x.k, &x.hs[pa], x.k, dab, pb)
            x.epoch += 1
        return

    cdef bint aleaf = x.LF[a]
    cdef bint bleaf = x.LF[b]
    cdef Py_ssize_t qcs = 0, qcn, rcs = 0, rcn
    if aleaf:
        qcn = 1
    else:
        qcs = x.cstart[a]; qcn = x.cnum[a]
    if bleaf:
        rcn = 1
    else:
        rcs = x.cstart[b]; rcn = x.cnum[b]
    cdef Py_ssize_t maxc = qcn * rcn

    cdef double kbuf[128]
    cdef double dbuf[128]
    cdef Py_ssize_t qbuf[128]
    cdef Py_ssize_t rbuf[128]
    cdef double* kk = kbuf
    cdef double* dd_ = dbuf
    cdef Py_ssize_t* qq = qbuf
    cdef Py_ssize_t* rr = rbuf
    cdef bint alloc = False
    if maxc > 128:
        kk = <double*> malloc(maxc * sizeof(double))
        dd_ = <double*> malloc(maxc * sizeof(double))
        qq = <Py_ssize_t*> malloc(maxc * sizeof(Py_ssize_t))
        rr = <Py_ssize_t*> malloc(maxc * sizeof(Py_ssize_t))
        alloc = True

    cdef Py_ssize_t iq, ir, qc, rc, j, m, t1, t2
    cdef double dc, key, lb, termq, termr, tk, td, bqc, rqc
    cdef double* qptr
    j = 0
    for iq in range(qcn):
        qc = a if aleaf else x.cval[qcs + iq]
        termq = 0.0 if qc == a else x.PCD[qc]
        bqc = _bq(x, qc)
        rqc = x.R[qc]
        qptr = x.data + x.C[qc] * x.nfeat
        for ir in range(rcn):
            rc = b if bleaf else x.cval[rcs + ir]
            termr = 0.0 if rc == b else x.PCD[rc]
            lb = dab - termq - termr - rqc - x.R[rc]
            if lb > 0.0 and lb >= bqc:
                continue
            dc = _eucl(qptr, x.data + x.C[rc] * x.nfeat, x.nfeat)
            key = dc - rqc - x.R[rc]
            if key < 0.0:
                key = 0.0
            kk[j] = key; dd_[j] = dc; qq[j] = qc; rr[j] = rc; j += 1
    for iq in range(1, j):
        tk = kk[iq]; td = dd_[iq]; t1 = qq[iq]; t2 = rr[iq]
        m = iq
        while m > 0 and kk[m - 1] > tk:
            kk[m] = kk[m - 1]; dd_[m] = dd_[m - 1]; qq[m] = qq[m - 1]; rr[m] = rr[m - 1]
            m -= 1
        kk[m] = tk; dd_[m] = td; qq[m] = t1; rr[m] = t2
    for iq in range(j):
        if kk[iq] < _bq(x, qq[iq]):
            _dtt(x, qq[iq], rr[iq], dd_[iq])

    if alloc:
        free(kk); free(dd_); free(qq); free(rr)


cdef object _flatten(tree):
    root = tree.root
    data = np.ascontiguousarray(tree.data_arr, dtype=np.float64)
    n = data.shape[0]
    C = []; R = []; LF = []; PCD = []; KIDS = []; LR = []
    LEAF = []

    def build(nd, ppt):
        pc = 0.0 if ppt < 0 else float(np.sqrt(((data[ppt] - data[nd.point_index]) ** 2).sum()))
        if not nd.children:
            e = len(C)
            C.append(nd.point_index); R.append(0.0); LF.append(1); PCD.append(pc); KIDS.append(())
            ls = len(LEAF); LEAF.append(nd.point_index); LR.append((ls, ls + 1))
            return e
        ls = len(LEAF)
        ch = [build(c, nd.point_index) for c in nd.children]
        se = len(C)
        C.append(nd.point_index); R.append(0.0); LF.append(1); PCD.append(0.0); KIDS.append(())
        LEAF.append(nd.point_index); LR.append((len(LEAF) - 1, len(LEAF)))
        ch.append(se)
        le = len(LEAF)
        e = len(C)
        C.append(nd.point_index); R.append(float(nd.max_dist)); LF.append(0); PCD.append(pc); KIDS.append(ch)
        LR.append((ls, le))
        return e

    rootE = build(root, -1)
    ne = len(C)
    cstart = np.empty(ne, dtype=np.intp); cnum = np.empty(ne, dtype=np.intp)
    cflat = []
    for e in range(ne):
        cstart[e] = len(cflat); cnum[e] = len(KIDS[e])
        cflat.extend(KIDS[e])
    lr = np.array(LR, dtype=np.intp)
    return (data, rootE,
            np.array(C, dtype=np.intp), np.array(R, dtype=np.float64),
            np.array(LF, dtype=np.uint8), np.array(PCD, dtype=np.float64),
            cstart, cnum,
            np.array(cflat, dtype=np.intp) if cflat else np.zeros(1, dtype=np.intp),
            np.ascontiguousarray(lr[:, 0]), np.ascontiguousarray(lr[:, 1]),
            np.array(LEAF, dtype=np.intp))


def all_knn_dualtree(tree, Py_ssize_t k):
    (data, rootE, C, R, LF, PCD, cstart, cnum, cval, lstart, lend, leafpts) = (tree if isinstance(tree, tuple) else _flatten(tree))
    cdef Py_ssize_t n = data.shape[0]
    cdef Py_ssize_t nfeat = data.shape[1]
    cdef Py_ssize_t ne = C.shape[0]
    cdef np.ndarray[np.intp_t, ndim=2] oi = np.full((n, k), -1, dtype=np.intp)
    cdef np.ndarray[double, ndim=2] od = np.full((n, k), INF, dtype=np.float64)
    if n == 0:
        return oi, od

    cdef np.ndarray[double, ndim=2, mode="c"] cdata = data
    cdef np.ndarray[np.intp_t] cC = C
    cdef np.ndarray[double] cR = R
    cdef np.ndarray[np.uint8_t] cLF = LF
    cdef np.ndarray[double] cPCD = PCD
    cdef np.ndarray[np.intp_t] ccs = cstart
    cdef np.ndarray[np.intp_t] ccn = cnum
    cdef np.ndarray[np.intp_t] ccv = cval
    cdef np.ndarray[np.intp_t] cls = lstart
    cdef np.ndarray[np.intp_t] cle = lend
    cdef np.ndarray[np.intp_t] clp = leafpts

    cdef double* hd = <double*> malloc(n * k * sizeof(double))
    cdef Py_ssize_t* hi = <Py_ssize_t*> malloc(n * k * sizeof(Py_ssize_t))
    cdef Py_ssize_t* hs = <Py_ssize_t*> malloc(n * sizeof(Py_ssize_t))
    cdef double* bqv = <double*> malloc(ne * sizeof(double))
    cdef long* bqep = <long*> malloc(ne * sizeof(long))
    cdef Py_ssize_t i
    for i in range(n):
        hs[i] = 0
    for i in range(ne):
        bqep[i] = -1

    cdef Ctx x
    x.data = &cdata[0, 0]; x.nfeat = nfeat
    x.C = <Py_ssize_t*> &cC[0]; x.R = &cR[0]; x.LF = &cLF[0]; x.PCD = &cPCD[0]
    x.cstart = <Py_ssize_t*> &ccs[0]; x.cnum = <Py_ssize_t*> &ccn[0]; x.cval = <Py_ssize_t*> &ccv[0]
    x.lstart = <Py_ssize_t*> &cls[0]; x.lend = <Py_ssize_t*> &cle[0]; x.leafpts = <Py_ssize_t*> &clp[0]
    x.hd = hd; x.hi = hi; x.hs = hs; x.k = k; x.bqv = bqv; x.bqep = bqep; x.epoch = 0

    _dtt(&x, rootE, rootE, 0.0)

    cdef Py_ssize_t j, m, jj, ti
    cdef double td
    for i in range(n):
        m = hs[i]
        for j in range(1, m):
            td = hd[i * k + j]; ti = hi[i * k + j]; jj = j
            while jj > 0 and hd[i * k + jj - 1] > td:
                hd[i * k + jj] = hd[i * k + jj - 1]; hi[i * k + jj] = hi[i * k + jj - 1]; jj -= 1
            hd[i * k + jj] = td; hi[i * k + jj] = ti
        for j in range(m):
            if j < k:
                od[i, j] = hd[i * k + j]; oi[i, j] = hi[i * k + j]

    free(hd); free(hi); free(hs); free(bqv); free(bqep)
    return oi, od


def all_knn_dualtree_parallel(tree, Py_ssize_t k, Py_ssize_t groups=0):
    (data, rootE, C, R, LF, PCD, cstart, cnum, cval, lstart, lend, leafpts) = (tree if isinstance(tree, tuple) else _flatten(tree))
    cdef Py_ssize_t n = data.shape[0]
    cdef Py_ssize_t nfeat = data.shape[1]
    cdef Py_ssize_t ne = C.shape[0]
    cdef np.ndarray[np.intp_t, ndim=2] oi = np.full((n, k), -1, dtype=np.intp)
    cdef np.ndarray[double, ndim=2] od = np.full((n, k), INF, dtype=np.float64)
    if n == 0:
        return oi, od

    import os
    if groups <= 0:
        groups = 4 * (os.cpu_count() or 4)
    frontset = {int(rootE)}
    while len(frontset) < groups:
        cand = -1
        best = -1
        for e in frontset:
            if LF[e] == 0 and cnum[e] > 0:
                sz = lend[e] - lstart[e]
                if sz > best:
                    best = sz; cand = e
        if cand < 0:
            break
        frontset.discard(cand)
        base = cstart[cand]
        for jc in range(cnum[cand]):
            frontset.add(int(cval[base + jc]))
    groots = np.array(sorted(frontset, key=lambda e: int(lend[e] - lstart[e]), reverse=True), dtype=np.intp)

    cdef np.ndarray[double, ndim=2, mode="c"] cdata = data
    cdef np.ndarray[np.intp_t] cC = C
    cdef np.ndarray[double] cR = R
    cdef np.ndarray[np.uint8_t] cLF = LF
    cdef np.ndarray[double] cPCD = PCD
    cdef np.ndarray[np.intp_t] ccs = cstart
    cdef np.ndarray[np.intp_t] ccn = cnum
    cdef np.ndarray[np.intp_t] ccv = cval
    cdef np.ndarray[np.intp_t] cls = lstart
    cdef np.ndarray[np.intp_t] cle = lend
    cdef np.ndarray[np.intp_t] clp = leafpts
    cdef np.ndarray[np.intp_t] cgr = groots
    cdef Py_ssize_t ng = cgr.shape[0]

    cdef double* hd = <double*> malloc(n * k * sizeof(double))
    cdef Py_ssize_t* hi = <Py_ssize_t*> malloc(n * k * sizeof(Py_ssize_t))
    cdef Py_ssize_t* hs = <Py_ssize_t*> malloc(n * sizeof(Py_ssize_t))
    cdef double* bqv = <double*> malloc(ne * sizeof(double))
    cdef long* bqep = <long*> malloc(ne * sizeof(long))
    cdef Ctx* ctxs = <Ctx*> malloc(ng * sizeof(Ctx))
    cdef Py_ssize_t i
    for i in range(n):
        hs[i] = 0
    for i in range(ne):
        bqep[i] = -1

    cdef Py_ssize_t* grp = <Py_ssize_t*> &cgr[0]
    cdef Py_ssize_t re = rootE
    cdef double* dp = &cdata[0, 0]
    cdef Py_ssize_t* Cp = <Py_ssize_t*> &cC[0]
    cdef double* Rp = &cR[0]
    cdef unsigned char* LFp = &cLF[0]
    cdef double* PCDp = &cPCD[0]
    cdef Py_ssize_t* csp = <Py_ssize_t*> &ccs[0]
    cdef Py_ssize_t* cnp = <Py_ssize_t*> &ccn[0]
    cdef Py_ssize_t* cvp = <Py_ssize_t*> &ccv[0]
    cdef Py_ssize_t* lsp = <Py_ssize_t*> &cls[0]
    cdef Py_ssize_t* lep = <Py_ssize_t*> &cle[0]
    cdef Py_ssize_t* lpp = <Py_ssize_t*> &clp[0]

    cdef Py_ssize_t gi, ga
    cdef double d0
    for gi in prange(ng, nogil=True, schedule="dynamic"):
        ctxs[gi].data = dp; ctxs[gi].nfeat = nfeat
        ctxs[gi].C = Cp; ctxs[gi].R = Rp; ctxs[gi].LF = LFp; ctxs[gi].PCD = PCDp
        ctxs[gi].cstart = csp; ctxs[gi].cnum = cnp; ctxs[gi].cval = cvp
        ctxs[gi].lstart = lsp; ctxs[gi].lend = lep; ctxs[gi].leafpts = lpp
        ctxs[gi].hd = hd; ctxs[gi].hi = hi; ctxs[gi].hs = hs; ctxs[gi].k = k
        ctxs[gi].bqv = bqv; ctxs[gi].bqep = bqep; ctxs[gi].epoch = 0
        ga = grp[gi]
        d0 = _eucl(dp + Cp[ga] * nfeat, dp + Cp[re] * nfeat, nfeat)
        _dtt(&ctxs[gi], ga, re, d0)

    cdef Py_ssize_t j, m, jj, ti
    cdef double td
    for i in range(n):
        m = hs[i]
        for j in range(1, m):
            td = hd[i * k + j]; ti = hi[i * k + j]; jj = j
            while jj > 0 and hd[i * k + jj - 1] > td:
                hd[i * k + jj] = hd[i * k + jj - 1]; hi[i * k + jj] = hi[i * k + jj - 1]; jj -= 1
            hd[i * k + jj] = td; hi[i * k + jj] = ti
        for j in range(m):
            if j < k:
                od[i, j] = hd[i * k + j]; oi[i, j] = hi[i * k + j]

    free(hd); free(hi); free(hs); free(bqv); free(bqep); free(ctxs)
    return oi, od


def flatten_tree(tree):
    return _flatten(tree)
