# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
import numpy as np
cimport numpy as np
from libc.math cimport sqrt
from libc.stdlib cimport malloc, free
from cython.parallel cimport prange

np.import_array()

cdef double INF = float("inf")


cdef struct Ctx:
    double* data
    Py_ssize_t nfeat
    Py_ssize_t* C
    double* R
    Py_ssize_t* cstart
    Py_ssize_t* cnum
    Py_ssize_t* cval
    Py_ssize_t* dstart
    Py_ssize_t* dend
    Py_ssize_t* ndc
    Py_ssize_t* subpts
    double* hd
    Py_ssize_t* hi
    Py_ssize_t* hs
    Py_ssize_t k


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


cdef void _dtt(Ctx* x, Py_ssize_t nq, Py_ssize_t nr, bint q_only, bint r_only, double dpiv) noexcept nogil:
    cdef double qm = 0.0 if q_only else x.R[nq]
    cdef double rm = 0.0 if r_only else x.R[nr]
    cdef double dmin = dpiv - qm - rm
    if dmin < 0.0:
        dmin = 0.0
    cdef Py_ssize_t pq = x.C[nq]
    cdef double b = _kth(x, pq) + qm
    cdef double be, v
    cdef Py_ssize_t i, p
    if (not q_only) and x.ndc[nq] <= 64:
        be = 0.0
        for i in range(x.dstart[nq], x.dend[nq]):
            v = _kth(x, x.subpts[i])
            if v > be:
                be = v
        if be < b:
            b = be
    if dmin > b:
        return

    cdef bint qh = (not q_only) and x.cnum[nq] > 0
    cdef bint rh = (not r_only) and x.cnum[nr] > 0
    if not qh and not rh:
        if pq != x.C[nr]:
            _push(x.hd + pq * x.k, x.hi + pq * x.k, &x.hs[pq], x.k, dpiv, x.C[nr])
        return

    cdef bint dr
    if not qh:
        dr = True
    elif not rh:
        dr = False
    else:
        dr = rm > qm

    cdef double keybuf[128]
    cdef double dbuf[128]
    cdef Py_ssize_t ebuf[128]
    cdef double* kk = keybuf
    cdef double* dd_ = dbuf
    cdef Py_ssize_t* ee = ebuf
    cdef bint alloc = False
    cdef Py_ssize_t cs, cn, j, ce
    cdef double dc, key, tk, td
    cdef Py_ssize_t te
    cdef const double* qp

    if dr:
        _dtt(x, nq, nr, q_only, True, dpiv)
        cs = x.cstart[nr]; cn = x.cnum[nr]
        if cn > 128:
            kk = <double*> malloc(cn * sizeof(double))
            dd_ = <double*> malloc(cn * sizeof(double))
            ee = <Py_ssize_t*> malloc(cn * sizeof(Py_ssize_t))
            alloc = True
        qp = x.data + pq * x.nfeat
        for i in range(cn):
            ce = x.cval[cs + i]
            dc = _eucl(qp, x.data + x.C[ce] * x.nfeat, x.nfeat)
            kk[i] = dc - qm - x.R[ce]; dd_[i] = dc; ee[i] = ce
        for i in range(1, cn):
            tk = kk[i]; td = dd_[i]; te = ee[i]; j = i
            while j > 0 and kk[j - 1] > tk:
                kk[j] = kk[j - 1]; dd_[j] = dd_[j - 1]; ee[j] = ee[j - 1]; j -= 1
            kk[j] = tk; dd_[j] = td; ee[j] = te
        for i in range(cn):
            _dtt(x, nq, ee[i], q_only, False, dd_[i])
    else:
        _dtt(x, nq, nr, True, r_only, dpiv)
        cs = x.cstart[nq]; cn = x.cnum[nq]
        if cn > 128:
            kk = <double*> malloc(cn * sizeof(double))
            dd_ = <double*> malloc(cn * sizeof(double))
            ee = <Py_ssize_t*> malloc(cn * sizeof(Py_ssize_t))
            alloc = True
        qp = x.data + x.C[nr] * x.nfeat
        for i in range(cn):
            ce = x.cval[cs + i]
            dc = _eucl(x.data + x.C[ce] * x.nfeat, qp, x.nfeat)
            kk[i] = dc - x.R[ce] - rm; dd_[i] = dc; ee[i] = ce
        for i in range(1, cn):
            tk = kk[i]; td = dd_[i]; te = ee[i]; j = i
            while j > 0 and kk[j - 1] > tk:
                kk[j] = kk[j - 1]; dd_[j] = dd_[j - 1]; ee[j] = ee[j - 1]; j -= 1
            kk[j] = tk; dd_[j] = td; ee[j] = te
        for i in range(cn):
            _dtt(x, ee[i], nr, False, r_only, dd_[i])

    if alloc:
        free(kk); free(dd_); free(ee)


cdef object _flatten(tree):
    root = tree.root
    data = np.ascontiguousarray(tree.data_arr, dtype=np.float64)
    C = []; R = []; cst = []; cnm = []; cval = []; dst = []; den = []; ndc = []
    subpts = []

    def build(nd):
        e = len(C)
        C.append(nd.point_index); R.append(float(nd.max_dist))
        cst.append(0); cnm.append(0); dst.append(0); den.append(0); ndc.append(0)
        ds = len(subpts); subpts.append(nd.point_index)
        ch = []
        for c in nd.children:
            ch.append(build(c))
        de = len(subpts)
        dst[e] = ds; den[e] = de; ndc[e] = de - ds
        cst[e] = len(cval); cnm[e] = len(ch); cval.extend(ch)
        return e

    rootE = build(root)
    return (data, rootE,
            np.array(C, dtype=np.intp), np.array(R, dtype=np.float64),
            np.array(cst, dtype=np.intp), np.array(cnm, dtype=np.intp),
            np.array(cval, dtype=np.intp) if cval else np.zeros(1, dtype=np.intp),
            np.array(dst, dtype=np.intp), np.array(den, dtype=np.intp),
            np.array(ndc, dtype=np.intp), np.array(subpts, dtype=np.intp))


def flatten_tree(tree):
    return _flatten(tree)


cdef object _extract(double* hd, Py_ssize_t* hi, Py_ssize_t* hs, Py_ssize_t n, Py_ssize_t k):
    cdef np.ndarray[np.intp_t, ndim=2] oi = np.full((n, k), -1, dtype=np.intp)
    cdef np.ndarray[double, ndim=2] od = np.full((n, k), INF, dtype=np.float64)
    cdef Py_ssize_t i, j, m, jj, ti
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
    return oi, od


def all_knn_dualtree(tree, Py_ssize_t k):
    flat = tree if isinstance(tree, tuple) else _flatten(tree)
    (data, rootE, C, R, cstart, cnum, cval, dstart, dend, ndc, subpts) = flat
    cdef Py_ssize_t n = data.shape[0]
    cdef Py_ssize_t nfeat = data.shape[1]
    if n == 0:
        return np.full((n, k), -1, dtype=np.intp), np.full((n, k), INF, dtype=np.float64)
    cdef np.ndarray[double, ndim=2, mode="c"] a0 = data
    cdef np.ndarray[np.intp_t] a1 = C
    cdef np.ndarray[double] a2 = R
    cdef np.ndarray[np.intp_t] a3 = cstart
    cdef np.ndarray[np.intp_t] a4 = cnum
    cdef np.ndarray[np.intp_t] a5 = cval
    cdef np.ndarray[np.intp_t] a6 = dstart
    cdef np.ndarray[np.intp_t] a7 = dend
    cdef np.ndarray[np.intp_t] a8 = ndc
    cdef np.ndarray[np.intp_t] a9 = subpts
    cdef double* hd = <double*> malloc(n * k * sizeof(double))
    cdef Py_ssize_t* hi = <Py_ssize_t*> malloc(n * k * sizeof(Py_ssize_t))
    cdef Py_ssize_t* hs = <Py_ssize_t*> malloc(n * sizeof(Py_ssize_t))
    cdef Py_ssize_t i
    for i in range(n):
        hs[i] = 0
    cdef Ctx x
    x.data = &a0[0, 0]; x.nfeat = nfeat
    x.C = <Py_ssize_t*> &a1[0]; x.R = &a2[0]
    x.cstart = <Py_ssize_t*> &a3[0]; x.cnum = <Py_ssize_t*> &a4[0]; x.cval = <Py_ssize_t*> &a5[0]
    x.dstart = <Py_ssize_t*> &a6[0]; x.dend = <Py_ssize_t*> &a7[0]; x.ndc = <Py_ssize_t*> &a8[0]
    x.subpts = <Py_ssize_t*> &a9[0]
    x.hd = hd; x.hi = hi; x.hs = hs; x.k = k
    cdef Py_ssize_t re = rootE
    _dtt(&x, re, re, False, False, 0.0)
    oi, od = _extract(hd, hi, hs, n, k)
    free(hd); free(hi); free(hs)
    return oi, od


def all_knn_dualtree_parallel(tree, Py_ssize_t k, Py_ssize_t groups=0):
    flat = tree if isinstance(tree, tuple) else _flatten(tree)
    (data, rootE, C, R, cstart, cnum, cval, dstart, dend, ndc, subpts) = flat
    cdef Py_ssize_t n = data.shape[0]
    cdef Py_ssize_t nfeat = data.shape[1]
    cdef Py_ssize_t ne = C.shape[0]
    if n == 0:
        return np.full((n, k), -1, dtype=np.intp), np.full((n, k), INF, dtype=np.float64)

    import os
    if groups <= 0:
        groups = 4 * (os.cpu_count() or 4)
    cnum_py = cnum; ndc_py = ndc; cstart_py = cstart; cval_py = cval
    front = [(int(rootE), 0)]
    while len(front) < groups:
        ci = -1; best = -1
        for idx in range(len(front)):
            e, qo = front[idx]
            if qo == 0 and cnum_py[e] > 0 and ndc_py[e] > best:
                best = ndc_py[e]; ci = idx
        if ci < 0:
            break
        e, qo = front.pop(ci)
        front.append((e, 1))
        base = cstart_py[e]
        for j in range(cnum_py[e]):
            front.append((int(cval_py[base + j]), 0))
    gnode = np.array([e for e, qo in front], dtype=np.intp)
    gqo = np.array([qo for e, qo in front], dtype=np.uint8)

    cdef np.ndarray[double, ndim=2, mode="c"] a0 = data
    cdef np.ndarray[np.intp_t] a1 = C
    cdef np.ndarray[double] a2 = R
    cdef np.ndarray[np.intp_t] a3 = cstart
    cdef np.ndarray[np.intp_t] a4 = cnum
    cdef np.ndarray[np.intp_t] a5 = cval
    cdef np.ndarray[np.intp_t] a6 = dstart
    cdef np.ndarray[np.intp_t] a7 = dend
    cdef np.ndarray[np.intp_t] a8 = ndc
    cdef np.ndarray[np.intp_t] a9 = subpts
    cdef np.ndarray[np.intp_t] ag = gnode
    cdef np.ndarray[np.uint8_t] aq = gqo
    cdef Py_ssize_t ng = ag.shape[0]

    cdef double* hd = <double*> malloc(n * k * sizeof(double))
    cdef Py_ssize_t* hi = <Py_ssize_t*> malloc(n * k * sizeof(Py_ssize_t))
    cdef Py_ssize_t* hs = <Py_ssize_t*> malloc(n * sizeof(Py_ssize_t))
    cdef Ctx* ctxs = <Ctx*> malloc(ng * sizeof(Ctx))
    cdef Py_ssize_t i
    for i in range(n):
        hs[i] = 0

    cdef double* dp = &a0[0, 0]
    cdef Py_ssize_t* Cp = <Py_ssize_t*> &a1[0]
    cdef double* Rp = &a2[0]
    cdef Py_ssize_t* csp = <Py_ssize_t*> &a3[0]
    cdef Py_ssize_t* cnp = <Py_ssize_t*> &a4[0]
    cdef Py_ssize_t* cvp = <Py_ssize_t*> &a5[0]
    cdef Py_ssize_t* dsp = <Py_ssize_t*> &a6[0]
    cdef Py_ssize_t* dep = <Py_ssize_t*> &a7[0]
    cdef Py_ssize_t* ndp = <Py_ssize_t*> &a8[0]
    cdef Py_ssize_t* spp = <Py_ssize_t*> &a9[0]
    cdef Py_ssize_t* gnp = <Py_ssize_t*> &ag[0]
    cdef unsigned char* gqp = &aq[0]
    cdef Py_ssize_t re = rootE
    cdef Py_ssize_t gi, ga
    cdef double d0
    cdef bint qob

    for gi in prange(ng, nogil=True, schedule="dynamic"):
        ctxs[gi].data = dp; ctxs[gi].nfeat = nfeat
        ctxs[gi].C = Cp; ctxs[gi].R = Rp
        ctxs[gi].cstart = csp; ctxs[gi].cnum = cnp; ctxs[gi].cval = cvp
        ctxs[gi].dstart = dsp; ctxs[gi].dend = dep; ctxs[gi].ndc = ndp; ctxs[gi].subpts = spp
        ctxs[gi].hd = hd; ctxs[gi].hi = hi; ctxs[gi].hs = hs; ctxs[gi].k = k
        ga = gnp[gi]
        qob = gqp[gi] != 0
        d0 = _eucl(dp + Cp[ga] * nfeat, dp + Cp[re] * nfeat, nfeat)
        _dtt(&ctxs[gi], ga, re, qob, False, d0)

    oi, od = _extract(hd, hi, hs, n, k)
    free(hd); free(hi); free(hs); free(ctxs)
    return oi, od
