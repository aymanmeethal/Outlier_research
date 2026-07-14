# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
import numpy as np
cimport numpy as np
from libc.math cimport sqrt
from libc.stdlib cimport malloc, free
from cython.parallel cimport prange

np.import_array()

cdef double INF = float("inf")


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


cdef inline double _hmax(double* hd, Py_ssize_t size, Py_ssize_t k) noexcept nogil:
    if size < k:
        return INF
    return hd[0]


cdef void _knn_rec(Py_ssize_t qi, Py_ssize_t node, double d_node,
                   const double* data, Py_ssize_t nfeat,
                   const Py_ssize_t* npi, const Py_ssize_t* cstart, const Py_ssize_t* cnum,
                   const Py_ssize_t* cval, const double* nmaxd,
                   double* hd, Py_ssize_t* hi, Py_ssize_t* hsize, Py_ssize_t k) noexcept nogil:
    cdef Py_ssize_t pt = npi[node]
    if pt != qi:
        _push(hd, hi, hsize, k, d_node, pt)
    cdef Py_ssize_t nch = cnum[node]
    if nch == 0:
        return
    cdef Py_ssize_t start = cstart[node]
    cdef double dbuf[64]
    cdef Py_ssize_t obuf[64]
    cdef double* cd = dbuf
    cdef Py_ssize_t* co = obuf
    cdef bint alloc = False
    if nch > 64:
        cd = <double*> malloc(nch * sizeof(double))
        co = <Py_ssize_t*> malloc(nch * sizeof(Py_ssize_t))
        alloc = True
    cdef const double* qp = data + qi * nfeat
    cdef Py_ssize_t i, j, ci, tmp
    for i in range(nch):
        ci = cval[start + i]
        cd[i] = _eucl(qp, data + npi[ci] * nfeat, nfeat)
        co[i] = i
    for i in range(1, nch):
        j = i
        while j > 0 and cd[co[j]] < cd[co[j - 1]]:
            tmp = co[j]; co[j] = co[j - 1]; co[j - 1] = tmp
            j -= 1
    for i in range(nch):
        ci = cval[start + co[i]]
        if _hmax(hd, hsize[0], k) > cd[co[i]] - nmaxd[ci]:
            _knn_rec(qi, ci, cd[co[i]], data, nfeat, npi, cstart, cnum, cval, nmaxd, hd, hi, hsize, k)
    if alloc:
        free(cd); free(co)


cdef inline void _sort_write(double* hd, Py_ssize_t* hi, Py_ssize_t hs, Py_ssize_t k,
                             np.intp_t* orow, double* drow) noexcept nogil:
    cdef Py_ssize_t i, j, ti
    cdef double td
    for i in range(1, hs):
        td = hd[i]; ti = hi[i]; j = i
        while j > 0 and hd[j - 1] > td:
            hd[j] = hd[j - 1]; hi[j] = hi[j - 1]; j -= 1
        hd[j] = td; hi[j] = ti
    for i in range(hs):
        if i < k:
            drow[i] = hd[i]; orow[i] = hi[i]


def all_knn_parallel(tree, Py_ssize_t k):
    cdef np.ndarray[double, ndim=2, mode="c"] data = np.ascontiguousarray(tree.data_arr, dtype=np.float64)
    cdef Py_ssize_t n = data.shape[0]
    cdef Py_ssize_t nfeat = data.shape[1]
    cdef np.ndarray[np.intp_t, ndim=2] oi = np.full((n, k), -1, dtype=np.intp)
    cdef np.ndarray[double, ndim=2] od = np.full((n, k), INF, dtype=np.float64)
    root = tree.root
    if root is None or n == 0:
        return oi, od

    nodes = []
    idmap = {}
    stack = [root]
    while stack:
        nd = stack.pop()
        idmap[id(nd)] = len(nodes)
        nodes.append(nd)
        for c in nd.children:
            stack.append(c)
    cdef Py_ssize_t nn = len(nodes)
    cdef np.ndarray[np.intp_t] npi = np.empty(nn, dtype=np.intp)
    cdef np.ndarray[double] nmaxd = np.empty(nn, dtype=np.float64)
    cdef np.ndarray[np.intp_t] cnum = np.empty(nn, dtype=np.intp)
    cdef np.ndarray[np.intp_t] cstart = np.empty(nn, dtype=np.intp)
    children_flat = []
    cdef Py_ssize_t i2
    for i2 in range(nn):
        nd = nodes[i2]
        npi[i2] = nd.point_index
        nmaxd[i2] = nd.max_dist
        ch = nd.children
        cnum[i2] = len(ch)
        cstart[i2] = len(children_flat)
        for c in ch:
            children_flat.append(idmap[id(c)])
    cdef np.ndarray[np.intp_t] cval = np.array(children_flat, dtype=np.intp) if children_flat else np.zeros(1, dtype=np.intp)

    cdef double* dp = &data[0, 0]
    cdef Py_ssize_t* npip = <Py_ssize_t*>&npi[0]
    cdef Py_ssize_t* cstartp = <Py_ssize_t*>&cstart[0]
    cdef Py_ssize_t* cnump = <Py_ssize_t*>&cnum[0]
    cdef Py_ssize_t* cvalp = <Py_ssize_t*>&cval[0]
    cdef double* nmaxdp = &nmaxd[0]
    cdef np.intp_t* oip = &oi[0, 0]
    cdef double* odp = &od[0, 0]
    cdef Py_ssize_t rootid = idmap[id(root)]
    cdef Py_ssize_t qi, hs
    cdef double d0
    cdef double* hd
    cdef Py_ssize_t* hi

    for qi in prange(n, nogil=True, schedule="dynamic"):
        hd = <double*> malloc(k * sizeof(double))
        hi = <Py_ssize_t*> malloc(k * sizeof(Py_ssize_t))
        hs = 0
        d0 = _eucl(dp + qi * nfeat, dp + npip[rootid] * nfeat, nfeat)
        _knn_rec(qi, rootid, d0, dp, nfeat, npip, cstartp, cnump, cvalp, nmaxdp, hd, hi, &hs, k)
        _sort_write(hd, hi, hs, k, oip + qi * k, odp + qi * k)
        free(hd); free(hi)
    return oi, od
