#include <mlpack.hpp>
#include <armadillo>
#include <vector>
#include <limits>
#include <cmath>
#include <algorithm>
#include <utility>
#include <unordered_map>
#include <fstream>
#include <iostream>

typedef mlpack::CoverTree<mlpack::EuclideanDistance, mlpack::EmptyStatistic, arma::mat> CoverTreeType;

static const double INF = std::numeric_limits<double>::infinity();

struct UnionFind {
    std::vector<long> parent;
    std::vector<long> rank_;
    UnionFind(long n) : parent(n), rank_(n, 0) {
        for (long i = 0; i < n; ++i) parent[i] = i;
    }
    long find(long x) {
        long root = x;
        while (parent[root] != root) root = parent[root];
        while (parent[x] != root) { long nx = parent[x]; parent[x] = root; x = nx; }
        return root;
    }
    void unite(long a, long b) {
        long ra = find(a), rb = find(b);
        if (ra == rb) return;
        if (rank_[ra] < rank_[rb]) std::swap(ra, rb);
        parent[rb] = ra;
        if (rank_[ra] == rank_[rb]) rank_[ra] += 1;
    }
};

struct Engine {
    const arma::mat& X;
    long n, ms, nn, nfeat;
    std::vector<long> npi, nparent;
    std::vector<double> nmd;
    std::vector<char> nleaf;
    std::vector<std::vector<long>> nchild;
    std::vector<double> core;
    std::vector<long> comp_pt, comp_node, cand_pt, cand_nb;
    std::vector<double> cand_d, bounds;
    UnionFind uf;
    std::vector<std::array<double,3>> edges;
    long ne;
    std::vector<long> components;

    Engine(const arma::mat& data, long minSamples,
           const arma::Mat<size_t>& nbr, const arma::mat& distm, CoverTreeType& tree)
        : X(data), n(data.n_cols), ms(minSamples), nfeat(data.n_rows), uf(data.n_cols), ne(0) {
        flatten(tree);
        core.resize(n);
        for (long i = 0; i < n; ++i) core[i] = distm(ms - 1, i);
        comp_pt.resize(n); comp_node.assign(nn, -1);
        cand_pt.assign(n, -1); cand_nb.assign(n, -1);
        cand_d.assign(n, INF); bounds.assign(nn, INF);
        edges.resize(n - 1);
        components.resize(n);
        for (long i = 0; i < n; ++i) { comp_pt[i] = i; components[i] = i; }
        for (long u = 0; u < n; ++u) {
            for (long i = 0; i < ms; ++i) {
                long m = (long) nbr(i, u);
                if (u == m) continue;
                if (core[m] <= core[u]) {
                    cand_pt[u] = u; cand_nb[u] = m; cand_d[u] = core[u];
                    break;
                }
            }
        }
        update();
    }

    void collect(CoverTreeType* node, std::vector<std::pair<CoverTreeType*, bool>>& flat) {
        if (node->NumChildren() == 0) { flat.push_back({node, false}); return; }
        flat.push_back({node, false});
        flat.push_back({node, true});
        for (size_t i = 0; i < node->NumChildren(); ++i) collect(&node->Child(i), flat);
    }

    void flatten(CoverTreeType& root) {
        std::vector<std::pair<CoverTreeType*, bool>> flat;
        collect(&root, flat);
        nn = (long) flat.size();
        npi.assign(nn, 0); nmd.assign(nn, 0.0); nleaf.assign(nn, 0); nparent.assign(nn, -1);
        nchild.assign(nn, {});
        std::unordered_map<CoverTreeType*, long> real_id;
        for (long i = 0; i < nn; ++i)
            if (!flat[i].second) real_id[flat[i].first] = i;
        for (long i = 0; i < nn; ++i) {
            CoverTreeType* nd = flat[i].first;
            bool syn = flat[i].second;
            if (syn) {
                npi[i] = (long) nd->Point(); nmd[i] = 0.0; nleaf[i] = 1;
                nparent[i] = i - 1; nchild[i - 1].push_back(i);
            } else {
                npi[i] = (long) nd->Point(); nmd[i] = nd->FurthestDescendantDistance();
                if (nd->NumChildren() == 0) nleaf[i] = 1;
                else {
                    nleaf[i] = 0;
                    for (size_t k = 0; k < nd->NumChildren(); ++k) {
                        long cid = real_id[&nd->Child(k)];
                        nchild[i].push_back(cid);
                        nparent[cid] = i;
                    }
                }
            }
        }
    }

    inline double dist(long i, long j) {
        const double* a = X.colptr(i);
        const double* b = X.colptr(j);
        double s = 0.0;
        for (long k = 0; k < nfeat; ++k) { double t = a[k] - b[k]; s += t * t; }
        return std::sqrt(s);
    }

    long update() {
        for (long c : components) {
            long s = cand_pt[c], t = cand_nb[c];
            if (s == -1 || t == -1) continue;
            if (uf.find(s) == uf.find(t)) { cand_pt[c] = -1; cand_nb[c] = -1; cand_d[c] = INF; continue; }
            edges[ne] = {(double) s, (double) t, cand_d[c]}; ne += 1;
            uf.unite(s, t); cand_d[c] = INF;
            if (ne == n - 1) { rebuild_components(); return (long) components.size(); }
        }
        for (long i = 0; i < n; ++i) comp_pt[i] = uf.find(i);
        for (long nd = nn - 1; nd >= 0; --nd) {
            if (nleaf[nd]) comp_node[nd] = comp_pt[npi[nd]];
            else {
                long cur = comp_pt[npi[nd]]; bool same = true;
                for (long cid : nchild[nd]) if (comp_node[cid] != cur) { same = false; break; }
                comp_node[nd] = same ? cur : -1;
            }
        }
        rebuild_components();
        std::fill(bounds.begin(), bounds.end(), INF);
        return (long) components.size();
    }

    void rebuild_components() {
        std::vector<long> roots;
        for (long i = 0; i < n; ++i) if (uf.find(i) == i) roots.push_back(i);
        components.swap(roots);
    }

    void dtt(long n1, long n2) {
        long p = npi[n1], q = npi[n2];
        double nd = dist(p, q) - nmd[n1] - nmd[n2];
        if (nd < 0) nd = 0.0;
        if (nd >= bounds[n1]) return;
        if (comp_node[n1] == comp_node[n2] && comp_node[n1] >= 0) return;
        if (nleaf[n1] && nleaf[n2]) {
            if (p == q) return;
            long c1 = comp_pt[p], c2 = comp_pt[q];
            if (core[p] > cand_d[c1]) return;
            if (core[q] > cand_d[c1]) return;
            if (c1 != c2) {
                double d = dist(p, q);
                double mr = std::max(d, std::max(core[p], core[q]));
                if (mr < cand_d[c1]) { cand_d[c1] = mr; cand_nb[c1] = q; cand_pt[c1] = p; }
                if (mr < cand_d[c2]) { cand_d[c2] = mr; cand_nb[c2] = p; cand_pt[c2] = q; }
            }
            long cur = n1;
            if (cand_d[c1] < bounds[cur]) {
                bounds[cur] = cand_d[c1];
                long par = nparent[cur];
                while (par != -1) {
                    double mx = 0.0;
                    for (long cid : nchild[par]) if (bounds[cid] > mx) mx = bounds[cid];
                    if (mx < bounds[par]) { bounds[par] = mx; cur = par; par = nparent[cur]; }
                    else break;
                }
            }
            return;
        }
        if (nleaf[n1] || (!nleaf[n2] && nmd[n2] > nmd[n1])) {
            const std::vector<long>& kids = nchild[n2];
            long nc = (long) kids.size();
            std::vector<std::pair<double, long>> dc(nc);
            for (long t = 0; t < nc; ++t) dc[t] = std::make_pair(dist(p, npi[kids[t]]), kids[t]);
            std::sort(dc.begin(), dc.end());
            for (long t = 0; t < nc; ++t) dtt(n1, dc[t].second);
        } else {
            const std::vector<long>& kids = nchild[n1];
            long nc = (long) kids.size();
            std::vector<std::pair<double, long>> dc(nc);
            for (long t = 0; t < nc; ++t) dc[t] = std::make_pair(dist(npi[kids[t]], q), kids[t]);
            std::sort(dc.begin(), dc.end());
            for (long t = 0; t < nc; ++t) dtt(dc[t].second, n2);
        }
    }

    arma::mat spanning_tree() {
        long nc = n;
        while (nc > 1) {
            dtt(0, 0);
            long nw = update();
            if (nw == nc) break;
            nc = nw;
        }
        arma::mat out(3, ne);
        for (long i = 0; i < ne; ++i) { out(0, i) = edges[i][0]; out(1, i) = edges[i][1]; out(2, i) = edges[i][2]; }
        return out;
    }
};

int main(int argc, char** argv) {
    if (argc < 6) { std::cerr << "usage: " << argv[0] << " in.bin out.bin min_samples n d\n"; return 2; }
    std::string inPath = argv[1], outPath = argv[2];
    long ms = std::stol(argv[3]);
    long n = std::stol(argv[4]);
    long d = std::stol(argv[5]);
    arma::mat data(d, n);
    std::ifstream fin(inPath, std::ios::binary);
    if (!fin) { std::cerr << "cannot open " << inPath << "\n"; return 3; }
    fin.read(reinterpret_cast<char*>(data.memptr()), (std::streamsize) sizeof(double) * n * d);
    fin.close();
    if (ms < 2) ms = 2;
    if (ms > n - 1) ms = n - 1;

    mlpack::KNN knn(data);
    arma::Mat<size_t> nbr;
    arma::mat distm;
    knn.Search(ms, nbr, distm);

    CoverTreeType tree(data, 1.3);
    Engine eng(data, ms, nbr, distm, tree);
    arma::mat mst = eng.spanning_tree();
    mst.save(outPath, arma::raw_binary);
    return 0;
}
