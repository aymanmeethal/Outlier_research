#ifndef COVERTREE_CPP_H
#define COVERTREE_CPP_H

#include <vector>
#include <cmath>
#include <algorithm>

struct CoverTreeNodeCpp {
    long point_index;
    int level;
    double max_dist;
    long num_descendants;
    double parent_dist;
    std::vector<CoverTreeNodeCpp*> children;

    CoverTreeNodeCpp(long idx, int lvl) 
        : point_index(idx), level(lvl), max_dist(0.0), num_descendants(1), parent_dist(0.0) {}

    // Destructor recursively deletes all children
    ~CoverTreeNodeCpp() {
        for (auto child : children) {
            delete child;
        }
    }

    bool is_leaf() const {
        return children.empty();
    }

    size_t n_children() const {
        return children.size();
    }

    CoverTreeNodeCpp* child(size_t i) const {
        return children[i];
    }

    void append_child(CoverTreeNodeCpp* c) {
        children.push_back(c);
    }

    CoverTreeNodeCpp* remove_child(size_t i) {
        if (i >= children.size()) return nullptr;
        CoverTreeNodeCpp* child = children[i];
        children.erase(children.begin() + i);
        return child;
    }

    void set_children(CoverTreeNodeCpp* c) {
        children.clear();
        children.push_back(c);
    }
};

// Heap node for global priority queue (Best-First Search)
struct BFSQueueItem {
    double min_dist_bound;
    CoverTreeNodeCpp* node;

    BFSQueueItem() : min_dist_bound(0.0), node(nullptr) {}
    BFSQueueItem(double dist, CoverTreeNodeCpp* nd) : min_dist_bound(dist), node(nd) {}

    // Min-heap: lower bound comes first, so we invert operator<
    bool operator<(const BFSQueueItem& other) const {
        return min_dist_bound > other.min_dist_bound;
    }
};

// Helper struct to encapsulate heap operations on a pre-allocated vector to avoid allocations
struct BFSHeap {
    std::vector<BFSQueueItem> buffer;

    void clear() {
        buffer.clear();
    }

    bool empty() const {
        return buffer.empty();
    }

    void push(double dist, CoverTreeNodeCpp* nd) {
        buffer.push_back(BFSQueueItem(dist, nd));
        std::push_heap(buffer.begin(), buffer.end());
    }

    BFSQueueItem pop() {
        std::pop_heap(buffer.begin(), buffer.end());
        BFSQueueItem top = buffer.back();
        buffer.pop_back();
        return top;
    }
};

// Sorting helper for children by parent_dist ascending
inline void sort_node_children(CoverTreeNodeCpp* node) {
    if (node == nullptr) return;
    std::sort(node->children.begin(), node->children.end(), [](const CoverTreeNodeCpp* a, const CoverTreeNodeCpp* b) {
        return a->parent_dist < b->parent_dist;
    });
}

#endif
