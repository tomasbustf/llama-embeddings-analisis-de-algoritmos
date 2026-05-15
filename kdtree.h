#pragma once

#include <Eigen/Dense>
#include <vector>
#include <algorithm>
#include <queue>
#include <numeric>
#include <cmath>
#include <iostream>

/**
 * KD-Tree implementation for semantic search comparison.
 *
 * A KD-Tree recursively partitions space by cycling through dimensions
 * (or choosing the dimension with greatest spread). Each internal node
 * splits the space with a hyperplane perpendicular to one axis.
 *
 * For k-nearest-neighbor search, pruning is done by comparing the distance
 * from the query to the splitting hyperplane against the current k-th best.
 *
 * Time Complexity:
 *   - Build: O(n * d * log n)  where d = embedding dimension
 *   - Query: O(d * log n) average case, O(n * d) worst case
 *   - Note: KD-Trees degrade in high dimensions (curse of dimensionality)
 *
 * Space Complexity: O(n * d) for storing embeddings + O(n) for tree structure
 */

typedef float Scalar;

struct KDTreeNode {
    int split_dim;      // Dimension used for splitting
    float split_val;    // Value used for splitting
    int left;           // Index of left child (-1 if leaf)
    int right;          // Index of right child (-1 if leaf)
    int start;          // Start index in the sorted indices array
    int end;            // End index (exclusive) in the sorted indices array
    bool is_leaf;       // Whether this is a leaf node
};

struct KDTreeResult {
    float distance;
    int index;

    bool operator>(const KDTreeResult& other) const {
        return distance > other.distance;
    }
    bool operator<(const KDTreeResult& other) const {
        return distance < other.distance;
    }
};

class KDTree {
public:
    /**
     * Build a KD-Tree from a set of embedding vectors.
     *
     * @param data       Vector of embedding vectors (each is an Eigen VectorXf)
     * @param leaf_size  Maximum number of points in a leaf node (base case size)
     */
    void build(const std::vector<Eigen::VectorXf>& data, int leaf_size = 10) {
        data_ = &data;
        leaf_size_ = leaf_size;
        n_ = (int)data.size();
        dim_ = (int)data[0].size();
        nodes_.clear();
        nodes_.reserve(2 * n_);

        // Initialize index array
        indices_.resize(n_);
        std::iota(indices_.begin(), indices_.end(), 0);

        // Build tree recursively
        build_recursive(0, n_);
    }

    /**
     * Find the k nearest neighbors to a query vector.
     *
     * @param query  The query embedding vector
     * @param k      Number of nearest neighbors to return
     * @return       Vector of (distance, original_index) pairs, sorted by distance ascending
     */
    std::vector<KDTreeResult> query(const Eigen::VectorXf& query, int k = 5) const {
        std::priority_queue<KDTreeResult> heap;
        query_recursive(0, query, k, heap);

        std::vector<KDTreeResult> results;
        results.reserve(heap.size());
        while (!heap.empty()) {
            results.push_back(heap.top());
            heap.pop();
        }
        std::reverse(results.begin(), results.end());
        return results;
    }

    /**
     * Get the total number of nodes in the tree.
     */
    size_t num_nodes() const { return nodes_.size(); }

    /**
     * Get approximate memory usage in bytes.
     */
    size_t memory_usage() const {
        size_t mem = 0;
        // Node storage (no center vector stored, just split info)
        mem += nodes_.size() * sizeof(KDTreeNode);
        // Index array
        mem += indices_.size() * sizeof(int);
        return mem;
    }

private:
    const std::vector<Eigen::VectorXf>* data_;
    std::vector<KDTreeNode> nodes_;
    std::vector<int> indices_;
    int leaf_size_;
    int n_;
    int dim_;

    /**
     * Recursively build the KD-Tree.
     *
     * Divide & Conquer strategy:
     *   1. DIVIDE: Find dimension with greatest spread, split by median
     *   2. CONQUER: Recursively build left and right subtrees
     *   3. COMBINE: Create internal node with split plane info
     *
     * Base case: When number of points <= leaf_size, create a leaf node.
     *
     * @param start  Start index in indices_ array
     * @param end    End index (exclusive) in indices_ array
     * @return       Index of the created node in nodes_ array
     */
    int build_recursive(int start, int end) {
        int node_idx = (int)nodes_.size();
        nodes_.emplace_back();
        KDTreeNode& node = nodes_[node_idx];
        node.start = start;
        node.end = end;

        int count = end - start;

        // BASE CASE: create leaf
        if (count <= leaf_size_) {
            node.is_leaf = true;
            node.left = -1;
            node.right = -1;
            node.split_dim = -1;
            node.split_val = 0.0f;
            return node_idx;
        }

        // DIVIDE: Find dimension with greatest spread
        int split_dim = 0;
        float max_spread = 0.0f;
        for (int d = 0; d < dim_; ++d) {
            float min_val = std::numeric_limits<float>::max();
            float max_val = std::numeric_limits<float>::lowest();
            for (int i = start; i < end; ++i) {
                float val = (*data_)[indices_[i]](d);
                min_val = std::min(min_val, val);
                max_val = std::max(max_val, val);
            }
            float spread = max_val - min_val;
            if (spread > max_spread) {
                max_spread = spread;
                split_dim = d;
            }
        }

        // Split by median along chosen dimension
        int mid = start + count / 2;
        std::nth_element(
            indices_.begin() + start,
            indices_.begin() + mid,
            indices_.begin() + end,
            [this, split_dim](int a, int b) {
                return (*data_)[a](split_dim) < (*data_)[b](split_dim);
            }
        );

        float split_val = (*data_)[indices_[mid]](split_dim);

        // CONQUER: Recursively build children
        node.is_leaf = false;
        node.split_dim = split_dim;
        node.split_val = split_val;

        int left_idx = build_recursive(start, mid);
        nodes_[node_idx].left = left_idx;
        int right_idx = build_recursive(mid, end);
        nodes_[node_idx].right = right_idx;

        return node_idx;
    }

    /**
     * Recursively search the KD-Tree for k nearest neighbors.
     *
     * Pruning rule: If the distance from the query to the splitting hyperplane
     * is greater than the current k-th best distance, we can skip the far child.
     *
     * @param node_idx  Current node index
     * @param query     Query vector
     * @param k         Number of neighbors to find
     * @param heap      Max-heap of current k-best results
     */
    void query_recursive(int node_idx, const Eigen::VectorXf& query, int k,
                         std::priority_queue<KDTreeResult>& heap) const {
        const KDTreeNode& node = nodes_[node_idx];

        // BASE CASE: Leaf node - linear scan
        if (node.is_leaf) {
            for (int i = node.start; i < node.end; ++i) {
                float dist = (query - (*data_)[indices_[i]]).norm();
                if ((int)heap.size() < k) {
                    heap.push({dist, indices_[i]});
                } else if (dist < heap.top().distance) {
                    heap.pop();
                    heap.push({dist, indices_[i]});
                }
            }
            return;
        }

        // Determine which side of the split the query falls on
        float diff = query(node.split_dim) - node.split_val;
        int near_child = (diff <= 0) ? node.left : node.right;
        int far_child = (diff <= 0) ? node.right : node.left;

        // Always search the near child
        query_recursive(near_child, query, k, heap);

        // PRUNING: Only search far child if the splitting plane is closer
        // than the current k-th best distance
        float plane_dist = std::abs(diff);
        if ((int)heap.size() < k || plane_dist < heap.top().distance) {
            query_recursive(far_child, query, k, heap);
        }
    }
};
