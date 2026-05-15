#pragma once

#include <Eigen/Dense>
#include <vector>
#include <algorithm>
#include <queue>
#include <numeric>
#include <cmath>
#include <iostream>
#include <chrono>

/**
 * Ball-Tree implementation for semantic search using Divide & Conquer.
 *
 * A Ball-Tree partitions points into nested hyper-spheres (balls).
 * Each internal node stores a center (centroid) and radius that encloses all
 * points in its subtree. The tree is built by recursively splitting along the
 * dimension of greatest spread.
 *
 * For k-nearest-neighbor search, the tree prunes entire subtrees when the
 * distance from the query to the ball's center minus the radius is already
 * greater than the current k-th best distance.
 *
 * Time Complexity:
 *   - Build: O(n * d * log n)  where d = embedding dimension
 *   - Query: O(d * log n) average case, O(n * d) worst case
 *
 * Space Complexity: O(n * d) for storing embeddings + O(n) for tree structure
 */

typedef float Scalar;

struct BallTreeNode {
    Eigen::VectorXf center;       // Centroid of the ball
    float radius;                 // Radius of the ball
    int left;                     // Index of left child (-1 if leaf)
    int right;                    // Index of right child (-1 if leaf)
    int start;                    // Start index in the sorted indices array
    int end;                      // End index (exclusive) in the sorted indices array
    bool is_leaf;                 // Whether this is a leaf node
};

struct BallTreeResult {
    float distance;
    int index;

    bool operator>(const BallTreeResult& other) const {
        return distance > other.distance;
    }
    bool operator<(const BallTreeResult& other) const {
        return distance < other.distance;
    }
};

class BallTree {
public:
    /**
     * Build a Ball-Tree from a set of embedding vectors.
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
        nodes_.reserve(2 * n_);  // Upper bound on number of nodes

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
    std::vector<BallTreeResult> query(const Eigen::VectorXf& query, int k = 5) const {
        // Max-heap: the top element is the farthest of the current k-best
        std::priority_queue<BallTreeResult> heap;

        query_recursive(0, query, k, heap);

        // Convert heap to sorted vector
        std::vector<BallTreeResult> results;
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
        // Node storage
        for (const auto& node : nodes_) {
            mem += sizeof(BallTreeNode);
            mem += node.center.size() * sizeof(float);  // Center vector
        }
        // Index array
        mem += indices_.size() * sizeof(int);
        return mem;
    }

private:
    const std::vector<Eigen::VectorXf>* data_;
    std::vector<BallTreeNode> nodes_;
    std::vector<int> indices_;
    int leaf_size_;
    int n_;
    int dim_;

    /**
     * Recursively build the Ball-Tree.
     *
     * Divide & Conquer strategy:
     *   1. DIVIDE: Find the dimension with greatest spread, split points by median
     *   2. CONQUER: Recursively build left and right subtrees
     *   3. COMBINE: Create internal node with center and radius enclosing both children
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
        BallTreeNode& node = nodes_[node_idx];
        node.start = start;
        node.end = end;

        int count = end - start;

        // Compute centroid
        node.center = Eigen::VectorXf::Zero(dim_);
        for (int i = start; i < end; ++i) {
            node.center += (*data_)[indices_[i]];
        }
        node.center /= (float)count;

        // Compute radius (max distance from center to any point)
        node.radius = 0.0f;
        for (int i = start; i < end; ++i) {
            float dist = ((*data_)[indices_[i]] - node.center).norm();
            node.radius = std::max(node.radius, dist);
        }

        // BASE CASE: create leaf
        if (count <= leaf_size_) {
            node.is_leaf = true;
            node.left = -1;
            node.right = -1;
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

        // CONQUER: Recursively build children
        node.is_leaf = false;
        int left_idx = build_recursive(start, mid);
        // Re-fetch reference after potential reallocation
        nodes_[node_idx].left = left_idx;
        int right_idx = build_recursive(mid, end);
        nodes_[node_idx].right = right_idx;

        return node_idx;
    }

    /**
     * Recursively search the Ball-Tree for k nearest neighbors.
     *
     * Pruning rule: If the minimum possible distance from the query to any
     * point in the ball (dist_to_center - radius) is greater than the current
     * k-th best distance, we can skip the entire subtree.
     *
     * @param node_idx  Current node index
     * @param query     Query vector
     * @param k         Number of neighbors to find
     * @param heap      Max-heap of current k-best results
     */
    void query_recursive(int node_idx, const Eigen::VectorXf& query, int k,
                         std::priority_queue<BallTreeResult>& heap) const {
        const BallTreeNode& node = nodes_[node_idx];

        // Compute distance from query to ball center
        float dist_to_center = (query - node.center).norm();

        // PRUNING: If we already have k results, check if this ball can contain
        // any point closer than our current worst
        if ((int)heap.size() == k) {
            float min_dist_to_ball = dist_to_center - node.radius;
            if (min_dist_to_ball >= heap.top().distance) {
                return;  // Prune this entire subtree
            }
        }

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

        // RECURSIVE CASE: Visit the closer child first for better pruning
        float dist_left = (query - nodes_[node.left].center).norm();
        float dist_right = (query - nodes_[node.right].center).norm();

        int first = node.left, second = node.right;
        if (dist_right < dist_left) {
            std::swap(first, second);
        }

        query_recursive(first, query, k, heap);
        query_recursive(second, query, k, heap);
    }
};
