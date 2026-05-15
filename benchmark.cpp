/**
 * benchmark.cpp — Benchmark program for Ball-Tree vs KD-Tree semantic search
 *
 * This program:
 *   1. Loads pre-computed embeddings from a binary file
 *   2. Builds Ball-Tree and KD-Tree with varying leaf sizes
 *   3. Runs k-NN queries and measures time + memory
 *   4. Validates results against brute-force search
 *   5. Outputs results in CSV format for analysis
 *
 * Usage:
 *   ./benchmark --embeddings <file> [--k 5] [--num-queries 100]
 *
 * Embedding binary format:
 *   int32: num_vectors
 *   int32: dimension
 *   float[num_vectors * dimension]: embedding data (row-major)
 */

#include "balltree.h"
#include "kdtree.h"

#include <Eigen/Dense>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <chrono>
#include <random>
#include <iomanip>
#include <cstring>
#include <numeric>
#include <algorithm>
#include <sstream>
#include <functional>

// ─── Memory measurement ────────────────────────────────────────────────────────

#ifdef __linux__
#include <fstream>
/**
 * Read VmRSS (Resident Set Size) from /proc/self/status on Linux.
 * Returns memory usage in KB.
 */
static long get_rss_kb() {
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            long kb = 0;
            std::sscanf(line.c_str(), "VmRSS: %ld kB", &kb);
            return kb;
        }
    }
    return 0;
}
#else
static long get_rss_kb() { return 0; }
#endif

// ─── Embedding I/O ─────────────────────────────────────────────────────────────

/**
 * Save embeddings to a binary file.
 * Format: [int32 n][int32 dim][float * n * dim]
 */
void save_embeddings(const std::string& filename,
                     const std::vector<Eigen::VectorXf>& embeddings) {
    std::ofstream out(filename, std::ios::binary);
    if (!out.is_open()) {
        std::cerr << "Error: cannot open " << filename << " for writing\n";
        return;
    }
    int32_t n = (int32_t)embeddings.size();
    int32_t dim = (int32_t)embeddings[0].size();
    out.write(reinterpret_cast<const char*>(&n), sizeof(int32_t));
    out.write(reinterpret_cast<const char*>(&dim), sizeof(int32_t));
    for (const auto& v : embeddings) {
        out.write(reinterpret_cast<const char*>(v.data()), dim * sizeof(float));
    }
    out.close();
    std::cout << "Saved " << n << " embeddings (dim=" << dim << ") to " << filename << "\n";
}

/**
 * Load embeddings from a binary file.
 */
std::vector<Eigen::VectorXf> load_embeddings(const std::string& filename) {
    std::ifstream in(filename, std::ios::binary);
    if (!in.is_open()) {
        std::cerr << "Error: cannot open " << filename << " for reading\n";
        return {};
    }
    int32_t n, dim;
    in.read(reinterpret_cast<char*>(&n), sizeof(int32_t));
    in.read(reinterpret_cast<char*>(&dim), sizeof(int32_t));

    std::vector<Eigen::VectorXf> embeddings(n);
    for (int i = 0; i < n; ++i) {
        embeddings[i].resize(dim);
        in.read(reinterpret_cast<char*>(embeddings[i].data()), dim * sizeof(float));
    }
    in.close();
    std::cout << "Loaded " << n << " embeddings (dim=" << dim << ") from " << filename << "\n";
    return embeddings;
}

// ─── Brute-force k-NN (ground truth) ───────────────────────────────────────────

/**
 * Brute-force k-NN for validation.
 * Returns sorted (distance, index) pairs.
 */
std::vector<std::pair<float, int>> brute_force_knn(
    const std::vector<Eigen::VectorXf>& data,
    const Eigen::VectorXf& query,
    int k
) {
    std::vector<std::pair<float, int>> dists;
    dists.reserve(data.size());
    for (int i = 0; i < (int)data.size(); ++i) {
        float d = (query - data[i]).norm();
        dists.push_back({d, i});
    }
    std::partial_sort(dists.begin(), dists.begin() + k, dists.end());
    dists.resize(k);
    return dists;
}

// ─── Benchmark runner ───────────────────────────────────────────────────────────

struct BenchmarkConfig {
    int dataset_size;
    int leaf_size;
    int k;
    int num_queries;
};

struct BenchmarkResult {
    std::string algorithm;
    int dataset_size;
    int leaf_size;
    int k;
    int num_queries;
    double build_time_ms;
    double avg_query_time_us;
    double total_query_time_ms;
    double brute_force_time_ms;
    double speedup;
    size_t tree_memory_bytes;
    long rss_before_kb;
    long rss_after_kb;
    long rss_delta_kb;
    size_t num_nodes;
    double recall;   // fraction of true k-NN found
};

/**
 * Run a single benchmark configuration.
 */
template<typename Tree, typename Result>
BenchmarkResult run_benchmark(
    const std::string& algorithm_name,
    const std::vector<Eigen::VectorXf>& all_data,
    const std::vector<Eigen::VectorXf>& queries,
    const BenchmarkConfig& config
) {
    BenchmarkResult result;
    result.algorithm = algorithm_name;
    result.dataset_size = config.dataset_size;
    result.leaf_size = config.leaf_size;
    result.k = config.k;
    result.num_queries = config.num_queries;

    // Subset the data
    std::vector<Eigen::VectorXf> data(all_data.begin(),
        all_data.begin() + std::min(config.dataset_size, (int)all_data.size()));

    // Measure RSS before building
    result.rss_before_kb = get_rss_kb();

    // BUILD
    Tree tree;
    auto t0 = std::chrono::high_resolution_clock::now();
    tree.build(data, config.leaf_size);
    auto t1 = std::chrono::high_resolution_clock::now();
    result.build_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Measure RSS after building
    result.rss_after_kb = get_rss_kb();
    result.rss_delta_kb = result.rss_after_kb - result.rss_before_kb;
    result.tree_memory_bytes = tree.memory_usage();
    result.num_nodes = tree.num_nodes();

    // QUERY with tree
    double total_query_us = 0;
    int total_correct = 0;

    for (int q = 0; q < config.num_queries; ++q) {
        auto tq0 = std::chrono::high_resolution_clock::now();
        auto tree_results = tree.query(queries[q], config.k);
        auto tq1 = std::chrono::high_resolution_clock::now();
        total_query_us += std::chrono::duration<double, std::micro>(tq1 - tq0).count();

        // Validate against brute force
        auto bf_results = brute_force_knn(data, queries[q], config.k);

        // Count how many of the tree's results match brute-force top-k
        std::vector<int> bf_indices;
        for (auto& r : bf_results) bf_indices.push_back(r.second);

        for (auto& tr : tree_results) {
            if (std::find(bf_indices.begin(), bf_indices.end(), tr.index) != bf_indices.end()) {
                total_correct++;
            }
        }
    }

    result.avg_query_time_us = total_query_us / config.num_queries;
    result.total_query_time_ms = total_query_us / 1000.0;
    result.recall = (double)total_correct / (config.num_queries * config.k);

    // BRUTE-FORCE timing
    auto tbf0 = std::chrono::high_resolution_clock::now();
    for (int q = 0; q < config.num_queries; ++q) {
        brute_force_knn(data, queries[q], config.k);
    }
    auto tbf1 = std::chrono::high_resolution_clock::now();
    result.brute_force_time_ms = std::chrono::duration<double, std::milli>(tbf1 - tbf0).count();

    result.speedup = result.brute_force_time_ms / result.total_query_time_ms;

    return result;
}

// ─── CSV output ─────────────────────────────────────────────────────────────────

void print_csv_header() {
    std::cout << "algorithm,dataset_size,leaf_size,k,num_queries,"
              << "build_time_ms,avg_query_us,total_query_ms,brute_force_ms,"
              << "speedup,tree_memory_bytes,rss_delta_kb,num_nodes,recall"
              << std::endl;
}

void print_csv_row(const BenchmarkResult& r) {
    std::cout << std::fixed << std::setprecision(4)
              << r.algorithm << ","
              << r.dataset_size << ","
              << r.leaf_size << ","
              << r.k << ","
              << r.num_queries << ","
              << r.build_time_ms << ","
              << r.avg_query_time_us << ","
              << r.total_query_time_ms << ","
              << r.brute_force_time_ms << ","
              << r.speedup << ","
              << r.tree_memory_bytes << ","
              << r.rss_delta_kb << ","
              << r.num_nodes << ","
              << r.recall
              << std::endl;
}

void print_table_row(const BenchmarkResult& r) {
    std::cerr << std::fixed << std::setprecision(2)
              << "| " << std::setw(10) << r.algorithm
              << " | " << std::setw(8) << r.dataset_size
              << " | " << std::setw(5) << r.leaf_size
              << " | " << std::setw(10) << r.build_time_ms << " ms"
              << " | " << std::setw(10) << r.avg_query_time_us << " µs"
              << " | " << std::setw(8) << r.speedup << "x"
              << " | " << std::setw(10) << (r.tree_memory_bytes / 1024) << " KB"
              << " | " << std::setw(6) << (r.recall * 100) << "%"
              << " |" << std::endl;
}

// ─── Main ───────────────────────────────────────────────────────────────────────

int main(int argc, char** argv) {
    // Parse arguments
    std::string embeddings_file = "";
    int k = 5;
    int num_queries = 50;
    bool generate_random = false;
    int random_n = 10000;
    int random_dim = 384;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--embeddings" && i + 1 < argc) {
            embeddings_file = argv[++i];
        } else if (arg == "--k" && i + 1 < argc) {
            k = std::atoi(argv[++i]);
        } else if (arg == "--num-queries" && i + 1 < argc) {
            num_queries = std::atoi(argv[++i]);
        } else if (arg == "--generate-random") {
            generate_random = true;
        } else if (arg == "--random-n" && i + 1 < argc) {
            random_n = std::atoi(argv[++i]);
        } else if (arg == "--random-dim" && i + 1 < argc) {
            random_dim = std::atoi(argv[++i]);
        } else if (arg == "--help" || arg == "-h") {
            std::cerr << "Usage: " << argv[0] << " [options]\n"
                      << "Options:\n"
                      << "  --embeddings <file>  Binary embeddings file\n"
                      << "  --k <int>            Number of nearest neighbors (default: 5)\n"
                      << "  --num-queries <int>  Number of queries to run (default: 50)\n"
                      << "  --generate-random    Generate random data (no embeddings file needed)\n"
                      << "  --random-n <int>     Number of random vectors (default: 10000)\n"
                      << "  --random-dim <int>   Dimension of random vectors (default: 384)\n"
                      << "  --help, -h           Show this help\n";
            return 0;
        }
    }

    // Load or generate data
    std::vector<Eigen::VectorXf> all_data;

    if (!embeddings_file.empty()) {
        all_data = load_embeddings(embeddings_file);
        if (all_data.empty()) {
            std::cerr << "Error: Failed to load embeddings from " << embeddings_file << "\n";
            return 1;
        }
    } else if (generate_random) {
        std::cerr << "Generating " << random_n << " random vectors of dimension " << random_dim << "...\n";
        std::mt19937 rng(42);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        all_data.resize(random_n);
        for (int i = 0; i < random_n; ++i) {
            all_data[i].resize(random_dim);
            for (int d = 0; d < random_dim; ++d) {
                all_data[i](d) = dist(rng);
            }
            all_data[i].normalize();  // Normalize like real embeddings
        }
    } else {
        std::cerr << "Error: Provide --embeddings <file> or use --generate-random\n";
        std::cerr << "Run with --help for usage information\n";
        return 1;
    }

    int total_n = (int)all_data.size();
    int dim = (int)all_data[0].size();
    std::cerr << "Data: " << total_n << " vectors, dimension " << dim << "\n";

    // Generate query vectors (random subset of data)
    std::mt19937 rng(123);
    std::vector<Eigen::VectorXf> queries(num_queries);
    std::uniform_int_distribution<int> idx_dist(0, total_n - 1);
    for (int i = 0; i < num_queries; ++i) {
        queries[i] = all_data[idx_dist(rng)];
        // Add small noise to make queries slightly different
        Eigen::VectorXf noise = Eigen::VectorXf::Random(dim) * 0.01f;
        queries[i] = (queries[i] + noise).normalized();
    }

    // Define benchmark configurations
    std::vector<int> dataset_sizes = {1000, 10000, 20000, 30000, 40000, 50000};
    std::vector<int> leaf_sizes = {5, 10, 20, 50, 100};

    // Filter sizes that exceed available data
    dataset_sizes.erase(
        std::remove_if(dataset_sizes.begin(), dataset_sizes.end(),
                       [total_n](int s) { return s > total_n; }),
        dataset_sizes.end());

    // Print header
    print_csv_header();

    std::cerr << "\n" << std::string(110, '=') << "\n";
    std::cerr << "BENCHMARK: Ball-Tree vs KD-Tree Semantic Search\n";
    std::cerr << std::string(110, '=') << "\n\n";

    std::cerr << std::string(110, '-') << "\n";
    std::cerr << "| " << std::setw(10) << "Algorithm"
              << " | " << std::setw(8) << "N"
              << " | " << std::setw(5) << "Leaf"
              << " | " << std::setw(14) << "Build Time"
              << " | " << std::setw(14) << "Avg Query"
              << " | " << std::setw(10) << "Speedup"
              << " | " << std::setw(13) << "Tree Mem"
              << " | " << std::setw(7) << "Recall"
              << " |" << std::endl;
    std::cerr << std::string(110, '-') << "\n";

    // Run benchmarks
    for (int ds : dataset_sizes) {
        for (int ls : leaf_sizes) {
            BenchmarkConfig config{ds, ls, k, num_queries};

            // Ball-Tree
            auto bt_result = run_benchmark<BallTree, BallTreeResult>(
                "BallTree", all_data, queries, config);
            print_csv_row(bt_result);
            print_table_row(bt_result);

            // KD-Tree
            auto kd_result = run_benchmark<KDTree, KDTreeResult>(
                "KDTree", all_data, queries, config);
            print_csv_row(kd_result);
            print_table_row(kd_result);

            std::cerr << std::string(110, '-') << "\n";
        }
        std::cerr << std::string(110, '=') << "\n";
    }

    std::cerr << "\nBenchmark complete.\n";
    return 0;
}
