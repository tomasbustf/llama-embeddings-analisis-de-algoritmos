#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <Eigen/Dense>
#include <json/json.h>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <map>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <set>
#include <queue>
#include <numeric>
#include <cmath>

// ============================================================================
//  BALL-TREE: Búsqueda semántica usando Divide y Vencerás con hiperesferas
// ============================================================================
//
// Un Ball-Tree particiona los puntos en hiperesferas anidadas (bolas).
// Cada nodo interno almacena un centro (centroide) y un radio que encierra
// todos los puntos de su subárbol. El árbol se construye dividiendo
// recursivamente por la dimensión de mayor dispersión.
//
// Para buscar los k vecinos más cercanos, el árbol poda subárboles completos
// cuando la distancia del query al centro de la bola menos el radio es mayor
// que la mejor k-ésima distancia actual.
//
// Complejidad Temporal:
//   - Construcción: O(n * d * log n)  donde d = dimensión del embedding
//   - Consulta: O(d * log n) caso promedio, O(n * d) peor caso
//
// Complejidad Espacial: O(n * d) para embeddings + O(n) para la estructura

struct BallTreeNode {
    Eigen::VectorXf center;       // Centroide de la bola
    float radius;                 // Radio de la bola
    int left;                     // Índice del hijo izquierdo (-1 si es hoja)
    int right;                    // Índice del hijo derecho (-1 si es hoja)
    int start;                    // Índice inicio en el array de índices ordenados
    int end;                      // Índice fin (exclusivo) en el array de índices
    bool is_leaf;                 // Si este nodo es una hoja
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
     * Construye un Ball-Tree a partir de un conjunto de vectores de embedding.
     *
     * @param data       Vector de vectores de embedding (cada uno es un Eigen VectorXf)
     * @param leaf_size  Número máximo de puntos en un nodo hoja (tamaño del caso base)
     */
    void build(const std::vector<Eigen::VectorXf>& data, int leaf_size = 10) {
        data_ = &data;
        leaf_size_ = leaf_size;
        n_ = (int)data.size();
        dim_ = (int)data[0].size();
        nodes_.clear();
        nodes_.reserve(2 * n_);

        indices_.resize(n_);
        std::iota(indices_.begin(), indices_.end(), 0);

        build_recursive(0, n_);
    }

    /**
     * Encuentra los k vecinos más cercanos a un vector de consulta.
     *
     * @param query  El vector de embedding de consulta
     * @param k      Número de vecinos más cercanos a retornar
     * @return       Vector de (distancia, índice_original), ordenado por distancia ascendente
     */
    std::vector<BallTreeResult> query(const Eigen::VectorXf& query, int k = 5) const {
        std::priority_queue<BallTreeResult> heap;
        query_recursive(0, query, k, heap);

        std::vector<BallTreeResult> results;
        results.reserve(heap.size());
        while (!heap.empty()) {
            results.push_back(heap.top());
            heap.pop();
        }
        std::reverse(results.begin(), results.end());
        return results;
    }

    size_t num_nodes() const { return nodes_.size(); }

    size_t memory_usage() const {
        size_t mem = 0;
        for (const auto& node : nodes_) {
            mem += sizeof(BallTreeNode);
            mem += node.center.size() * sizeof(float);
        }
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
     * Construye recursivamente el Ball-Tree (Divide y Vencerás).
     *
     * Estrategia:
     *   1. DIVIDIR: Encontrar la dimensión con mayor dispersión, partir por la mediana
     *   2. CONQUISTAR: Construir recursivamente los subárboles izquierdo y derecho
     *   3. COMBINAR: Crear nodo interno con centro y radio que encierre ambos hijos
     *
     * Caso base: Cuando el número de puntos <= leaf_size, crear un nodo hoja.
     */
    int build_recursive(int start, int end) {
        int node_idx = (int)nodes_.size();
        nodes_.emplace_back();
        BallTreeNode& node = nodes_[node_idx];
        node.start = start;
        node.end = end;

        int count = end - start;

        // Calcular centroide
        node.center = Eigen::VectorXf::Zero(dim_);
        for (int i = start; i < end; ++i) {
            node.center += (*data_)[indices_[i]];
        }
        node.center /= (float)count;

        // Calcular radio (distancia máxima del centro a cualquier punto)
        node.radius = 0.0f;
        for (int i = start; i < end; ++i) {
            float dist = ((*data_)[indices_[i]] - node.center).norm();
            node.radius = std::max(node.radius, dist);
        }

        // CASO BASE: crear hoja
        if (count <= leaf_size_) {
            node.is_leaf = true;
            node.left = -1;
            node.right = -1;
            return node_idx;
        }

        // DIVIDIR: Encontrar dimensión con mayor dispersión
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

        // Partir por la mediana en la dimensión elegida
        int mid = start + count / 2;
        std::nth_element(
            indices_.begin() + start,
            indices_.begin() + mid,
            indices_.begin() + end,
            [this, split_dim](int a, int b) {
                return (*data_)[a](split_dim) < (*data_)[b](split_dim);
            }
        );

        // CONQUISTAR: Construir hijos recursivamente
        node.is_leaf = false;
        int left_idx = build_recursive(start, mid);
        nodes_[node_idx].left = left_idx;
        int right_idx = build_recursive(mid, end);
        nodes_[node_idx].right = right_idx;

        return node_idx;
    }

    /**
     * Busca recursivamente los k vecinos más cercanos en el Ball-Tree.
     *
     * Regla de poda: Si la distancia mínima posible del query a cualquier
     * punto en la bola (dist_al_centro - radio) es mayor que la k-ésima
     * mejor distancia actual, podemos saltar todo el subárbol.
     */
    void query_recursive(int node_idx, const Eigen::VectorXf& query, int k,
                         std::priority_queue<BallTreeResult>& heap) const {
        const BallTreeNode& node = nodes_[node_idx];

        float dist_to_center = (query - node.center).norm();

        // PODA: Si ya tenemos k resultados, verificar si esta bola puede
        // contener algún punto más cercano que nuestro peor actual
        if ((int)heap.size() == k) {
            float min_dist_to_ball = dist_to_center - node.radius;
            if (min_dist_to_ball >= heap.top().distance) {
                return;  // Podar este subárbol completo
            }
        }

        // CASO BASE: Nodo hoja - búsqueda lineal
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

        // CASO RECURSIVO: Visitar el hijo más cercano primero para mejor poda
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

// ============================================================================
//  KD-TREE: Búsqueda semántica usando Divide y Vencerás con hiperplanos
// ============================================================================
//
// Un KD-Tree particiona recursivamente el espacio eligiendo la dimensión
// con mayor dispersión. Cada nodo interno divide el espacio con un
// hiperplano perpendicular a un eje.
//
// Para buscar los k vecinos más cercanos, la poda se hace comparando la
// distancia del query al hiperplano de división contra la k-ésima mejor actual.
//
// Complejidad Temporal:
//   - Construcción: O(n * d * log n)
//   - Consulta: O(d * log n) caso promedio, O(n * d) peor caso
//   - Nota: Los KD-Trees se degradan en alta dimensionalidad (maldición de la dimensionalidad)
//
// Complejidad Espacial: O(n * d) para embeddings + O(n) para la estructura

struct KDTreeNode {
    int split_dim;      // Dimensión usada para la división
    float split_val;    // Valor usado para la división
    int left;           // Índice del hijo izquierdo (-1 si es hoja)
    int right;          // Índice del hijo derecho (-1 si es hoja)
    int start;          // Índice inicio en el array de índices ordenados
    int end;            // Índice fin (exclusivo) en el array de índices
    bool is_leaf;       // Si este nodo es una hoja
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
     * Construye un KD-Tree a partir de un conjunto de vectores de embedding.
     */
    void build(const std::vector<Eigen::VectorXf>& data, int leaf_size = 10) {
        data_ = &data;
        leaf_size_ = leaf_size;
        n_ = (int)data.size();
        dim_ = (int)data[0].size();
        nodes_.clear();
        nodes_.reserve(2 * n_);

        indices_.resize(n_);
        std::iota(indices_.begin(), indices_.end(), 0);

        build_recursive(0, n_);
    }

    /**
     * Encuentra los k vecinos más cercanos a un vector de consulta.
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

    size_t num_nodes() const { return nodes_.size(); }

    size_t memory_usage() const {
        size_t mem = 0;
        mem += nodes_.size() * sizeof(KDTreeNode);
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
     * Construye recursivamente el KD-Tree (Divide y Vencerás).
     *
     * Estrategia:
     *   1. DIVIDIR: Encontrar dimensión con mayor dispersión, partir por mediana
     *   2. CONQUISTAR: Construir recursivamente los subárboles
     *   3. COMBINAR: Crear nodo interno con información del plano de corte
     *
     * Caso base: Cuando el número de puntos <= leaf_size, crear un nodo hoja.
     */
    int build_recursive(int start, int end) {
        int node_idx = (int)nodes_.size();
        nodes_.emplace_back();
        KDTreeNode& node = nodes_[node_idx];
        node.start = start;
        node.end = end;

        int count = end - start;

        // CASO BASE: crear hoja
        if (count <= leaf_size_) {
            node.is_leaf = true;
            node.left = -1;
            node.right = -1;
            node.split_dim = -1;
            node.split_val = 0.0f;
            return node_idx;
        }

        // DIVIDIR: Encontrar dimensión con mayor dispersión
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

        // Partir por la mediana en la dimensión elegida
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

        // CONQUISTAR: Construir hijos recursivamente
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
     * Busca recursivamente los k vecinos más cercanos en el KD-Tree.
     *
     * Regla de poda: Si la distancia del query al hiperplano de división
     * es mayor que la k-ésima mejor distancia actual, podemos saltar el hijo lejano.
     */
    void query_recursive(int node_idx, const Eigen::VectorXf& query, int k,
                         std::priority_queue<KDTreeResult>& heap) const {
        const KDTreeNode& node = nodes_[node_idx];

        // CASO BASE: Nodo hoja - búsqueda lineal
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

        // Determinar en qué lado del corte cae el query
        float diff = query(node.split_dim) - node.split_val;
        int near_child = (diff <= 0) ? node.left : node.right;
        int far_child = (diff <= 0) ? node.right : node.left;

        // Siempre buscar en el hijo cercano
        query_recursive(near_child, query, k, heap);

        // PODA: Solo buscar en el hijo lejano si el plano de corte
        // está más cerca que la k-ésima mejor distancia actual
        float plane_dist = std::abs(diff);
        if ((int)heap.size() < k || plane_dist < heap.top().distance) {
            query_recursive(far_child, query, k, heap);
        }
    }
};

// ============================================================================
//  Estructuras de datos y funciones auxiliares
// ============================================================================

typedef float Scalar;
const int Dim = Eigen::Dynamic;

struct LatamCitiesQA {
    Eigen::Matrix<Scalar, Dim, 1> embeddings;
    std::map<std::string, std::string> metadata;
};

// --- Helper Functions ---

static void batch_add_seq(llama_batch & batch, const std::vector<int32_t> & tokens, llama_seq_id seq_id) {
    size_t n_tokens = tokens.size();
    for (size_t i = 0; i < n_tokens; i++) {
        common_batch_add(batch, tokens[i], i, { seq_id }, true);
    }
}

static void batch_decode(llama_context * ctx, llama_batch & batch, float * output, int n_embd_out, int embd_norm) {
    const enum llama_pooling_type pooling_type = llama_pooling_type(ctx);

    llama_memory_clear(llama_get_memory(ctx), true);

    if (llama_decode(ctx, batch) < 0) {
        LOG_ERR("%s : failed to process\n", __func__);
        return;
    }

    for (int i = 0; i < batch.n_tokens; i++) {
        if (!batch.logits[i]) {
            continue;
        }

        const float * embd = nullptr;
        int embd_pos = 0;

        if (pooling_type == LLAMA_POOLING_TYPE_NONE) {
            embd = llama_get_embeddings_ith(ctx, i);
            embd_pos = i;
        } else {
            embd = llama_get_embeddings_seq(ctx, batch.seq_id[i][0]);
            embd_pos = batch.seq_id[i][0];
        }

        if (embd == nullptr) {
            LOG_ERR("%s : failed to get embeddings for token/seq %d\n", __func__, embd_pos);
            continue;
        }

        float * out = output + embd_pos * n_embd_out;
        common_embd_normalize(embd, out, n_embd_out, embd_norm);
    }
}

// --- Implementation Functions ---

std::vector<LatamCitiesQA> load_latam_dataset(const std::string & filename, std::vector<std::string> & questions) {
    std::vector<LatamCitiesQA> dataset;
    std::ifstream file(filename);
    if (!file.is_open()) {
        LOG_ERR("%s: failed to open %s\n", __func__, filename.c_str());
        return dataset;
    }

    std::string line;
    Json::Value root;
    Json::CharReaderBuilder builder;
    std::string errs;

    while (std::getline(file, line)) {
        if (line.empty()) continue;
        std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
        if (reader->parse(line.c_str(), line.c_str() + line.length(), &root, &errs)) {
            LatamCitiesQA item;
            item.metadata["question"] = root.get("question", "").asString();
            item.metadata["city"] = root.get("city", "").asString();
            item.metadata["country"] = root.get("country", "").asString();
            item.metadata["topic"] = root.get("topic", "").asString();
            item.metadata["answer"] = root.get("answer", "").asString(); // Keep answer for display
            
            if (root.isMember("metadata") && root["metadata"].isObject()) {
                for (auto const& id : root["metadata"].getMemberNames()) {
                    item.metadata[id] = root["metadata"][id].asString();
                }
            }

            questions.push_back(root.get("question", "").asString());
            dataset.push_back(item);
        } else {
            LOG_WRN("%s: failed to parse JSON line: %s\n", __func__, errs.c_str());
        }
    }

    LOG_INF("%s: Loaded %zu items from %s\n", __func__, dataset.size(), filename.c_str());
    return dataset;
}

void compute_embeddings(
    const llama_model * model,
    llama_context * ctx,
    const common_params & params,
    const std::vector<std::string> & texts,
    std::vector<Eigen::Matrix<Scalar, Dim, 1>> & output_embeddings
) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_embd_out = llama_model_n_embd_out(model);
    const enum llama_pooling_type pooling_type = llama_pooling_type(ctx);

    std::vector<std::vector<int32_t>> inputs;
    for (const auto & text : texts) {
        inputs.push_back(common_tokenize(ctx, text, true, true));
    }

    for (size_t i = 0; i < inputs.size(); i++) {
        if (inputs[i].size() > params.n_batch) {
            LOG_ERR("%s: input %zu exceeds batch size (%zu > %d)\n", __func__, i, inputs[i].size(), (int)params.n_batch);
            return;
        }
    }

    int n_embd_count = (pooling_type == LLAMA_POOLING_TYPE_NONE) ? 0 : (int)inputs.size();
    if (pooling_type == LLAMA_POOLING_TYPE_NONE) {
        for (const auto & inp : inputs) n_embd_count += (int)inp.size();
    }

    std::vector<float> embeddings_buffer(n_embd_count * n_embd_out, 0);
    float * emb_ptr = embeddings_buffer.data();

    struct llama_batch batch = llama_batch_init(params.n_batch, 0, 1);
    const int n_seq_max = llama_max_parallel_sequences();

    int e = 0; // number of embeddings already stored
    int s = 0; // number of prompts in current batch
    for (int k = 0; k < (int)inputs.size(); k++) {
        auto & inp = inputs[k];
        if (batch.n_tokens + (int)inp.size() > (int)params.n_batch || s >= n_seq_max) {
            float * out = emb_ptr + e * n_embd_out;
            batch_decode(ctx, batch, out, n_embd_out, params.embd_normalize);
            e += (pooling_type == LLAMA_POOLING_TYPE_NONE) ? batch.n_tokens : s;
            s = 0;
            common_batch_clear(batch);
        }
        batch_add_seq(batch, inp, s);
        s += 1;
    }

    if (batch.n_tokens > 0) {
        float * out = emb_ptr + e * n_embd_out;
        batch_decode(ctx, batch, out, n_embd_out, params.embd_normalize);
    }

    if (pooling_type != LLAMA_POOLING_TYPE_NONE) {
        output_embeddings.resize(texts.size());
        for (int i = 0; i < (int)texts.size(); ++i) {
            output_embeddings[i].resize(n_embd_out);
            for (int j = 0; j < n_embd_out; ++j) {
                output_embeddings[i](j) = embeddings_buffer[i * n_embd_out + j];
            }
        }
    }

    llama_batch_free(batch);
}

// --- Save/Load embeddings in binary format ---

void save_embeddings_binary(const std::string& filename,
                            const std::vector<Eigen::VectorXf>& embeddings) {
    std::ofstream out(filename, std::ios::binary);
    if (!out.is_open()) {
        LOG_ERR("Cannot open %s for writing\n", filename.c_str());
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
    LOG_INF("Saved %d embeddings (dim=%d) to %s\n", n, dim, filename.c_str());
}

std::vector<Eigen::VectorXf> load_embeddings_binary(const std::string& filename) {
    std::ifstream in(filename, std::ios::binary);
    if (!in.is_open()) return {};
    int32_t n, dim;
    in.read(reinterpret_cast<char*>(&n), sizeof(int32_t));
    in.read(reinterpret_cast<char*>(&dim), sizeof(int32_t));
    std::vector<Eigen::VectorXf> embeddings(n);
    for (int i = 0; i < n; ++i) {
        embeddings[i].resize(dim);
        in.read(reinterpret_cast<char*>(embeddings[i].data()), dim * sizeof(float));
    }
    in.close();
    LOG_INF("Loaded %d embeddings (dim=%d) from %s\n", n, dim, filename.c_str());
    return embeddings;
}

// --- PCA Dimensionality Reduction ---

/**
 * Apply PCA to reduce embedding dimensionality.
 * 
 * Steps:
 *   1. Center the data (subtract mean)
 *   2. Compute covariance matrix
 *   3. Eigen decomposition to get principal components
 *   4. Project data onto top-k components
 *
 * @param embeddings     Input embeddings (will be modified in-place)
 * @param target_dim     Target dimensionality
 * @param projection_out Output: projection matrix (original_dim x target_dim)
 * @param mean_out       Output: mean vector for centering new queries
 */
static void apply_pca(
    std::vector<Eigen::VectorXf>& embeddings,
    int target_dim,
    Eigen::MatrixXf& projection_out,
    Eigen::VectorXf& mean_out
) {
    int n = (int)embeddings.size();
    int d = (int)embeddings[0].size();
    
    if (target_dim >= d) {
        LOG_WRN("PCA target dim (%d) >= original dim (%d), skipping\n", target_dim, d);
        return;
    }

    LOG_INF("Applying PCA: %d -> %d dimensions...\n", d, target_dim);
    auto t0 = std::chrono::high_resolution_clock::now();

    // 1. Build data matrix (n x d)
    Eigen::MatrixXf data(n, d);
    for (int i = 0; i < n; ++i) {
        data.row(i) = embeddings[i].transpose();
    }

    // 2. Center the data
    mean_out = data.colwise().mean();
    data.rowwise() -= mean_out.transpose();

    // 3. Compute covariance matrix (d x d)
    Eigen::MatrixXf cov = (data.transpose() * data) / (float)(n - 1);

    // 4. Eigen decomposition (self-adjoint = symmetric, much faster)
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXf> solver(cov);
    
    // 5. Take top-k eigenvectors (they come in ascending order, so take last ones)
    projection_out = solver.eigenvectors().rightCols(target_dim);

    // 6. Project all embeddings
    for (int i = 0; i < n; ++i) {
        Eigen::VectorXf centered = embeddings[i] - mean_out;
        embeddings[i] = (projection_out.transpose() * centered).normalized();
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    LOG_INF("PCA completed in %.2f ms. New dim: %d\n", ms, target_dim);
}

/**
 * Apply a pre-computed PCA projection to a single query vector.
 */
static Eigen::VectorXf apply_pca_to_query(
    const Eigen::VectorXf& query,
    const Eigen::MatrixXf& projection,
    const Eigen::VectorXf& mean
) {
    Eigen::VectorXf centered = query - mean;
    return (projection.transpose() * centered).normalized();
}

// --- Main ---

int main(int argc, char ** argv) {
    common_params params;

    // Parse custom arguments and build filtered argv for llama.cpp
    std::string dataset_file = "dataset/latam_cities_1000.jsonl";
    std::string search_method = "compare";  // "brute", "balltree", "kdtree", "compare"
    std::string save_emb_file = "";
    std::string load_emb_file = "";
    int leaf_size = 10;
    int top_k = 5;
    int pca_dim = 0;  // 0 = disabled

    // Pre-scan for --pca-dim
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--pca-dim" && i + 1 < argc) {
            pca_dim = std::atoi(argv[i + 1]);
        }
    }

    // Set of custom arg names that take a value (will skip arg + next)
    std::set<std::string> custom_args_with_value = {
        "--dataset", "--search", "--save-embeddings", "--load-embeddings",
        "--leaf-size", "--top-k"
    };

    // Build filtered argv for llama.cpp (strip our custom args)
    std::vector<char*> filtered_argv;
    filtered_argv.push_back(argv[0]);

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--dataset" && i + 1 < argc) {
            dataset_file = argv[++i];
        } else if (arg == "--search" && i + 1 < argc) {
            search_method = argv[++i];
        } else if (arg == "--save-embeddings" && i + 1 < argc) {
            save_emb_file = argv[++i];
        } else if (arg == "--load-embeddings" && i + 1 < argc) {
            load_emb_file = argv[++i];
        } else if (arg == "--leaf-size" && i + 1 < argc) {
            leaf_size = std::atoi(argv[++i]);
        } else if (arg == "--pca-dim" && i + 1 < argc) {
            // parsed below, just skip here
            ++i;
        } else if (arg == "--top-k" && i + 1 < argc) {
            top_k = std::atoi(argv[++i]);
        } else {
            // Not a custom arg, pass through to llama.cpp
            filtered_argv.push_back(argv[i]);
        }
    }

    int filtered_argc = (int)filtered_argv.size();

    if (!common_params_parse(filtered_argc, filtered_argv.data(), params, LLAMA_EXAMPLE_EMBEDDING)) {
        return 1;
    }

    common_init();

    params.embedding = true;

    if (params.n_parallel == 1) {
        params.kv_unified = true;
        params.n_parallel = llama_max_parallel_sequences();
    }

    if (params.n_batch < params.n_ctx) {
        params.n_batch = params.n_ctx;
    }

    if (params.attention_type != LLAMA_ATTENTION_TYPE_CAUSAL) {
        params.n_ubatch = params.n_batch;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx = llama_init->context();

    if (model == NULL) {
        LOG_ERR("%s: unable to load model\n", __func__);
        return 1;
    }

    // 1. Load Dataset
    std::vector<std::string> questions;
    std::vector<LatamCitiesQA> dataset = load_latam_dataset(dataset_file, questions);

    if (dataset.empty()) {
        LOG_ERR("%s: no data to process\n", __func__);
        return 1;
    }

    // 2. Compute or load embeddings
    std::vector<Eigen::Matrix<Scalar, Dim, 1>> dataset_embeddings;

    if (!load_emb_file.empty()) {
        dataset_embeddings = load_embeddings_binary(load_emb_file);
        if (dataset_embeddings.size() != dataset.size()) {
            LOG_WRN("Embeddings count (%zu) != dataset count (%zu). Recomputing...\n",
                    dataset_embeddings.size(), dataset.size());
            dataset_embeddings.clear();
        }
    }

    if (dataset_embeddings.empty()) {
        compute_embeddings(model, ctx, params, questions, dataset_embeddings);
    }

    for (size_t i = 0; i < dataset.size(); ++i) {
        dataset[i].embeddings = dataset_embeddings[i];
    }

    // Save embeddings if requested
    if (!save_emb_file.empty()) {
        save_embeddings_binary(save_emb_file, dataset_embeddings);
    }

    // 2.5 Apply PCA if requested
    Eigen::MatrixXf pca_projection;
    Eigen::VectorXf pca_mean;
    if (pca_dim > 0) {
        apply_pca(dataset_embeddings, pca_dim, pca_projection, pca_mean);
        // Update dataset embeddings reference
        for (size_t i = 0; i < dataset.size(); ++i) {
            dataset[i].embeddings = dataset_embeddings[i];
        }
    }

    LOG_INF("%s: Dataset processed (%zu items, dim=%d). Method: %s (leaf_size=%d, pca=%d)\n",
            __func__, dataset.size(), (int)dataset_embeddings[0].size(),
            search_method.c_str(), leaf_size, pca_dim);

    // 3. Build search indices
    BallTree balltree;
    KDTree kdtree;
    bool use_balltree = (search_method == "balltree" || search_method == "compare");
    bool use_kdtree   = (search_method == "kdtree"   || search_method == "compare");
    bool use_brute    = (search_method == "brute"     || search_method == "compare");

    if (use_balltree) {
        auto t0 = std::chrono::high_resolution_clock::now();
        balltree.build(dataset_embeddings, leaf_size);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        LOG_INF("Ball-Tree built: %zu nodes, %.2f ms, memory: %zu bytes\n",
                balltree.num_nodes(), ms, balltree.memory_usage());
    }
    if (use_kdtree) {
        auto t0 = std::chrono::high_resolution_clock::now();
        kdtree.build(dataset_embeddings, leaf_size);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        LOG_INF("KD-Tree built: %zu nodes, %.2f ms, memory: %zu bytes\n",
                kdtree.num_nodes(), ms, kdtree.memory_usage());
    }

    std::cout << "\n";
    std::cout << "╔══════════════════════════════════════════════════════════════════════╗\n";
    std::cout << "║       Semantic Search - Comparación de Algoritmos                   ║\n";
    std::cout << "║  Dataset: " << dataset.size() << " items | Leaf size: " << leaf_size
              << " | Top-k: " << top_k << std::string(std::max(0, 30 - (int)std::to_string(dataset.size()).size()), ' ') << "║\n";
    std::cout << "║  Modo: " << search_method << std::string(std::max(0, 56 - (int)search_method.size()), ' ') << "║\n";
    std::cout << "╚══════════════════════════════════════════════════════════════════════╝\n";

    // 4. Interactive Query Loop
    std::string query;
    while (true) {
        std::cout << "\n>> Ingrese consulta (o 'exit' para salir): ";
        if (!std::getline(std::cin, query) || query == "exit") {
            break;
        }
        if (query.empty()) continue;

        // Compute query embedding
        auto emb_t0 = std::chrono::high_resolution_clock::now();
        std::vector<Eigen::Matrix<Scalar, Dim, 1>> query_emb_vec;
        compute_embeddings(model, ctx, params, {query}, query_emb_vec);
        auto emb_t1 = std::chrono::high_resolution_clock::now();
        double emb_ms = std::chrono::duration<double, std::milli>(emb_t1 - emb_t0).count();

        if (query_emb_vec.empty()) {
            std::cout << "Error: no se pudo generar el embedding.\n";
            continue;
        }
        const auto & query_emb = query_emb_vec[0];

        // Apply PCA to query if enabled
        Eigen::VectorXf search_emb = query_emb;
        if (pca_dim > 0) {
            search_emb = apply_pca_to_query(query_emb, pca_projection, pca_mean);
        }

        std::cout << "\n  Embedding generado en " << std::fixed << std::setprecision(2)
                  << emb_ms << " ms (dim original=" << query_emb.size()
                  << ", dim busqueda=" << search_emb.size() << ")\n";

        // Lambda to print results
        auto print_results = [&](const std::string& method_name,
                                 const std::vector<std::pair<float, int>>& results,
                                 double time_ms) {
            std::cout << "\n  ┌─── " << method_name << " ─── "
                      << std::fixed << std::setprecision(4) << time_ms << " ms"
                      << " ───────────────────────────────────────────\n";
            for (int i = 0; i < (int)results.size() && i < top_k; ++i) {
                int idx = results[i].second;
                float sim = results[i].first;
                std::cout << "  │ " << (i + 1) << ". [Sim: " << std::fixed << std::setprecision(6) << sim << "] "
                          << dataset[idx].metadata["city"] << " (" << dataset[idx].metadata["country"] << ")\n";
                std::cout << "  │    Q: " << dataset[idx].metadata["question"].substr(0, 100);
                if (dataset[idx].metadata["question"].length() > 100) std::cout << "...";
                std::cout << "\n";
            }
            std::cout << "  └──────────────────────────────────────────────────────────────\n";
        };

        // ═══ BALL-TREE ═══
        if (use_balltree) {
            auto t0 = std::chrono::high_resolution_clock::now();
            auto bt_results = balltree.query(search_emb, top_k);
            auto t1 = std::chrono::high_resolution_clock::now();
            double bt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            // Convert to (cosine_similarity, index) pairs
            std::vector<std::pair<float, int>> bt_pairs;
            for (auto& r : bt_results) {
                float cos_sim = 1.0f - (r.distance * r.distance) / 2.0f;
                bt_pairs.push_back({cos_sim, r.index});
            }
            print_results("BALL-TREE", bt_pairs, bt_ms);
        }

        // ═══ KD-TREE ═══
        if (use_kdtree) {
            auto t0 = std::chrono::high_resolution_clock::now();
            auto kd_results = kdtree.query(search_emb, top_k);
            auto t1 = std::chrono::high_resolution_clock::now();
            double kd_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            std::vector<std::pair<float, int>> kd_pairs;
            for (auto& r : kd_results) {
                float cos_sim = 1.0f - (r.distance * r.distance) / 2.0f;
                kd_pairs.push_back({cos_sim, r.index});
            }
            print_results("KD-TREE", kd_pairs, kd_ms);
        }

        // ═══ BRUTE FORCE ═══
        if (use_brute) {
            auto t0 = std::chrono::high_resolution_clock::now();
            std::vector<std::pair<float, int>> similarities;
            for (int i = 0; i < (int)dataset.size(); ++i) {
                float sim = search_emb.dot(dataset[i].embeddings);
                similarities.push_back({sim, i});
            }
            std::sort(similarities.begin(), similarities.end(),
                [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                    return a.first > b.first;
                });
            auto t1 = std::chrono::high_resolution_clock::now();
            double bf_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            similarities.resize(std::min(top_k, (int)similarities.size()));
            print_results("FUERZA BRUTA", similarities, bf_ms);
        }

        // ═══ RESUMEN COMPARATIVO ═══
        if (search_method == "compare") {
            // Rerun to get clean timings (without print overhead)
            auto bt_t0 = std::chrono::high_resolution_clock::now();
            auto bt_r = balltree.query(search_emb, top_k);
            auto bt_t1 = std::chrono::high_resolution_clock::now();
            double bt_ms = std::chrono::duration<double, std::milli>(bt_t1 - bt_t0).count();

            auto kd_t0 = std::chrono::high_resolution_clock::now();
            auto kd_r = kdtree.query(search_emb, top_k);
            auto kd_t1 = std::chrono::high_resolution_clock::now();
            double kd_ms = std::chrono::duration<double, std::milli>(kd_t1 - kd_t0).count();

            auto bf_t0 = std::chrono::high_resolution_clock::now();
            std::vector<std::pair<float, int>> bf_sims;
            for (int i = 0; i < (int)dataset.size(); ++i) {
                bf_sims.push_back({search_emb.dot(dataset[i].embeddings), i});
            }
            std::partial_sort(bf_sims.begin(), bf_sims.begin() + std::min(top_k, (int)bf_sims.size()), bf_sims.end(),
                [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; });
            auto bf_t1 = std::chrono::high_resolution_clock::now();
            double bf_ms = std::chrono::duration<double, std::milli>(bf_t1 - bf_t0).count();

            // Check if results match
            std::vector<int> bf_indices;
            for (int i = 0; i < std::min(top_k, (int)bf_sims.size()); ++i) bf_indices.push_back(bf_sims[i].second);

            int bt_correct = 0, kd_correct = 0;
            for (auto& r : bt_r) {
                if (std::find(bf_indices.begin(), bf_indices.end(), r.index) != bf_indices.end()) bt_correct++;
            }
            for (auto& r : kd_r) {
                if (std::find(bf_indices.begin(), bf_indices.end(), r.index) != bf_indices.end()) kd_correct++;
            }

            std::cout << "\n  ╔══════════════════════════════════════════════════════╗\n";
            std::cout << "  ║             RESUMEN COMPARATIVO                      ║\n";
            std::cout << "  ╠══════════════════════════════════════════════════════╣\n";
            std::cout << "  ║  Algoritmo    │  Tiempo (ms)  │  Recall │  Memoria  ║\n";
            std::cout << "  ╠══════════════════════════════════════════════════════╣\n";
            std::cout << "  ║  Ball-Tree    │  " << std::setw(11) << std::fixed << std::setprecision(4) << bt_ms
                      << "  │  " << bt_correct << "/" << top_k
                      << "   │  " << std::setw(6) << (balltree.memory_usage() / 1024) << " KB ║\n";
            std::cout << "  ║  KD-Tree      │  " << std::setw(11) << std::fixed << std::setprecision(4) << kd_ms
                      << "  │  " << kd_correct << "/" << top_k
                      << "   │  " << std::setw(6) << (kdtree.memory_usage() / 1024) << " KB ║\n";
            std::cout << "  ║  Fuerza Bruta │  " << std::setw(11) << std::fixed << std::setprecision(4) << bf_ms
                      << "  │  " << top_k << "/" << top_k
                      << "   │     N/A ║\n";
            std::cout << "  ╠══════════════════════════════════════════════════════╣\n";
            std::cout << "  ║  Speedup BT vs Bruta: " << std::setw(6) << std::setprecision(2) << (bf_ms / bt_ms)
                      << "x                        ║\n";
            std::cout << "  ║  Speedup KD vs Bruta: " << std::setw(6) << std::setprecision(2) << (bf_ms / kd_ms)
                      << "x                        ║\n";
            std::cout << "  ╚══════════════════════════════════════════════════════╝\n";
        }
    }

    // 5. Cleanup
    llama_backend_free();

    return 0;
}