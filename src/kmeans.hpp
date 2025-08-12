#pragma once

#include "utils.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <ostream>
#include <random>

using image = std::vector<float>;

struct KMeans {

    std::random_device rd;
    std::mt19937 gen{std::random_device{}()};

    const std::vector<image> &images;
    const std::vector<int> &labels;
    std::vector<image> centroids;
    std::vector<image> prev_centroids;
    std::vector<int> classes;

    const int N_IMAGES = 70000;
    const int IMAGE_SIZE = 784;

    int ITERATIONS = 1000;
    int BATCH_SIZE = 500;
    int N_CENTROIDS = 6;
    int N_THREADS = 10;

    bool PARALLEL_UPDATE = false;

    const bool VERBOSE = true;

    KMeans(const std::vector<image> &images, const std::vector<int> &labels,
           int batch_size, int n_clusters, int n_cores, int iterations,
           bool verbose)
        : images(images), labels(labels), BATCH_SIZE(batch_size),
          N_CENTROIDS(n_clusters), N_THREADS(n_cores), ITERATIONS(iterations),
          VERBOSE(verbose) {}

    // computes centroids
    void train() {

        // gen.seed(69);
        omp_set_num_threads(N_THREADS);
        // msg();

        centroids = {};
        prev_centroids = {};

        if (PARALLEL_UPDATE) {
            train_parallel();
        } else {
            train_sequential();
        }
    }

    // computes centroids in parallel using formula from slides
    void train_parallel() {

        // init variables
        std::uniform_int_distribution<size_t> dist(0, images.size() - 1);
        std::vector<size_t> global_frequencies(N_CENTROIDS, 0);

        // sample initial centroids
        std::sample(images.begin(), images.end(), std::back_inserter(centroids),
                    N_CENTROIDS, gen);

        for (int it = 0; it < ITERATIONS; it++) {

            // id of centroid for img from batch
            std::vector<int> batch_centroids_idx(BATCH_SIZE);

            // minibatch
            std::vector<size_t> batch_idx(BATCH_SIZE);

            // local frequencies computed in parallel to be summed up
            std::vector<std::vector<size_t>> local_frequencies(
                N_THREADS, std::vector<size_t>(N_CENTROIDS, 0));

            // local centroids computed in parallel to be summed up
            std::vector<std::vector<image>> temp_centroids(
                N_THREADS, std::vector<image>(N_CENTROIDS, image(IMAGE_SIZE)));

            // choose mini batch randomly
            for (int i = 0; i < BATCH_SIZE; i++) {
                batch_idx[i] = dist(gen);
            }

            // compute imgs closest centroids id parallel
            scan_centroids(batch_idx, centroids, batch_centroids_idx,
                           global_frequencies, local_frequencies);

            prev_centroids = centroids;

            // compute lr freequencies
            compute_lr_frequencies(local_frequencies, global_frequencies);

            // compute local centroids for given chunk of minibatch
            update_temp_centroids(local_frequencies, global_frequencies,
                                  batch_idx, batch_centroids_idx,
                                  temp_centroids);

            // add temp centroids to global centroids according to formula
            for (int i = 0; i < N_CENTROIDS; i++) {
                auto to = local_frequencies[0][i];
                auto from = global_frequencies[i];

                centroids[i] = compute_lr_product(from, to) * centroids[i];
            }

            for (int thread = 0; thread < N_THREADS; thread++) {
                for (int ctr = 0; ctr < N_CENTROIDS; ctr++) {
                    centroids[ctr] += temp_centroids[thread][ctr];
                }
            }

            verbose_msg(it);
        }
    }

    // computes temp centroids (aprtial sums) within a batch
    void
    update_temp_centroids(std::vector<std::vector<size_t>> &lr_freq,
                          const std::vector<size_t> &global_freq,
                          const std::vector<size_t> &image_idx,
                          const std::vector<int> &centroid_idx,
                          std::vector<std::vector<image>> &temp_centroids) {

#pragma omp parallel num_threads(N_THREADS)
        {
            int thread_id = omp_get_thread_num();

            size_t block_size = (image_idx.size() / N_THREADS);
            size_t start_index = thread_id * block_size;

            size_t end_index = (thread_id == N_THREADS - 1)
                                   ? image_idx.size()
                                   : start_index + block_size;

            std::vector<image> &tc = temp_centroids[thread_id];
            std::vector<float> temp_lr(N_CENTROIDS, 1);

            for (size_t i = end_index - 1; i + 1 > start_index; i--) {

                auto img_id = image_idx[i];
                auto image = images[img_id];

                auto ctr_id = centroid_idx[i];

                auto freq_for_img = lr_freq[thread_id][ctr_id];

                // lr product doesnt need to be recomputed all over again but i
                // am lazy
                auto lr_product =
                    compute_lr_product(global_freq[ctr_id], freq_for_img);

                auto lr = 1.0 / lr_freq[thread_id][ctr_id];

                tc[ctr_id] += lr_product * lr * image;

                lr_freq[thread_id][ctr_id] -= 1;
            }
        }
    }

    // computes frequencies for given chunk of minibatch so it matches the
    // formula for parallel updates
    void compute_lr_frequencies(std::vector<std::vector<size_t>> &freq,
                                std::vector<size_t> &global_freq) {

        for (int ctr = 0; ctr < N_CENTROIDS; ctr++) {
            freq[0][ctr] += global_freq[ctr];
        }

        for (int ctr = 0; ctr < N_CENTROIDS; ctr++) {
            for (int thread = 0; thread < N_THREADS - 1; thread++) {
                freq[thread + 1][ctr] += freq[thread][ctr];
            }
        }

        for (int ctr = 0; ctr < N_CENTROIDS; ctr++) {
            global_freq[ctr] = freq[N_THREADS - 1][ctr];
        }
    }

    // assigns centroids for a minibatch and computes frequencies
    void scan_centroids(const std::vector<size_t> &image_idx,
                        const std::vector<image> &centroids,
                        std::vector<int> &centroid_idx,
                        std::vector<size_t> &global_frequencies,
                        std::vector<std::vector<size_t>> &frequencies) {

#pragma omp parallel num_threads(N_THREADS)
        {
            int thread_id = omp_get_thread_num();

            size_t block_size = (image_idx.size() / N_THREADS);
            size_t start_index = thread_id * block_size;

            size_t end_index = (thread_id == N_THREADS - 1)
                                   ? image_idx.size()
                                   : start_index + block_size;

            for (size_t i = start_index; i < end_index; i++) {
                auto img = images[image_idx[i]];
                auto ctr_id = compute_closest_centroid_id(img, centroids);

                centroid_idx[i] = ctr_id;
                frequencies[thread_id][ctr_id] += 1;
            }
        }
    }

    // assigns centroids for a minibatch and DOES NOT computes frequencies
    void scan_centroids_without(const std::vector<size_t> &image_idx,
                                const std::vector<image> &centroids,
                                std::vector<int> &centroid_idx) {

#pragma omp parallel num_threads(N_THREADS)
        {
            int thread_id = omp_get_thread_num();

            size_t block_size = (image_idx.size() / N_THREADS);
            size_t start_index = thread_id * block_size;

            size_t end_index = (thread_id == N_THREADS - 1)
                                   ? image_idx.size()
                                   : start_index + block_size;

            for (size_t i = start_index; i < end_index; i++) {
                auto img = images[image_idx[i]];
                auto ctr_id = compute_closest_centroid_id(img, centroids);

                centroid_idx[i] = ctr_id;
            }
        }
    }

    // scan over the dataset and assigns nearest centroid for each img
    void scan_dataset() {
        classes.resize(images.size());

#pragma omp parallel num_threads(N_THREADS)
        {
            int thread_id = omp_get_thread_num();

            size_t block_size = (images.size() / N_THREADS);
            size_t start_index = thread_id * block_size;

            size_t end_index = (thread_id == N_THREADS - 1)
                                   ? images.size()
                                   : start_index + block_size;

            for (size_t i = start_index; i < end_index; i++) {
                classes[i] = compute_closest_centroid_id(images[i], centroids);
            }
        }
    }

    // returns id of the closest centroid for given image
    int compute_closest_centroid_id(const image &img,
                                    const std::vector<image> &centroids) {

        int index = 0;
        float dist = euclidian_distance(img, centroids[0]);

        // centroids.size() > 1
        for (int i = 1; i < centroids.size(); i++) {

            float dist_next = euclidian_distance(img, centroids[i]);

            if (dist_next < dist) {
                // std::cout << dist << " " << dist_next << '\n';
                index = i;
                dist = dist_next;
            }
        }

        return index;
    }

    // computes L2 error
    float error() {
        float error = 0;

        for (size_t i = 0; i < images.size(); i++) {
            error +=
                euclidian_distance_squared(images[i], centroids[classes[i]]);
        }

        return error;
    }

    // computes NMI
    float nmi() {
        std::vector<std::vector<size_t>> c_table(N_CENTROIDS,
                                                 std::vector<size_t>(10, 0));

        float res = 0;

        for (size_t i = 0; i < images.size(); i++) {
            auto label = labels[i];
            auto ctr_id = classes[i];

            c_table[ctr_id][label] += 1;
        }

        std::vector<size_t> sum_l(10, 0);
        std::vector<size_t> sum_c(N_CENTROIDS, 0);

        for (int c = 0; c < N_CENTROIDS; c++) {
            for (int l = 0; l < 10; l++) {
                sum_l[l] += c_table[c][l];
                sum_c[c] += c_table[c][l];
            }
        }

        float mi = 0;

        for (int c = 0; c < N_CENTROIDS; c++) {
            for (int l = 0; l < 10; l++) {
                if (c_table[c][l] == 0) {
                    continue;
                }
                float a = static_cast<float>(c_table[c][l]) / N_IMAGES;
                float s_l = static_cast<float>(sum_l[l]) / N_IMAGES;
                float s_c = static_cast<float>(sum_c[c]) / N_IMAGES;

                mi += a * std::log(a / (s_l * s_c));
            }
        }

        float h_l = 0;
        float h_c = 0;

        for (int i = 0; i < N_CENTROIDS; i++) {
            if (sum_c[i] == 0)
                continue;

            double p = static_cast<double>(sum_c[i]) / N_IMAGES;
            h_c -= p * std::log(p);
        }

        for (int i = 0; i < 10; i++) {
            if (sum_l[i] == 0)
                continue;

            double p = static_cast<double>(sum_l[i]) / N_IMAGES;
            h_l -= p * std::log(p);
        }

        res = (h_c + h_l) > 0 ? (2 * mi) / (h_c + h_l) : 0;

        return res;
    }

    void msg() {
        std::cout << "Batch size: " << std::setw(5) << BATCH_SIZE << "\n";
        std::cout << "Centroids: " << std::setw(6) << N_CENTROIDS << "\n";
        std::cout << "Threads: " << std::setw(10) << N_THREADS << "\n";
        std::cout << "Iterations: " << std::setw(5) << ITERATIONS << "\n";
    }

    // computes centroids in sequential mode
    void train_sequential() {

        // init variables
        std::uniform_int_distribution<size_t> dist(0, images.size() - 1);
        std::vector<size_t> global_frequencies(N_CENTROIDS, 0);

        centroids = {};
        prev_centroids = {};

        // sample initial centroids
        std::sample(images.begin(), images.end(), std::back_inserter(centroids),
                    N_CENTROIDS, gen);

        for (int it = 0; it < ITERATIONS; it++) {

            // id of centroid for img from batch
            std::vector<int> batch_centroids_idx(BATCH_SIZE);
            std::vector<size_t> batch_idx(BATCH_SIZE);

            for (int i = 0; i < BATCH_SIZE; i++) {
                batch_idx[i] = dist(gen);
            }

            // // TODO: scan
            scan_centroids_without(batch_idx, centroids, batch_centroids_idx);

            prev_centroids = centroids;

            // update
            for (int i = 0; i < batch_idx.size(); i++) {

                auto img_id = batch_idx[i];
                auto centroid_id = batch_centroids_idx[i];

                global_frequencies[centroid_id] += 1;

                float lr = 1.0 / global_frequencies[centroid_id];

                // auto lhs = (1 - lr) * centroids[centroid_id];
                // auto rhs = lr * images[img_id];

                centroids[centroid_id] =
                    (1 - lr) * centroids[centroid_id] + lr * images[img_id];
            }

            verbose_msg(it);
        }
    }

    void verbose_msg(size_t it) {
        if (it % 1 == 0 && VERBOSE) {
            std::cout << "Iteration " << it << "/" << ITERATIONS << ' ';

            for (int i = 0; i < centroids.size(); i++) {
                std::cout << std::setw(10) << std::fixed << std::setprecision(2)
                          << euclidian_distance(prev_centroids[i], centroids[i])
                          << ' ';
            }
            // std::cout << '\n';
            scan_dataset();
            std::cout << " Error: " << error() << "";
            std::cout << " NMI: " << nmi() << "\n";
        }
    }
};
