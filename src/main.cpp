#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <vector>

#include "kmeans.hpp"
#include "utils.hpp"

// g++-14 -std=c++11 -O3 -fopenmp kmeans.cpp -o kmeans
//
std::vector<image> images;
std::vector<int> labels;

std::string t1_file = "../output/task_one.csv";
std::string t2_file = "../output//task_two.csv";
std::string t3_file = "../output//task_three.csv";
std::string t3_cont_file = "../output//task_three_cont.csv";
std::string t4_file = "../output//task_four.csv";

void task_one() {
    int batch_size = 1000;
    int n_centroids = 10;
    int n_cores = 10;
    int iters = 1000;
    bool verbose = false;

    const int RUNS = 15;
    const int N_CTR = 20;

    KMeans km(images, labels, batch_size, n_centroids, n_cores, iters, verbose);

    km.PARALLEL_UPDATE = true;
    std::ofstream output(t1_file, std::ios::out);
    if (output.is_open()) {
        output << "n_centroids" << ";" << "nmi" << ";" << "error" << "\n";
    } else {
        std::cout << "error";
        exit(-1);
    }

    for (int i = 1; i <= RUNS; i++) {
        std::cout << "RUN: " << i << "/" << RUNS << "\n";

        for (int n_ctr = 1; n_ctr <= N_CTR; n_ctr++) {
            km.N_CENTROIDS = n_ctr;
            km.train();
            km.scan_dataset();
            auto nmi = km.nmi();
            auto error = km.error();

            if (output.is_open()) {
                // std::cout << n_ctr << " " << nmi << " " << error << "\n";
                output << n_ctr << ";" << nmi << ";" << error << "\n";
            }
        }
    }

    output.close();
}

void task_two() {
    int batch_size = 1000;
    int n_centroids = 10;
    int n_cores = 10;
    int iters = 1000;
    bool verbose = false;

    const int RUNS = 15;

    KMeans km(images, labels, batch_size, n_centroids, n_cores, iters, verbose);

    km.PARALLEL_UPDATE = true;

    auto bs = {100, 200, 400, 600, 800, 1000, 1500, 2000, 4000};

    std::ofstream output(t2_file, std::ios::out);
    if (output.is_open()) {
        output << "bs" << ";" << "nmi" << ";" << "error" << "\n";
    } else {
        std::cout << "error";
        exit(-1);
    }

    for (int i = 1; i <= RUNS; i++) {
        std::cout << "RUN: " << i << "/" << RUNS << "\n";

        for (auto b : bs) {
            km.BATCH_SIZE = b;
            km.train();
            km.scan_dataset();

            auto nmi = km.nmi();
            auto error = km.error();

            if (output.is_open()) {
                std::cout << b << " " << nmi << " " << error << "\n";
                output << b << ";" << nmi << ";" << error << "\n";
            }
        }
    }
}

void task_three() {
    int batch_size = 1000;
    int n_centroids = 10;
    int n_cores = 1;
    int iters = 500;
    bool verbose = false;

    const int RUNS = 15;

    KMeans km(images, labels, batch_size, n_centroids, n_cores, iters, verbose);

    km.PARALLEL_UPDATE = true;

    std::ofstream output(t3_file, std::ios::out);
    if (output.is_open()) {
        output << "n_threads" << ";" << "time" << ";" << "parallel" << "\n";
    } else {
        std::cout << "error";
        exit(-1);
    }

    for (int i = 0; i < RUNS; i++) {
        for (int n_threads = 1; n_threads <= 10; n_threads++) {
            km.N_THREADS = n_threads;

            auto s = std::chrono::high_resolution_clock::now();

            km.train();
            km.scan_dataset();

            auto e = std::chrono::high_resolution_clock::now();

            std::chrono::duration<double> elapsed = e - s;

            std::cout << n_threads << " " << elapsed.count() << "\n";

            if (output.is_open()) {
                output << n_threads << ";" << elapsed.count() << ";"
                       << km.PARALLEL_UPDATE << "\n";
            }
        }

        km.PARALLEL_UPDATE = false;

        for (int n_threads = 1; n_threads <= 10; n_threads++) {
            km.N_THREADS = n_threads;

            auto s = std::chrono::high_resolution_clock::now();

            km.train();
            km.scan_dataset();

            auto e = std::chrono::high_resolution_clock::now();

            std::chrono::duration<double> elapsed = e - s;

            std::cout << n_threads << " " << elapsed.count() << "\n";

            if (output.is_open()) {
                output << n_threads << ";" << elapsed.count() << ";"
                       << km.PARALLEL_UPDATE << "\n";
            }
        }
    }
}

void task_four() {
    int batch_size = 1000;
    int n_centroids = 10;
    int n_cores = 8;
    int iters = 1000;
    bool verbose = false;

    const int RUNS = 15;

    KMeans km(images, labels, batch_size, n_centroids, n_cores, iters, verbose);

    km.PARALLEL_UPDATE = true;

    std::ofstream output(t4_file, std::ios::out);
    if (output.is_open()) {
        output << "time" << ";" << "phase" << "\n";
    } else {
        std::cout << "error";
        exit(-1);
    }

    for (int i = 0; i < RUNS; i++) {

        auto s = std::chrono::high_resolution_clock::now();

        km.train();

        auto e = std::chrono::high_resolution_clock::now();

        std::chrono::duration<double> elapsed = e - s;

        std::cout << "time " << elapsed.count() << "\n";

        if (output.is_open()) {
            output << elapsed.count() << ";" << "train" << "\n";
        }
    }

    for (int i = 0; i < RUNS; i++) {

        auto s = std::chrono::high_resolution_clock::now();
        km.scan_dataset();
        auto e = std::chrono::high_resolution_clock::now();

        std::chrono::duration<double> elapsed = e - s;

        std::cout << "time " << elapsed.count() << "\n";

        if (output.is_open()) {
            output << elapsed.count() << ";" << "scan" << "\n";
        }
    }
}

int main() {

    // load_MNIST("../data/mnist-images.txt", "../data/mnist-labels.txt",
    // images,
    //            labels);

    // task_one();
    // task_two();
    // task_three();

    load_MNIST("../data/train-images-m.txt", "../data/train-labels-m.txt",
               images, labels);

    task_four();
}
