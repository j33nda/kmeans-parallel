#include "utils.hpp"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

using image = std::vector<float>;

image operator*(float scalar, const image &vec) {
    std::vector<float> result(vec.size());

    for (int i = 0; i < vec.size(); i++) {
        result[i] = scalar * vec[i];
    }

    return result;
}

image operator+(const image &lhs, const image &rhs) {
    std::vector<float> result(lhs.size());

    for (int i = 0; i < lhs.size(); i++) {
        result[i] = lhs[i] + rhs[i];
    }

    return result;
}

image &operator+=(image &lhs, const image &rhs) {
    for (int i = 0; i < lhs.size(); i++) {
        lhs[i] += rhs[i];
    }
    return lhs;
}

image &operator*=(image &lhs, float scalar) {
    for (int i = 0; i < lhs.size(); i++) {
        lhs[i] *= scalar;
    }
    return lhs;
}

float compute_lr_product(size_t from, size_t to) {
    assert(from > 0);

    double res = 1.0;
    for (size_t i = from; i > to; i--) {
        auto lr = 1.0 / i;
        res *= (1.0 - lr);
    }

    return res;
}

float euclidian_distance_squared(const image &a, const image &b) {
    float distance = 0;

    for (size_t i = 0; i < a.size(); i++) {
        distance += (a[i] - b[i]) * (a[i] - b[i]);
    }

    return distance;
}

float euclidian_distance(const image &a, const image &b) {
    return std::sqrt(euclidian_distance_squared(a, b));
}

float error(const std::vector<image> &images, const std::vector<int> &classes,
            const std::vector<image> &centroids) {
    float error = 0;

    for (size_t i = 0; i < images.size(); i++) {
        error += euclidian_distance_squared(images[i], centroids[classes[i]]);
    }

    return error;
}

void pretty_print(const image &vec) {
    for (int i = 0; i < 28; i++) {
        for (int j = 0; j < 28; j++) {
            float n = vec[i * 28 + j];
            char ch = n > 0 ? '*' : ' ';
            std::cout << ch;
        }

        std::cout << std::endl;
    }
}

void print_vector(const image &vec) {
    std::cout << std::fixed << std::setprecision(2);
    for (int i = 100; i < 120; i++) {
        std::cout << vec[i] << " ";
    }
    std::cout << '\n';
}

void load_MNIST(const char *images_file, const char *labels_file,
                std::vector<std::vector<float>> &images,
                std::vector<int> &labels) {
    int rows = 70000, cols = 784;

    std::ifstream file(images_file);
    if (!file) {
        std::cerr << "Error opening file!" << std::endl;
        return;
    }

    // resize matrix
    images.resize(rows);
    for (auto &i : images)
        i.resize(cols);

    // Read the matrix elements
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            file >> images[i][j];
        }
    }

    file.close();

    std::ifstream file2(labels_file);
    if (!file2) {
        std::cerr << "Error opening file!" << std::endl;
        return;
    }

    // resize matrix
    labels.resize(rows);

    // Read the matrix elements
    for (int i = 0; i < rows; i++)
        file2 >> labels[i];

    file2.close();
}
