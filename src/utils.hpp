#pragma once

#include <cassert>
#include <cstddef>
#include <vector>

// neat functions
using image = std::vector<float>;

image operator*(float scalar, const image &vec);
image operator+(const image &lhs, const image &rhs);
image &operator+=(image &lhs, const image &rhs);
image &operator*=(image &lhs, float scalar);

// general utils
float compute_lr_product(size_t from, size_t to);
float euclidian_distance_squared(const image &a, const image &b);
float euclidian_distance(const image &a, const image &b);

void pretty_print(const image &vec);
void print_vector(const image &vec);

void load_MNIST(const char *images_file, const char *labels_file,
                std::vector<std::vector<float>> &images,
                std::vector<int> &labels);
