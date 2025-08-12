cmake_minimum_required( VERSION 3.12)
project( Assignment1 )

set( CMAKE_CXX_STANDARD 17 )
set( CMAKE_CXX_STANDARD_REQUIRED ON )
set( CMAKE_BUILD_TYPE Release )

list(APPEND CMAKE_PREFIX_PATH "/opt/homebrew/opt/libomp")
find_package(OpenMP REQUIRED)

# default compiler set to clang
# set( CMAKE_CXX_COMPILER "/opt/homebrew/Cellar/gcc/14.2.0_1/bin/g++-14" )
set( CMAKE_CXX_COMPILER "clang++" )


set( CXX_OPTIONS -fopenmp -Wall -Wextra -Werror -march=native -v )
set( CXX_DEBUG_OPTIONS -g )
set( CXX_RELEASE_OPTIONS -O3 )


set( CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR} )

add_subdirectory( src )
