add_executable( hw1 main.cpp utils.cpp)

target_include_directories( hw1 PRIVATE /opt/homebrew/opt/libomp/include )
target_link_libraries(hw1 PRIVATE OpenMP::OpenMP_CXX)
