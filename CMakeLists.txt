cmake_minimum_required(VERSION 3.20)
project(fast_vector_backtest LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)

execute_process(
  COMMAND "${Python_EXECUTABLE}" -c "import sys; print(sys.prefix)"
  OUTPUT_VARIABLE _python_prefix
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(_python_prefix)
  foreach(_eigen_dir
      "${_python_prefix}/Library/share/eigen3/cmake"
      "${_python_prefix}/share/eigen3/cmake")
    if(EXISTS "${_eigen_dir}/Eigen3Config.cmake")
      set(Eigen3_DIR "${_eigen_dir}")
      list(APPEND CMAKE_PREFIX_PATH "${_eigen_dir}")
    endif()
  endforeach()
endif()

execute_process(
  COMMAND "${Python_EXECUTABLE}" -c "import pybind11; print(pybind11.get_cmake_dir())"
  OUTPUT_VARIABLE _pybind11_cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_QUIET
)
if(_pybind11_cmake_dir)
  if(EXISTS "${_pybind11_cmake_dir}/pybind11Config.cmake")
    list(APPEND CMAKE_PREFIX_PATH "${_pybind11_cmake_dir}")
  endif()
endif()

find_package(pybind11 CONFIG REQUIRED)
find_package(OpenMP REQUIRED)
find_package(Eigen3 CONFIG REQUIRED)

pybind11_add_module(_formula_native MODULE fastbt/native/formula_engine.cpp)
target_link_libraries(_formula_native PRIVATE OpenMP::OpenMP_CXX)
target_compile_definitions(_formula_native PRIVATE VERSION_INFO="${PROJECT_VERSION}")

pybind11_add_module(_backtest_native MODULE fastbt/native/backtest_engine.cpp)
target_link_libraries(_backtest_native PRIVATE OpenMP::OpenMP_CXX Eigen3::Eigen)
target_compile_definitions(_backtest_native PRIVATE EIGEN_NO_DEBUG EIGEN_DONT_PARALLELIZE)

if(MSVC)
  target_compile_options(_formula_native PRIVATE /O2 /openmp /utf-8)
  target_compile_options(_backtest_native PRIVATE /O2 /openmp /utf-8)
else()
  target_compile_options(_formula_native PRIVATE -O3 -fopenmp)
  target_compile_options(_backtest_native PRIVATE -O3 -fopenmp)
endif()

install(TARGETS _formula_native _backtest_native LIBRARY DESTINATION fastbt RUNTIME DESTINATION fastbt)
install(FILES fastbt/examples/data/sample_etf_ohlcv.csv DESTINATION fastbt/examples/data)
