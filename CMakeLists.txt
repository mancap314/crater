cmake_minimum_required(VERSION 3.20)
project(crater VERSION 1.0.0 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

option(BUILD_SHARED_LIBS "Build crater as a shared library" OFF)
option(CRATER_ENABLE_NATIVE_SIMD "Enable -march=native for AVX2/FMA acceleration" ON)
option(CRATER_ENABLE_OPENBLAS "Use OpenBLAS (CBLAS) and LAPACKE as the math backend" OFF)
option(CRATER_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(CRATER_ENABLE_TSAN "Enable ThreadSanitizer" OFF)
option(CRATER_BUILD_TESTS "Build crater unit and integration tests" ON)
option(CRATER_BUILD_BENCHES "Build crater benchmark suite" ON)
option(CRATER_BUILD_EXAMPLES "Build crater example programs" ON)

find_package(Threads REQUIRED)

set(CRATER_SOURCES
    src/core.c
    src/thread_pool.c
    src/serialize.c
    src/math/blas.c
    src/math/lapack.c
    src/preprocess.c
    src/metrics.c
    src/cv.c
    src/linear.c
    src/logistic.c
    src/svm_linear.c
    src/svm_kernel.c
    src/tree.c
    src/forest.c
    src/gbdt.c
    src/kmeans.c
    src/knn.c
    src/pca.c
    src/pipeline.c
    src/search.c
    src/sparse.c
    src/naive_bayes.c
    src/dbscan.c
    src/multioutput.c
)

add_library(crater ${CRATER_SOURCES})
add_library(crater::crater ALIAS crater)

set_target_properties(crater PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    C_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)
target_compile_definitions(crater PRIVATE CRATER_BUILDING_LIB=1)
if(BUILD_SHARED_LIBS)
    target_compile_definitions(crater PUBLIC CRATER_SHARED=1)
    set(CRATER_PC_CFLAGS "-DCRATER_SHARED=1")
else()
    set(CRATER_PC_CFLAGS "")
endif()

target_include_directories(crater
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(crater
    PUBLIC
        Threads::Threads
        m
)

if(CRATER_ENABLE_OPENBLAS)
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(OPENBLAS QUIET openblas)
        pkg_check_modules(LAPACKE QUIET lapacke)
    endif()
    find_path(CBLAS_INCLUDE_DIR NAMES cblas.h PATH_SUFFIXES openblas x86_64-linux-gnu)
    find_path(LAPACKE_INCLUDE_DIR NAMES lapacke.h PATH_SUFFIXES openblas x86_64-linux-gnu)
    find_library(OPENBLAS_LIBRARY NAMES openblas)
    find_library(LAPACKE_LIBRARY NAMES lapacke openblas)

    if(OPENBLAS_LIBRARY AND CBLAS_INCLUDE_DIR)
        target_compile_definitions(crater PUBLIC CRATER_HAVE_OPENBLAS=1)
        target_include_directories(crater PRIVATE ${CBLAS_INCLUDE_DIR})
        target_link_libraries(crater PUBLIC ${OPENBLAS_LIBRARY})
        if(LAPACKE_INCLUDE_DIR AND LAPACKE_LIBRARY)
            target_compile_definitions(crater PUBLIC CRATER_HAVE_LAPACKE=1)
            target_include_directories(crater PRIVATE ${LAPACKE_INCLUDE_DIR})
            if(NOT LAPACKE_LIBRARY STREQUAL OPENBLAS_LIBRARY)
                target_link_libraries(crater PUBLIC ${LAPACKE_LIBRARY})
            endif()
        endif()
        message(STATUS "Crater math backend: OpenBLAS (${OPENBLAS_LIBRARY})")
    else()
        message(FATAL_ERROR "CRATER_ENABLE_OPENBLAS=ON requested, but OpenBLAS/cblas.h was not found. Install libopenblas-dev and liblapacke-dev.")
    endif()
else()
    message(STATUS "Crater math backend: Zero-dependency C11 + AVX2/FMA")
endif()

target_compile_options(crater PRIVATE
    -Wall
    -Wextra
    -Werror
    -Wshadow
    -Wstrict-prototypes
    -Wmissing-prototypes
)

if(CRATER_ENABLE_NATIVE_SIMD)
    target_compile_options(crater PRIVATE -march=native)
endif()

if(CRATER_ENABLE_SANITIZERS)
    target_compile_options(crater PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(crater PUBLIC -fsanitize=address,undefined)
elseif(CRATER_ENABLE_TSAN)
    target_compile_options(crater PUBLIC -fsanitize=thread -fno-omit-frame-pointer)
    target_link_options(crater PUBLIC -fsanitize=thread)
endif()

if(CRATER_BUILD_TESTS)
    enable_testing()

    foreach(t IN ITEMS test_phase0 test_phase1 test_phase2 test_phase3 test_phase4 test_crunch_bridge test_phase10 test_phase11 test_phase12 test_edge_cases test_format_compat)
        add_executable(${t} tests/${t}.c)
        target_link_libraries(${t} PRIVATE crater)
        target_compile_options(${t} PRIVATE -Wall -Wextra -Werror)
    endforeach()

    add_executable(parity_runner tests/parity/parity_runner.c)
    target_link_libraries(parity_runner PRIVATE crater)
    target_compile_options(parity_runner PRIVATE -Wall -Wextra -Werror)

    add_test(NAME phase0_core_math_serialize COMMAND test_phase0)
    add_test(NAME phase1_preprocess_metrics_cv COMMAND test_phase1)
    add_test(NAME phase2_linear_svm COMMAND test_phase2)
    add_test(NAME phase3_trees_rf_gbdt COMMAND test_phase3)
    add_test(NAME phase4_kmeans_knn_pca COMMAND test_phase4)
    add_test(NAME phase5_crunch_bridge_pipeline COMMAND test_crunch_bridge)
    add_test(NAME phase10_gbdt_columnar_inspection COMMAND test_phase10)
    add_test(NAME phase11_weights_pipeline_search COMMAND test_phase11)
    add_test(NAME phase12_sparse_nb_dbscan_tsvd_multioutput COMMAND test_phase12)
    target_compile_definitions(test_format_compat PRIVATE CRATER_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")

    add_test(NAME phase13_edge_cases COMMAND test_edge_cases)
    add_test(NAME phase13_format_compat COMMAND test_format_compat)
endif()

if(CRATER_BUILD_BENCHES)
    add_executable(bench_crater benches/bench_crater.c)
    target_link_libraries(bench_crater PRIVATE crater)
    target_compile_options(bench_crater PRIVATE -Wall -Wextra -Werror)
    if(CRATER_ENABLE_NATIVE_SIMD)
        target_compile_options(bench_crater PRIVATE -march=native)
    endif()
endif()

if(CRATER_BUILD_EXAMPLES)
    foreach(ex IN ITEMS 01_linear_and_pipeline 02_trees_and_gbdt 03_unsupervised_pca_kmeans)
        add_executable(example_${ex} example/${ex}.c)
        target_link_libraries(example_${ex} PRIVATE crater)
        target_compile_options(example_${ex} PRIVATE -Wall -Wextra -Werror)
    endforeach()
endif()

# =========================================================================
# Install & Packaging (find_package(crater 1.0 REQUIRED) + pkg-config)
# =========================================================================
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

install(TARGETS crater
    EXPORT craterTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

install(DIRECTORY include/crater
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(EXPORT craterTargets
    FILE craterTargets.cmake
    NAMESPACE crater::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/crater
)

configure_package_config_file(
    cmake/craterConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/craterConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/crater
)

write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/craterConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/craterConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/craterConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/crater
)

configure_file(
    cmake/crater.pc.in
    ${CMAKE_CURRENT_BINARY_DIR}/crater.pc
    @ONLY
)

install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/crater.pc
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig
)
