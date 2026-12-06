cmake_minimum_required(VERSION 3.21)
project(RASH LANGUAGES CXX)

if(NOT DEFINED CMAKE_CXX_STANDARD)
    set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(PkgConfig REQUIRED)
pkg_check_modules(RASH_OPENBLAS REQUIRED IMPORTED_TARGET GLOBAL openblas)
# Use the installed CBLAS headers and library without OpenBLAS's build flags.
# For example, Homebrew can emit the pair -Xpreprocessor -fopenmp.
set_property(TARGET PkgConfig::RASH_OPENBLAS PROPERTY INTERFACE_COMPILE_OPTIONS "")

add_library(rash INTERFACE)
add_library(RASH::rash ALIAS rash)
target_include_directories(rash INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(rash INTERFACE cxx_std_17)
target_link_libraries(rash INTERFACE PkgConfig::RASH_OPENBLAS)

set(rash_small_default OFF)
if(NOT MSVC AND CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$" AND
   (APPLE OR CMAKE_SYSTEM_NAME STREQUAL "Linux" OR MINGW))
    set(rash_small_default ON)
endif()
option(RASH_SMALL_BINARIES "Remove unused code and symbols from RASH executables" ${rash_small_default})
if(RASH_SMALL_BINARIES)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
        message(FATAL_ERROR "RASH_SMALL_BINARIES requires a GCC- or Clang-style compiler")
    endif()
    set(rash_executable "$<STREQUAL:$<TARGET_PROPERTY:TYPE>,EXECUTABLE>")
    if(APPLE)
        target_link_options(rash INTERFACE "$<${rash_executable}:LINKER:-dead_strip,-dead_strip_dylibs,-x>")
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" OR MINGW)
        target_compile_options(rash INTERFACE "$<${rash_executable}:-ffunction-sections;-fdata-sections>")
        target_link_options(rash INTERFACE "$<${rash_executable}:LINKER:--gc-sections,--strip-all>")
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
            target_link_options(rash INTERFACE "$<${rash_executable}:LINKER:--as-needed>")
        endif()
    else()
        message(FATAL_ERROR "RASH_SMALL_BINARIES supports macOS, Linux, and MinGW builds")
    endif()
endif()

if(PROJECT_IS_TOP_LEVEL)
    include(CTest)
endif()

if(PROJECT_IS_TOP_LEVEL AND BUILD_TESTING)
    function(add_rash_test name)
        foreach(source IN LISTS ARGN)
            set(source_path "${CMAKE_CURRENT_SOURCE_DIR}/${source}")
            set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source_path}")
            file(STRINGS "${source_path}" rash_headers
                REGEX [=[^[ 	]*#[ 	]*include[ 	]*[<"]([.][.]/)*rash/[^>"]+[.](h|hpp)[>"]]=]
                LIMIT_COUNT 1)
            if(NOT rash_headers)
                message(FATAL_ERROR "Test source ${source} must directly include a RASH header")
            endif()
        endforeach()
        add_executable(${name} ${ARGN})
        target_link_libraries(${name} PRIVATE RASH::rash)
        target_compile_options(${name} PRIVATE
            "$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall;-Wextra;-Wpedantic>"
        )
        file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test-runs/${name}")
        if(name STREQUAL "aSimpleANNNetwork")
            add_test(NAME ${name} COMMAND ${name} 20000)
        else()
            add_test(NAME ${name} COMMAND ${name})
        endif()
        set_tests_properties(${name} PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test-runs/${name}"
            ENVIRONMENT "OPENBLAS_NUM_THREADS=1"
        )
    endfunction()

    foreach(example IN ITEMS
        aBitMoreComplexFunction
        aSimpleANNNetwork
        fairlyEasyMatmulOperationWithTensorMeta
        fairlySimpleOptimizationTaskUsingTensors
        tensorRegression
    )
        add_rash_test(${example} tests/${example}.cpp)
    endforeach()
    add_rash_test(headerLink tests/integration/headerLink.cpp tests/integration/headerModel.cpp)

    add_rash_test(tensorMetaTests tests/tensorMetaTests.cpp)
    add_rash_test(tensorTests tests/tensorTests.cpp)
    set_tests_properties(tensorMetaTests tensorTests tensorRegression PROPERTIES LABELS tensor)

    add_rash_test(optimizerTests tests/optimizerTests.cpp)
    set_tests_properties(optimizerTests PROPERTIES LABELS optimizer)

    add_rash_test(networkTests tests/networkTests.cpp)
    set_tests_properties(networkTests PROPERTIES LABELS network)
endif()
