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

option(RASH_ENABLE_CUDA "Enable the optional FP64 CUDA tensor backend" OFF)
if(RASH_ENABLE_CUDA)
    if(APPLE)
        message(FATAL_ERROR "RASH CUDA requires a supported NVIDIA GPU and toolchain")
    endif()
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
        set(CMAKE_CUDA_ARCHITECTURES 75)
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit 12.0 REQUIRED)
    add_library(rash_cuda STATIC rash/backend/cuda.cu rash/backend/cuda_layers.cu rash/backend/cuda_recurrent.cu)
    set_target_properties(rash_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES
        CUDA_RUNTIME_LIBRARY Shared POSITION_INDEPENDENT_CODE YES)
    target_compile_options(rash_cuda PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
    target_link_libraries(rash_cuda PUBLIC CUDA::cudart CUDA::cublas)
    target_compile_definitions(rash INTERFACE RASH_ENABLE_CUDA)
    target_link_libraries(rash INTERFACE rash_cuda)
endif()

option(RASH_BUILD_BACKEND_BENCHMARK "Build the CPU/CUDA backend benchmark" OFF)
if(RASH_BUILD_BACKEND_BENCHMARK)
    add_executable(rashBackendBench benchmarks/backendProfile.cpp)
    add_executable(rashLayerBench benchmarks/layerProfile.cpp)
    add_executable(rashTrainingBench benchmarks/cudaTrainingProfile.cpp)
    target_link_libraries(rashTrainingBench PRIVATE RASH::rash)
    target_link_libraries(rashLayerBench PRIVATE RASH::rash)
    target_link_libraries(rashBackendBench PRIVATE RASH::rash)
endif()

option(RASH_ENABLE_FFMPEG_AUDIO "Enable the optional MP3 and M4A reader" OFF)
if(RASH_ENABLE_FFMPEG_AUDIO)
    pkg_check_modules(RASH_FFMPEG REQUIRED IMPORTED_TARGET GLOBAL
        libavformat>=59.27 libavcodec>=59.37 libavutil>=57.28 libswresample>=4.7)
    add_library(rash_ffmpeg_audio INTERFACE)
    add_library(RASH::ffmpeg_audio ALIAS rash_ffmpeg_audio)
    target_include_directories(rash_ffmpeg_audio INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_features(rash_ffmpeg_audio INTERFACE cxx_std_17)
    target_compile_definitions(rash_ffmpeg_audio INTERFACE RASH_ENABLE_FFMPEG_AUDIO)
    target_link_libraries(rash_ffmpeg_audio INTERFACE PkgConfig::RASH_FFMPEG)
endif()

option(RASH_ENABLE_PARQUET "Enable the optional Apache Arrow Parquet reader" OFF)
if(RASH_ENABLE_PARQUET)
    find_package(Arrow CONFIG QUIET)
    find_package(Parquet CONFIG QUIET)
    if(NOT Arrow_FOUND OR NOT Parquet_FOUND)
        message(FATAL_ERROR
            "Parquet support requires the Apache Arrow and Parquet C++ development packages.\n"
            "On macOS with Homebrew, run: brew install apache-arrow\n"
            "For a custom installation, set CMAKE_PREFIX_PATH to its installation prefix.\n"
            "For the toy next-token experiment, run: make next-token-toy")
    endif()
    if(ARROW_VERSION VERSION_LESS 21)
        message(FATAL_ERROR "RASH Parquet requires Apache Arrow 21 or newer")
    endif()
    add_library(rash_parquet INTERFACE)
    add_library(RASH::parquet ALIAS rash_parquet)
    target_compile_definitions(rash_parquet INTERFACE RASH_ENABLE_PARQUET)
    if(ARROW_VERSION VERSION_GREATER_EQUAL 23)
        target_compile_features(rash_parquet INTERFACE cxx_std_20)
    endif()
    if(TARGET Arrow::arrow_shared AND TARGET Parquet::parquet_shared)
        target_link_libraries(rash_parquet INTERFACE RASH::rash Arrow::arrow_shared Parquet::parquet_shared)
    else()
        target_link_libraries(rash_parquet INTERFACE RASH::rash Arrow::arrow_static Parquet::parquet_static)
    endif()
    add_executable(rashParquetBench EXCLUDE_FROM_ALL benchmarks/parquetReaderProfile.cpp)
    target_link_libraries(rashParquetBench PRIVATE RASH::parquet)
endif()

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
    if(RASH_ENABLE_CUDA)
        add_rash_test(cudaTensorTests tests/cudaTensorTests.cpp)
        set_tests_properties(cudaTensorTests PROPERTIES SKIP_RETURN_CODE 77 LABELS cuda)
    endif()


    add_rash_test(tensorMetaTests tests/tensorMetaTests.cpp)
    add_rash_test(tensorTests tests/tensorTests.cpp)
    set_tests_properties(tensorMetaTests tensorTests tensorRegression PROPERTIES LABELS tensor)

    add_rash_test(metricsTests tests/metricsTests.cpp)
    set_tests_properties(metricsTests PROPERTIES LABELS metrics)

    add_rash_test(optimizerTests tests/optimizerTests.cpp)
    set_tests_properties(optimizerTests PROPERTIES LABELS optimizer)

    add_rash_test(networkTests tests/networkTests.cpp)
    add_rash_test(layerTests tests/layerTests.cpp)
    add_rash_test(checkpointTests tests/checkpointTests.cpp)
    set_tests_properties(networkTests layerTests checkpointTests PROPERTIES LABELS network)

    add_rash_test(dataLoaderTests tests/dataLoaderTests.cpp)
    set_tests_properties(dataLoaderTests PROPERTIES LABELS dataloader)

    foreach(suite IN ITEMS csvFileTests imageFileTests audioFileTests textFileTests)
        add_rash_test(${suite} tests/${suite}.cpp)
        set_tests_properties(${suite} PROPERTIES LABELS dataloader)
    endforeach()

    add_rash_test(tokenizerTests tests/tokenizerTests.cpp)
    set_tests_properties(tokenizerTests PROPERTIES LABELS dataloader)

    if(RASH_ENABLE_PARQUET)
        add_rash_test(parquetFileTests tests/parquetFileTests.cpp)
        target_link_libraries(parquetFileTests PRIVATE RASH::parquet)
        set_tests_properties(parquetFileTests PROPERTIES LABELS dataloader)
    endif()

    if(RASH_ENABLE_FFMPEG_AUDIO)
        find_program(RASH_FFMPEG_EXECUTABLE ffmpeg REQUIRED)
        add_rash_test(compressedAudioTests tests/compressedAudioTests.cpp)
        target_link_libraries(compressedAudioTests PRIVATE RASH::ffmpeg_audio)
        set_tests_properties(compressedAudioTests PROPERTIES LABELS dataloader)
        set(audio_fixtures "${CMAKE_CURRENT_BINARY_DIR}/test-runs/compressedAudioTests")
        add_custom_command(
            OUTPUT "${audio_fixtures}/source.wav" "${audio_fixtures}/stereo.MP3"
                   "${audio_fixtures}/mono.mp3" "${audio_fixtures}/stereo track.m4a"
                   "${audio_fixtures}/lossless.m4a"
            WORKING_DIRECTORY "${audio_fixtures}"
            COMMAND "${RASH_FFMPEG_EXECUTABLE}" -nostdin -v error -y -f lavfi -i
                "aevalsrc=0.25*sin(2*PI*440*t)|0.125*cos(2*PI*880*t):s=48000:d=0.25"
                -c:a pcm_s16le source.wav
            COMMAND "${RASH_FFMPEG_EXECUTABLE}" -nostdin -v error -y -i source.wav
                -c:a libmp3lame -f mp3 stereo.MP3
            COMMAND "${RASH_FFMPEG_EXECUTABLE}" -nostdin -v error -y -i source.wav
                -ac 1 -ar 24000 -c:a libmp3lame mono.mp3
            COMMAND "${RASH_FFMPEG_EXECUTABLE}" -nostdin -v error -y -i source.wav
                -c:a aac "stereo track.m4a"
            COMMAND "${RASH_FFMPEG_EXECUTABLE}" -nostdin -v error -y -i source.wav
                -c:a alac lossless.m4a
            VERBATIM
        )
        add_custom_target(compressedAudioFixtures DEPENDS
            "${audio_fixtures}/source.wav" "${audio_fixtures}/stereo.MP3"
            "${audio_fixtures}/mono.mp3" "${audio_fixtures}/stereo track.m4a" "${audio_fixtures}/lossless.m4a")
        add_dependencies(compressedAudioTests compressedAudioFixtures)
    endif()
endif()
