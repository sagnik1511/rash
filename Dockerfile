FROM ubuntu:24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake libopenblas-dev pkg-config \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /rash-nn
COPY CMakeLists.txt ./
COPY rash/ rash/
COPY tests/ tests/

ARG RASH_CXX_STANDARD=17
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD="$RASH_CXX_STANDARD" \
    && cmake --build build --parallel

CMD ["ctest", "--test-dir", "build", "--output-on-failure"]
