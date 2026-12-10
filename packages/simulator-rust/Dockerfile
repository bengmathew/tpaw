# syntax=docker/dockerfile:1.2

# -----------------------------------------------------
# DOCKER BUILD SHOULD BE RUN FROM THE PARENT DIRECTORY!
# docker build -f simulator-rust/Dockerfile -t simulator .
# -----------------------------------------------------
  FROM nvidia/cuda:12.9.2-devel-ubuntu24.04 AS build
  USER root
  WORKDIR /root
  
  RUN \
    apt-get update && \
    apt-get install -y --no-install-recommends \
      ca-certificates \
      clang-19 \
      curl \
      libssl-dev \
      meson \
      pkg-config \
      protobuf-compiler && \
    rm -rf /var/lib/apt/lists/* && \
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | bash -s -- -y && \
    . "$HOME/.cargo/env" && \
    cargo install bindgen-cli

  ENV CLANG_PATH=/usr/bin/clang-19
  
  # This is where the libsimulator-cuda.so ends up, but is not picked up by
  # by the linker without adding to the path.
  ENV LD_LIBRARY_PATH="/usr/local/lib:$LD_LIBRARY_PATH"
  
  # Need to copy rust as well for cuda compilation because bindgen will write a 
  # file into simulator-rust.
  COPY simulator-rust /root/simulator-rust
  COPY simulator-cuda /root/simulator-cuda
  
  WORKDIR /root/simulator-cuda
  ARG CUDA_BUILD_JOBS
  RUN meson setup buildrelease --buildtype=release -Dtest_mode=false && \
    cd buildrelease && \
    ninja ${CUDA_BUILD_JOBS:+-j "$CUDA_BUILD_JOBS"} install
  
  WORKDIR /root/simulator-rust
  RUN \
    . "$HOME/.cargo/env" && \
    cargo build --release
  
  FROM nvidia/cuda:12.9.2-runtime-ubuntu24.04 AS runtime
  USER root
  WORKDIR /root/simulator-rust

  RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates libssl3t64 libstdc++6 && \
    rm -rf /var/lib/apt/lists/*

  ENV LD_LIBRARY_PATH="/usr/local/lib:$LD_LIBRARY_PATH"

  COPY --from=build /usr/local/lib/libsimulator-cuda.so /usr/local/lib/libsimulator-cuda.so
  COPY --from=build /root/simulator-rust/target/release/simulator target/release/simulator

  ENTRYPOINT ["/root/simulator-rust/target/release/simulator", "serve"]
