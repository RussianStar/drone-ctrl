# Builds

There are many manual builds necesarry

## OpenCv with cuda

To build opencv with cuda 13.0:
- install cuda
- clone repo
- build with the cuda flags

```
export CUDA_HOME=/usr/local/cuda-13.0
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
nvcc -V                           # must say release 13.0

# cuDNN 9.14 must live under CUDA 13
ls -l /usr/local/cuda-13.0/include/cudnn*.h
ls -l /usr/local/cuda-13.0/lib64/libcudnn*.so*   # if only .so.9* exist, add generic .so symlinks:
bash -lc 'cd /usr/local/cuda-13.0/lib64; for f in libcudnn*.so.*; do ln -sfn "$f" "${f%%.so.*}.so"; done'
ldconfig


# get ffmpeg
apt-get update
apt-get install -y libavcodec-dev libavformat-dev libavutil-dev libswscale-dev libswresample-dev libavfilter-dev \
                   build-essential cmake ninja-build pkg-config git


export ENABLE_CONTRIB=1
export ENABLE_HEADLESS=1
export ENABLE_ROLLING=1     

export CMAKE_ARGS="
 -DWITH_CUDA=ON
 -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-13.0
 -DCUDAToolkit_ROOT=/usr/local/cuda-13.0
 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc
 -DCUDA_ARCH_BIN=8.6
 -DOPENCV_DNN_CUDA=ON
 -DWITH_CUDNN=ON
 -DCUDNN_ROOT_DIR=/usr/local/cuda-13.0
 -DCUDNN_INCLUDE_DIR=/usr/local/cuda-13.0/include
 -DCUDNN_LIBRARY=/usr/local/cuda-13.0/lib64/libcudnn.so
 -DWITH_FFMPEG=ON
 -DWITH_NVCUVID=OFF -DWITH_NVCUVENC=OFF
"

uv venv
source .venv/bin/activate
uv pip install -U build scikit-build-core wheel numpy
uv build --wheel --out-dir dist
```
