CUDA code in OpenMS. A build with WITH_CUDA (the GPU candidate search of ProSE for NVIDIA GPUs) contains

- code of CUB, Thrust and libcu++ (the CUDA Core Compute Libraries, https://github.com/NVIDIA/cccl), which are header
  libraries of the CUDA toolkit: LICENSE.txt and LICENSE-CUB.txt, next to this file.
- the static CUDA runtime (cudart_static), a redistributable part of the NVIDIA CUDA toolkit. It is under NVIDIA's
  End User License Agreement (https://docs.nvidia.com/cuda/eula/index.html), not under the license of OpenMS.

A build without WITH_CUDA contains neither.
