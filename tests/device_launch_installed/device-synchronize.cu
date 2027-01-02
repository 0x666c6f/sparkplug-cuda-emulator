// nvcc -std=c++17 -arch=sm_121a -rdc=true device-synchronize.cu -lcudadevrt: device-synchronize-nvcc.txt
__global__ void k() { cudaDeviceSynchronize(); }
int main() {}
