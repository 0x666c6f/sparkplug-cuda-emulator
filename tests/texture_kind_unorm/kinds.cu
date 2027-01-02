// The six unsigned normalized kinds of CUDA (cudaChannelFormatKindUnsignedNormalized8X1 to 16X4): made with their own channels and others, over
// linear memory, pitched memory, planes, layers and levels, and read. See ../texture/object_cases.cuh for the lines.
#include "../texture/object_cases.cuh"

static void cases() {
  const int kinds[] = {cudaChannelFormatKindUnsignedNormalized8X1, cudaChannelFormatKindUnsignedNormalized8X2, cudaChannelFormatKindUnsignedNormalized8X4,
                       cudaChannelFormatKindUnsignedNormalized16X1, cudaChannelFormatKindUnsignedNormalized16X2, cudaChannelFormatKindUnsignedNormalized16X4};
  kind_cases(kinds, 6);
  // the channels of the kind by its name
  const cudaChannelFormatDesc named[] = {cudaCreateChannelDesc<cudaChannelFormatKindUnsignedNormalized8X1>(), cudaCreateChannelDesc<cudaChannelFormatKindUnsignedNormalized8X2>(),
                                         cudaCreateChannelDesc<cudaChannelFormatKindUnsignedNormalized8X4>(), cudaCreateChannelDesc<cudaChannelFormatKindUnsignedNormalized16X1>(),
                                         cudaCreateChannelDesc<cudaChannelFormatKindUnsignedNormalized16X2>(), cudaCreateChannelDesc<cudaChannelFormatKindUnsignedNormalized16X4>()};
  for (const auto& c : named) say("cudaCreateChannelDesc %d,%d,%d,%d,%d\n", c.x, c.y, c.z, c.w, (int)c.f);
}

int main() {
  setup();
  cases();
  return 0;
}
