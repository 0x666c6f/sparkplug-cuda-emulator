// The six signed normalized kinds of CUDA (cudaChannelFormatKindSignedNormalized8X1 to 16X4): made with their own channels and others, over
// linear memory, pitched memory, planes, layers and levels, and read. See ../texture/object_cases.cuh for the lines.
#include "../texture/object_cases.cuh"

static void cases() {
  const int kinds[] = {cudaChannelFormatKindSignedNormalized8X1, cudaChannelFormatKindSignedNormalized8X2, cudaChannelFormatKindSignedNormalized8X4,
                       cudaChannelFormatKindSignedNormalized16X1, cudaChannelFormatKindSignedNormalized16X2, cudaChannelFormatKindSignedNormalized16X4};
  kind_cases(kinds, 6);
  // the channels of the kind by its name
  const cudaChannelFormatDesc named[] = {cudaCreateChannelDesc<cudaChannelFormatKindSignedNormalized8X1>(), cudaCreateChannelDesc<cudaChannelFormatKindSignedNormalized8X2>(),
                                         cudaCreateChannelDesc<cudaChannelFormatKindSignedNormalized8X4>(), cudaCreateChannelDesc<cudaChannelFormatKindSignedNormalized16X1>(),
                                         cudaCreateChannelDesc<cudaChannelFormatKindSignedNormalized16X2>(), cudaCreateChannelDesc<cudaChannelFormatKindSignedNormalized16X4>()};
  for (const auto& c : named) say("cudaCreateChannelDesc %d,%d,%d,%d,%d\n", c.x, c.y, c.z, c.w, (int)c.f);
}

int main() {
  setup();
  cases();
  return 0;
}
