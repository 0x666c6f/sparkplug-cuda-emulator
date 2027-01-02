// cudaChannelFormatKindUnsignedNormalized1010102: made with its own channels (10, 10, 10 and 2 bits) and others, over linear memory, pitched memory,
// planes, layers and levels, and read. See ../texture/object_cases.cuh for the lines.
#include "../texture/object_cases.cuh"

static void cases() {
  const int kinds[] = {cudaChannelFormatKindUnsignedNormalized1010102};
  kind_cases(kinds, 1);
  const cudaChannelFormatDesc c = cudaCreateChannelDesc<cudaChannelFormatKindUnsignedNormalized1010102>();
  say("cudaCreateChannelDesc %d,%d,%d,%d,%d\n", c.x, c.y, c.z, c.w, (int)c.f);
  // every address mode, on pitched memory at normalized coordinates, and over more texels of linear memory
  for (int address = 0; address < 4; address++)
    for (int mode = 0; mode < 2; mode++) {
      cudaTextureDesc t = texture_desc(mode);
      t.normalizedCoords = 1, t.addressMode[0] = t.addressMode[1] = (cudaTextureAddressMode)address;
      t.borderColor[0] = 0.5f, t.borderColor[1] = 1.0f, t.borderColor[2] = -1.0f, t.borderColor[3] = 0.125f;
      say("pitch address%d mode%d", address, mode), made(pitch_desc(c), t, PLANE_NORMALIZED);
    }
  // (less than one texel: see texture_linear_size)
  for (size_t size : {(size_t)4, (size_t)64, (size_t)4096}) say("linear size%zu", size), made(linear_desc(c, size), texture_desc(0), FETCH);
}

int main() {
  setup();
  cases();
  return 0;
}
