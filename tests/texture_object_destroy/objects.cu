// cudaDestroyTextureObject and the three cudaGetTextureObject*Desc calls on objects that are made, destroyed, zero and never made, with null
// pointers to give back into. See ../texture/object_cases.cuh for the lines.
#include "../texture/object_cases.cuh"

static void gets(const char* name, cudaTextureObject_t x, bool nulls) {
  cudaResourceDesc rb;
  cudaTextureDesc tb;
  cudaResourceViewDesc vb;
  memset(&rb, 0xa5, sizeof rb), memset(&tb, 0xa5, sizeof tb), memset(&vb, 0xa5, sizeof vb);
  const cudaError_t e1 = cudaGetTextureObjectResourceDesc(nulls ? nullptr : &rb, x);
  const cudaError_t e2 = cudaGetTextureObjectTextureDesc(nulls ? nullptr : &tb, x);
  const cudaError_t e3 = cudaGetTextureObjectResourceViewDesc(nulls ? nullptr : &vb, x);
  bool left = true; // without a view CUDA gives back bytes that change from run to run
  for (size_t i = 0; i < sizeof vb; i++) left = left && ((const unsigned char*)&vb)[i] == 0xa5;
  say("%s get %d %d %d resType %08x addressMode %08x view %s\n", name, (int)CODE(e1), (int)CODE(e2), (int)CODE(e3), (unsigned)rb.resType, (unsigned)tb.addressMode[0], left ? "left" : "written");
}
static void destroy(const char* name, cudaTextureObject_t x) {
  const cudaError_t e = cudaDestroyTextureObject(x);
  say("%s destroy %d\n", name, (int)CODE(e));
}

static void cases() {
  const cudaChannelFormatDesc f = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
  cudaArray_t a = nullptr;
  ok(cudaMallocArray(&a, &f, kW, kH), "cudaMallocArray");
  const cudaResourceDesc r = array_desc(a);
  const cudaTextureDesc t = texture_desc(0);
  cudaTextureObject_t o;
  ok(cudaCreateTextureObject(&o, &r, &t, nullptr), "cudaCreateTextureObject");
  gets("made", o, false);
  gets("made-null-out", o, true);
  gets("zero", 0, false);
  gets("zero-null-out", 0, true);
  for (cudaTextureObject_t x : {2ull, 0x12345ull, 0x7fffffffull, 0xffffffffffffffffull}) {
    char name[40];
    snprintf(name, sizeof name, "never-made-%llx", x);
    gets(name, x, false);
    gets((std::string(name) + "-null-out").c_str(), x, true);
    destroy(name, x);
  }
  destroy("zero", 0);
  destroy("made", o);
  gets("destroyed", o, false);
  destroy("destroyed", o);
  // a new object after one is destroyed (a GB10 gives it the same number again; the emulator does not, see the README)
  cudaTextureObject_t p;
  ok(cudaCreateTextureObject(&p, &r, &t, nullptr), "cudaCreateTextureObject");
  gets("made-after-destroy", p, false);
  ok(cudaDestroyTextureObject(p), "cudaDestroyTextureObject");
  // linear memory stays the program's: the object outlives nothing of it
  const cudaResourceDesc rl = linear_desc(f);
  ok(cudaCreateTextureObject(&p, &rl, &t, nullptr), "cudaCreateTextureObject");
  gets("linear", p, false);
  destroy("linear", p);
}

int main() {
  setup();
  cases();
  return 0;
}
