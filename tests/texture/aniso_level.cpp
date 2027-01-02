// The levels of aniso_level.cu by the rule of a GB10, with the arithmetic of emu/texture.cpp: that file is a part of this one. The emulator
// rejects some of these reads.   aniso_level [FAULT [LINE]]
#include "aniso_rule.h"

#include <stdio.h>
#include <stdlib.h>
namespace fixture {
#include "aniso_level.h"
}
static int32_t level_at(const fixture::Shape& s, const fixture::Footprint& f, unsigned limit, int fault) {
  Level l = {};
  l.width = s.w, l.height = s.h ? s.h : 1, l.depth = 1;
  if (s.form != fixture::FACES && s.form != fixture::CUBES) {
    const bool line = s.form == fixture::LINE;
    const Vector a = {{scaled10(f.dx[0], l.width), line ? 0 : scaled10(f.dx[1], l.height), 0}}, b = {{scaled10(f.dy[0], l.width), line ? 0 : scaled10(f.dy[1], l.height), 0}};
    return level_of_many(a, b, limit, fault);
  }
  TextureRead r;
  r.shape = Shape::Cube;
  for (int i = 0; i < 3; i++) r.at[i] = f.at[i], r.dx[i] = f.dx[i], r.dy[i] = f.dy[i];
  float at[3][3];
  three_places(r, at);
  const OnCube from = on_cube(at[0]), one = on_cube(at[1]), two = on_cube(at[2]);
  // A footprint over an edge of the cube has one sample.
  if (fault != OVER_EDGE && (one.face != from.face || two.face != from.face)) return level_on_cube(l, r);
  Vector move[2] = {};
  for (int i = 0, part = 0; i < 3; i++) {
    if (i == from.face / 2) continue;
    move[0].at[part] = scaled10(move24(one.at[i], from.at[i]) / 2, l.width);
    move[1].at[part++] = scaled10(move24(two.at[i], from.at[i]) / 2, l.width);
  }
  return level_of_many(move[0], move[1], limit, fault);
}
static std::vector<float> levels_of(const fixture::Shape& s, const std::vector<fixture::Footprint>& all, const fixture::Way& way, unsigned limit, int fault) {
  cudaTextureDesc d = {};
  d.maxAnisotropy = limit, d.disableTrilinearOptimization = way.plain, d.mipmapLevelBias = way.bias;
  d.mipmapFilterMode = cudaTextureFilterMode(way.between);
  std::vector<float> levels;
  for (const fixture::Footprint& f : all) {
    int32_t at = biased(d, level_at(s, f, limit, fault)) + (fault == NEXT_LEVEL ? 256 : fault == LEVEL_BEFORE ? -256 : 0);
    at = std::max(std::min(at, in_256ths(way.high)), in_256ths(way.low));
    at = std::min(std::max(at, 0), (s.levels - 1) * 256);
    levels.push_back(float(way.between ? at : (at + 128) & ~255));
  }
  return levels;
}
int main(int argc, char** argv) {
  const int fault = argc > 1 ? atoi(argv[1]) : NONE, only = argc > 2 ? atoi(argv[2]) : -1;
  if (fault < 0 || fault >= FAULTS) return 9;
  int number = 0;
  for (int shape = 0; shape < fixture::kShapeCount; shape++) {
    const fixture::Shape& s = fixture::kShapes[shape];
    const std::vector<fixture::Footprint> all = fixture::footprints(shape);
    for (const fixture::Way& way : fixture::kWays)
      for (const unsigned limit : fixture::kLimits) {
        const std::vector<float> levels = levels_of(s, all, way, limit, fault);
        if (number == only)
          for (size_t i = 0; i < levels.size(); i++) printf("%d %.9g\n", int(i), levels[i]);
        printf("%d %s/%s/%u %016llx\n", number++, s.name, way.name, limit, fixture::digest(levels));
      }
  }
  return 0;
}
