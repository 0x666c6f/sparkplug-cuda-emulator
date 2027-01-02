// The levels of ../texture/aniso_level.cu by the rule alone, with no texture: 768 words for each of its 308 lines, after the number. aniso_level.cpp has the rule and prints them line by line.
#define main one_line
#include "../texture/aniso_level.cpp"
#undef main

int main() {
  int number = 0;
  for (const fixture::Shape& s : fixture::kShapes) {
    const std::vector<fixture::Footprint> all = fixture::footprints(int(&s - fixture::kShapes));
    for (const fixture::Way& way : fixture::kWays)
      for (const unsigned limit : fixture::kLimits) {
        printf("%d", number++);
        for (const float level : levels_of(s, all, way, limit, NONE)) printf(" %08x", bits<uint32_t>(level));
        printf("\n");
      }
  }
  return 0;
}
