"""falsify.py: faults put into a copy of emu/texture.cpp, one at a time. Each must change a case of golden.txt or,
for the faults of maxAnisotropy, of copies, of long sides and of a view, of the file of their name.

Not part of CTest: it builds the emulator once for each fault. Needs GNU C++."""
import subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from check import VIEW_GRADIENTS, differing

ROOT = Path(__file__).resolve().parents[2]
FAULTS = [
    ('a texel keeps three bits more, not four', 'curve ? 0 : 4', 'curve ? 0 : 3'),
    ('a coordinate keeps one bit more', ': longer > 8192 ? 22 : 21', ': longer > 8192 ? 23 : 22'),
    ('a coordinate of a large side keeps 21 bits', ': longer > 8192 ? 22 : 21', ': 21'),
    ('a weight is cut, not rounded', 'v * 256 - 127.5', 'v * 256 - 128'),
    ('the first half of a plane rounds a tie up', '(x0 * ky + 127) >> 8', '(x0 * ky + 128) >> 8'),
    ('the second half of a volume rounds a tie up', '(whole * z.weight + 127) >> 8', '(whole * z.weight + 128) >> 8'),
    ('a NaN with a rounded weight of zero is left out', 'if (!g.at[i].there) continue;', 'if (!g.at[i].weight) continue;'),
    ('a NaN of FP16 has the bits of FP32', 'half ? 0x7FFFE000u : 0x7FFFFFFFu', '0x7FFFFFFFu'),
    ('signed bytes are widened without the third step', '(sum >> (digits + 4)) * (1 << (digits - 4))', '0'),
    ('32-bit integers are rounded between levels', 'n == 32 ? 0 : 128', '128'),
    ('a border rounds a tie up', 'ceil(floor(a * one * 16) / 16 - a - 0.5)', 'floor(floor(a * one * 16) / 16 - a + 0.5)'),
    ('a border of FP16 is rounded to nearest', '((a - 0x38000000u) >> 13)', '((a - 0x38000000u + 0x1000u) >> 13)'),
    ('a derivative is scaled without its 7/8', 'uint32_t eighths = 7;', 'uint32_t eighths = 0;'),
    ('the sum of two derivatives counts fully', 'v[0] * 11 / 16', 'v[0] * 12 / 16'),
    ('a negative layer is the first', 'std::min(uint32_t(layer), layers - 1)', 'std::max(0, std::min(layer, int32_t(layers) - 1))'),
    ('a mipmap level is cut', 'uint32_t(at + 128) >> 8', 'uint32_t(at) >> 8'),
    ('the bias counts for a read without a level', 'if (r.detail != Detail::Base) at = biased', 'at = biased'),
    ('tex1D does not see the border above it', 'axis(1, l.height, y), z, whole', 'r.shape == Shape::D1 ? Axis{{0, 0}, 0} : axis(1, l.height, y), z, whole'),
    ('groups are added in digits of base 2', '+ guard + digits + bias) & ~3)', '+ guard + digits + bias))'),
    ('a shifted group is cut toward zero', 'return down >= 0 ? v >> std::min(down, 63)', 'return down >= 0 ? (v < 0 ? -(-v >> std::min(down, 63)) : v >> std::min(down, 63))'),
    ('all groups are added at once', 'first + (fours ? 4 : 2)', 'first + 99'),
    ('sRGB codes keep the digits of their value', '? 0 : 4, bias', '? 4 : 4, bias'),
    ('sRGB codes below a power of two have its exponent', 'return 1;\n  return 0;', 'return 0;\n  return 0;'),
    ('a sum of derivatives has no digit to spare', 'unit(large, digits));\n  const double sum', 'unit(large, digits - 1));\n  const double sum'),
    ('the smallest part of a move does not count', 'cut_to(v[2] / 4, unit(middle, 9))', '0'),
    ('a volume takes its derivatives as they are', 'move24(at[k + 1][i], at[0][i])', '(k ? r.dy : r.dx)[i]'),
    ('a direction is divided exactly', 'at[i] * r;', 'at[i] / (1 / r);'),
    ('a tie of a direction goes to x', 'if (a[2] >= a[0] && a[2] >= a[1])', 'if (a[2] > a[0] && a[2] > a[1])'),
    ('the corner of a cube is lost', 'i == 3 - missing ? w[missing] - 2 * beside : beside', '0'),
    ('the rest at a corner goes to a neighbor', 'i == 3 - missing ?', 'i == (missing ^ 1) ?'),
    ('seamless is off', 'if (linear && t.desc.seamlessCubemap)', 'if (false)'),
    ('a move over an edge has its sum candidates', 'level_of(move[0], move[1], one_face)', 'level_of(move[0], move[1], true)'),
    ('the opposite face is as near as the same', 'to.face != from.face ? l.width : 0', 'to.face != from.face ? 0 : 0'),
    ('gather begins at another corner', '{{0, 1}, {1, 1}, {1, 0}, {0, 0}}', '{{0, 0}, {1, 0}, {1, 1}, {0, 1}}'),
]
ANISO_FAULTS = [
    ('maxAnisotropy only counts for derivatives', 'if (d.maxAnisotropy < 2 || d.disableTrilinearOptimization)', 'if (true)'),
    ('disableTrilinearOptimization is not looked at', 'd.maxAnisotropy < 2 || d.disableTrilinearOptimization', 'd.maxAnisotropy < 2'),
    ('derivatives in texels are shares of a side', 'wide = shares ? whole.width : 1, high = shares ? whole.height : 1;', 'wide = whole.width, high = whole.height;'),
    ('places in texels are shares of a side for several samples', ': !shares ? in_units(r.at[d], of.digits) : on_line(', ': on_line('),
    ('a value over 16 is refused', 'if (!object || !resource || !d ||', 'if (!object || !resource || !d || d->maxAnisotropy > 16 ||'),
    ('a value over 16 is none', 'if (d.maxAnisotropy < 2 ||', 'if (d.maxAnisotropy < 2 || d.maxAnisotropy > 16 ||'),
    ('a value of 2^31 is negative', 'if (d.maxAnisotropy < 2 ||', 'if (int(d.maxAnisotropy) < 2 ||'),
    ('the object gives back the value that it uses', '*texture = t->desc;', '*texture = t->desc, texture->maxAnisotropy = std::min(texture->maxAnisotropy, 16u);'),
    ('4 is of the class of 2', 'd.maxAnisotropy < 4 ? 0', 'd.maxAnisotropy < 5 ? 0'),
    ('8 is of the class of 4', 'd.maxAnisotropy < 8 ? 1', 'd.maxAnisotropy < 9 ? 1'),
    ('the bias is cut before the start of the step is taken off', 'capped(bias - start[kind]) + first[kind]', 'capped(bias)'),
    ('a step begins at a seventh', '1.0f / 6', '1.0f / 7'),
    ('a point filter between levels has no start of a step', 'if (d.maxAnisotropy < 2 || d.disableTrilinearOptimization)', 'if (d.maxAnisotropy < 2 || d.disableTrilinearOptimization || d.mipmapFilterMode != cudaFilterModeLinear)'),
    ('a bias that is NaN is 0', 'd.mipmapLevelBias != d.mipmapLevelBias ? 16', 'd.mipmapLevelBias != d.mipmapLevelBias ? 0'),
    ('a volume takes several samples', 'r.shape != Shape::D3 && r.shape != Shape::Layered1', 'r.shape != Shape::Layered1'),
    ('an array without levels gives one sample', 'if (r.detail == Detail::Gradient && t.desc.maxAnisotropy > 1 &&', 'if (r.detail == Detail::Gradient && t.desc.maxAnisotropy > 1 && t.levels.size() > 1 &&'),
    ('a step ends at 7/8', ', 0), 256);\n}', ', 0), 224);\n}'),
]
VIEW_FAULTS = [
    ('a view keeps the format of the array', 't->format.channels = channels, t->format.bits = bits, ', '0, '),
    ('the sign of a view is that of the array', '*sign = type < 6 && type % 2;', '0;'),
    ('the layers of a view begin at the first', 'l.bytes += v.firstLayer * l.slice, ', ''),
    ('the first layer of a cubemap is a cube', 'v.firstLayer * l.slice', 'v.firstLayer * faces * l.slice'),
    ('the layers of a view end with the array', ', l.depth = (v.lastLayer - v.firstLayer + 1) * faces', ''),
    ('the levels of a view begin at the first', 't->levels.begin() + first,', 't->levels.begin(),'),
    ('the levels of a view end with the array', 't->levels.begin() + last + 1', 't->levels.end()'),
    ('words of 32 bits are fractions', 'm.bits < 32 && (!elements || number || words)', '(!elements || number || words)'),
    ('an array of words seen as bytes has whole numbers', '(!elements || number || words) ?', '(!elements) ?'),
    ('a view of no format is the array', 'if (!code || code > cudaResViewFormatFloat4) return cudaErrorInvalidValue;', 'if (!code) return cudaSuccess;'),
    ('a view may be smaller', 'if (v.width != a.extent.width ||', 'if ('),
    ('a view may be of another size of texel', 'if (channels * bits != t->format.channels * t->format.bits) return cudaErrorInvalidValue;', ''),
]
VIEW_GRADIENT_FAULTS = [
    ('one sample counts in texels of the first level of the view', 'const Level& l = t.whole;', 'const Level& l = t.levels[0];'),
    ('several samples count in texels of the first level of the view', '&whole = t.whole;', '&whole = t.levels[0];'),
    ('the level of one sample is that of the array', 'at -= t.skipped;', '{}'),
    ('the level of several samples is that of the array', 'biased(t.desc, f.level) - t.skipped', 'biased(t.desc, f.level)'),
]
POINT_FAULTS = [
    ('a texel without a filter is as it is, whatever maxAnisotropy says', ' || (t.desc.maxAnisotropy > 1 && r.shape != Shape::D3 && !whole_number(t))', ''),
    ('a texel of a volume is blended too', 't.desc.maxAnisotropy > 1 && r.shape != Shape::D3 && !whole', 't.desc.maxAnisotropy > 1 && !whole'),
    ('a value of 1 blends too', '(t.desc.maxAnisotropy > 1 && r.shape != Shape::D3 && !whole', '(t.desc.maxAnisotropy && r.shape != Shape::D3 && !whole'),
    ('any texture may be seamless', 'if (d->seamlessCubemap && ', 'if (false && '),
    ('pitched memory may be seamless', 'if (d->seamlessCubemap && ', 'if (d->seamlessCubemap && resource->resType != cudaResourceTypePitch2D && '),
]
MIXED_VIEW_FAULTS = [
    ('a long line without a filter is not blended', 'r.shape != Shape::D3 && !whole_number(t))', 'r.shape != Shape::D3 && !whole_number(t) && t.levels[0].width <= 16384)'),
    ('a texture with a view may be seamless', 'if (d->seamlessCubemap && ', 'if (d->seamlessCubemap && !view && '),
    ('derivatives count in texels of the view', '&whole = t.whole;', '&whole = t.levels[0];'),
]
CHANNEL_FAULTS = [
    ('samples of small texels are added two at a time, but sRGB', 'fours = t.format.channels * t.format.bits <= 32 &&', 'fours = curve &&'),
    ('samples of all texels are added four at a time', 'fours = t.format.channels * t.format.bits <= 32 &&', 'fours ='),
    ('samples of small texels are added across levels', 'while (fours && groups', 'while (fours && curve && groups'),
    ('no digit under 2^-22 is kept of any small texel', 'if (fours && curve) next', 'if (fours) next'),
    ('all of one or two channels are sRGB', '(c == 0 || (c < 3 && t.format.channels == 4))', '(c < 3)'),
]
LEVEL_FAULTS = [
    ('a bias has no end', 'in_256ths(std::min(std::max(v, -15.0f), 15.0f))', 'in_256ths(v)'),
    ('a bias ends at 16', '15.0f), 15.0f)', '16.0f), 16.0f)'),
    ('a lowest or highest level that is NaN is 0', 'in_256ths(v != v ? 16 : v)', 'in_256ths(v)'),
    ('the highest level counts before the lowest', 'std::max(std::min(level, limit(d.maxMipmapLevelClamp)), limit(d.minMipmapLevelClamp))', 'std::min(std::max(level, limit(d.minMipmapLevelClamp)), limit(d.maxMipmapLevelClamp))'),
    ('several samples have no lowest and highest level', 'limited(t.desc, biased(t.desc, f.level) - t.skipped)', '(biased(t.desc, f.level) - t.skipped)'),
    ('a row goes on after the next face', 'if (p->i >= 2 * n - 1) *p = {2 * n - 1, 0};', ''),
]
COPY_FAULTS = [
    ('x of the memory counts bytes', 'o.y * s->pitch + o.x * unit;\n    // CUDA', 'o.y * s->pitch + o.x;\n    // CUDA'),
    ('a short pitch is taken', 'm.pitch < o.x * unit + row', 'm.pitch < row'),
    ('a short pitch has one error', '(rows && m.pitch < p->extent.width) || ', ''),
    ('few rows of a slice have one error', ' || (slices && m.ysize < p->extent.height)', ''),
    ('few rows of a slice are taken', 'm.ysize < o.y + p->extent.height', 'm.ysize < p->extent.height'),
    ('no pitch is the width alone', 'm.pitch = o.x * unit + row', 'm.pitch = row'),
    ('no rows is the height alone', 'm.ysize = o.y + p->extent.height', 'm.ysize = p->extent.height'),
    ('layers of lines are ysize rows apart on the device', 's->slice = m.pitch;\n    return', ';\n    return'),
]
MIXED_FAULTS = [
    ('an area over 2^32 counts', 'std::min(square, 0x1p32 - 0x1p22)', 'square'),
    ('the next level has the row of the first', 'row_of(f.ratio ? f.ratio + int32_t(next) - 256 : 0, f.to, next, 0)', 'row_of(f.ratio, f.to, next, 0)'),
    ('the steps are not longer between levels', 'row_of(f.ratio, f.to, 256 - next, next)', 'row_of(f.ratio, f.to, 256 - next, 0)'),
    ('the limit is not cut to sixteenths of a level', '{256, 512, 656, 768, 848, 912, 912, 1024}', '{256, 512, 662, 768, 850, 918, 918, 1024}'),
    ('a sum of opposite derivatives has the other direction', 'lb >= la ? both(b, a, -1)', 'lb > la ? both(b, a, -1)'),
    ('ties of the weights go up in both halves', '* share + 127 + half) >> 8', '* share + 128) >> 8'),
    ('sRGB samples are added across levels', 'while (fours && groups', 'while (false && groups'),
    ('sRGB samples keep digits under 2^-22', 'if (fours && curve) next = std::max(next, -22);', ''),
    ('several samples have the weights of one', 'int kDigits = 8, kDigitsOfMany = 10', 'int kDigits = 8, kDigitsOfMany = 9'),
    ('a coordinate is not folded', 'v = isinf(x) ? 0 : fmod(v, 2.0);', 'v = isinf(x) ? 0 : v;'),
    ('the address mode of x is that of y', 'axis_of(on[0], side[0], mode_of(t, 0))', 'axis_of(on[0], side[0], mode_of(t, 1))'),
    ('steps are rounded toward zero', 'const int32_t step = to.at[i] * stretch >> 6;', 'const int32_t step = to.at[i] * stretch / 64;'),
]
CUBE_FAULTS = [
    ('the samples are on the opposite face', 'cube ? layer * 6 + c.face : layer', 'cube ? layer * 6 + (c.face ^ 1) : layer'),
    ('a sample over an edge stays on the first face', 'layer * 6 + at.face, w[i]', 'layer * 6 + face, w[i]'),
    ('the two mipmap levels are swapped', '(at + 128) >> 8) + i]', '(at + 128) >> 8) + (next ? 1 - i : 0)]'),
    ('derivatives that leave the face make a row', 'if (one.face != from.face || two.face != from.face)', 'if (false)'),
    ('only the first row of the next face is read', 'in = n - 1 - 2 * past;', 'in = n - 1;'),
    ('a sample far over a corner is not moved back', 'if (p->i >= n) *p = {n - 1, 255};', ''),
    ('a sample moved back to a corner has its full weight', '{n - 1, 255}', '{n - 1, 256}'),
    ('a row stops at the edge of its face', 'cube && linear && t.desc.seamlessCubemap;', 'false;'),
    ('every layer is the first', 'layer_of(r.layer, l.depth / 6) : r.shape == Shape::Layered2', '0 : r.shape == Shape::Layered2'),
]
ZERO_FAULTS = [
    ('a number with a weight of zero leaves a zero negative', 'if (exp || (half && frac)) negative = false;', ''),
    ('a negative zero with a weight of zero makes a zero positive', 'if (exp || (half && frac)) negative = false;', 'negative = false;'),
    ('a subnormal of FP16 with a weight of zero is a zero', 'if (exp || (half && frac)) negative = false;', 'if (exp) negative = false;'),
    ('a NaN at a corner is left out with its weight', ', g.at[i].there = whole > 0;', ';'),
]
LIMIT_FAULTS = [
    ('one limit of 16,384 for every side', 'if (too_large(e, flags, mipmap)) return', 'if (std::max({e.width, e.height, e.depth}) > 16384) return'),
    ('no limit', 'if (too_large(e, flags, mipmap)) return', 'if (false) return'),
    ('a deep volume may be as wide as others', 'over(8192, 8192, 32768)', 'over(16384, 16384, 32768)'),
    ('a deep volume may be used by surfaces', '(surface || over(8192', '(over(8192'),
    ('a line for surfaces is as long as others', '|| (!e.height && surface)', ''),
    ('a mipmap is as long as an array', 'if (mipmap || flags', 'if (flags'),
    ('there is no limit for layers', 'over(32768, 32768, 2048)', 'over(32768, 32768, 32768)'),
    ('a pitch has no limit', ' || l.pitchInBytes > 2097120', ''),
    ('pitched memory is as high as an array', 'l.height > 65000', 'l.height > 65536'),
]
LONG_FAULTS = [
    ('one limit of 16,384 for every side stops reads', 'l->digits = std::max(', 'if (std::max(longer, depth) > 16384) stop("old limit");\n  l->digits = std::max('),
    ('22 digits at most', '? 23 : longer > 8192', '? 22 : longer > 8192'),
    ('a plain line has 23 digits as soon as others', '(plain ? 65536u : 16384u)', '16384u'),
    ('the depth has 22 digits over 8,192', 'depth > 2300 ? 22', 'depth > 8192 ? 22'),
    ('the depth has 22 digits over 2,048', 'depth > 2300 ? 22', 'depth > 2048 ? 22'),
    ('width and height do not go by the depth', ': 21, l->deep_digits);', ': 21, 21);'),
    ('the depth goes by width and height', 'd == 2 ? l.deep_digits : l.digits', 'l.digits'),
    ('each side has digits of its own', 'std::max(l->width, l->height), depth', 'std::min(l->width, l->height), depth'),
]
FLAGS = '-std=c++17 -O1 -w -ffp-contract=off -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -pthread'.split()


def build(out, texture, objects):
    subprocess.run(['g++', *FLAGS, f'-I{ROOT}/emu', f'-I{ROOT}/emu/include', str(texture), *map(str, objects), '-o', str(out)], check=True)


def main():
    names = ('golden', 'aniso', 'copies', 'aniso_mixed', 'aniso_mixed_cube', 'zero_weight', 'side_limits', 'long_filter', 'views', 'point_aniso', 'views_mixed', '../texture_aniso_channels/gb10', '../texture_aniso_level/gb10')
    golden = [[line.split(' ')[-1] for line in (Path(__file__).parent / f'{name}.txt').read_text().splitlines()] for name in names]
    golden.insert(9, VIEW_GRADIENTS)
    source = (ROOT / 'emu/texture.cpp').read_text()
    sets = (FAULTS, ANISO_FAULTS, COPY_FAULTS, MIXED_FAULTS, CUBE_FAULTS, ZERO_FAULTS, LIMIT_FAULTS, LONG_FAULTS, VIEW_FAULTS, VIEW_GRADIENT_FAULTS, POINT_FAULTS, MIXED_VIEW_FAULTS, CHANNEL_FAULTS, LEVEL_FAULTS)
    all_faults = [(which, *fault) for which, faults in enumerate(sets) for fault in faults]
    programs = ('reads', 'aniso', 'copies', 'mixed', 'mixed_cube', 'zero', 'limits', 'long', 'views', 'view_gradients', 'point', 'views_mixed', 'channels', 'level')
    defines = {'aniso': ['-DTEXTURE_ANISO'], 'copies': ['-DTEXTURE_COPIES'], 'mixed': ['-DTEXTURE_MIXED'], 'mixed_cube': ['-DTEXTURE_MIXED_CUBE'], 'zero': ['-DTEXTURE_ZERO'],
               'limits': ['-DTEXTURE_LIMITS'], 'long': ['-DTEXTURE_LONG_FILTER'], 'views': ['-DTEXTURE_VIEWS'], 'view_gradients': ['-DTEXTURE_VIEW_GRADIENTS'], 'point': ['-DTEXTURE_POINT_ANISO'], 'views_mixed': ['-DTEXTURE_VIEWS_MIXED']}
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        parts = [(name, {'channels': 'tests/texture_aniso_channels/replay.cpp', 'level': 'tests/texture_aniso_level/replay.cpp'}.get(name, 'tests/texture/emulator.cpp')) for name in programs] + [('core', 'emu/cuda_emu.cpp'), ('api', 'emu/api.cpp'), ('runtime', 'emu/runtime_core.cpp')]
        for name, path in parts:
            subprocess.run(['g++', *FLAGS, f'-I{ROOT}/emu', f'-I{ROOT}/emu/include', *defines.get(name, []), '-c', str(ROOT / path), '-o', str(d / f'{name}.o')], check=True)

        def one(k):
            which, name, old, new = (-1 - k, 'no fault', '', '') if k < 0 else all_faults[k]
            if k >= 0 and source.count(old) != 1:
                return f'{name}: its place is not in the source once', False
            f = d / f'fault{k}.cpp'
            f.write_text(source.replace(old, new) if k >= 0 else source)
            build(d / f'run{k}', f, [d / f'{n}.o' for n in (programs[which], 'core', 'api', 'runtime')])
            run = subprocess.run([str(d / f'run{k}')], capture_output=True, text=True)
            lines = run.stdout.splitlines()
            if run.returncode or len(lines) != len(golden[which]):
                return f'{name}: the program stops', k >= 0
            rejected = {n for n, line in enumerate(lines) if line.endswith(' rejected')}
            if programs[which] in ('channels', 'level'):
                lines = [f'{n} {line}' for n, line in enumerate(lines)]  # its lines have no numbers
            wrong = len(differing(lines, golden[which], {0: 0, 1: 2, 8: 2}.get(which, 1)) - rejected)
            return f'{name}: {wrong} cases', (wrong == 0) == (k < 0)

        with ThreadPoolExecutor(6) as pool:
            results = list(pool.map(one, range(-len(sets), len(all_faults))))
    for text, fine in results:
        print('ok  ' if fine else 'BAD ', text)
    return 0 if all(fine for _, fine in results) else 1


if __name__ == '__main__':
    sys.exit(main())
