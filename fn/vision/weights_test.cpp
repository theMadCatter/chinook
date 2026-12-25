// CPU unit test for fn/vision/weights.cpp's F16 projector loading (VIS1): load_host reads synthetic Qwen3-VL merger
// projector files written here (the profile's metadata and all 334 tensors, the data left sparse), once in the
// profile's own formats (BF16 matrices, F32 patch kernels) and once as llama.cpp's --outtype f16 stores them (both
// F16). Checks that F16 matrices arrive as BF16 rounded to nearest, ties to even, that F16 patch kernels arrive
// widened exactly to F32, that the BF16 file loads its stored words and floats unchanged, and that an unsupported
// type is still refused.

#include "fn/vision/profile.h"
#include "fn/vision/weights.h"

#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int fails = 0;

void check(bool ok, const std::string & what) {
    std::printf("vision-weights-test: %s: %s\n", what.c_str(), ok ? "PASS" : "FAIL");
    if (!ok) {
        ++fails;
    }
}

// ---- a minimal GGUF v3 writer ---------------------------------------------------------------------------------

struct buf {
    std::vector<uint8_t> b;
    template <typename T> void put(T v) {
        uint8_t t[sizeof(T)];
        std::memcpy(t, &v, sizeof(T));
        b.insert(b.end(), t, t + sizeof(T));
    }
    void str(const std::string & s) {
        put<uint64_t>(s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
};

enum : uint32_t { gg_f32 = 0, gg_f16 = 1, gg_bf16 = 30 };

struct kv {
    std::string key;
    uint32_t    type;  // GGUF value type
    int64_t     i = 0;
    float       f = 0;
    std::string s;
    std::vector<float> fa;
    std::vector<bool>  ba;
};

struct tensor {
    std::string           name;
    uint32_t              type;
    std::vector<int64_t>  ne;
    uint64_t              offset = 0, bytes = 0;
    std::vector<uint8_t>  head;  // the leading bytes to store; the rest of the tensor stays a sparse hole (zeros)
};

bool write_gguf(const std::string & path, const std::vector<kv> & kvs, std::vector<tensor> & ts) {
    buf h;
    h.b.insert(h.b.end(), { 'G', 'G', 'U', 'F' });
    h.put<uint32_t>(3);
    h.put<uint64_t>(ts.size());
    h.put<uint64_t>(kvs.size());
    for (const kv & k : kvs) {
        h.str(k.key);
        h.put<uint32_t>(k.type);
        if (k.type == 4) {
            h.put<uint32_t>(uint32_t(k.i));
        } else if (k.type == 6) {
            h.put<float>(k.f);
        } else if (k.type == 8) {
            h.str(k.s);
        } else if (k.type == 9 && !k.fa.empty()) {
            h.put<uint32_t>(6);
            h.put<uint64_t>(k.fa.size());
            for (float v : k.fa) {
                h.put<float>(v);
            }
        } else if (k.type == 9) {
            h.put<uint32_t>(7);
            h.put<uint64_t>(k.ba.size());
            for (bool v : k.ba) {
                h.put<uint8_t>(v ? 1 : 0);
            }
        }
    }
    const uint64_t align = 32;
    uint64_t       off   = 0;
    for (tensor & t : ts) {
        h.str(t.name);
        h.put<uint32_t>(uint32_t(t.ne.size()));
        for (int64_t d : t.ne) {
            h.put<uint64_t>(uint64_t(d));
        }
        h.put<uint32_t>(t.type);
        h.put<uint64_t>(off);
        t.offset = off;
        off += (t.bytes + align - 1) / align * align;
    }
    const uint64_t data = (h.b.size() + align - 1) / align * align;
    FILE *         f    = std::fopen(path.c_str(), "wb");
    if (f == nullptr) {
        return false;
    }
    bool ok = std::fwrite(h.b.data(), 1, h.b.size(), f) == h.b.size();
    ok      = ok && ftruncate(fileno(f), off_t(data + off)) == 0;  // sparse: every tensor reads as zeros
    for (const tensor & t : ts) {
        if (!t.head.empty()) {
            ok = ok && std::fseek(f, long(data + t.offset), SEEK_SET) == 0 &&
                 std::fwrite(t.head.data(), 1, t.head.size(), f) == t.head.size();
        }
    }
    return std::fclose(f) == 0 && ok;
}

// ---- the synthetic projectors ---------------------------------------------------------------------------------

std::vector<uint8_t> words16(const std::vector<uint16_t> & w) {
    std::vector<uint8_t> b(w.size() * 2);
    std::memcpy(b.data(), w.data(), b.size());
    return b;
}

std::vector<uint8_t> floats32(const std::vector<float> & w) {
    std::vector<uint8_t> b(w.size() * 4);
    std::memcpy(b.data(), w.data(), b.size());
    return b;
}

// F16 words: 1.0, 1 + 2^-10 (below the BF16 tie), 1 + 2^-9 (a tie, even), 1 + 2^-9 + 2^-10 (a tie, odd -> up),
// 1 + 3 * 2^-10 (above the tie), -2, the smallest subnormal 2^-24, the largest finite 65504, -0, +inf
const std::vector<uint16_t> mat_f16 = { 0x3c00, 0x3c01, 0x3c04, 0x3c0c, 0x3c06, 0xc000, 0x0001, 0x7bff, 0x8000, 0x7c00 };
const std::vector<uint16_t> mat_bf16_want = { 0x3f80, 0x3f80, 0x3f80, 0x3f82, 0x3f81,
                                             0xc000, 0x3380, 0x4780, 0x8000, 0x7f80 };
// BF16 words as a BF16 file stores them, kept as they are
const std::vector<uint16_t> mat_bf16 = { 0x3f81, 0xbf80, 0x3f00, 0x4049, 0x0001, 0x7f80, 0xff80, 0x7fc0 };

// F16 patch words: 1.0, -2, 2^-24, 65504, 0.333251953125, -0
const std::vector<uint16_t> p0_f16 = { 0x3c00, 0xc000, 0x0001, 0x7bff, 0x3555, 0x8000 };
const std::vector<uint16_t> p1_f16 = { 0x4000, 0x3c00, 0x0001, 0xfbff, 0x3555, 0x0000 };
// the same values as the F32 a BF16 file stores
const std::vector<float> p0_f32 = { 1.0f, -2.0f, 0x1p-24f, 65504.0f, 0.333251953125f, -0.0f };
const std::vector<float> p1_f32 = { 2.0f, 1.0f, 0x1p-24f, -65504.0f, 0.333251953125f, 0.0f };

enum class kind { bf16_file, f16_file, bad_type };

std::string write_projector(const std::string & dir, kind k) {
    using namespace fn::vision;
    const vision_profile & p = vision_profiles[0];
    std::vector<kv>        kvs;
    auto                   str = [&](const char * key, const char * v) { kvs.push_back({ key, 8, 0, 0, v, {}, {} }); };
    auto                   i32 = [&](const char * key, int64_t v) { kvs.push_back({ key, 4, v, 0, {}, {}, {} }); };
    str("general.architecture", "clip");
    str("clip.projector_type", p.projector_type);
    i32("clip.vision.block_count", p.n_block);
    i32("clip.vision.embedding_length", p.n_embd);
    i32("clip.vision.feed_forward_length", p.n_ff);
    i32("clip.vision.attention.head_count", p.n_head);
    i32("clip.vision.patch_size", p.patch_size);
    i32("clip.vision.spatial_merge_size", p.merge_size);
    i32("clip.vision.projection_dim", p.proj_dim);
    kvs.push_back({ "clip.vision.attention.layer_norm_epsilon", 6, 0, float(p.eps), {}, {}, {} });
    kvs.push_back({ "clip.vision.image_mean", 9, 0, 0, {}, { p.mean, p.mean, p.mean }, {} });
    kvs.push_back({ "clip.vision.image_std", 9, 0, 0, {}, { p.std_, p.std_, p.std_ }, {} });
    kvs.push_back({ "clip.use_gelu", 9, 0, 0, {}, {}, { p.use_gelu } });

    std::vector<tensor> ts;
    for (int32_t i = 0; i < vp_count; ++i) {
        const vtensor_rule & r = p.t[i];
        for (int32_t b = 0; b < (r.per_block ? p.n_block : 1); ++b) {
            char name[96];
            std::snprintf(name, sizeof(name), r.name, b);
            tensor t;
            t.name = name;
            int64_t n = 1;
            for (int32_t d = 0; d < 4; ++d) {
                n *= r.ne[d];
                if (r.ne[d] != 1 || d == 0) {
                    t.ne.push_back(r.ne[d]);
                }
            }
            while (t.ne.size() > 1 && t.ne.back() == 1) {
                t.ne.pop_back();
            }
            const bool matrix = r.f == vfmt::bf16;
            if (k == kind::f16_file) {
                t.type = gg_f16;
            } else {
                t.type = matrix ? gg_bf16 : gg_f32;
            }
            t.bytes = uint64_t(n) * (t.type == gg_f32 ? 4 : 2);
            if (k == kind::bad_type && i == vp_patch0) {
                t.type  = gg_bf16;  // neither F32 nor F16
                t.bytes = uint64_t(n) * 2;
            }
            const bool f16 = t.type == gg_f16;
            if (i == vp_patch0 || i == vp_patch1) {
                const bool first = i == vp_patch0;
                t.head = f16 ? words16(first ? p0_f16 : p1_f16) : floats32(first ? p0_f32 : p1_f32);
            } else if (matrix && b == 0) {
                t.head = f16 ? words16(mat_f16) : words16(mat_bf16);
            }
            ts.push_back(t);
        }
    }
    const std::string path = dir + (k == kind::f16_file ? "/mmproj-synth-f16.gguf"
                                     : k == kind::bf16_file ? "/mmproj-synth-bf16.gguf"
                                                            : "/mmproj-synth-bad.gguf");
    return write_gguf(path, kvs, ts) ? path : std::string();
}

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

}  // namespace

int main() {
    using namespace fn::vision;
    char tmpl[] = "/tmp/fnfl-vision-weights-test-XXXXXX";
    const char * dir = mkdtemp(tmpl);
    if (dir == nullptr) {
        std::perror("mkdtemp");
        return 1;
    }

    // 1. the F16 projector: matrices rounded to BF16, patch kernels widened exactly to F32
    {
        const std::string path = write_projector(dir, kind::f16_file);
        host_weights      w;
        std::string       err;
        const bool        ok = !path.empty() && load_host(path, w, err);
        check(ok, "F16 projector loads" + (ok ? std::string() : ": " + err));
        if (ok) {
            bool same = w.blk[0].qkv.size() >= mat_bf16_want.size() && w.mm0.size() >= mat_bf16_want.size();
            for (size_t i = 0; same && i < mat_bf16_want.size(); ++i) {
                same = w.blk[0].qkv[i] == mat_bf16_want[i] && w.mm0[i] == mat_bf16_want[i];
            }
            check(same, "F16 matrices rounded to BF16, nearest, ties to even");
            bool zeros = true;
            check(w.blk[0].qkv.size() > 8 && w.blk[0].qkv[8] == 0x8000, "F16 -0 stays BF16 -0");
            for (size_t i = mat_bf16_want.size(); i < w.blk[0].o.size(); ++i) {
                zeros = zeros && w.blk[0].o[i] == 0;
            }
            check(zeros, "F16 +0 stays BF16 +0");
            // patch = p0 + p1, each widened exactly: 1+2, -2+1, 2^-24+2^-24, 65504-65504, 2*0.333251953125, -0+0
            const float want[6] = { 3.0f, -1.0f, 0x1p-23f, 0.0f, 2.0f * 0.333251953125f, 0.0f };
            bool        exact   = w.patch.size() >= 6;
            for (size_t i = 0; exact && i < 6; ++i) {
                exact = bits(w.patch[i]) == bits(want[i]);
            }
            check(exact, "F16 patch kernels widened exactly to F32");
        }
    }

    // 2. the BF16 projector: stored BF16 words and F32 patch values unchanged
    {
        const std::string path = write_projector(dir, kind::bf16_file);
        host_weights      w;
        std::string       err;
        const bool        ok = !path.empty() && load_host(path, w, err);
        check(ok, "BF16 projector loads" + (ok ? std::string() : ": " + err));
        if (ok) {
            bool same = w.blk[0].qkv.size() >= mat_bf16.size() && w.mm2.size() >= mat_bf16.size();
            for (size_t i = 0; same && i < mat_bf16.size(); ++i) {
                same = w.blk[0].qkv[i] == mat_bf16[i] && w.mm2[i] == mat_bf16[i];
            }
            check(same, "BF16 matrices kept as stored");
            const float want[6] = { 3.0f, -1.0f, 0x1p-23f, 0.0f, 2.0f * 0.333251953125f, 0.0f };
            bool        exact   = w.patch.size() >= 6;
            for (size_t i = 0; exact && i < 6; ++i) {
                exact = bits(w.patch[i]) == bits(want[i]);
            }
            check(exact, "F32 patch kernels kept as stored");
        }
    }

    // 3. another type is still refused, naming the accepted ones
    {
        const std::string path = write_projector(dir, kind::bad_type);
        host_weights      w;
        std::string       err;
        const bool        refused = !path.empty() && !load_host(path, w, err);
        check(refused && err.find("v.patch_embd.weight is bf16, not f32 or f16") != std::string::npos,
              "BF16 patch kernel refused: " + err);
    }

    for (const char * n : { "/mmproj-synth-f16.gguf", "/mmproj-synth-bf16.gguf", "/mmproj-synth-bad.gguf" }) {
        std::remove((std::string(dir) + n).c_str());
    }
    rmdir(dir);
    std::printf("vision-weights-test: %s\n", fails == 0 ? "PASS" : "FAIL");
    return fails == 0 ? 0 : 1;
}
