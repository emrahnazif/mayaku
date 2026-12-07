// mayaku_decode.h — Single-header, zero-dependency C++17 pre- and post-processing
// for exported Mayaku detection and instance-segmentation models (ONNX Runtime,
// TensorRT, OpenVINO, and microcontroller INT8 runtimes).
//
// Apache-2.0 License — matches `mayaku.inference.preprocess` and `mayaku.inference.decode`.
//
// Expected raw network output order (`L = strides.size()`, 3 or 4):
//   - Detection (`2 * L` float32 NCHW tensors, batch 1):
//       cls0, box0, cls1, box1, ...  where cls_l is (1, nc, H/s_l, W/s_l)
//                                    and   box_l is (1, 4*reg_max, H/s_l, W/s_l)
//   - Instance segmentation (`2 * L + 1 + L` float32 NCHW tensors, batch 1):
//       the `2 * L` detection tensors above, followed by
//       mask (1, mask_channels, H/ms, W/ms) and ker0 .. ker{L-1} (1, K, H/s_l, W/s_l)

#ifndef MAYAKU_DECODE_H_
#define MAYAKU_DECODE_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mayaku {

struct MaskSpec {
    int stride = 8;
    int channels = 16;
    int coord_scale = 8;
    std::vector<std::pair<int, int>> kernel_layout = {{18, 8}, {8, 8}, {8, 1}};

    int kernel_params() const {
        int n = 0;
        for (const auto& kv : kernel_layout) n += kv.first * kv.second + kv.second;
        return n;
    }
};

struct Config {
    int canvas_h = 896;
    int canvas_w = 896;
    int num_classes = 80;
    std::vector<std::string> class_names;
    std::vector<int> strides = {8, 16, 32, 64};
    int reg_max = 16;
    float conf = 0.4f;
    float iou = 0.5f;
    int max_det = 300;
    int topk = 1000;
    bool multi_label = false;
    uint8_t pad_value = 114;
    bool has_mask = false;
    MaskSpec mask;
};

struct LetterboxMeta {
    int orig_h = 0;
    int orig_w = 0;
    int fit_h = 0;
    int fit_w = 0;
    int pad_left = 0;
    int pad_top = 0;
    float ratio = 1.0f;
};

struct Detection {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    int class_id = 0;

    // Cropped boolean mask inside [mask_y0, mask_y1) x [mask_x0, mask_x1) in original pixels.
    // Populated only when `cfg.has_mask` is true; avoids allocating full-frame 1080p buffers.
    int mask_y0 = 0;
    int mask_y1 = 0;
    int mask_x0 = 0;
    int mask_x1 = 0;
    std::vector<uint8_t> mask_crop;

    bool mask_at(int y, int x) const {
        if (y < mask_y0 || y >= mask_y1 || x < mask_x0 || x >= mask_x1 || mask_crop.empty()) {
            return false;
        }
        return mask_crop[static_cast<size_t>(y - mask_y0) * (mask_x1 - mask_x0) + (x - mask_x0)] != 0;
    }

    std::vector<uint8_t> full_mask(int orig_h, int orig_w) const {
        std::vector<uint8_t> out(static_cast<size_t>(orig_h) * orig_w, 0);
        int cw = mask_x1 - mask_x0;
        if (cw <= 0 || mask_y1 <= mask_y0 || mask_crop.empty()) return out;
        for (int y = mask_y0; y < mask_y1; ++y) {
            std::memcpy(&out[static_cast<size_t>(y) * orig_w + mask_x0],
                        &mask_crop[static_cast<size_t>(y - mask_y0) * cw],
                        static_cast<size_t>(cw));
        }
        return out;
    }
};

namespace detail {

inline int round_even(double v) {
    double f = std::floor(v);
    double d = v - f;
    if (d < 0.5) return static_cast<int>(f);
    if (d > 0.5) return static_cast<int>(f + 1.0);
    int i = static_cast<int>(f);
    return (i % 2 == 0) ? i : (i + 1);
}

inline size_t skip_ws(const std::string& s, size_t i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    return i;
}

inline size_t skip_value(const std::string& s, size_t i) {
    i = skip_ws(s, i);
    if (i >= s.size()) return i;
    if (s[i] == '"') {
        ++i;
        while (i < s.size()) {
            if (s[i] == '\\') { i += 2; continue; }
            if (s[i] == '"') return i + 1;
            ++i;
        }
        return i;
    }
    if (s[i] == '{' || s[i] == '[') {
        char open = s[i], close = (open == '{') ? '}' : ']';
        int depth = 1;
        ++i;
        while (i < s.size() && depth > 0) {
            if (s[i] == '"') { i = skip_value(s, i); continue; }
            if (s[i] == open) ++depth;
            else if (s[i] == close) --depth;
            ++i;
        }
        return i;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
           s[i] != ' ' && s[i] != '\t' && s[i] != '\n' && s[i] != '\r') {
        ++i;
    }
    return i;
}

// Find top-level key `"key":` inside a JSON object substring `s[obj_start .. obj_end)`.
inline size_t find_key(const std::string& s, const std::string& key, size_t start = 0, size_t end = std::string::npos) {
    if (end == std::string::npos) end = s.size();
    size_t i = skip_ws(s, start);
    if (i >= end || s[i] != '{') return std::string::npos;
    ++i;
    while (i < end) {
        i = skip_ws(s, i);
        if (i >= end || s[i] == '}') return std::string::npos;
        if (s[i] == ',') { ++i; continue; }
        if (s[i] != '"') return std::string::npos;
        size_t ks = i + 1;
        size_t ke = skip_value(s, i);
        std::string k = s.substr(ks, ke - 1 - ks);
        i = skip_ws(s, ke);
        if (i >= end || s[i] != ':') return std::string::npos;
        size_t val = skip_ws(s, i + 1);
        if (k == key) return val;
        i = skip_value(s, val);
    }
    return std::string::npos;
}

inline double parse_num(const std::string& s, size_t i, double def = 0.0) {
    if (i == std::string::npos || i >= s.size()) return def;
    size_t e = skip_value(s, i);
    try { return std::stod(s.substr(i, e - i)); } catch (...) { return def; }
}

inline bool parse_bool(const std::string& s, size_t i, bool def = false) {
    if (i == std::string::npos || i >= s.size()) return def;
    if (s.compare(i, 4, "true") == 0) return true;
    if (s.compare(i, 5, "false") == 0) return false;
    return def;
}

inline std::vector<int> parse_int_array(const std::string& s, size_t i) {
    std::vector<int> out;
    if (i == std::string::npos || i >= s.size() || s[i] != '[') return out;
    size_t end = skip_value(s, i);
    ++i;
    while (i < end) {
        i = skip_ws(s, i);
        if (i >= end || s[i] == ']') break;
        if (s[i] == ',') { ++i; continue; }
        size_t ve = skip_value(s, i);
        out.push_back(static_cast<int>(std::stoi(s.substr(i, ve - i))));
        i = ve;
    }
    return out;
}

inline std::string unescape_json_str(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '\\' && i + 1 < raw.size()) {
            char c = raw[++i];
            if (c == 'n') out.push_back('\n');
            else if (c == 't') out.push_back('\t');
            else if (c == 'r') out.push_back('\r');
            else out.push_back(c);
        } else {
            out.push_back(raw[i]);
        }
    }
    return out;
}

inline std::vector<std::string> parse_str_array(const std::string& s, size_t i) {
    std::vector<std::string> out;
    if (i == std::string::npos || i >= s.size() || s[i] != '[') return out;
    size_t end = skip_value(s, i);
    ++i;
    while (i < end) {
        i = skip_ws(s, i);
        if (i >= end || s[i] == ']') break;
        if (s[i] == ',') { ++i; continue; }
        if (s[i] == '"') {
            size_t ve = skip_value(s, i);
            out.push_back(unescape_json_str(s.substr(i + 1, ve - 2 - i)));
            i = ve;
        } else {
            i = skip_value(s, i);
        }
    }
    return out;
}

struct Axis1D {
    int out_len = 0;
    std::vector<int> lo;
    std::vector<int> hi;
    // Up to 3 consecutive cell weights per output pixel r: cell lo[r] + k (k = 0, 1, 2).
    std::vector<float> w3;
};

// Exact 1D counterpart of `mayaku.model.mask._axis`: cells -> canvas (`cells * ms`) ->
// crop `[offset, offset + fit)` -> `out` original pixels via two `align_corners=False` steps.
inline Axis1D build_axis(int cells, int ms, int offset, int fit, int out) {
    int canv = cells * ms;
    std::vector<int> lo1(canv, 0), hi1(canv, 0);
    std::vector<float> w1_0(canv, 0.0f), w1_1(canv, 0.0f);
    for (int p = 0; p < canv; ++p) {
        int i0, i1;
        float lam;
        if (cells == canv) {
            i0 = i1 = p;
            lam = 0.0f;
        } else {
            double real = (static_cast<double>(cells) / canv) * (p + 0.5) - 0.5;
            if (real < 0.0) {
                i0 = 0;
                lam = 0.0f;
            } else {
                i0 = static_cast<int>(real);
                lam = static_cast<float>(real - i0);
            }
            i1 = std::min(i0 + 1, cells - 1);
        }
        lo1[p] = i0;
        hi1[p] = i1;
        if (i0 == i1) {
            w1_0[p] = 1.0f;
            w1_1[p] = 0.0f;
        } else {
            w1_0[p] = 1.0f - lam;
            w1_1[p] = lam;
        }
    }

    Axis1D ax;
    ax.out_len = out;
    ax.lo.resize(out);
    ax.hi.resize(out);
    ax.w3.assign(static_cast<size_t>(out) * 3, 0.0f);
    for (int r = 0; r < out; ++r) {
        int p0, p1;
        float lam;
        if (fit == out) {
            p0 = p1 = r;
            lam = 0.0f;
        } else {
            double real = (static_cast<double>(fit) / out) * (r + 0.5) - 0.5;
            if (real < 0.0) {
                p0 = 0;
                lam = 0.0f;
            } else {
                p0 = static_cast<int>(real);
                lam = static_cast<float>(real - p0);
            }
            p1 = std::min(p0 + 1, fit - 1);
        }
        int cp0 = offset + p0, cp1 = offset + p1;
        int l = std::min(lo1[cp0], lo1[cp1]);
        int h = std::max(hi1[cp0], hi1[cp1]);
        ax.lo[r] = l;
        ax.hi[r] = h;
        float a0 = 1.0f - lam, a1 = lam;
        ax.w3[r * 3 + (lo1[cp0] - l)] += a0 * w1_0[cp0];
        if (hi1[cp0] != lo1[cp0]) ax.w3[r * 3 + (hi1[cp0] - l)] += a0 * w1_1[cp0];
        ax.w3[r * 3 + (lo1[cp1] - l)] += a1 * w1_0[cp1];
        if (hi1[cp1] != lo1[cp1]) ax.w3[r * 3 + (hi1[cp1] - l)] += a1 * w1_1[cp1];
    }
    return ax;
}

}  // namespace detail

// Parse a Mayaku embedded sidecar JSON (or compact browser sidecar JSON).
// `mode` is "predict" (default application thresholds) or "eval" (COCO-AP thresholds).
inline Config parse_sidecar_json(const std::string& json, const std::string& mode = "predict") {
    Config cfg;
    size_t chw = detail::find_key(json, "canvas_hw");
    if (chw != std::string::npos) {
        auto v = detail::parse_int_array(json, chw);
        if (v.size() == 2) { cfg.canvas_h = v[0]; cfg.canvas_w = v[1]; }
    }
    size_t cn = detail::find_key(json, "class_names");
    if (cn != std::string::npos) {
        cfg.class_names = detail::parse_str_array(json, cn);
        if (!cfg.class_names.empty()) cfg.num_classes = static_cast<int>(cfg.class_names.size());
    }
    // Top-level compact keys (browser `.json` format)
    size_t top_st = detail::find_key(json, "strides");
    if (top_st != std::string::npos) cfg.strides = detail::parse_int_array(json, top_st);
    size_t top_rm = detail::find_key(json, "reg_max");
    if (top_rm != std::string::npos) cfg.reg_max = static_cast<int>(detail::parse_num(json, top_rm, 16));
    size_t top_cf = detail::find_key(json, "conf");
    if (top_cf != std::string::npos) cfg.conf = static_cast<float>(detail::parse_num(json, top_cf, cfg.conf));
    size_t top_io = detail::find_key(json, "iou");
    if (top_io != std::string::npos) cfg.iou = static_cast<float>(detail::parse_num(json, top_io, cfg.iou));
    size_t top_md = detail::find_key(json, "max_det");
    if (top_md != std::string::npos) cfg.max_det = static_cast<int>(detail::parse_num(json, top_md, cfg.max_det));
    size_t top_pv = detail::find_key(json, "pad_value");
    if (top_pv != std::string::npos) cfg.pad_value = static_cast<uint8_t>(detail::parse_num(json, top_pv, 114));

    // Full checkpoint/artifact sidecar blocks (`decode`, `predict`, `preprocess`, `mask`)
    size_t dec = detail::find_key(json, "decode");
    if (dec != std::string::npos && json[dec] == '{') {
        size_t dec_end = detail::skip_value(json, dec);
        size_t st = detail::find_key(json, "strides", dec, dec_end);
        if (st != std::string::npos) cfg.strides = detail::parse_int_array(json, st);
        size_t rm = detail::find_key(json, "reg_max", dec, dec_end);
        if (rm != std::string::npos) cfg.reg_max = static_cast<int>(detail::parse_num(json, rm, 16));
        if (mode == "eval") {
            cfg.conf = static_cast<float>(detail::parse_num(json, detail::find_key(json, "conf", dec, dec_end), 0.001));
            cfg.iou = static_cast<float>(detail::parse_num(json, detail::find_key(json, "iou", dec, dec_end), 0.7));
            cfg.max_det = static_cast<int>(detail::parse_num(json, detail::find_key(json, "max_det", dec, dec_end), 300));
            cfg.topk = static_cast<int>(detail::parse_num(json, detail::find_key(json, "topk", dec, dec_end), 1000));
            cfg.multi_label = detail::parse_bool(json, detail::find_key(json, "multi_label", dec, dec_end), true);
        }
    }
    if (mode != "eval") {
        size_t pr = detail::find_key(json, "predict");
        if (pr != std::string::npos && json[pr] == '{') {
            size_t pr_end = detail::skip_value(json, pr);
            cfg.conf = static_cast<float>(detail::parse_num(json, detail::find_key(json, "conf", pr, pr_end), 0.4));
            cfg.iou = static_cast<float>(detail::parse_num(json, detail::find_key(json, "iou", pr, pr_end), 0.5));
            cfg.max_det = static_cast<int>(detail::parse_num(json, detail::find_key(json, "max_det", pr, pr_end), 300));
            cfg.topk = static_cast<int>(detail::parse_num(json, detail::find_key(json, "topk", pr, pr_end), 1000));
            cfg.multi_label = detail::parse_bool(json, detail::find_key(json, "multi_label", pr, pr_end), false);
        }
    }
    size_t pp = detail::find_key(json, "preprocess");
    if (pp != std::string::npos && json[pp] == '{') {
        size_t pp_end = detail::skip_value(json, pp);
        size_t pv = detail::find_key(json, "pad_value", pp, pp_end);
        if (pv != std::string::npos) cfg.pad_value = static_cast<uint8_t>(detail::parse_num(json, pv, 114));
    }
    size_t mk = detail::find_key(json, "mask");
    if (mk != std::string::npos && json[mk] == '{') {
        cfg.has_mask = true;
        size_t mk_end = detail::skip_value(json, mk);
        cfg.mask.stride = static_cast<int>(detail::parse_num(json, detail::find_key(json, "stride", mk, mk_end), 8));
        cfg.mask.channels = static_cast<int>(detail::parse_num(json, detail::find_key(json, "channels", mk, mk_end), 16));
        cfg.mask.coord_scale = static_cast<int>(detail::parse_num(json, detail::find_key(json, "coord_scale", mk, mk_end), 8));
        size_t kl = detail::find_key(json, "kernel_layout", mk, mk_end);
        if (kl != std::string::npos && json[kl] == '[') {
            cfg.mask.kernel_layout.clear();
            size_t kl_end = detail::skip_value(json, kl);
            size_t i = kl + 1;
            while (i < kl_end) {
                i = detail::skip_ws(json, i);
                if (i >= kl_end || json[i] == ']') break;
                if (json[i] == ',') { ++i; continue; }
                if (json[i] == '[') {
                    auto pair = detail::parse_int_array(json, i);
                    if (pair.size() == 2) cfg.mask.kernel_layout.emplace_back(pair[0], pair[1]);
                }
                i = detail::skip_value(json, i);
            }
        }
    }
    return cfg;
}

// Read a Mayaku TensorRT `.engine` file (either embedded `<4B len><json><engine>` or
// `--raw-engine` with a sibling `<stem>.json`). Returns raw engine bytes ready for
// `nvinfer1::IRuntime::deserializeCudaEngine` and fills `sidecar_json` if found.
inline std::vector<uint8_t> read_tensorrt_engine(const std::string& engine_path,
                                                 std::string* sidecar_json = nullptr) {
    std::ifstream f(engine_path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open TensorRT engine: " + engine_path);
    size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<uint8_t> buf(sz);
    if (sz > 0) f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
    if (sz >= 6) {
        uint32_t n = static_cast<uint32_t>(buf[0]) | (static_cast<uint32_t>(buf[1]) << 8) |
                     (static_cast<uint32_t>(buf[2]) << 16) | (static_cast<uint32_t>(buf[3]) << 24);
        if (n >= 2 && n <= sz - 4 && buf[4] == '{') {
            if (sidecar_json) {
                sidecar_json->assign(reinterpret_cast<const char*>(buf.data() + 4), n);
            }
            buf.erase(buf.begin(), buf.begin() + 4 + n);
            return buf;
        }
    }
    if (sidecar_json) {
        sidecar_json->clear();
        size_t dot = engine_path.find_last_of('.');
        std::string jpath = (dot == std::string::npos ? engine_path : engine_path.substr(0, dot)) + ".json";
        std::ifstream jf(jpath);
        if (jf) {
            sidecar_json->assign(std::istreambuf_iterator<char>(jf), std::istreambuf_iterator<char>());
        }
    }
    return buf;
}

inline LetterboxMeta compute_letterbox(int orig_h, int orig_w, int canvas_h, int canvas_w) {
    LetterboxMeta m;
    m.orig_h = orig_h;
    m.orig_w = orig_w;
    double r = std::min(static_cast<double>(canvas_h) / orig_h,
                        static_cast<double>(canvas_w) / orig_w);
    m.ratio = static_cast<float>(r);
    m.fit_h = detail::round_even(orig_h * r);
    m.fit_w = detail::round_even(orig_w * r);
    m.pad_left = (canvas_w - m.fit_w) / 2;
    m.pad_top = (canvas_h - m.fit_h) / 2;
    return m;
}

// Letterbox an interleaved uint8 HWC image (BGR by default, matching OpenCV) into
// planar float32 RGB `(1, 3, canvas_h, canvas_w)` scaled by `1 / 255.0f`.
inline LetterboxMeta letterbox_planar_rgb(const uint8_t* img_hwc, int orig_h, int orig_w,
                                          int canvas_h, int canvas_w, float* out_nchw,
                                          bool input_is_bgr = true, uint8_t pad_value = 114,
                                          int row_stride_bytes = 0) {
    if (row_stride_bytes <= 0) row_stride_bytes = orig_w * 3;
    LetterboxMeta m = compute_letterbox(orig_h, orig_w, canvas_h, canvas_w);
    const size_t plane = static_cast<size_t>(canvas_h) * canvas_w;
    const float pad_f = static_cast<float>(pad_value) / 255.0f;
    std::fill(out_nchw, out_nchw + 3 * plane, pad_f);

    const int c_r = input_is_bgr ? 2 : 0;
    const int c_g = 1;
    const int c_b = input_is_bgr ? 0 : 2;
    const double sy = static_cast<double>(orig_h) / m.fit_h;
    const double sx = static_cast<double>(orig_w) / m.fit_w;

    struct ColumnSample { int x0, x1; float wx; };
    std::vector<ColumnSample> columns(static_cast<size_t>(m.fit_w));
    for (int dx = 0; dx < m.fit_w; ++dx) {
        double fx = (m.fit_w == orig_w) ? dx : ((dx + 0.5) * sx - 0.5);
        int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, orig_w - 1);
        int x1 = std::clamp(x0 + 1, 0, orig_w - 1);
        float wx = (fx < 0.0 || fx >= orig_w - 1) ? 0.0f : static_cast<float>(fx - std::floor(fx));
        columns[static_cast<size_t>(dx)] = {x0, x1, wx};
    }

    for (int dy = 0; dy < m.fit_h; ++dy) {
        double fy = (m.fit_h == orig_h) ? dy : ((dy + 0.5) * sy - 0.5);
        int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, orig_h - 1);
        int y1 = std::clamp(y0 + 1, 0, orig_h - 1);
        float wy = (fy < 0.0 || fy >= orig_h - 1) ? 0.0f : static_cast<float>(fy - std::floor(fy));
        const uint8_t* row0 = img_hwc + static_cast<size_t>(y0) * row_stride_bytes;
        const uint8_t* row1 = img_hwc + static_cast<size_t>(y1) * row_stride_bytes;
        size_t dst_row = static_cast<size_t>(m.pad_top + dy) * canvas_w + m.pad_left;

        for (int dx = 0; dx < m.fit_w; ++dx) {
            const auto [x0, x1, wx] = columns[static_cast<size_t>(dx)];
            float w00 = (1.0f - wy) * (1.0f - wx);
            float w01 = (1.0f - wy) * wx;
            float w10 = wy * (1.0f - wx);
            float w11 = wy * wx;

            const uint8_t* p00 = row0 + x0 * 3;
            const uint8_t* p01 = row0 + x1 * 3;
            const uint8_t* p10 = row1 + x0 * 3;
            const uint8_t* p11 = row1 + x1 * 3;

            auto interp = [&](int ch) -> float {
                float v = w00 * p00[ch] + w01 * p01[ch] + w10 * p10[ch] + w11 * p11[ch];
                return std::round(v) / 255.0f;
            };
            size_t idx = dst_row + dx;
            out_nchw[idx] = interp(c_r);
            out_nchw[plane + idx] = interp(c_g);
            out_nchw[2 * plane + idx] = interp(c_b);
        }
    }
    return m;
}

// Decode raw NCHW float32 output tensors into `Detection`s in original image pixels.
// `outputs` must match `mayaku.model.detector.output_names`:
//   [cls0, box0, cls1, box1, ..., (optional: mask, ker0, ker1, ...)]
inline std::vector<Detection> decode_outputs(const std::vector<const float*>& outputs,
                                             const Config& cfg,
                                             int orig_h, int orig_w,
                                             float conf_override = -1.0f) {
    const size_t n_levels = cfg.strides.size();
    if (outputs.size() < 2 * n_levels) {
        throw std::invalid_argument("not enough output tensors for configured strides");
    }
    const float conf = (conf_override >= 0.0f) ? conf_override : cfg.conf;
    if (conf >= 1.0f || cfg.max_det <= 0) return {};
    const float floor_logit = (conf <= 0.0f)
        ? -1e30f
        : std::log(conf / (1.0f - conf));

    struct Cand {
        float score;
        int label;
        size_t level;
        int y;
        int x;
        int order;
        float cx1, cy1, cx2, cy2;
    };

    std::vector<Cand> cands;
    int order_counter = 0;
    const int nc = cfg.num_classes;
    const int reg_max = cfg.reg_max;

    for (size_t lv = 0; lv < n_levels; ++lv) {
        const int s = cfg.strides[lv];
        const int h = cfg.canvas_h / s;
        const int w = cfg.canvas_w / s;
        const size_t hw = static_cast<size_t>(h) * w;
        const float* cls = outputs[2 * lv];

        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t cell = static_cast<size_t>(y) * w + x;
                if (cfg.multi_label) {
                    for (int c = 0; c < nc; ++c) {
                        float lg = cls[static_cast<size_t>(c) * hw + cell];
                        if (lg > floor_logit) {
                            float sc = 1.0f / (1.0f + std::exp(-lg));
                            cands.push_back({sc, c, lv, y, x, order_counter, 0, 0, 0, 0});
                        }
                        ++order_counter;
                    }
                } else {
                    float best = cls[cell];
                    int best_c = 0;
                    for (int c = 1; c < nc; ++c) {
                        float lg = cls[static_cast<size_t>(c) * hw + cell];
                        if (lg > best) {
                            best = lg;
                            best_c = c;
                        }
                    }
                    if (best > floor_logit) {
                        float sc = 1.0f / (1.0f + std::exp(-best));
                        cands.push_back({sc, best_c, lv, y, x, order_counter, 0, 0, 0, 0});
                    }
                    ++order_counter;
                }
            }
        }
    }

    if (cands.empty()) return {};

    // Top-K descending by score (stable on anchor order).
    auto cmp = [](const Cand& a, const Cand& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.order < b.order;
    };
    if (cfg.topk > 0 && static_cast<int>(cands.size()) > cfg.topk) {
        std::partial_sort(cands.begin(), cands.begin() + cfg.topk, cands.end(), cmp);
        cands.resize(static_cast<size_t>(cfg.topk));
    } else {
        std::sort(cands.begin(), cands.end(), cmp);
    }

    // DFL expectation on surviving candidates only.
    std::vector<float> bins(static_cast<size_t>(reg_max));
    for (auto& cd : cands) {
        const int s = cfg.strides[cd.level];
        const int h = cfg.canvas_h / s;
        const int w = cfg.canvas_w / s;
        const size_t hw = static_cast<size_t>(h) * w;
        const size_t cell = static_cast<size_t>(cd.y) * w + cd.x;
        const float* box_map = outputs[2 * cd.level + 1];

        float dist[4];
        for (int side = 0; side < 4; ++side) {
            const size_t base = static_cast<size_t>(side * reg_max);
            float mx = -1e30f;
            for (int b = 0; b < reg_max; ++b) {
                float v = box_map[(base + b) * hw + cell];
                bins[b] = v;
                if (v > mx) mx = v;
            }
            float sum_e = 0.0f, sum_be = 0.0f;
            for (int b = 0; b < reg_max; ++b) {
                float e = std::exp(bins[b] - mx);
                sum_e += e;
                sum_be += static_cast<float>(b) * e;
            }
            dist[side] = (sum_be / sum_e) * static_cast<float>(s);
        }
        const float px = (static_cast<float>(cd.x) + 0.5f) * static_cast<float>(s);
        const float py = (static_cast<float>(cd.y) + 0.5f) * static_cast<float>(s);
        cd.cx1 = px - dist[0];
        cd.cy1 = py - dist[1];
        cd.cx2 = px + dist[2];
        cd.cy2 = py + dist[3];
    }

    // Greedy class-aware NMS on canvas boxes.
    const size_t n = cands.size();
    std::vector<uint8_t> suppressed(n, 0);
    std::vector<size_t> kept;
    kept.reserve(std::min(n, static_cast<size_t>(cfg.max_det)));
    for (size_t i = 0; i < n; ++i) {
        if (suppressed[i]) continue;
        kept.push_back(i);
        if (static_cast<int>(kept.size()) == cfg.max_det) break;
        const auto& a = cands[i];
        const float area_a = std::max(0.0f, a.cx2 - a.cx1) * std::max(0.0f, a.cy2 - a.cy1);
        for (size_t j = i + 1; j < n; ++j) {
            if (suppressed[j] || cands[j].label != a.label) continue;
            const auto& b = cands[j];
            const float ix1 = std::max(a.cx1, b.cx1);
            const float iy1 = std::max(a.cy1, b.cy1);
            const float ix2 = std::min(a.cx2, b.cx2);
            const float iy2 = std::min(a.cy2, b.cy2);
            const float inter = std::max(0.0f, ix2 - ix1) * std::max(0.0f, iy2 - iy1);
            const float area_b = std::max(0.0f, b.cx2 - b.cx1) * std::max(0.0f, b.cy2 - b.cy1);
            const float uni = area_a + area_b - inter;
            if (uni > 0.0f && inter > cfg.iou * uni) suppressed[j] = 1;
        }
    }

    const LetterboxMeta lb = compute_letterbox(orig_h, orig_w, cfg.canvas_h, cfg.canvas_w);
    const bool do_seg = cfg.has_mask && outputs.size() >= 2 * n_levels + 1 + n_levels;
    detail::Axis1D ax_y, ax_x;
    int hs = 0, ws = 0;
    if (do_seg) {
        hs = cfg.canvas_h / cfg.mask.stride;
        ws = cfg.canvas_w / cfg.mask.stride;
        ax_y = detail::build_axis(hs, cfg.mask.stride, lb.pad_top, lb.fit_h, orig_h);
        ax_x = detail::build_axis(ws, cfg.mask.stride, lb.pad_left, lb.fit_w, orig_w);
    }

    std::vector<Detection> out;
    out.reserve(kept.size());
    const int kparams = cfg.mask.kernel_params();
    std::vector<float> ker_vec(do_seg ? static_cast<size_t>(kparams) : 0);

    for (size_t ki : kept) {
        const auto& cd = cands[ki];
        Detection d;
        d.x1 = std::clamp((cd.cx1 - lb.pad_left) / lb.ratio, 0.0f, static_cast<float>(orig_w));
        d.y1 = std::clamp((cd.cy1 - lb.pad_top) / lb.ratio, 0.0f, static_cast<float>(orig_h));
        d.x2 = std::clamp((cd.cx2 - lb.pad_left) / lb.ratio, 0.0f, static_cast<float>(orig_w));
        d.y2 = std::clamp((cd.cy2 - lb.pad_top) / lb.ratio, 0.0f, static_cast<float>(orig_h));
        d.score = cd.score;
        d.class_id = cd.label;

        if (do_seg) {
            const int ms = cfg.mask.stride;
            const int c_x0 = std::clamp(static_cast<int>(std::floor(cd.cx1 / ms)), 0, ws - 1);
            const int c_y0 = std::clamp(static_cast<int>(std::floor(cd.cy1 / ms)), 0, hs - 1);
            const int c_x1 = std::min(std::max(static_cast<int>(std::ceil(cd.cx2 / ms)), c_x0 + 1), ws);
            const int c_y1 = std::min(std::max(static_cast<int>(std::ceil(cd.cy2 / ms)), c_y0 + 1), hs);

            // Pixel bounds [r_y0, r_y1) x [r_x0, r_x1) where all read cells lie inside [c0, c1).
            int r_y0 = orig_h, r_y1 = 0;
            for (int r = 0; r < orig_h; ++r) {
                if (ax_y.lo[r] >= c_y0 && ax_y.hi[r] < c_y1) {
                    if (r < r_y0) r_y0 = r;
                    r_y1 = r + 1;
                }
            }
            int r_x0 = orig_w, r_x1 = 0;
            for (int r = 0; r < orig_w; ++r) {
                if (ax_x.lo[r] >= c_x0 && ax_x.hi[r] < c_x1) {
                    if (r < r_x0) r_x0 = r;
                    r_x1 = r + 1;
                }
            }

            if (r_y1 > r_y0 && r_x1 > r_x0) {
                d.mask_y0 = r_y0;
                d.mask_y1 = r_y1;
                d.mask_x0 = r_x0;
                d.mask_x1 = r_x1;

                // Gather the 233 dynamic kernel parameters at (cd.level, cd.y, cd.x).
                const int s = cfg.strides[cd.level];
                const int lh = cfg.canvas_h / s;
                const int lw = cfg.canvas_w / s;
                const size_t lhw = static_cast<size_t>(lh) * lw;
                const size_t lcell = static_cast<size_t>(cd.y) * lw + cd.x;
                const float* ker_map = outputs[2 * n_levels + 1 + cd.level];
                for (int p = 0; p < kparams; ++p) {
                    ker_vec[p] = ker_map[static_cast<size_t>(p) * lhw + lcell];
                }

                const float* mask_feat = outputs[2 * n_levels];
                const size_t mhw = static_cast<size_t>(hs) * ws;
                const int mch = cfg.mask.channels;
                const float px = (static_cast<float>(cd.x) + 0.5f) * static_cast<float>(s);
                const float py = (static_cast<float>(cd.y) + 0.5f) * static_cast<float>(s);
                const float inv_scale = 1.0f / static_cast<float>(cfg.mask.coord_scale * s);

                const int ch_cells = c_y1 - c_y0;
                const int cw_cells = c_x1 - c_x0;
                std::vector<float> lg(static_cast<size_t>(ch_cells) * cw_cells, 0.0f);
                std::vector<float> act_a(static_cast<size_t>(mch + 2));
                std::vector<float> act_b;

                for (int cy = c_y0; cy < c_y1; ++cy) {
                    const float ry = ((static_cast<float>(cy) + 0.5f) * ms - py) * inv_scale;
                    for (int cx = c_x0; cx < c_x1; ++cx) {
                        const float rx = ((static_cast<float>(cx) + 0.5f) * ms - px) * inv_scale;
                        act_a.resize(static_cast<size_t>(mch + 2));
                        act_a[0] = rx;
                        act_a[1] = ry;
                        const size_t mcell = static_cast<size_t>(cy) * ws + cx;
                        for (int c = 0; c < mch; ++c) {
                            act_a[c + 2] = mask_feat[static_cast<size_t>(c) * mhw + mcell];
                        }
                        int ko = 0;
                        const size_t nl = cfg.mask.kernel_layout.size();
                        for (size_t li = 0; li < nl; ++li) {
                            int cin = cfg.mask.kernel_layout[li].first;
                            int cout = cfg.mask.kernel_layout[li].second;
                            const float* w_ptr = ker_vec.data() + ko;
                            const float* b_ptr = w_ptr + cin * cout;
                            ko += cin * cout + cout;
                            act_b.resize(static_cast<size_t>(cout));
                            for (int o = 0; o < cout; ++o) {
                                float sum = b_ptr[o];
                                const float* row = w_ptr + o * cin;
                                for (int i = 0; i < cin; ++i) sum += row[i] * act_a[i];
                                if (li + 1 < nl && sum < 0.0f) sum = 0.0f;
                                act_b[o] = sum;
                            }
                            act_a.swap(act_b);
                        }
                        lg[static_cast<size_t>(cy - c_y0) * cw_cells + (cx - c_x0)] = act_a[0];
                    }
                }

                // Separable bilinear evaluation `A @ lg @ B^T > 0`: first horizontal `(ch_cells x r_w)`, then vertical.
                const int r_h = r_y1 - r_y0;
                const int r_w = r_x1 - r_x0;
                std::vector<float> tmp(static_cast<size_t>(ch_cells) * r_w, 0.0f);
                for (int ic = 0; ic < ch_cells; ++ic) {
                    const float* lg_row = lg.data() + static_cast<size_t>(ic) * cw_cells;
                    float* t_row = tmp.data() + static_cast<size_t>(ic) * r_w;
                    for (int rx = r_x0; rx < r_x1; ++rx) {
                        int l = ax_x.lo[rx];
                        int h = ax_x.hi[rx];
                        float acc = 0.0f;
                        for (int k = 0; k <= h - l; ++k) {
                            acc += ax_x.w3[rx * 3 + k] * lg_row[(l + k) - c_x0];
                        }
                        t_row[rx - r_x0] = acc;
                    }
                }

                d.mask_crop.resize(static_cast<size_t>(r_h) * r_w, 0);
                for (int ry = r_y0; ry < r_y1; ++ry) {
                    int l = ax_y.lo[ry];
                    int h = ax_y.hi[ry];
                    uint8_t* m_row = d.mask_crop.data() + static_cast<size_t>(ry - r_y0) * r_w;
                    for (int dx = 0; dx < r_w; ++dx) {
                        float acc = 0.0f;
                        for (int k = 0; k <= h - l; ++k) {
                            acc += ax_y.w3[ry * 3 + k] *
                                   tmp[static_cast<size_t>((l + k) - c_y0) * r_w + dx];
                        }
                        m_row[dx] = (acc > 0.0f) ? 1 : 0;
                    }
                }
            }
        }
        out.push_back(std::move(d));
    }
    return out;
}

}  // namespace mayaku

#endif  // MAYAKU_DECODE_H_
