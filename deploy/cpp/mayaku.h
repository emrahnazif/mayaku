// mayaku.h: run an exported mayaku detection or segmentation model from C++.
//
// One header, C++17, no dependencies. It does the two halves around the
// network that every runtime leaves to you:
//
//   * `Model::input` letterboxes an image onto the model's canvas and returns
//     the planar RGB floats the network takes;
//   * `Model::decode` turns the network's outputs into detections (boxes,
//     scores, classes and, for a segmentation model, masks) in the original
//     image's pixels.
//
// Both follow mayaku's Python package (`mayaku.inference.preprocess` and
// `mayaku.inference.decode`); tests hold them to it. A model describes itself
// in the JSON "sidecar" every mayaku export carries, so `Model` needs nothing
// else:
//
//   ONNX Runtime  Ort::Session::GetModelMetadata()
//                   .LookupCustomMetadataMapAllocated("mayaku", allocator)
//   OpenVINO      model->get_rt_info<std::string>("mayaku")
//   TensorRT      mayaku::read_engine(path, &sidecar) (the engine follows it)
//
// Usage:
//
//   mayaku::Model model(sidecar);
//   mayaku::Letterbox lb;
//   std::vector<float> x = model.input(pixels, height, width, 3, /*bgr=*/true, &lb);
//   // run x, shaped (1, 3, model.canvas_height, model.canvas_width), and
//   // collect each output in model.outputs by name
//   std::map<std::string, const float*> out = ...;
//   for (const mayaku::Detection& d : model.decode(out, lb))
//       printf("%s %.2f\n", model.class_names[d.label].c_str(), d.score);
//
// Apache-2.0, as mayaku.

#ifndef MAYAKU_H_
#define MAYAKU_H_

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace mayaku {

// Where an image sits on the canvas: scaled by `ratio` to `width` x `height`
// and placed at (`left`, `top`); the rest is grey.
struct Letterbox {
    double ratio = 1;
    int left = 0, top = 0, width = 0, height = 0;
    int image_height = 0, image_width = 0;
};

// A detection's mask: `data` (row-major, 1 = the object) covers the
// `width` x `height` rectangle at (`x`, `y`) of the original image; every
// pixel outside it is background.
struct Mask {
    int x = 0, y = 0, width = 0, height = 0;
    std::vector<uint8_t> data;
};

// One detection in the original image's pixels.
struct Detection {
    float x1, y1, x2, y2;
    float score;
    int label;  // an index into Model::class_names
    Mask mask;  // empty unless the model segments
};

// The TensorRT engine at `path` (what to deserialize), with the sidecar
// mayaku writes in front of it put in `sidecar`.
inline std::vector<char> read_engine(const std::string& path, std::string* sidecar) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);
    unsigned char size[4];
    f.read(reinterpret_cast<char*>(size), 4);
    sidecar->resize(size_t(size[0]) | size[1] << 8 | size[2] << 16 | uint32_t(size[3]) << 24);
    f.read(&(*sidecar)[0], std::streamsize(sidecar->size()));
    if (!f) throw std::runtime_error(path + " has no mayaku header");
    return std::vector<char>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

namespace detail {

// Just enough JSON for a sidecar.
struct Json {
    enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
    bool boolean = false;
    double number = 0;
    std::string string;
    std::vector<Json> items;
    std::vector<std::pair<std::string, Json>> fields;

    const Json* find(const std::string& key) const {
        for (const auto& f : fields)
            if (f.first == key) return &f.second;
        return nullptr;
    }
    const Json& operator[](const std::string& key) const {
        const Json* v = find(key);
        if (!v) throw std::runtime_error("sidecar has no \"" + key + "\"");
        return *v;
    }
    bool is_null() const { return kind == Null; }
};

class Parser {
public:
    explicit Parser(const std::string& text) : p_(text.data()), end_(text.data() + text.size()) {}

    Json parse() {
        Json v = value();
        if (skip() != end_) fail();
        return v;
    }

private:
    const char* p_;
    const char* end_;

    [[noreturn]] void fail() const { throw std::runtime_error("the sidecar is not valid JSON"); }
    const char* skip() {
        while (p_ < end_ && std::strchr(" \t\r\n", *p_)) ++p_;
        return p_;
    }
    char next() {
        if (skip() == end_) fail();
        return *p_++;
    }
    void expect(const char* word) {
        for (; *word; ++word)
            if (p_ == end_ || *p_++ != *word) fail();
    }

    Json value() {
        Json v;
        char c = next();
        if (c == '{') {
            v.kind = Json::Object;
            if (skip() != end_ && *p_ == '}') return ++p_, v;
            do {
                if (next() != '"') fail();
                std::string key = text();
                if (next() != ':') fail();
                v.fields.emplace_back(std::move(key), value());
            } while ((c = next()) == ',');
            if (c != '}') fail();
        } else if (c == '[') {
            v.kind = Json::Array;
            if (skip() != end_ && *p_ == ']') return ++p_, v;
            do v.items.push_back(value());
            while ((c = next()) == ',');
            if (c != ']') fail();
        } else if (c == '"') {
            v.kind = Json::String;
            v.string = text();
        } else if (c == 't' || c == 'f') {
            v.kind = Json::Bool;
            v.boolean = c == 't';
            expect(c == 't' ? "rue" : "alse");
        } else if (c == 'n') {
            expect("ull");
        } else {
            char* stop;
            v.kind = Json::Number;
            v.number = std::strtod(p_ - 1, &stop);
            if (stop == p_ - 1) fail();
            p_ = stop;
        }
        return v;
    }

    // A string's contents after its opening quote, escapes decoded to UTF-8.
    std::string text() {
        std::string s;
        while (true) {
            if (p_ == end_) fail();
            char c = *p_++;
            if (c == '"') return s;
            if (c != '\\') {
                s += c;
                continue;
            }
            if (p_ == end_) fail();
            switch (c = *p_++) {
                case '"': case '\\': case '/': s += c; break;
                case 'b': s += '\b'; break;
                case 'f': s += '\f'; break;
                case 'n': s += '\n'; break;
                case 'r': s += '\r'; break;
                case 't': s += '\t'; break;
                case 'u': {
                    uint32_t u = hex4();
                    if (u >= 0xD800 && u < 0xDC00) {  // a surrogate pair
                        expect("\\u");
                        u = 0x10000 + ((u - 0xD800) << 10) + (hex4() - 0xDC00);
                    }
                    utf8(u, &s);
                    break;
                }
                default: fail();
            }
        }
    }
    uint32_t hex4() {
        uint32_t u = 0;
        for (int i = 0; i < 4; ++i) {
            if (p_ == end_ || !std::isxdigit(static_cast<unsigned char>(*p_))) fail();
            char c = *p_++;
            u = u * 16 + (c <= '9' ? c - '0' : (c | 0x20) - 'a' + 10);
        }
        return u;
    }
    static void utf8(uint32_t u, std::string* s) {
        if (u < 0x80) {
            *s += char(u);
        } else if (u < 0x800) {
            *s += char(0xC0 | u >> 6), *s += char(0x80 | (u & 0x3F));
        } else if (u < 0x10000) {
            *s += char(0xE0 | u >> 12), *s += char(0x80 | (u >> 6 & 0x3F)), *s += char(0x80 | (u & 0x3F));
        } else {
            *s += char(0xF0 | u >> 18), *s += char(0x80 | (u >> 12 & 0x3F));
            *s += char(0x80 | (u >> 6 & 0x3F)), *s += char(0x80 | (u & 0x3F));
        }
    }
};

// Bilinear sampling of `in` pixels for output pixel `o` of `out`, as
// OpenCV's cv2.resize computes it (mayaku letterboxes with it), so the input
// is the Python package's to the bit: weights `w0`, `w1` in 1/2048ths. Past
// the edge, columns (`clamp`) read the edge pixel alone; rows read it with
// both weights.
struct Resample {
    int i0, i1, w0, w1;
};

inline Resample resample(int o, int in, int out, bool clamp) {
    float f = float((o + 0.5) * (1 / (double(out) / in)) - 0.5);
    int i = int(std::floor(f));
    f -= float(i);
    if (clamp && i < 0) i = 0, f = 0;
    if (clamp && i >= in - 1) i = in - 1, f = 0;
    auto weight = [](float v) { return int(std::nearbyint(v * 2048)); };
    return {std::clamp(i, 0, in - 1), std::clamp(i + 1, 0, in - 1), weight(1 - f), weight(f)};
}

// Bilinear sampling along one axis, as PyTorch's `interpolate(...,
// align_corners=False)` reads it: output index `o` of `out` reads input
// indices `i0` and `i1` (equal at the edge) of `in` with weights `w0`, `w1`.
struct Tap {
    int i0, i1;
    float w0, w1;
};

inline Tap tap(int o, int in, int out) {
    float src = static_cast<float>(in) / static_cast<float>(out) * (o + 0.5f) - 0.5f;
    if (src < 0) src = 0;
    int i0 = static_cast<int>(src);
    float w1 = src - i0;
    return {i0, i0 + (i0 < in - 1), 1 - w1, w1};
}

// One axis of a mask's way to the image: mask cells -> canvas pixels
// (x `stride`), then the letterboxed part [offset, offset + fit) of the
// canvas -> `size` image pixels, both bilinear. Each image pixel reads four
// cells, some with zero weight.
struct Reads {
    int cell[4];
    float weight[4];
};

inline std::vector<Reads> axis(int size, int fit, int offset, int cells, int stride) {
    std::vector<Reads> out(size);
    for (int o = 0; o < size; ++o) {
        Tap t = tap(o, fit, size);
        Tap a = tap(offset + t.i0, cells, cells * stride);
        Tap b = tap(offset + t.i1, cells, cells * stride);
        out[o] = {{a.i0, a.i1, b.i0, b.i1}, {t.w0 * a.w0, t.w0 * a.w1, t.w1 * b.w0, t.w1 * b.w1}};
    }
    return out;
}

// The rows (or columns) [*first, *last) whose every read is a cell in [lo, hi).
inline void inside(const std::vector<Reads>& reads, int lo, int hi, int* first, int* last) {
    auto in = [&](const Reads& r) {
        return std::all_of(r.cell, r.cell + 4, [&](int c) { return c >= lo && c < hi; });
    };
    *first = int(std::find_if(reads.begin(), reads.end(), in) - reads.begin());
    *last = *first;
    while (*last < int(reads.size()) && in(reads[*last])) ++*last;
}

inline int round_half_even(double v) { return static_cast<int>(std::nearbyint(v)); }

}  // namespace detail

class Model {
public:
    // The thresholds a decode applies.
    struct Decode {
        double conf = 0.4;          // the score a detection needs
        double iou = 0.5;           // NMS removes a box overlapping a better one of its class more
        int max_det = 300;          // detections kept at most
        int topk = 1000;            // candidates NMS sees at most
        bool multi_label = false;   // every class above `conf` per location, or its best only
    };
    // Each network output by name: float32 NCHW data, batch 1.
    using Outputs = std::map<std::string, const float*>;

    int canvas_height = 0, canvas_width = 0;
    std::vector<std::string> class_names;
    std::vector<std::string> outputs;  // the network's outputs, in order
    Decode decode_settings;            // the model's prediction settings; change them at will

    // `sidecar`: the JSON a mayaku export carries.
    explicit Model(const std::string& sidecar) {
        detail::Json s = detail::Parser(sidecar).parse();
        const detail::Json *task = s.find("task"), *kpt = s.find("keypoints"), *obb = s.find("obb");
        if ((task && task->string != "detect") || (kpt && !kpt->is_null()) || (obb && obb->boolean))
            throw std::runtime_error("this decoder runs detection and segmentation models");
        canvas_height = int(s["canvas_hw"].items[0].number);
        canvas_width = int(s["canvas_hw"].items[1].number);
        for (const auto& n : s["class_names"].items) class_names.push_back(n.string);
        for (const auto& n : s["outputs"].items) outputs.push_back(n.string);
        const detail::Json& d = s["decode"];
        for (const auto& v : d["strides"].items) strides_.push_back(int(v.number));
        reg_max_ = int(d["reg_max"].number);
        // a model saved before it had prediction settings predicts with the defaults
        if (const detail::Json* p = s.find("predict"); p && !p->is_null())
            decode_settings = {(*p)["conf"].number, (*p)["iou"].number, int((*p)["max_det"].number),
                               int((*p)["topk"].number), (*p)["multi_label"].boolean};
        if (const detail::Json* m = s.find("mask"); m && !m->is_null()) {
            mask_stride_ = int((*m)["stride"].number);
            mask_channels_ = int((*m)["channels"].number);
            coord_scale_ = float((*m)["coord_scale"].number);
            for (const auto& l : (*m)["kernel_layout"].items)
                layers_.emplace_back(int(l.items[0].number), int(l.items[1].number));
        }
    }

    bool segments() const { return mask_stride_ > 0; }

    // The network input for an 8-bit image: (1, 3, canvas_height,
    // canvas_width) RGB floats in [0, 1]. `pixels` is `height` x `width`
    // interleaved, `channels` per pixel (3, or 4 with alpha last) in RGB
    // order, or BGR when `bgr`. `letterbox` receives where the image went,
    // which `decode` needs.
    std::vector<float> input(const uint8_t* pixels, int height, int width, int channels, bool bgr,
                             Letterbox* letterbox) const {
        Letterbox& lb = *letterbox;
        lb.image_height = height, lb.image_width = width;
        lb.ratio = std::min(double(canvas_height) / height, double(canvas_width) / width);
        lb.height = detail::round_half_even(height * lb.ratio);
        lb.width = detail::round_half_even(width * lb.ratio);
        lb.top = (canvas_height - lb.height) / 2, lb.left = (canvas_width - lb.width) / 2;
        const size_t plane = size_t(canvas_height) * canvas_width;
        std::vector<float> x(3 * plane, 114 / 255.f);
        std::vector<detail::Resample> cols(lb.width);
        for (int o = 0; o < lb.width; ++o) cols[o] = detail::resample(o, width, lb.width, true);
        for (int o = 0; o < lb.height; ++o) {
            const detail::Resample r = detail::resample(o, height, lb.height, false);
            for (int c = 0; c < 3; ++c) {
                const int at = bgr ? 2 - c : c;
                auto row = [&](int y, const detail::Resample& q) {
                    const uint8_t* p = pixels + size_t(y) * width * channels + at;
                    return (p[q.i0 * channels] * q.w0 + p[q.i1 * channels] * q.w1) >> 4;
                };
                float* out = x.data() + c * plane + size_t(lb.top + o) * canvas_width + lb.left;
                for (int i = 0; i < lb.width; ++i) {
                    const int v = ((row(r.i0, cols[i]) * r.w0 >> 16) + (row(r.i1, cols[i]) * r.w1 >> 16) + 2) >> 2;
                    out[i] = float(std::clamp(v, 0, 255)) / 255.f;
                }
            }
        }
        return x;
    }

    // The detections in an image's network outputs, best first, in the
    // original image's pixels. `out` holds every name in `outputs`;
    // `letterbox` is what `input` gave.
    std::vector<Detection> decode(const Outputs& out, const Letterbox& lb) const {
        const std::vector<Candidate> kept = nms(candidates(out));
        const float r = float(lb.ratio);
        auto x = [&](float v) { return std::clamp((v - lb.left) / r, 0.f, float(lb.image_width)); };
        auto y = [&](float v) { return std::clamp((v - lb.top) / r, 0.f, float(lb.image_height)); };
        std::vector<Detection> dets;
        for (const Candidate& c : kept)
            dets.push_back({x(c.box[0]), y(c.box[1]), x(c.box[2]), y(c.box[3]),
                            1 / (1 + std::exp(-c.logit)), c.label, {}});
        if (segments() && !kept.empty()) masks(out, lb, kept, &dets);
        return dets;
    }

private:
    struct Candidate {
        float logit;
        int label, level, cell;
        float px, py;  // its cell's centre, canvas pixels
        float box[4];  // canvas pixels
    };

    std::vector<int> strides_;
    int reg_max_ = 16;
    int mask_stride_ = 0, mask_channels_ = 0;
    float coord_scale_ = 8;
    std::vector<std::pair<int, int>> layers_;  // (inputs, outputs) of each 1x1 layer

    static const float* get(const Outputs& out, const std::string& name) {
        auto it = out.find(name);
        if (it == out.end()) throw std::runtime_error("no output \"" + name + "\"");
        return it->second;
    }

    std::vector<Candidate> candidates(const Outputs& out) const {
        const Decode& d = decode_settings;
        const float floor = float(std::log(d.conf / (1 - d.conf)));  // `conf` as a logit
        const int nc = int(class_names.size());
        std::vector<Candidate> cands;
        for (size_t l = 0; l < strides_.size(); ++l) {
            const int hw = (canvas_height / strides_[l]) * (canvas_width / strides_[l]);
            const float* cls = get(out, "cls" + std::to_string(l));
            auto add = [&](int cell, int c) {
                if (cls[size_t(c) * hw + cell] > floor)
                    cands.push_back({cls[size_t(c) * hw + cell], c, int(l), cell, 0, 0, {}});
            };
            for (int cell = 0; cell < hw; ++cell) {
                if (d.multi_label) {
                    for (int c = 0; c < nc; ++c) add(cell, c);
                } else {
                    int best = 0;
                    for (int c = 1; c < nc; ++c)
                        if (cls[size_t(c) * hw + cell] > cls[size_t(best) * hw + cell]) best = c;
                    add(cell, best);
                }
            }
        }
        // the best `topk`, ties in the order found
        auto better = [](const Candidate& a, const Candidate& b) {
            return a.logit != b.logit ? a.logit > b.logit
                                      : std::tie(a.level, a.cell, a.label) < std::tie(b.level, b.cell, b.label);
        };
        const size_t k = std::min(cands.size(), size_t(d.topk));
        std::partial_sort(cands.begin(), cands.begin() + k, cands.end(), better);
        cands.resize(k);
        std::vector<const float*> bins;
        for (size_t l = 0; l < strides_.size(); ++l) bins.push_back(get(out, "box" + std::to_string(l)));
        std::vector<float> e(reg_max_);
        for (Candidate& c : cands) box(bins[c.level], &c, &e);
        return cands;
    }

    // The candidate's box: the expected distance of each side from its cell's
    // centre, over `reg_max_` bins (softmax-weighted), in strides. `e` is scratch.
    void box(const float* bins, Candidate* c, std::vector<float>* e) const {
        const int s = strides_[c->level], w = canvas_width / s, hw = (canvas_height / s) * w;
        float side[4];
        for (int k = 0; k < 4; ++k) {
            const float* b = bins + size_t(k) * reg_max_ * hw + c->cell;
            float top = b[0];
            for (int r = 1; r < reg_max_; ++r) top = std::max(top, b[size_t(r) * hw]);
            float sum = 0;
            for (int r = 0; r < reg_max_; ++r) sum += (*e)[r] = std::exp(b[size_t(r) * hw] - top);
            float mean = 0;
            for (int r = 0; r < reg_max_; ++r) mean += (*e)[r] / sum * r;
            side[k] = mean * s;
        }
        c->px = (c->cell % w + 0.5f) * s, c->py = (c->cell / w + 0.5f) * s;
        c->box[0] = c->px - side[0], c->box[1] = c->py - side[1];
        c->box[2] = c->px + side[2], c->box[3] = c->py + side[3];
    }

    // Class-wise non-maximum suppression over candidates sorted best first.
    std::vector<Candidate> nms(const std::vector<Candidate>& cands) const {
        std::vector<Candidate> kept;
        std::vector<bool> gone(cands.size());
        for (size_t i = 0; i < cands.size() && int(kept.size()) < decode_settings.max_det; ++i) {
            if (gone[i]) continue;
            const float* a = cands[i].box;
            const float area_a = (a[2] - a[0]) * (a[3] - a[1]);
            for (size_t j = i + 1; j < cands.size(); ++j) {
                if (gone[j] || cands[j].label != cands[i].label) continue;
                const float* b = cands[j].box;
                const float iw = std::max(0.f, std::min(a[2], b[2]) - std::max(a[0], b[0]));
                const float ih = std::max(0.f, std::min(a[3], b[3]) - std::max(a[1], b[1]));
                const float inter = iw * ih;
                if (inter / (area_a + (b[2] - b[0]) * (b[3] - b[1]) - inter) > decode_settings.iou)
                    gone[j] = true;
            }
            kept.push_back(cands[i]);
        }
        return kept;
    }

    // Each detection's mask: its kernels (a small per-detection network) run
    // over the mask cells its box covers, resized to the image, above 0.
    void masks(const Outputs& out, const Letterbox& lb, const std::vector<Candidate>& kept,
               std::vector<Detection>* dets) const {
        const int ms = mask_stride_, hs = canvas_height / ms, ws = canvas_width / ms;
        const float* feat = get(out, "mask");
        const auto rows = detail::axis(lb.image_height, lb.height, lb.top, hs, ms);
        const auto cols = detail::axis(lb.image_width, lb.width, lb.left, ws, ms);
        for (size_t n = 0; n < kept.size(); ++n) {
            const Candidate& c = kept[n];
            // the box's cells, at least one
            const int x0 = std::clamp(int(std::floor(c.box[0] / ms)), 0, ws - 1);
            const int y0 = std::clamp(int(std::floor(c.box[1] / ms)), 0, hs - 1);
            const int x1 = std::min(std::max(int(std::ceil(c.box[2] / ms)), x0 + 1), ws);
            const int y1 = std::min(std::max(int(std::ceil(c.box[3] / ms)), y0 + 1), hs);
            const float* ker = get(out, "ker" + std::to_string(c.level));
            const std::vector<float> logits = cells(ker, feat, c, x0, y0, x1, y1);
            Mask& m = (*dets)[n].mask;
            int r0, r1, c0, c1;
            detail::inside(rows, y0, y1, &r0, &r1);
            detail::inside(cols, x0, x1, &c0, &c1);
            m.x = c0, m.y = r0, m.width = c1 - c0, m.height = r1 - r0;
            m.data.assign(size_t(m.width) * m.height, 0);
            for (int y = r0; y < r1; ++y)
                for (int x = c0; x < c1; ++x) {
                    float v = 0;
                    for (int i = 0; i < 4; ++i)
                        for (int j = 0; j < 4; ++j)
                            v += rows[y].weight[i] * cols[x].weight[j] *
                                 logits[size_t(rows[y].cell[i] - y0) * (x1 - x0) + cols[x].cell[j] - x0];
                    m.data[size_t(y - r0) * m.width + x - c0] = v > 0;
                }
        }
    }

    // The mask logits of the cells [x0, x1) x [y0, y1), row-major: each
    // cell's centre relative to the detection's anchor and its mask features
    // (`feat`) through the detection's layers (from `ker`), ReLU between them.
    std::vector<float> cells(const float* ker, const float* feat, const Candidate& c, int x0, int y0,
                             int x1, int y1) const {
        const int s = strides_[c.level], hw = (canvas_height / s) * (canvas_width / s);
        const int hs = canvas_height / mask_stride_, ws = canvas_width / mask_stride_;
        std::vector<float> k;
        for (const auto& l : layers_)
            for (int i = 0; i < l.first * l.second + l.second; ++i) k.push_back(ker[k.size() * hw + c.cell]);
        const float scale = coord_scale_ * s;
        std::vector<float> out, x, y;
        for (int i = y0; i < y1; ++i)
            for (int j = x0; j < x1; ++j) {
                x = {((j + 0.5f) * mask_stride_ - c.px) / scale, ((i + 0.5f) * mask_stride_ - c.py) / scale};
                for (int f = 0; f < mask_channels_; ++f) x.push_back(feat[(size_t(f) * hs + i) * ws + j]);
                size_t o = 0;
                for (size_t l = 0; l < layers_.size(); ++l) {
                    const int cin = layers_[l].first, cout = layers_[l].second;
                    y.assign(k.begin() + o + cin * cout, k.begin() + o + cin * cout + cout);
                    for (int co = 0; co < cout; ++co)
                        for (int ci = 0; ci < cin; ++ci) y[co] += k[o + size_t(co) * cin + ci] * x[ci];
                    if (l + 1 < layers_.size())
                        for (float& v : y) v = std::max(v, 0.f);
                    o += size_t(cin) * cout + cout;
                    std::swap(x, y);
                }
                out.push_back(x[0]);
            }
        return out;
    }
};

}  // namespace mayaku

#endif  // MAYAKU_H_
