// Runs deploy/cpp/mayaku.h on a case `test_decoders.py` wrote to a folder:
// sidecar.json, image.bin (height x width x 3 BGR, size in image.txt) and
// one <output>.bin of float32 per network output. Writes the
// network input (input.bin) and result.json.
#include <cstdio>
#include <fstream>
#include <iterator>
#include <sstream>

#include "mayaku.h"

static std::string slurp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

int main(int, char** argv) {
    const std::string dir = std::string(argv[1]) + "/";
    mayaku::Model model(slurp(dir + "sidecar.json"));
    int h, w;
    std::istringstream(slurp(dir + "image.txt")) >> h >> w;
    const std::string image = slurp(dir + "image.bin");
    mayaku::Letterbox lb;
    const std::vector<float> x =
        model.input(reinterpret_cast<const uint8_t*>(image.data()), h, w, 3, true, &lb);
    std::ofstream(dir + "input.bin", std::ios::binary)
        .write(reinterpret_cast<const char*>(x.data()), std::streamsize(x.size() * sizeof(float)));

    std::map<std::string, std::string> bytes;
    std::map<std::string, const float*> outputs;
    for (const std::string& name : model.outputs) {
        bytes[name] = slurp(dir + name + ".bin");
        outputs[name] = reinterpret_cast<const float*>(bytes[name].data());
    }
    FILE* f = std::fopen((dir + "result.json").c_str(), "w");
    std::fprintf(f, "{\"letterbox\": [%.17g, %d, %d, %d, %d], \"detections\": [", lb.ratio, lb.left,
                 lb.top, lb.width, lb.height);
    const char* sep = "";
    for (const mayaku::Detection& d : model.decode(outputs, lb)) {
        std::string bits;
        for (uint8_t v : d.mask.data) bits += char('0' + v);
        std::fprintf(f, "%s[%.9g, %.9g, %.9g, %.9g, %.9g, %d, %d, %d, %d, %d, \"%s\"]", sep, d.x1,
                     d.y1, d.x2, d.y2, d.score, d.label, d.mask.x, d.mask.y, d.mask.width,
                     d.mask.height, bits.c_str());
        sep = ", ";
    }
    std::fprintf(f, "]}\n");
    std::fclose(f);
}
