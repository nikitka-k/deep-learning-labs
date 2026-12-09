#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// Вход P6 PPM без комментариев, RGB, максимум 255.
struct Image {
    int width;
    int height;
    std::vector<std::uint8_t> rgb;
};

Image read_ppm(const char* filename) {
    std::ifstream stream(filename, std::ios::binary);
    Image image{};
    std::string magic;
    int maximum = 0;
    stream >> magic >> image.width >> image.height >> maximum;
    if (magic != "P6" || maximum != 255 || image.width <= 0 || image.height <= 0 ||
        image.width > 8192 || image.height > 8192 || stream.get() != '\n') {
        throw std::runtime_error("Ожидается P6 PPM с RGB 8 бит");
    }
    image.rgb.resize(static_cast<std::size_t>(image.width) * image.height * 3);
    stream.read(reinterpret_cast<char*>(image.rgb.data()), image.rgb.size());
    if (!stream) {
        throw std::runtime_error("Не удалось прочитать все пиксели");
    }
    return image;
}

float bilinear(const Image& image, float x, float y, int channel) {
    x = std::clamp(x, 0.0f, float(image.width - 1));
    y = std::clamp(y, 0.0f, float(image.height - 1));
    int x0 = int(x);
    int y0 = int(y);
    int x1 = std::min(x0 + 1, image.width - 1);
    int y1 = std::min(y0 + 1, image.height - 1);
    auto pixel = [&](int px, int py) { return image.rgb[(py * image.width + px) * 3 + channel]; };
    float top = std::lerp(float(pixel(x0,y0)), float(pixel(x1,y0)), x-x0);
    float bottom = std::lerp(float(pixel(x0,y1)), float(pixel(x1,y1)), x-x0);
    return std::round(std::lerp(top, bottom, y-y0)) / 255.0f;
}

struct Box {
    float x1, y1, x2, y2, score;
    int category;
};

float iou(const Box& a, const Box& b) {
    float width = std::max(0.0f, std::min(a.x2,b.x2)-std::max(a.x1,b.x1));
    float height = std::max(0.0f, std::min(a.y2,b.y2)-std::max(a.y1,b.y1));
    float intersection = width*height;
    float area_a = (a.x2-a.x1)*(a.y2-a.y1);
    float area_b = (b.x2-b.x1)*(b.y2-b.y1);
    return intersection / std::max(area_a + area_b - intersection, 1e-8f);
}

std::vector<Box> detect(Ort::Session& session, const Image& image) {
    constexpr int size = 416;
    constexpr int classes = 80;
    float ratio = std::min(float(size)/image.width, float(size)/image.height);
    int width = int(std::round(image.width*ratio));
    int height = int(std::round(image.height*ratio));
    int left = (size-width)/2;
    int top = (size-height)/2;
    std::vector<float> input(3*size*size, 114.0f/255);
    for (int c=0; c<3; ++c) {
        for (int y=0; y<height; ++y) {
            for (int x=0; x<width; ++x) {
                float px = (x+0.5f)*image.width/width-0.5f;
                float py = (y+0.5f)*image.height/height-0.5f;
                input[(c*size+y+top)*size+x+left] = bilinear(image,px,py,c);
            }
        }
    }

    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::array<int64_t,4> shape{1,3,size,size};
    auto tensor = Ort::Value::CreateTensor<float>(memory,input.data(),input.size(),shape.data(),shape.size());
    Ort::AllocatorWithDefaultOptions allocator;
    auto input_name = session.GetInputNameAllocated(0, allocator);
    auto output_name = session.GetOutputNameAllocated(0, allocator);
    const char* inputs[]{input_name.get()};
    const char* outputs[]{output_name.get()};
    auto result = session.Run(Ort::RunOptions{nullptr},inputs,&tensor,1,outputs,1);
    auto dimensions = result[0].GetTensorTypeAndShapeInfo().GetShape();
    if (dimensions.size()!=3 || dimensions[0]!=1 || dimensions[1]!=4+classes || dimensions[2]<=0) {
        throw std::runtime_error("Ожидается выход YOLO11 Detect [1, 84, N]");
    }
    const float* values = result[0].GetTensorData<float>();
    int count = int(dimensions[2]);
    std::vector<Box> candidates;
    for (int i=0; i<count; ++i) {
        int category = 0;
        float score = values[4*count+i];
        for (int c=1; c<classes; ++c) {
            float candidate_score = values[(4+c)*count+i];
            if (candidate_score > score) {
                score = candidate_score;
                category = c;
            }
        }
        if (score >= 0.25f) {
            float cx=values[i], cy=values[count+i];
            float bw=values[2*count+i], bh=values[3*count+i];
            candidates.push_back({cx-bw/2,cy-bh/2,cx+bw/2,cy+bh/2,score,category});
        }
    }

    std::sort(candidates.begin(),candidates.end(),[](const Box& a,const Box& b){return a.score>b.score;});
    std::vector<Box> detected;
    for (const Box& candidate : candidates) {
        bool suppressed = std::any_of(detected.begin(),detected.end(),[&](const Box& box) {
            return candidate.category==box.category && iou(candidate,box)>0.70f;
        });
        if (!suppressed) {
            detected.push_back(candidate);
        }
        if (detected.size()==100) {
            break;
        }
    }
    for (Box& box : detected) {
        box.x1=std::clamp((box.x1-left)/ratio,0.0f,float(image.width));
        box.x2=std::clamp((box.x2-left)/ratio,0.0f,float(image.width));
        box.y1=std::clamp((box.y1-top)/ratio,0.0f,float(image.height));
        box.y2=std::clamp((box.y2-top)/ratio,0.0f,float(image.height));
    }
    return detected;
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Запуск: ./yolo_cpp <модель.onnx> <кадр.ppm>\n";
        return 2;
    }
    try {
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "yolo");
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(4);
        Ort::Session session(env,argv[1],options);
        const auto detected=detect(session,read_ppm(argv[2]));
        std::cout << "class_id,confidence,x1,y1,x2,y2\n" << std::fixed << std::setprecision(5);
        for (const Box& box : detected) {
            std::cout << box.category << ',' << box.score << ',' << box.x1 << ',' << box.y1
                      << ',' << box.x2 << ',' << box.y2 << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
