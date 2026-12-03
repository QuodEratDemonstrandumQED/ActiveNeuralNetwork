#include <random>
#include <filesystem>
#include <vector>

#include "IANN Visualizer.hpp"
#include "IANN Vehicle Simulator.hpp"

int main() {
    std::random_device rd;
    std::mt19937 gen(rd());
    QED::IANN::NeuralNetwork NN = QED::IANN::NeuralNetwork(36u, 64u, 4u, gen);

    NN.Step();

    NN.Evolve(1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, gen);

    QED::IANN::NeuralNetwork NN2 = QED::IANN::NeuralNetwork(NN);

    NN2.Evolve(1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, gen);

    QED::IANNV::NeuralNetworkVisualizer NNV = QED::IANNV::NeuralNetworkVisualizer(&NN);

    std::vector<QED::IANNVS::SegDecoder::Segment> Segments;
    std::filesystem::path path = std::filesystem::current_path() / "Road Segments";
    for (const auto& e : std::filesystem::directory_iterator(path))
        if (e.is_regular_file())
            Segments.emplace_back(e.path().string());
    QED::IANNVS::SegDecoder::Track Track = QED::IANNVS::SegDecoder::Track(Segments);

    while (!NNV.Visualize(false)) { }

    return 0;
}