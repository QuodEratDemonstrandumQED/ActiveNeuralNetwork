#include <random>

#include "IANN Visualizer.hpp"
#include "IANN Vehicle Simulator.hpp"

int main() {
    QED::IANNVS::SegDecoder::Segment s = QED::IANNVS::SegDecoder::Segment("Road Segments/Zig-Zag.seg");
    std::random_device rd;
    std::mt19937 gen(rd());
    QED::IANN::NeuralNetwork NN = QED::IANN::NeuralNetwork(2u, 20u, 2u, gen);

    NN.Step();

    NN.Evolve(1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, gen);

    QED::IANN::NeuralNetwork NN2 = QED::IANN::NeuralNetwork(NN);

    NN2.Evolve(1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, gen);

    QED::IANNV::NeuralNetworkVisualizer NNV = QED::IANNV::NeuralNetworkVisualizer(&NN);
    while (!NNV.Visualize(false)) { }

    return 0;
}