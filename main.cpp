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

    QED::IANNVS::Set_Track(Track);
    QED::IANNVS::Set_mt19937(gen);

    QED::IANNVS::Populate(25);

    //while (!NNV.Visualize(true)) { }
    for (unsigned i = 0; i < 125; ++i) {
        QED::IANNVS::ContinuousSimulation(5u, 4u);
        std::cout << "Generation " << i << " | Last Score " << QED::IANNVS::Trackers[0].LastScore << " | Best Score " << QED::IANNVS::Trackers[0].BestScore << std::endl;
    }

    return 0;
}