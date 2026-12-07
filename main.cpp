#include <random>
#include <filesystem>
#include <vector>

//#include "IANN Visualizer.hpp"
#include "IANN Vehicle Simulator.hpp"

int main() {
    std::random_device rd;
    std::mt19937 gen(rd());

    std::vector<QED::IANNVS::SegDecoder::Segment> Segments;
    std::filesystem::path path = std::filesystem::current_path() / "Road Segments";
    for (const auto& e : std::filesystem::directory_iterator(path))
        if (e.is_regular_file())
            Segments.emplace_back(e.path().string());
    QED::IANNVS::SegDecoder::Track Track = QED::IANNVS::SegDecoder::Track(Segments);

    QED::IANNVS::Set_Track(Track);
    QED::IANNVS::Set_mt19937(gen);

    QED::IANNVS::Populate(1u);
    QED::IANNVS::Repopulate(2499u);

    //while (!NNV.Visualize(true)) { }

    QED::IANNVS::V::Init(30u);
    for (unsigned i = 0; i < 500; ++i) {
        bool b = QED::IANNVS::ContinuousSimulation(10u, 249u, 5u, i);
        std::cout << "Generation " << i + 1 << " | Last Score " << QED::IANNVS::Trackers[0].LastScore << " | Best Score " << QED::IANNVS::Trackers[0].BestScore << std::endl;
        if (b) break;
    }

    return 0;
}