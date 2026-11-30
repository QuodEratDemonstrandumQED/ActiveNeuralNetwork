#include <random>

#include "ImprovedActiveNeuralNetwork.hpp"

int main() {
    std::random_device rd;
    std::mt19937 gen(rd());
    QED::IANN::NeuralNetwork NN = QED::IANN::NeuralNetwork(2, 20, 2, gen);

    NN.Step();

    return 0;
}