#ifndef QED_IANNV
#define QED_IANNV

#include "raylib.h"
#include "ImprovedActiveNeuralNetwork.hpp"


namespace QED::IANNV {
    class NeuralNetworkVisualizer {
        IANN::NeuralNetwork* NN;
    public:
        NeuralNetworkVisualizer(IANN::NeuralNetwork* nn) : NN(nn) {
            SetExitKey(0);
            InitWindow(500, 500, "Ian (IANN) Visualizer Applet");
        }
        bool Visualize() {
            if (WindowShouldClose()) return true;
            BeginDrawing();
                ClearBackground({0, 0, 0, 255});
                static int centreX = 250,
                           centreY = 250;
                if (NN->Input.size() != 1)  for (int i = 0; i < NN->Input.size(); ++i)  DrawCircle(centreX * 0.25f, centreY * (0.1f + (1.8f * i) / (NN->Input.size() - 1)),  10, {255, 255, 255, 255});
                else DrawCircle(centreX * 0.25f, centreY, 10, {255, 255, 255, 255});
                if (NN->Hidden.size() != 1) for (int i = 0; i < NN->Hidden.size(); ++i) DrawCircle(centreX, centreY * (0.1f + (1.8f * i) / (NN->Hidden.size() - 1)), 10, {255, 255, 255, 255});
                else DrawCircle(centreX, centreY, 10, {255, 255, 255, 255});
                if (NN->Output.size() != 1) for (int i = 0; i < NN->Output.size(); ++i) DrawCircle(centreX * 1.75f, centreY * (0.1f + (1.8f * i) / (NN->Output.size() - 1)), 10, {255, 255, 255, 255});
                else DrawCircle(centreX * 1.75f, centreY, 10, {255, 255, 255, 255});
            EndDrawing();
            return false;
        }
    };
}

#endif