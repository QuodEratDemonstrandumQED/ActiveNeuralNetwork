#ifndef QED_IANNV
#define QED_IANNV

#include "raylib.h"
#include "ImprovedActiveNeuralNetwork.hpp"


namespace QED::rlUtils {
    #include "rlgl.h"
    namespace {
        static inline Vector2 EvalQuadCurve(Vector2 p0, Vector2 p1, Vector2 p2, float t) {
            float u = 1.0f - t;
            float tt = t * t;
            float uu = u * u;

            return {
                uu * p0.x + 2.0f * u * t * p1.x + tt * p2.x,
                uu * p0.y + 2.0f * u * t * p1.y + tt * p2.y
            };
        }
    }
    inline void DrawLineGradient(Vector2 startPos, Vector2 endPos, Color startColour, Color endColour) {
        rlBegin(RL_LINES);
            rlColor4ub(startColour.r, startColour.g, startColour.b, startColour.a);
            rlVertex2f(startPos.x, startPos.y);
            rlColor4ub(endColour.r, endColour.g, endColour.b, endColour.a);
            rlVertex2f(endPos.x, endPos.y);
        rlEnd();
    }
    inline void DrawCurveGradient(Vector2 startPos, Vector2 endPos, Vector2 controlPos, Color startColour, Color endColour) {
        static unsigned segments = 20u;

        rlBegin(RL_LINES);
            for (int i = 0; i < segments; ++i) {
                float t1 = ((float) i) / ((float) segments);
                float t2 = ((float) i + 1) / ((float) segments);
                Vector2 p1 = EvalQuadCurve(startPos, controlPos, endPos, t1);
                Vector2 p2 = EvalQuadCurve(startPos, controlPos, endPos, t2);
                Color c1 = ColorLerp(startColour, endColour, t1);
                Color c2 = ColorLerp(startColour, endColour, t2);
                rlColor4ub(c1.r, c1.g, c1.b, c1.a);
                rlVertex2f(p1.x, p1.y);
                rlColor4ub(c2.r, c2.g, c2.b, c2.a);
                rlVertex2f(p2.x, p2.y);
            }
        rlEnd();
    }
}


namespace QED::IANNV {
    class NeuralNetworkVisualizer {
        IANN::NeuralNetwork* NN;
    public:
        NeuralNetworkVisualizer(IANN::NeuralNetwork* nn) : NN(nn) {
            SetExitKey(0);
            InitWindow(1920, 1080, "Ian (IANN) Visualizer Applet");
        }
        bool Visualize(bool upd) {
            if (WindowShouldClose()) return true;
            BeginDrawing();
                ClearBackground({0, 0, 0, 255});
                static int centreX = 1920/2,
                           centreY = 1080/2;

                // Setting positions
                static std::vector<Vector2> InputPoints;
                static std::vector<Vector2> HiddenPoints;
                static std::vector<Vector2> OutputPoints;
                if (upd) {
                    InputPoints = {};
                    HiddenPoints = {};
                    OutputPoints = {};
                }
                InputPoints.reserve(NN->Input.size());
                if (NN->Input.size() == 1)                       InputPoints.emplace_back(centreX * 0.25f,  centreY);
                else for (int i = 0; i < NN->Input.size(); ++i)  InputPoints.emplace_back(centreX * 0.25f,  centreY * (0.1f + (1.8f * i) / (NN->Input.size() - 1)));
                if (NN->Hidden.size() == 1)                      HiddenPoints.emplace_back(centreX,         centreY);
                else for (int i = 0; i < NN->Hidden.size(); ++i) HiddenPoints.emplace_back(centreX,         centreY * (0.1f + (1.8f * i) / (NN->Hidden.size() - 1)));
                if (NN->Output.size() == 1)                      OutputPoints.emplace_back(centreX * 1.75f, centreY);
                else for (int i = 0; i < NN->Output.size(); ++i) OutputPoints.emplace_back(centreX * 1.75f, centreY * (0.1f + (1.8f * i) / (NN->Output.size() - 1)));

                // Drawing Axons
                for (int i = 0; i < NN->Input.size(); ++i)
                    for (IANN::Telodendron& t : NN->Input[i]->AxonComponent.Telodendria)
                        rlUtils::DrawLineGradient(InputPoints[i], HiddenPoints[t.Target->INDEX], {0, 255, 0, 255}, {255, 0, 255, 255});
                for (int i = 0; i < NN->Hidden.size(); ++i)
                    for (IANN::Telodendron& t : NN->Hidden[i]->AxonComponent.Telodendria)
                        t.Target->Type==IANN::HiddenNeuron
                          ? rlUtils::DrawCurveGradient(HiddenPoints[i], HiddenPoints[t.Target->INDEX], {centreX * ((i + t.Target->INDEX) % 2 == 0 ? 1.0f - 0.5f * std::abs(HiddenPoints[i].y - HiddenPoints[t.Target->INDEX].y) / centreY : 1.0f + 0.5f * std::abs(HiddenPoints[i].y - HiddenPoints[t.Target->INDEX].y) / centreY), (HiddenPoints[i].y + HiddenPoints[t.Target->INDEX].y) / 2.0f}, {0, 255, 0, 255}, {255, 0, 255, 255})
                          : rlUtils::DrawLineGradient(HiddenPoints[i], OutputPoints[t.Target->INDEX], {0, 255, 0, 255}, {255, 0, 255, 255});

                // Drawing Neurons
                for (int i = 0; i < NN->Input.size(); ++i)  DrawCircle(InputPoints[i].x,  InputPoints[i].y,  10, {255, 255, 255, 255});
                for (int i = 0; i < NN->Hidden.size(); ++i) DrawCircle(HiddenPoints[i].x, HiddenPoints[i].y, 10, {255, 255, 255, 255});
                for (int i = 0; i < NN->Output.size(); ++i) DrawCircle(OutputPoints[i].x, OutputPoints[i].y, 10, {255, 255, 255, 255});
            EndDrawing();
            return false;
        }
    };
}

#endif