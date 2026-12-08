#ifndef QED_IANNVS
#define QED_IANNVS

#include <vector>
#include <algorithm>
#include <string>
#include <fstream>
#include <stdexcept>
#include <format>
#include <unordered_map>
#include <utility>
#include <numbers>
#include <cmath>
#include <chrono>
#include <thread>
#include <omp.h>

#include "ImprovedActiveNeuralNetwork.hpp"

namespace QED::IANNVS {
    namespace SegDecoder {
        constexpr unsigned SEGVER = 1u;
        constexpr unsigned SUPMIN = 1u;
        constexpr unsigned SEGW   = 7u;
        constexpr unsigned SEGH   = 7u;
        struct Vector2 {
            float x, y;
        };
        struct Wall {
            Vector2 A, B;
        };
        enum segsec { Intermediate, Version, Identifier, Layout, Connections };
        struct Segment {
            std::string Name;
            std::string Description;
            int Difficulty;
            std::vector<Wall> Walls;
            Segment() { }
            Segment(std::string fpath) {
                static std::unordered_map<char, segsec> ssmap = {
                    {'V', Version},
                    {'N', Identifier},
                    {'L', Layout},
                    {'C', Connections}
                };
                std::ifstream file(fpath, std::ios::in);
                if (!file.is_open()) throw std::logic_error(std::format("Unable to open file: {0}", fpath));
                segsec ss = Intermediate;
                std::string line;
                std::vector<std::pair<char, Vector2>> Points;
                int cline = -1;
                while (std::getline(file, line)) {
                    if (line == "") continue;
                    unsigned i = 0;
                    char c = line[i];
                    switch (c) {
                        case '!':
                            c = line[++i];
                            if (i != line.size() - 1) {
                                if (line[i + 1] == '~' && ssmap[c] == ss) {
                                    ss = Intermediate;
                                    if (i != line.size() - 2)
                                        throw std::logic_error(std::format("Unexpected symbol following segsec change: {0} ({1})", line[i + 2], fpath));
                                    continue;
                                }
                                if (ssmap[c] != ss) throw std::logic_error(std::format("Attempted to clear the wrong segsec. ({0})", fpath));
                                throw std::logic_error(std::format("Unexpected symbol following segsec change: {0} ({1})", line[i + 1], fpath));
                            }
                            if (ss != Intermediate) throw std::logic_error(std::format("Attempted to set new segsec without clearing the last segsec. ({0})", fpath));
                            ss = ssmap[c];
                            continue;
                        case '.': {
                            ++i;
                            if (ss == Version && line.substr(i, 4) == "seg?" && ss == Version) {
                                int v = std::stoi(line.substr(i+4, line.size() - (i + 4)));
                                if (v >= SUPMIN) continue;
                                throw std::logic_error(std::format("Unsupported seg file version. Minimum supported is {0} and file is {1} ({2})", SUPMIN, v, fpath));
                            }
                            if (ss != Identifier) throw std::logic_error(std::format("Unexpected period (.) while outside of !V and !N. ({0})", fpath));
                            std::string lss = line.substr(i, 5);
                            if (lss == "name?")
                                { Name = line.substr(i+5, line.size() - (i + 5)); continue; }
                            if (lss == "desc?")
                                { Description = line.substr(i+5, line.size() - (i + 5)); continue; }
                            if (lss == "difc?")
                                { Difficulty = std::stoi(line.substr(i+5, line.size() - (i + 5))); continue; }
                            throw std::logic_error(std::format("Unexpected symbol in seg file following period (.): {0} ({1})", line[i], fpath));
                        } case '|':
                            if (ss != Layout) break;
                            ++cline;
                            c = line[++i];
                            for (int x = 0; c != '|'; c = line[++i], ++x) {
                                static const std::string skip = "# ";
                                if (skip.contains(c)) continue;
                                Points.push_back({c, {(float) x, (float) cline}});
                            }
                            continue;
                        default:
                            if (ss != Connections) break;
                            if (line.substr(1, 2) == "..") {
                                if (line.size() > 4) throw std::logic_error(std::format("Unexpected symbol in seg file: {0} ({1})", line[4], fpath));
                                char a = line[0], b = line[3];
                                auto it_a = std::find_if(Points.begin(), Points.end(), [a](std::pair<char, Vector2> p) {
                                    return p.first == a;
                                });
                                auto it_b = std::find_if(Points.begin(), Points.end(), [b](std::pair<char, Vector2> p) {
                                    return p.first == b;
                                });
                                Walls.emplace_back(it_a->second, it_b->second);
                                continue;
                            }
                    }
                    throw std::logic_error(std::format("Unexpected symbol in seg file: {0} ({1})", c, fpath));
                }
                if (ss != Intermediate) std::cerr << "Warning: seg file ended with unfinished secseg. (" << fpath << ")";
                Walls.push_back({{0.0f, 0.0f}, {0.0f, 7.0f}});
                Walls.push_back({{7.0f, 0.0f}, {7.0f, 7.0f}});
            }
            friend std::ostream& operator<<(std::ostream& os, const Segment& seg) {
                for (const Wall& w : seg.Walls) os << "(" << w.A.x << ", " << w.A.y << "), (" << w.B.x << ", " << w.B.y << ")\n";
                return os;
            }
        };
        struct Track {
            std::vector<Segment> SegmentCollection;
            std::vector<Segment> Segments;
            Track(std::vector<Segment>& SC) : SegmentCollection(SC) { for (Segment& s : SegmentCollection) std::cout << s << std::endl; }
            Track() { }
            void push_back(Segment s) {
                Segments.push_back(s);
            }
            void CheckGeneration(unsigned curpos, std::mt19937& gen) {
                static std::uniform_int_distribution<unsigned> dist(0u, SegmentCollection.size() - 1u);
                if (Segments.size() < (curpos + 3) % 5u + 5u) {
                    #pragma omp critical
                    while (Segments.size() < (curpos + 3) % 5u + 5u) push_back(SegmentCollection[dist(gen)]);
                }
            }
            void Reset() {
                Segments.resize(0u);
            }
        };
    }
    namespace V {
        namespace {
            namespace rl {
                #include "raylib.h"
            }
            unsigned sMult;
            bool init;
        }
        void Init(unsigned smult) {
            sMult = smult;
            init = true;
            rl::SetExitKey(0);
            rl::InitWindow(sMult * 7u, sMult * 28u, "Ian (IANN) Vehicle Simulator Visualiser");
            while (!rl::WindowShouldClose()) {
                if (rl::IsKeyDown(rl::KEY_SPACE)) break;
                rl::BeginDrawing();
                    rl::ClearBackground({0, 0, 0, 255});
                rl::EndDrawing();
            }
        }
        void DrawSegment(SegDecoder::Segment& s, SegDecoder::Vector2 p, unsigned sp) {
            static unsigned hh = sMult * 14u;
            rl::DrawLine(0, hh - sMult * (sp * 7.0f - p.y), sMult * 7.0f, hh - sMult * (sp * 7.0f - p.y), {127, 127, 127, 255});
            for (SegDecoder::Wall w : s.Walls) rl::DrawLine(sMult * w.A.x, hh - sMult * (w.A.y - p.y + sp * 7.0f), sMult * w.B.x, hh - sMult * (w.B.y - p.y + sp * 7.0f), {0, 255, 255, 255});
        }
        bool Spectate(SegDecoder::Track& t, std::pair<float, std::vector<SegDecoder::Vector2>>& tracking, float speed) {
            if (!init) return false;
            for (SegDecoder::Vector2& pos : tracking.second) {
                if (rl::WindowShouldClose()) return true;
                rl::BeginDrawing();
                    rl::ClearBackground({0, 0, 0, 255});
                    for (unsigned i = 0; i < t.Segments.size(); ++i) DrawSegment(t.Segments[i], pos, i);
                    rl::DrawCircle(pos.x * sMult, sMult * 14u, sMult / 5.0f, {255, 0, 0, 255});
                rl::EndDrawing();
                std::this_thread::sleep_for(std::chrono::milliseconds((int) (speed * 100.0f)));
            }
            return false;
        }
    }
    namespace {
        float mys = 0.2f,
              wgt = 0.2f,
              lrt = 0.2f,
              ext = 0.2f,
              sni = 0.2f,
              con = 0.1f;
        std::mt19937 gen;
        SegDecoder::Track Track;
        struct IANN_Tracker {
            IANN::NeuralNetwork* NN;
            float BestScore, LastScore;           // The best score and latest score achieved by this Neural Network.
            unsigned Age;                         // The amount of generations this Neural Network has survived for.
            unsigned Legacy;                      // The highest placement this Neural Network has acheived.
            IANN_Tracker(IANN::NeuralNetwork* nn) : NN(nn), BestScore(0), LastScore(0), Age(0), Legacy(0) { }
            IANN_Tracker(const IANN_Tracker& tgtcpy) : BestScore(0), LastScore(0), Age(0), Legacy(0) {
                NN = new IANN::NeuralNetwork(*tgtcpy.NN);
                NN->Evolve(mys, wgt, lrt, ext, sni, con, gen);
            }
            IANN_Tracker() : NN(nullptr), BestScore(0.0f), LastScore(0.0f), Age(0u), Legacy(0u) { }
            IANN_Tracker(IANN_Tracker&& tgtmv) noexcept : NN(tgtmv.NN), BestScore(tgtmv.BestScore), LastScore(tgtmv.LastScore), Age(tgtmv.Age), Legacy(tgtmv.Legacy) {
                tgtmv.NN = nullptr;
            }
            ~IANN_Tracker() {
                delete NN;
            }
            IANN_Tracker& operator=(const IANN_Tracker& tgtas) noexcept {
                if (this != &tgtas) {
                    delete NN;
                    NN = new IANN::NeuralNetwork(*tgtas.NN);
                    BestScore = tgtas.BestScore;
                    LastScore = tgtas.LastScore;
                    Age = tgtas.Age;
                    Legacy = tgtas.Legacy;
                }
                return *this;
            }
            IANN_Tracker& operator=(IANN_Tracker&& tgtas) noexcept {
                if (this != &tgtas) {
                    delete NN;
                    NN = tgtas.NN;
                    BestScore = tgtas.BestScore;
                    LastScore = tgtas.LastScore;
                    Age = tgtas.Age;
                    Legacy = tgtas.Legacy;
                    tgtas.NN = nullptr;
                }
                return *this;
            }
            void SetNewScore(float score) {
                LastScore = score;
                if (score > BestScore) BestScore = score;
                ++Age;
            }
        };
        std::vector<IANN_Tracker> Trackers;
        void NaturalSelection(unsigned top) {
            std::sort(Trackers.begin(), Trackers.end(), [](const IANN_Tracker& a, const IANN_Tracker& b) {
                return a.LastScore > b.LastScore || (a.LastScore == b.LastScore && a.Legacy < b.Legacy);
            });
            Trackers.resize(top);
        }
        void Repopulate(unsigned ChildCount) {
            unsigned InitialSize = Trackers.size();
            for (unsigned i = 0; i < InitialSize; ++i) for (unsigned j = 0; j < ChildCount; ++j) Trackers.emplace_back(Trackers[i]);
        }
        void Populate(unsigned Amount) {
            Trackers.reserve(Amount);
            for (unsigned i = 0; i < Amount; ++i) {
                Trackers.push_back(IANN_Tracker(new IANN::NeuralNetwork(36, 64, 4, gen)));
            }
        }
        float Singlecast(SegDecoder::Vector2 Position, SegDecoder::Vector2 Direction, SegDecoder::Wall& Wall, unsigned WallOffset) {
            SegDecoder::Vector2 a = {Wall.A.x - Position.x, Wall.A.y + WallOffset - Position.y};
            SegDecoder::Vector2 d = {Wall.B.x - Wall.A.x, Wall.B.y - Wall.A.y};
            if ((Direction.x == 0 && Direction.y == 0) || (d.x == 0 && d.y == 0)) return -1;

            float q = (a.x * Direction.y - a.y * Direction.x) / (d.y * Direction.x - d.x * Direction.y);
            if (q < 0 || q > 1) return -1.0f;
            float w;
            if (Direction.x != 0) w = (a.x + q * d.x) / Direction.x;
            else w = (a.y + q * d.y) / Direction.y;
            if (w < 0) return -1.0f;
            return w;
        }
        float Raycast(SegDecoder::Vector2 Position, SegDecoder::Vector2 Direction, SegDecoder::Track& Track) {
            float Shortest = 14.0f;
            for (unsigned i = 0; i < Track.Segments.size(); ++i) {
                SegDecoder::Segment& s = Track.Segments[i];
                for (SegDecoder::Wall& w : s.Walls) {
                    float d = Singlecast(Position, Direction, w, 7u * i);
                    if (d != -1 && d < Shortest) Shortest = d;
                }
            }
            return Shortest;
        }
        bool Hitcast(SegDecoder::Vector2 Position, SegDecoder::Vector2 Direction, SegDecoder::Track& Track) {
            float d = Raycast(Position, Direction, Track);
            if (d > 1.0f) return false;
            return true;
        }
        std::vector<float> Circlecast(SegDecoder::Vector2 Position, float Direction, SegDecoder::Track& Track) {
            std::vector<float> ret;
            ret.reserve(36u);
            for (float d = Direction, i = 0; i < 36.0f; ++i, d = std::fmod(d + std::numbers::pi / 18.0f, 2.0f * std::numbers::pi)) {
                ret.push_back(14.0f/Raycast(Position, {std::cos(d), std::sin(d)}, Track));
            }
            return ret;
        }
        float SumOutput(std::vector<IANN::Signal*>& Signals) {
            float sum = 0.0f;
            for (IANN::Signal*& s : Signals) {
                sum += s->Weight;
                delete s;
            }
            Signals.clear();
            return sum;
        }
        unsigned murderstotal = 0u;
        unsigned murders = 0u;
        std::tuple<float, std::vector<SegDecoder::Vector2>, float> SimulateSingle(IANN_Tracker& t) {
            SegDecoder::Vector2 Position = {3.5f, 0.0f};
            float Direction = std::numbers::pi / 2.0f;
            SegDecoder::Vector2 Velocity = {0.0f, 0.0f};
            float TotalTime = 0.0f;
            float timestep = t.NN->TimestepDuration;
            std::vector<SegDecoder::Vector2> PositionTracking;
            while (true) {
                Track.CheckGeneration(std::max(((int) Position.y) / 8, 0), gen);
                t.NN->AddInputs(Circlecast(Position, Direction, Track));
                float time;
                try {
                    time = t.NN->Step() / 10.0f;
                } catch (std::logic_error& err) {
                    ++murders;
                    break;
                }
                TotalTime += time;
                std::vector<std::vector<IANN::Signal*>>& Output = t.NN->SM.Outgoing;
                std::vector<float> Outsum;
                for (std::vector<IANN::Signal*>& sv : Output) Outsum.push_back(SumOutput(sv));
                Direction += Outsum[2] - Outsum[3];
                Velocity.x += 0.25f * (Outsum[0] - Outsum[1]) * std::cos(Direction);
                Velocity.y += 0.25f * (Outsum[0] - Outsum[1]) * std::sin(Direction);
                if (Hitcast(Position, {Velocity.x * time, Velocity.y * time}, Track)) break;
                Position.x += Velocity.x * time;
                Position.y += Velocity.y * time;
                Velocity.x *= std::pow(0.99f, time);
                Velocity.y *= std::pow(0.99f, time);
                PositionTracking.push_back(Position);
                if (Position.x < 0.0f || Position.x > 7.0f) break;
                if (TotalTime >= 30.0f) { TotalTime += 10.0f; break; }
            }
            t.SetNewScore(Position.y += TotalTime);
            return std::make_tuple(Position.y, PositionTracking, timestep);
        }
        struct retdata {
            bool quit;
            float best, average, worst;
        };
        retdata Simulate(bool Spectate) {
            Track.Reset();
            Track.CheckGeneration(0, gen);
            std::pair<float, std::vector<SegDecoder::Vector2>> BestTracker = {0.0f, {}};
            float tm = 0.0f;
            float worstscore = 0.0f;
            float totalscore = 0.0f;
            #pragma omp parallel for
            for (IANN_Tracker& t : Trackers) {
                std::tuple<float, std::vector<SegDecoder::Vector2>, float> temp = SimulateSingle(t);
                #pragma omp critical
                {
                    if (std::get<0>(temp) < worstscore) worstscore = std::get<0>(temp);
                    totalscore += std::get<0>(temp);
                    if (std::get<0>(temp) >= BestTracker.first) {
                        BestTracker = {std::get<0>(temp), std::get<1>(temp)};
                        tm = std::get<2>(temp);
                    }
                }
            }
            murderstotal += murders;
            //std::cout << "Executions this generation: " << murders << " | Total executions: " << murderstotal << std::endl;
            murders = 0u;
            return {Spectate ? V::Spectate(Track, BestTracker, tm) : false, BestTracker.first, totalscore / Trackers.size(), worstscore};
        }
        bool ContinuousSimulation(unsigned top, unsigned ChildCount, unsigned SpectatingFrequency, unsigned i) {
            retdata b = Simulate((i + 1) % SpectatingFrequency == 0);
            std::cout << b.best << " " << b.average << " " << b.worst << std::endl;
            NaturalSelection(top);
            Repopulate(ChildCount);
            return b.quit;
        }
    }
    void Set_Track(SegDecoder::Track& track) { Track = track; }
    void Set_mt19937(std::mt19937& mt19937) { gen = mt19937; }
}

#endif