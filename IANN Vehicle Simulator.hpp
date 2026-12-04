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

#include "ImprovedActiveNeuralNetwork.hpp"


namespace QED::IANNVS {
    namespace SegDecoder {
        constexpr unsigned SEGVER = 1u;
        constexpr unsigned SUPMIN = 1u;
        constexpr unsigned SEGW   = 8u;
        constexpr unsigned SEGH   = 8u;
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
            }
            friend std::ostream& operator<<(std::ostream& os, const Segment& seg) {
                for (const Wall& w : seg.Walls) os << "(" << w.A.x << ", " << w.A.y << "), (" << w.B.x << ", " << w.B.y << ")\n";
                return os;
            }
        };
        struct Track {
            std::vector<Segment> SegmentCollection;
            std::vector<Segment> Segments;
            Track(std::vector<Segment>& SC) : SegmentCollection(SC) { }
            Track() { }
            void push_back(Segment s) {
                Segments.push_back(s);
            }
            void CheckGeneration(unsigned curpos, std::mt19937 gen) {
                static std::uniform_int_distribution<unsigned> dist(0u, SegmentCollection.size() - 1u);
                if (Segments.size() < curpos + 2u) push_back(SegmentCollection[dist(gen)]);
            }
            void Reset() {
                Segments.resize(0u);
            }
        };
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
            IANN_Tracker() { }
            IANN_Tracker(IANN_Tracker&&) noexcept = default;
            ~IANN_Tracker() {
                delete NN;
            }
            IANN_Tracker& operator=(const IANN_Tracker& other) noexcept {
                if (this != &other) {
                    delete NN;
                    NN = other.NN;
                    BestScore = other.BestScore;
                    LastScore = other.LastScore;
                    Age = other.Age;
                    Legacy = other.Legacy;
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
            std::sort(Trackers.begin(), Trackers.end(), [](IANN_Tracker a, IANN_Tracker b) {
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
            float t = (Direction.y * (Wall.A.x - Position.x) - Direction.x * (Wall.A.y + WallOffset - Position.y))/(Direction.x * (Wall.B.y - Wall.A.y) - Direction.y * (Wall.B.x - Wall.A.x));
            if (t <= 0) return -1;
            return ((Wall.B.y - Wall.A.y) * t + Wall.A.y + WallOffset - Position.y) / Direction.y;
        }
        float Raycast(SegDecoder::Vector2 Position, SegDecoder::Vector2 Direction, SegDecoder::Track& Track) {
            float Shortest = 16.0f;
            for (unsigned i = 0; i < Track.Segments.size(); ++i) {
                SegDecoder::Segment& s = Track.Segments[i];
                for (SegDecoder::Wall& w : s.Walls) {
                    float d = Singlecast(Position, Direction, w, 8u * i);
                    if (d != -1 && d < Shortest) Shortest = d;
                }
            }
            return Shortest;
        }
        bool Hitcast(SegDecoder::Vector2 Position, SegDecoder::Vector2 Direction, SegDecoder::Track& Track) {
            float d = Raycast(Position, Direction, Track);
            if (d * d > Direction.x * Direction.x + Direction.y * Direction.y) return false;
            return true;
        }
        std::vector<float> Circlecast(SegDecoder::Vector2 Position, float Direction, SegDecoder::Track Track) {
            std::vector<float> ret;
            ret.reserve(36u);
            for (float d = Direction, i = 0; i < 36.0f; ++i, d = std::fmod(d + std::numbers::pi / 18.0f, 2.0f * std::numbers::pi)) {
                ret.push_back(1.0f/Raycast(Position, {std::cos(d), std::sin(d)}, Track));
            }
            return ret;
        }
        float SumOutput(std::vector<QED::IANN::Signal*> Signals) {
            float sum = 0.0f;
            for (QED::IANN::Signal*& s : Signals) {
                sum += s->Weight;
                delete s;
            }
            Signals = {};
            return sum;
        }
        void Simulate() {
            Track.Reset();
            Track.CheckGeneration(0, gen);
            for (IANN_Tracker& t : Trackers) {
                SegDecoder::Vector2 Position;
                float Direction;
                SegDecoder::Vector2 Velocity;
                while (true) {
                    Track.CheckGeneration(0, gen);
                    t.NN->AddInputs(Circlecast(Position, Direction, Track));
                    float time = t.NN->Step() / 10.0f;
                    std::vector<std::vector<QED::IANN::Signal*>>& Output = t.NN->SM.Outgoing;
                    std::vector<float> Outsum;
                    for (std::vector<QED::IANN::Signal*> sv : Output) Outsum.push_back(SumOutput(sv));
                    Direction += Outsum[2] - Outsum[3];
                    Velocity.x += 0.25f * (Outsum[0] - Outsum[1]) * std::cos(Direction);
                    Velocity.y += 0.25f * (Outsum[0] - Outsum[1]) * std::sin(Direction);
                    if (Hitcast(Position, {Velocity.x * time, Velocity.y * time}, Track)) break;
                    Position.x += Velocity.x * time;
                    Position.y += Velocity.y * time;
                    Velocity.x *= std::pow(0.99f, time);
                    Velocity.y *= std::pow(0.99f, time);
                }
                t.SetNewScore(Position.y);
            }
        }
        void ContinuousSimulation(unsigned top, unsigned ChildCount) {
            Simulate();
            NaturalSelection(top);
            Repopulate(ChildCount);
        }
    }
    void Set_Track(SegDecoder::Track& track) { Track = track; }
    void Set_mt19937(std::mt19937& mt19937) { gen = mt19937; }
    void Trial(unsigned top, unsigned count) {
        Simulate();
        NaturalSelection(top);
        Repopulate(count);
    }
}

#endif