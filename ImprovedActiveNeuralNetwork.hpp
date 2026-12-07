#ifndef QED_IANN
#define QED_IANN

#include <random>
#include <algorithm>
#include <iostream>
#include <vector>
#include <stdexcept>
#include <format>


/**
 * @brief Improved Active Neural Network
 *
 * The improved version of the badly-written ActiveNeuralNetwork.hpp project, meant to do things more efficiently.
 *
 * Timestep: min(shortest connection, shortest inter-signal time)
 */
namespace QED::IANN {
    // Defining the timestamp type.
    typedef float timestamp;

    // Forward declarations.
    struct Signal;
    class Neuron;
    class Axon;
    class SignalManager;
    class NeuralNetwork;

    /**
     * @brief A signal sent through an Axon from one Neuron to another.
     */
    struct Signal {
        timestamp ArrivalTimestamp;
        float Weight;
        Axon* Sender;
        unsigned AxonIndex;
        Signal(timestamp arr, float wgt, Axon* snd, unsigned axi, SignalManager*& SM, bool out);
    };

    /**
     * @brief The various types of neurons: Input, Hidden, and Output.
     */
    enum NeuronType { InputNeuron, HiddenNeuron, OutputNeuron };

    /**
     * @brief The terminal of an Axon.
     *
     * Singular: Telodendron;
     * Plural:   Telodendria.
     *
     * Points to the target neuron to send signals to.
     */
    class Telodendron {
        Axon* Sender;
    public:
        Neuron* Target;
        float Weight;
        Telodendron(Neuron*& tgt, Axon* snd, float wgt) : Target(tgt), Sender(snd), Weight(wgt) { }

        /**
         * @brief Creates a copy of the Telodendron.
         *
         * @param nn The Neural Network that the Telodendron is a part of.
         * @param ax The Axon that is the parent of the Telodendron.
         * @return The new Telodendron that was created from the Telodendron.
         */
        Telodendron(Telodendron& tgtcpy, NeuralNetwork*& NN, Axon* ax) {
            Sender = ax;
            Weight = tgtcpy.Weight;

            Target = nullptr;
        }

        void ResetTarget(Telodendron& tgtcpy, NeuralNetwork*& NN);

        /**
         * @brief Sends a Signal to the Neuron that the Telodendron connects to.
         *
         * @param s The Signal being sent.
         * @param at The timestamp at which the signal should've arrived at.
         * @param ct The current timestamp.
         * @return The Signal being sent.
         */
        void SendSignal(Signal s, timestamp at, timestamp ct) const;

        /**
         * @brief Checks if the Telodendron is connecting to a specific target Neuron.
         *
         * @param tgt The Neuron to connect to.
         * @return If there's already a connection between the two Neurons, then true, otherwise false.
         */
        bool HasConnection(Neuron* tgt) {
            if (tgt == Target) return true;
            return false;
        }
    };

    /**
     * @brief The tail of a Neuron that sends Signals.
     */
    class Axon {
        std::vector<Signal*> Signals;
    public:
        std::vector<Telodendron> Telodendria;
        unsigned MyelinSheath;                    // Dictates the signal time as inversely proportional to the Myelin Sheath.
        float Weight;                             // The Weight of the signal being sent. Telodendria further modify this number.
        Neuron* Sender;
        Axon(std::vector<Telodendron>& tda, float wgt, Neuron* sender) : Telodendria(tda), MyelinSheath(3), Weight(wgt), Sender(sender) { }
        Axon(Neuron* sender) : MyelinSheath(3), Weight(1), Sender(sender) { }
        Axon(Axon& tgtcpy, Neuron* sender, NeuralNetwork* NN);
        ~Axon() {
            for (Signal*& s : Signals) delete s;
        }

        void ResetTarget(Axon* tgtcpy, NeuralNetwork* NN) {
            for (unsigned i = 0; i < tgtcpy->Telodendria.size(); ++i) Telodendria[i].ResetTarget(tgtcpy->Telodendria[i], NN);
        }

        /**
         * @brief Sends a Signal down the Axon.
         *
         * @param at The timestamp at which the Signal was sent.
         * @param ct The current timestamp.
         * @return The Signal being sent.
         */
        void SendSignal(timestamp at, timestamp ct, bool out);

        /**
         * @brief Feeds a signal down the Axon and through the Telodendria.
         *
         * @param idx The index of the Signal being fed through within the Axon's Signals std::vector.
         * @param ct The current timestamp.
         */
        void FeedSignal(unsigned idx, timestamp ct) {
            for (Telodendron t : Telodendria) t.SendSignal(*Signals[idx], Signals[idx]->ArrivalTimestamp, ct);
            delete Signals[idx];
            Signals.erase(Signals.begin() + idx);
            for (unsigned i = idx; i < Signals.size(); ++i) Signals[i]->AxonIndex--;
        }

        /**
         * @brief Connect the Axon to a Neuron.
         *
         * @param tgt The target Neuron to connect to.
         */
        void Connect(Neuron* tgt) {
            Telodendria.emplace_back(tgt, this, 1);
        }

        /**
         * @brief Check if there's already a connection between two Neurons before trying to establish a new one.
         *
         * @param tgt The Neuron that the Axon's parent is trying to connect to.
         * @return If there's already a connection between the two Neurons, then true, otherwise false.
         */
        bool HasConnection(Neuron* tgt) {
            for (Telodendron& tdn : Telodendria) if (tdn.HasConnection(tgt)) return true;
            return false;
        }

        void SeverConnection(Neuron* tgt) {
            for (int i = 0; i < Telodendria.size(); ++i) if (Telodendria[i].HasConnection(tgt)) { Telodendria.erase(Telodendria.begin() + i); return; }
            throw std::logic_error("Attempting to sever a connection between two unconnected neurons is not permitted.");
        }
    };

    /**
     * @brief A Neuron, the basis of a Neural Network.
     */
    class Neuron {
        timestamp LastChange;                     // The last update to the Neuron's excitation. Stored as an absolute timestamp relative to the beginning of the Neural Network's runtime.
        timestamp LastSignal;                     // The last signal received by the neuron. Stored as an absolute timestamp relative to the beginning of the Neural Network's runtime.
    public:
        float Excitation;                         // The current Excitation level of the Neuron. Firing a Signal does not inherently decrease Excitation.
        NeuronType Type;
        SignalManager* SM;
        float LeakRate;                           // The rate at which the Excitation decreases at with respect to time.
        float ExcitationThreshold;                // Dictates the minimum Excitation required for this Neuron to send a signal. Surpassing the Excitation Threshold fires a Signal, and prevents the Neuron from firing another Signal until the Signal Interval time has passed. Firing a Signal does not inherently decrease Excitation.
        float SignalInterval;                     // The required interval between firing Signals.
        Axon AxonComponent;
        unsigned INDEX;                           // The Index of the Neuron within the std::vector of the Neural Network it's a part of.
        Neuron(unsigned index, NeuronType type, SignalManager* sm) : LeakRate(0.1), ExcitationThreshold(1), Excitation(0), LastChange(0), SignalInterval(1), LastSignal(0), INDEX(index), Type(type), AxonComponent(this), SM(sm) { }

        Neuron(Neuron*& tgtcpy, NeuralNetwork* NN);

        void ResetTarget(Neuron* tgtcpy, NeuralNetwork* NN) {
            AxonComponent.ResetTarget(&tgtcpy->AxonComponent, NN);
        }

        /**
         * @brief Makes the Neuron receive a Signal.
         *
         * @param s The Signal being received.
         * @param at The timestamp at which the Signal was received.
         * @param ct The current timestamp.
         * @return The Signal emitted to the Axon to keep track of.
         */
        void ReceiveSignal(Signal& s, timestamp at, timestamp ct) {
            UpdateLastChange(at);
            Excitation += s.Weight;
            LastChange = at;
            if (at - LastSignal >= SignalInterval) {
                LastSignal = at;
                AxonComponent.SendSignal(at, ct, Type == OutputNeuron);
            }
        }

        /**
         * @brief Updates the last change of the Neuron.
         *
         * @param ct The current timestamp.
         */
        void UpdateLastChange(timestamp ct) {
            // Check if another Signal can be sent before the timestep ends.
            if (LastSignal + SignalInterval >= LastChange && LastSignal + SignalInterval <= ct && CalculateLeak(LastSignal + SignalInterval) >= ExcitationThreshold) {
                LastSignal += SignalInterval;
                AxonComponent.SendSignal(LastSignal, ct, Type == OutputNeuron);
            }
            Excitation = CalculateLeak(ct);
            LastChange = ct;
        }

        /**
         * @brief Connects one Neuron to another by adding another Telodendron to the Axon.
         *
         * @param tgt The target Neuron to connect to.
         */
        void Connect(Neuron* tgt) {
            AxonComponent.Connect(tgt);
        }

        /**
         * @brief Check if there's already a connection between two Neurons before trying to establish a new one.
         *
         * @param tgt The Neuron trying to connect to this Neuron.
         * @return If there's already a connection between the two Neurons, then true, otherwise false.
         */
        bool HasConnection(Neuron* tgt) {
            return AxonComponent.HasConnection(tgt);
        }

        void SeverConnection(Neuron* tgt) {
            AxonComponent.SeverConnection(tgt);
        }

        /**
         * @brief Calculates the post-leak excitation of a Neuron for a given target timestamp.
         *
         * @param tgt The timestamp representing the point in time that you're calculating for.
         * @return The new excitation value after the leaking.
         */
        [[nodiscard]] float CalculateLeak(timestamp tgt) const {
            if (tgt < LastChange) throw std::logic_error(std::format("Attempting to calculate the excitation of a Neuron at a timestamp prior to its last excitation change is not permitted. {0} < {1}", tgt, LastChange));
            if (tgt == LastChange || Excitation == 0) return Excitation;
            if (Excitation > 0) return Excitation - (tgt - LastChange) * LeakRate;
            return Excitation + (tgt - LastChange) * LeakRate;
        }
    };

    /**
     * @brief A central Signal Manager that manages most Signal-related activity, such as checking when they arrive.
     */
    class SignalManager {
        std::vector<Signal*> Signals;
    public:
        std::vector<std::vector<Signal*>> Outgoing;
    private:
        NeuralNetwork* NN;
    public:
        /**
         * @param nn The Neural Network that the Signal Manager resides within.
         */
        SignalManager(NeuralNetwork* nn);
        SignalManager(SignalManager& tgtcpy, NeuralNetwork* nn) : NN(nn) {
            Outgoing.reserve(tgtcpy.Outgoing.size());
            for (int i = 0; i < tgtcpy.Outgoing.size(); ++i) Outgoing.emplace_back();
        }
        SignalManager() {
            NN = nullptr;
        }
        ~SignalManager() {
            for (std::vector<Signal*>& sv : Outgoing)
                for (Signal*& s : sv)
                    delete s;
        }

        /**
         * @brief Adds a Signal to the std::vector of Signals.
         *
         * @param snl The Signal being appended.
         * @param out Whether the signal is outgoing (true) or if it stays within the Neural Network (false).
         * @param idx The index of the Neuron within its layer, in the event that the Signal is outgoing.
         * @return The index of the Signal within the Signal Manager's std::vector. 0 if it's the first Signal or if it's an outgoing Signal.
         */
        void push_back(Signal* snl, bool out, unsigned idx) {
            if (out) { Outgoing[idx].push_back(snl); return; }
            Signals.push_back(snl);
        }

        /**
         * @brief Performs an update step.
         *
         * @param ct The current timestamp.
         */
        void Update(timestamp ct) {
            std::sort(Signals.begin(), Signals.end(), [](Signal* a, Signal* b) {
                return a->ArrivalTimestamp > b->ArrivalTimestamp;
            });

            for (int i = Signals.size() - 1; i >= 0; --i)
                if (Signals[i]->ArrivalTimestamp < ct) {
                    Signals[i]->Sender->FeedSignal(Signals[i]->AxonIndex, ct);
                    Signals.erase(Signals.begin() + i);
                } else
                    break;
        }
    };

    class NeuralNetwork {
        timestamp TimeSinceBeginning;             // A timestamp relative to the beginning of the execution of the Neural Network.
    public:
        float TimestepDuration;
        SignalManager SM;
        std::vector<Neuron*> Input;
        std::vector<Neuron*> Hidden;
        std::vector<Neuron*> Output;

        /**
         * @param inputs The number of inputs, as an unsigned integer.
         * @param hidden The number of hidden Neurons, as an unsigned integer.
         * @param outputs The number of outputs, as an unsigned integer.
         * @param gen The Mersenne Twister 19937 Pseudo-Random Number Generator used to randomise the inter-Neuronal connections and weights of the Neural Network.
         */
        NeuralNetwork(unsigned inputs, unsigned hidden, unsigned outputs, std::mt19937& gen) : TimeSinceBeginning(0.0f) {
            Input.reserve(inputs);
            Hidden.reserve(hidden);
            Output.reserve(outputs);

            // Generating Neurons.
            for (unsigned i = 0; i < inputs; ++i) Input.push_back(new Neuron(i, InputNeuron, &SM));
            for (unsigned i = 0; i < hidden; ++i) Hidden.push_back(new Neuron(i, HiddenNeuron, &SM));
            for (unsigned i = 0; i < outputs; ++i) Output.push_back(new Neuron(i, OutputNeuron, &SM));

            SM = {this};

            // Random distributions.
            std::uniform_int_distribution<unsigned> iDist(0, inputs - 1);
            std::uniform_int_distribution<unsigned> hDist(0, hidden - 1);
            //std::uniform_int_distribution<unsigned> oDist(0, outputs - 1);

            // Baseline Input-Hidden connections.
            for (unsigned i = 0; i < inputs; ++i) {
                Neuron* tgt = Hidden[hDist(gen)];
                Input[i]->Connect(tgt);
            }
            // Additional Input-Hidden connections.
            for (unsigned i = 0; i < inputs; ++i) {
                Neuron* snd = Input[iDist(gen)];
                Neuron* tgt = Hidden[hDist(gen)];
                if (!snd->HasConnection(tgt)) snd->Connect(tgt);
                else --i;
            }

            // Baseline Hidden-Hidden connections.
            for (unsigned i = 0; i < 3*hidden; ++i) {
                Neuron* snd = Hidden[i/3];
                Neuron* tgt = Hidden[hDist(gen)];
                if (tgt != snd && !snd->HasConnection(tgt) && !tgt->HasConnection(snd)) snd->Connect(tgt);
                else --i;
            }
            // Additional Hidden-Hidden connections.
            for (unsigned i = 0; i < 2*hidden; ++i) {
                Neuron* snd = Hidden[hDist(gen)];
                Neuron* tgt = Hidden[hDist(gen)];
                if (tgt != snd && !snd->HasConnection(tgt) && !tgt->HasConnection(snd)) snd->Connect(tgt);
                else --i;
            }

            // Baseline Hidden-Output connections.
            for (unsigned i = 0; i < 2*outputs; ++i) {
                Neuron* snd = Hidden[hDist(gen)];
                Neuron* tgt = Output[i/2];
                if (!snd->HasConnection(tgt)) snd->Connect(tgt);
                else --i;
            }

            TimestepDuration = 1.0f;
        }

        NeuralNetwork(NeuralNetwork& tgtcpy) : TimeSinceBeginning(0.0f), TimestepDuration(tgtcpy.TimestepDuration), SM(tgtcpy.SM, this) {
             Input.reserve(tgtcpy.Input.size());
            Hidden.reserve(tgtcpy.Hidden.size());
            Output.reserve(tgtcpy.Output.size());
            for (Neuron*& i : tgtcpy.Input)  {  Input.push_back(new Neuron(i,  this)); }
            for (Neuron*& i : tgtcpy.Hidden) { Hidden.push_back(new Neuron(i, this)); }
            for (Neuron*& i : tgtcpy.Output) { Output.push_back(new Neuron(i, this)); }

            for (int i = 0; i < tgtcpy.Input.size();  ++i) {  Input[i]->ResetTarget(tgtcpy.Input[i],  this); }
            for (int i = 0; i < tgtcpy.Hidden.size(); ++i) { Hidden[i]->ResetTarget(tgtcpy.Hidden[i], this); }
            for (int i = 0; i < tgtcpy.Output.size(); ++i) { Output[i]->ResetTarget(tgtcpy.Output[i], this); }
        }
        ~NeuralNetwork() {
            for (Neuron*& n : Input)  delete n;
            for (Neuron*& n : Hidden) delete n;
            for (Neuron*& n : Output) delete n;
        }

        /**
         * @brief Calculates one timestep of the Neural Network.
         *
         * @return The duration of the timestep, in arbitrary time units.
         */
        float Step() {
            TimeSinceBeginning += TimestepDuration;
            SM.Update(TimeSinceBeginning);
            for (Neuron* n : Input)  n->UpdateLastChange(TimeSinceBeginning);
            for (Neuron* n : Hidden) n->UpdateLastChange(TimeSinceBeginning);
            for (Neuron* n : Output) n->UpdateLastChange(TimeSinceBeginning);
            return TimestepDuration;
        }

        /**
         * @brief Modifies the Neural Network.
         *
         * @param mys Axon Myelin Sheath modification amplitude. (non-negative, 0.0f for none)
         * @param wgt Axon and Telodendron Signal weight modification amplitude. (non-negative, 0.0f for none)
         * @param lrt Neuron Leak Rate modification amplitude. (non-negative, 0.0f for none)
         * @param ext Neuron Excitation Threshold modification amplitude. (non-negative, 0.0f for none)
         * @param sni Neuron Signal Interval modification amplitude. (non-negative, 0.0f for none)
         * @param con Inter-neuronal connection occurrence amplitude. (non-negative, 0.0f for none)
         * @param gen The same Mersenne Twister 19937 Pseudo-Random Number Generator previously used in the Neural Network's constructor to randomise the inter-Neuronal connections and weights of the Neural Network.
         */
        void Evolve(float mys, float wgt, float lrt, float ext, float sni, float con, std::mt19937& gen) {
            static std::uniform_real_distribution<float> dist_01(0.0f, 1.0f);
            if (mys > 0) {
                std::uniform_real_distribution<float> dist(-mys, mys);
                for (Neuron*& n : Input) {
                    float an = dist(gen);
                    n->AxonComponent.MyelinSheath = (unsigned) std::abs(std::trunc(an + n->AxonComponent.MyelinSheath) + std::copysign(1.0f, an + n->AxonComponent.MyelinSheath) * (dist_01(gen) < std::fmod(std::abs(an + n->AxonComponent.MyelinSheath), 1)));
                    if (n->AxonComponent.MyelinSheath == 0u) n->AxonComponent.MyelinSheath = 1u;
                }
                for (Neuron*& n : Hidden) {
                    float an = dist(gen);
                    n->AxonComponent.MyelinSheath = (unsigned) std::abs(std::trunc(an + n->AxonComponent.MyelinSheath) + std::copysign(1.0f, an + n->AxonComponent.MyelinSheath) * (dist_01(gen) < std::fmod(std::abs(an + n->AxonComponent.MyelinSheath), 1)));
                    if (n->AxonComponent.MyelinSheath == 0u) n->AxonComponent.MyelinSheath = 1u;
                }
                for (Neuron*& n : Output) {
                    float an = dist(gen);
                    n->AxonComponent.MyelinSheath = (unsigned) std::abs(std::trunc(an + n->AxonComponent.MyelinSheath) + std::copysign(1.0f, an + n->AxonComponent.MyelinSheath) * (dist_01(gen) < std::fmod(std::abs(an + n->AxonComponent.MyelinSheath), 1)));
                    if (n->AxonComponent.MyelinSheath == 0u) n->AxonComponent.MyelinSheath = 1u;
                }
            }
            if (wgt > 0) {
                std::uniform_real_distribution<float> dist(-wgt, wgt);
                for (Neuron*& n : Input) {
                    n->AxonComponent.Weight += dist(gen);
                    for (Telodendron& t : n->AxonComponent.Telodendria) {
                        t.Weight += dist(gen)/2.0f;
                    }
                }
                for (Neuron*& n : Hidden) {
                    n->AxonComponent.Weight += dist(gen);
                    for (Telodendron& t : n->AxonComponent.Telodendria) {
                        t.Weight += dist(gen)/2.0f;
                    }
                }
                for (Neuron*& n : Output) {
                    n->AxonComponent.Weight += dist(gen);
                }
            }
            if (lrt > 0) {
                std::uniform_real_distribution<float> dist(-lrt, lrt);
                for (Neuron*& n : Input)  n->LeakRate = std::abs(n->LeakRate + dist(gen));
                for (Neuron*& n : Hidden) n->LeakRate = std::abs(n->LeakRate + dist(gen));
                for (Neuron*& n : Output) n->LeakRate = std::abs(n->LeakRate + dist(gen));
            }
            if (ext > 0) {
                std::uniform_real_distribution<float> dist(-ext, ext);
                for (Neuron*& n : Input)  n->ExcitationThreshold = std::abs(n->ExcitationThreshold + dist(gen));
                for (Neuron*& n : Hidden) n->ExcitationThreshold = std::abs(n->ExcitationThreshold + dist(gen));
                for (Neuron*& n : Output) n->ExcitationThreshold = std::abs(n->ExcitationThreshold + dist(gen));
            }
            if (sni > 0) {
                std::uniform_real_distribution<float> dist(-sni, sni);
                for (Neuron*& n : Input)  n->SignalInterval = std::abs(n->SignalInterval + dist(gen));
                for (Neuron*& n : Hidden) n->SignalInterval = std::abs(n->SignalInterval + dist(gen));
                for (Neuron*& n : Output) n->SignalInterval = std::abs(n->SignalInterval + dist(gen));
            }
            if (con > 0) {
                std::uniform_int_distribution<unsigned> hDist(0, Hidden.size() - 1);
                for (Neuron*& n : Hidden) {
                    if (dist_01(gen) >= con) continue;
                    Neuron* t = n;
                    while (t == n) t = Hidden[hDist(gen)];
                    if (n->HasConnection(t)) n->SeverConnection(t);
                    else n->Connect(t);
                }
            }
        }
        void AddInputs(std::vector<float> inputs) {
            if (inputs.size() != Input.size()) throw std::logic_error(std::format("Wrong number of inputs provided to Improved Active Neural Network. ({0} provided, {1} required)", inputs.size(), Input.size()));
            for (unsigned i = 0; i < Input.size(); ++i) Input[i]->Excitation += inputs[i];
        }
    };

    inline Signal::Signal(timestamp arr, float wgt, Axon* snd, unsigned axi, SignalManager*& SM, bool out) : ArrivalTimestamp(arr), Weight(wgt), Sender(snd), AxonIndex(axi) {
        SM->push_back(this, out, snd->Sender->INDEX);
    }

    inline void Telodendron::SendSignal(Signal s, timestamp at, timestamp ct) const {
        s.Weight *= Weight;
        Target->ReceiveSignal(s, at, ct);
    }
    inline void Telodendron::ResetTarget(Telodendron& tgtcpy, NeuralNetwork*& NN) {
        if (tgtcpy.Target->Type == InputNeuron)  { Target = NN->Input[tgtcpy.Target->INDEX];  return; }
        if (tgtcpy.Target->Type == HiddenNeuron) { Target = NN->Hidden[tgtcpy.Target->INDEX]; return; }
        if (tgtcpy.Target->Type == OutputNeuron) { Target = NN->Output[tgtcpy.Target->INDEX]; return; }

        // If this section is reached, it means that the previous if statements all failed, and therefore the target Neuron has no type.
        throw std::logic_error("\n\nTelodendria Target Neuron has no type. Must be either InputNeuron, HiddenNeuron, or OutputNeuron.\n");
    }

    inline void Axon::SendSignal(timestamp at, timestamp ct, bool out) {
        if (!out) Signals.push_back(new Signal(at + 10.0f / MyelinSheath, Weight, this, (unsigned) Signals.size(), Sender->SM, false));
        else new Signal(at + 10.0f / MyelinSheath, Weight, this, (unsigned) Signals.size(), Sender->SM, true);
    }
    inline Axon::Axon(Axon& tgtcpy, Neuron* sender, NeuralNetwork* NN) : Sender(sender), Weight(tgtcpy.Weight), MyelinSheath(tgtcpy.MyelinSheath) {
        Telodendria.reserve(tgtcpy.Telodendria.size());
        for (Telodendron& t : tgtcpy.Telodendria) {
            Telodendria.emplace_back(t, NN, this);
        }
    }

    inline Neuron::Neuron(Neuron*& tgtcpy, NeuralNetwork* NN) : AxonComponent(tgtcpy->AxonComponent, this, NN), Excitation(0), ExcitationThreshold(tgtcpy->ExcitationThreshold), LastChange(0.0f), LastSignal(0.0f), LeakRate(tgtcpy->LeakRate), Type(tgtcpy->Type), SM(&NN->SM), SignalInterval(tgtcpy->SignalInterval), INDEX(tgtcpy->INDEX)  { }

    inline SignalManager::SignalManager(NeuralNetwork* nn) : NN(nn) {
        for (int i = 0; i < nn->Output.size(); ++i) Outgoing.emplace_back();
    }
}

#endif // QED_IANN