#include "SoftwareLimiter.h"
#include "../constants.h"
#include <cmath>
#include <cstring>

namespace {
constexpr uint32_t kLookahead = 256;
constexpr float kDefaultReleaseTauSec = 0.080f;
constexpr float kAttackTauSec = 0.00035f;
constexpr float kMinReleaseTauSec = 0.0001f;
constexpr float kMinGate = 1e-6f;
constexpr float kDenormFix = 1e-25f;
}  // namespace

SoftwareLimiter::SoftwareLimiter() :
    samplingRate(VIPER_DEFAULT_SAMPLING_RATE),
    writeIndex(0),
    gate(0.999999f),
    releaseTauSec(kDefaultReleaseTauSec),
    releaseCoeff(0.0f),
    attackCoeff(1.0f),
    gainEnvelope(1.0f),
    arr256{},
    arr512{} {
    UpdateCoeffs();
    Reset();
}

void SoftwareLimiter::UpdateCoeffs() {
    const double fs = static_cast<double>(this->samplingRate);
    this->releaseCoeff = static_cast<float>(
        1.0 - std::exp(-1.0 / (static_cast<double>(this->releaseTauSec) * fs))
    );
    this->attackCoeff = static_cast<float>(
        1.0 - std::exp(-1.0 / (static_cast<double>(kAttackTauSec) * fs))
    );
}

float SoftwareLimiter::Process(float sample) {
    if (!std::isfinite(sample)) sample = 0.0f;

    const uint32_t wi = this->writeIndex;

    // Lookahead invariant: arr256[wi] holds sample[t - 256], and arr512[1] holds
    // max(|sample[t - 256]|, ..., |sample[t - 1]|), so windowPeak >= |delayed|.
    const float delayed = this->arr256[wi];
    const float windowPeak = this->arr512[1];

    const float targetGain = (windowPeak > this->gate) ? (this->gate / windowPeak) : 1.0f;
    float gain = 1.0f;
    if (targetGain < this->gainEnvelope) {
        gain = this->gainEnvelope + this->attackCoeff * (targetGain - this->gainEnvelope);
    } else {
        gain = this->gainEnvelope + this->releaseCoeff * (1.0f - this->gainEnvelope) + kDenormFix;
    }
    if (gain > 1.0f) gain = 1.0f;

    float out = delayed * gain;
    if (std::fabs(out) > this->gate) {
        gain = this->gate / std::fabs(delayed);
        out = delayed * gain;
    }
    this->gainEnvelope = gain;

    uint32_t node = kLookahead + wi;
    this->arr512[node] = std::fabs(sample);
    while (node > 1) {
        const uint32_t parent = node >> 1;
        const uint32_t sibling = node ^ 1;
        const float a = this->arr512[node];
        const float b = this->arr512[sibling];
        this->arr512[parent] = (a > b) ? a : b;
        node = parent;
    }
    this->arr256[wi] = sample;
    this->writeIndex = (wi + 1) & (kLookahead - 1);

    return out;
}

void SoftwareLimiter::Reset() {
    std::memset(this->arr256, 0, sizeof(this->arr256));
    std::memset(this->arr512, 0, sizeof(this->arr512));
    this->writeIndex = 0;
    this->gainEnvelope = 1.0f;
}

void SoftwareLimiter::SetGate(float newGate) {
    this->gate = (std::isfinite(newGate) && newGate > kMinGate) ? newGate : kMinGate;
}

void SoftwareLimiter::SetSamplingRate(uint32_t newSamplingRate) {
    if (newSamplingRate == 0 || newSamplingRate == this->samplingRate) return;
    this->samplingRate = newSamplingRate;
    UpdateCoeffs();
}

void SoftwareLimiter::SetReleaseTauSec(float newReleaseTauSec) {
    if (!std::isfinite(newReleaseTauSec) || newReleaseTauSec < kMinReleaseTauSec) {
        newReleaseTauSec = kMinReleaseTauSec;
    }
    this->releaseTauSec = newReleaseTauSec;
    UpdateCoeffs();
}
