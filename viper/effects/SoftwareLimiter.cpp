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
} // namespace

SoftwareLimiter::SoftwareLimiter() :
    sampling_rate_(VIPER_DEFAULT_SAMPLING_RATE),
    write_index_(0),
    gate_(0.999999f),
    release_tau_sec_(kDefaultReleaseTauSec),
    release_coeff_(0.0f),
    attack_coeff_(1.0f),
    gain_envelope_(1.0f),
    arr256_{},
    arr512_{} {
    UpdateCoeffs();
    Reset();
}

void SoftwareLimiter::UpdateCoeffs() {
    const double fs = static_cast<double>(sampling_rate_);
    release_coeff_ = static_cast<float>(
        1.0 - std::exp(-1.0 / (static_cast<double>(release_tau_sec_) * fs))
    );
    attack_coeff_ = static_cast<float>(
        1.0 - std::exp(-1.0 / (static_cast<double>(kAttackTauSec) * fs))
    );
}

float SoftwareLimiter::Process(float sample) {
    if (!std::isfinite(sample)) sample = 0.0f;

    const uint32_t wi = write_index_;

    // Lookahead invariant: arr256_[wi] holds sample[t - 256], and arr512_[1] holds
    // max(|sample[t - 256]|, ..., |sample[t - 1]|), so window_peak >= |delayed|.
    const float delayed = arr256_[wi];
    const float window_peak = arr512_[1];

    const float target_gain = window_peak > gate_ ? gate_ / window_peak : 1.0f;
    float gain = 1.0f;
    if (target_gain < gain_envelope_) {
        gain = gain_envelope_ + attack_coeff_ * (target_gain - gain_envelope_);
    } else {
        gain = gain_envelope_ + release_coeff_ * (1.0f - gain_envelope_) + kDenormFix;
        if (gain > target_gain) gain = target_gain;
    }
    if (gain > 1.0f) gain = 1.0f;

    float out = delayed * gain;
    if (std::fabs(out) > gate_) {
        gain = gate_ / std::fabs(delayed);
        out = std::copysign(gate_, delayed);
    }
    gain_envelope_ = gain;

    uint32_t node = kLookahead + wi;
    arr512_[node] = std::fabs(sample);
    while (node > 1) {
        const uint32_t parent = node >> 1;
        const uint32_t sibling = node ^ 1;
        float a = arr512_[node];
        float b = arr512_[sibling];
        arr512_[parent] = a > b ? a : b;
        node = parent;
    }
    arr256_[wi] = sample;
    write_index_ = (wi + 1) & (kLookahead - 1);

    return out;
}

void SoftwareLimiter::Reset() {
    std::memset(arr256_, 0, sizeof(arr256_));
    std::memset(arr512_, 0, sizeof(arr512_));
    write_index_ = 0;
    gain_envelope_ = 1.0f;
}

void SoftwareLimiter::SetGate(const float gate) {
    gate_ = (std::isfinite(gate) && gate > kMinGate) ? gate : kMinGate;
}

void SoftwareLimiter::SetSamplingRate(const uint32_t sampling_rate) {
    if (sampling_rate == 0 || sampling_rate == sampling_rate_) return;
    sampling_rate_ = sampling_rate;
    UpdateCoeffs();
}

void SoftwareLimiter::SetReleaseTauSec(float release_tau_sec) {
    if (!std::isfinite(release_tau_sec) || release_tau_sec < kMinReleaseTauSec) {
        release_tau_sec = kMinReleaseTauSec;
    }
    release_tau_sec_ = release_tau_sec;
    UpdateCoeffs();
}
