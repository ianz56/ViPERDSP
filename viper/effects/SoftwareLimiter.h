#pragma once

#include <cstdint>

class SoftwareLimiter {
public:
    SoftwareLimiter();

    float Process(float sample);
    void Reset();

    void SetGate(float gate);
    void SetSamplingRate(uint32_t sampling_rate);
    void SetReleaseTauSec(float release_tau_sec);

private:
    void UpdateCoeffs();

    uint32_t sampling_rate_;
    uint32_t write_index_;

    float gate_;
    float release_tau_sec_;
    float release_coeff_;
    float attack_coeff_;
    float gain_envelope_;
    float arr256_[256];
    float arr512_[512];
};
