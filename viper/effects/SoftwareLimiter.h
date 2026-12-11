#pragma once

#include <cstdint>

class SoftwareLimiter {
public:
    SoftwareLimiter();

    float Process(float sample);
    void Reset();
    void SetGate(float gate);
    void SetSamplingRate(uint32_t samplingRate);
    void SetReleaseTauSec(float releaseTauSec);

private:
    void UpdateCoeffs();

    uint32_t samplingRate;
    uint32_t writeIndex;

    float gate;
    float releaseTauSec;
    float releaseCoeff;
    float attackCoeff;
    float gainEnvelope;
    float arr256[256];
    float arr512[512];
};
