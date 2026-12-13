#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "viper/ViPER.h"
#include "viper/effects/SoftwareLimiter.h"

namespace {

constexpr std::array<uint32_t, 4> kSampleRates = {44100U, 48000U, 88200U, 96000U};
constexpr uint32_t kLookahead = 256U;
constexpr double kReleaseTauSec = 0.080;
constexpr double kAttackTauSec = 0.00035;
constexpr double kPi = 3.14159265358979323846;

bool BitEqual(float a, float b) {
    uint32_t ua = 0;
    uint32_t ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

void ProcessViPERBlocks(
    ViPER &viper, std::vector<float> &interleaved, uint32_t chunk_frames = 512U
) {
    const uint32_t total_frames = static_cast<uint32_t>(interleaved.size() / 2U);
    std::vector<float> chunk(static_cast<size_t>(chunk_frames) * 2U, 0.0f);
    uint32_t offset = 0;
    while (offset < total_frames) {
        const uint32_t count = std::min(chunk_frames, total_frames - offset);
        std::copy_n(
            interleaved.data() + static_cast<size_t>(offset) * 2U,
            static_cast<size_t>(count) * 2U,
            chunk.data()
        );
        viper.Process(chunk, count);
        std::copy_n(
            chunk.data(),
            static_cast<size_t>(count) * 2U,
            interleaved.data() + static_cast<size_t>(offset) * 2U
        );
        offset += count;
    }
}

double ComputeRms(const float *data, size_t count) {
    if (count == 0U) return 0.0;
    double sum_sq = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double v = static_cast<double>(data[i]);
        sum_sq += v * v;
    }
    return std::sqrt(sum_sq / static_cast<double>(count));
}

double ComputeSinusoidThd(
    const float *samples, size_t count, double freq_hz, uint32_t fs
) {
    if (count == 0U || fs == 0U) return 0.0;
    double fund_power = 0.0;
    double harm_power = 0.0;
    for (int h = 1; h <= 10; ++h) {
        const double f_h = freq_hz * static_cast<double>(h);
        if (f_h >= 0.5 * static_cast<double>(fs)) break;
        const double w = 2.0 * kPi * f_h / static_cast<double>(fs);
        double re = 0.0;
        double im = 0.0;
        for (size_t n = 0; n < count; ++n) {
            const double x = static_cast<double>(samples[n]);
            const double angle = w * static_cast<double>(n);
            re += x * std::cos(angle);
            im -= x * std::sin(angle);
        }
        const double power = re * re + im * im;
        if (h == 1) {
            fund_power = power;
        } else {
            harm_power += power;
        }
    }
    if (fund_power <= 0.0) return std::numeric_limits<double>::infinity();
    return std::sqrt(harm_power / fund_power);
}

class NaiveReferenceLimiter {
public:
    explicit NaiveReferenceLimiter(uint32_t fs, float gate) :
        gate_(gate),
        write_index_(0),
        gain_envelope_(1.0f) {
        delay_.fill(0.0f);
        release_coeff_ = static_cast<float>(
            1.0 - std::exp(-1.0 / (kReleaseTauSec * static_cast<double>(fs)))
        );
        attack_coeff_ = static_cast<float>(
            1.0 - std::exp(-1.0 / (kAttackTauSec * static_cast<double>(fs)))
        );
    }

    float Process(float sample) {
        if (!std::isfinite(sample)) sample = 0.0f;

        const float delayed = delay_[write_index_];
        float window_peak = 0.0f;
        for (uint32_t i = 0; i < kLookahead; ++i) {
            const float v = std::fabs(delay_[i]);
            if (v > window_peak) window_peak = v;
        }

        const float target_gain = window_peak > gate_ ? gate_ / window_peak : 1.0f;
        float gain = 1.0f;
        if (target_gain < gain_envelope_) {
            gain = gain_envelope_ + attack_coeff_ * (target_gain - gain_envelope_);
        } else {
            gain = gain_envelope_ + release_coeff_ * (1.0f - gain_envelope_) + 1e-25f;
            if (gain > target_gain) gain = target_gain;
        }
        if (gain > 1.0f) gain = 1.0f;

        float out = delayed * gain;
        if (std::fabs(out) > gate_) {
            gain = gate_ / std::fabs(delayed);
            out = std::copysign(gate_, delayed);
        }
        gain_envelope_ = gain;

        delay_[write_index_] = sample;
        write_index_ = (write_index_ + 1U) & (kLookahead - 1U);
        return out;
    }

private:
    float gate_;
    float release_coeff_;
    float attack_coeff_;
    uint32_t write_index_;
    float gain_envelope_;
    std::array<float, kLookahead> delay_;
};

uint32_t XorShift32(uint32_t &state) {
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    return state;
}

bool TestLookaheadInvariant() {
    // Subtest 1A: Exact 256-sample sub-threshold alignment at 44100 and 96000 Hz.
    for (const uint32_t fs : {44100U, 96000U}) {
        SoftwareLimiter lim;
        lim.SetSamplingRate(fs);
        lim.SetGate(0.9f);
        lim.Reset();

        for (uint32_t t = 0; t < 1024U; ++t) {
            const float in = (t == 100U) ? 0.5f : 0.0f;
            const float out = lim.Process(in);
            const float expected = (t == 356U) ? 0.5f : 0.0f;
            if (!BitEqual(out, expected)) {
                std::cerr << "[FAIL] LookaheadInvariant 1A fs=" << fs << " t=" << t
                          << " out=" << out << " expected=" << expected << "\n";
                return false;
            }
        }
    }

    // Subtest 1B: Lookahead pre-attenuation & release start boundary at 48000 Hz.
    {
        constexpr uint32_t fs = 48000U;
        SoftwareLimiter lim;
        lim.SetSamplingRate(fs);
        lim.SetGate(0.5f);
        lim.Reset();

        std::vector<float> out(701U, 0.0f);
        for (uint32_t t = 0; t <= 700U; ++t) {
            const float in = (t == 300U) ? 2.0f : 0.1f;
            out[t] = lim.Process(in);
        }

        for (uint32_t t = 256U; t <= 300U; ++t) {
            if (std::fabs(out[t] - 0.1f) >= 1e-7f) {
                std::cerr << "[FAIL] LookaheadInvariant 1B pre-window t=" << t
                          << " out=" << out[t] << "\n";
                return false;
            }
        }
        if (out[301] >= 0.098f) {
            std::cerr << "[FAIL] LookaheadInvariant 1B pre-attenuation t=301 out="
                      << out[301] << "\n";
            return false;
        }
        if (std::fabs(out[556] - 0.5f) > 1e-6f || std::fabs(out[556]) > 0.5f) {
            std::cerr << "[FAIL] LookaheadInvariant 1B peak exit t=556 out=" << out[556]
                      << "\n";
            return false;
        }
        const float gain_556 = out[556] / 2.0f;
        const float gain_557 = out[557] / 0.1f;
        if (gain_557 <= gain_556) {
            std::cerr << "[FAIL] LookaheadInvariant 1B release start t=557 gain_557="
                      << gain_557 << " <= gain_556=" << gain_556 << "\n";
            return false;
        }
    }

    // Subtest 1C: Bit-exact O(256) sliding-window oracle over 4096 adversarial samples.
    for (const uint32_t fs : {44100U, 96000U}) {
        SoftwareLimiter lim;
        lim.SetSamplingRate(fs);
        lim.SetGate(0.5f);
        lim.Reset();

        NaiveReferenceLimiter oracle(fs, 0.5f);
        uint32_t rng = 0x12345678U ^ fs;

        for (uint32_t t = 0; t < 4096U; ++t) {
            float sample = 0.0f;
            const uint32_t phase = t % 512U;
            if (phase < 64U) {
                sample = 0.0f;
            } else if (phase < 128U) {
                sample = 0.2f * ((phase & 1U) != 0U ? 1.0f : -1.0f);
            } else if (phase < 192U) {
                sample = (static_cast<float>(phase - 128U) / 64.0f) * 3.5f;
            } else if (phase < 256U) {
                sample = (static_cast<float>(256U - phase) / 64.0f) * -3.5f;
            } else {
                const uint32_t r = XorShift32(rng);
                const float unit = static_cast<float>(r & 0xFFFFU) / 32768.0f - 1.0f;
                sample = unit * ((r & 0x10000U) != 0U ? 3.5f : 0.3f);
            }

            const float got = lim.Process(sample);
            const float expected = oracle.Process(sample);
            if (!BitEqual(got, expected)) {
                std::cerr << "[FAIL] LookaheadInvariant 1C oracle mismatch fs=" << fs
                          << " t=" << t << " got=" << got << " expected=" << expected
                          << "\n";
                return false;
            }
        }
    }

    return true;
}

bool TestAttackAndReleaseConsistency() {
    constexpr std::array<double, 6> kCheckpointsSec = {
        0.010, 0.050, 0.100, 0.200, 0.400, 0.800
    };
    std::array<std::array<double, 6>, 4> gains_by_rate{};
    double g44_at_2205 = 0.0;
    double g96_at_2205 = 0.0;

    for (size_t ri = 0; ri < kSampleRates.size(); ++ri) {
        const uint32_t fs = kSampleRates[ri];

        // Subtest 2A: 0.35 ms smoothed attack envelope.
        {
            SoftwareLimiter lim;
            lim.SetSamplingRate(fs);
            lim.SetGate(0.5f);
            lim.Reset();

            const uint32_t k_max = static_cast<uint32_t>(std::ceil(0.002 * fs));
            std::vector<float> out(301U + k_max, 0.0f);
            for (uint32_t t = 0; t <= 300U + k_max; ++t) {
                const float in = (t < 300U) ? 0.1f : 2.0f;
                out[t] = lim.Process(in);
            }

            const float attack_coeff = static_cast<float>(
                1.0 - std::exp(-1.0 / (kAttackTauSec * static_cast<double>(fs)))
            );
            for (uint32_t k = 1U; k <= k_max; ++k) {
                const float measured_gain = out[300U + k] / 0.1f;
                const float expected_gain =
                    0.25f + 0.75f * std::pow(1.0f - attack_coeff, static_cast<float>(k));
                if (std::fabs(measured_gain - expected_gain) > 1e-5f) {
                    std::cerr << "[FAIL] AttackAndReleaseConsistency 2A fs=" << fs
                              << " k=" << k << " measured=" << measured_gain
                              << " expected=" << expected_gain << "\n";
                    return false;
                }
            }

            const uint32_t n_tau =
                static_cast<uint32_t>(std::llround(kAttackTauSec * fs));
            const float gain_tau = out[300U + n_tau] / 0.1f;
            const float norm_drop = (1.0f - gain_tau) / 0.75f;
            if (norm_drop < 0.58f || norm_drop > 0.68f) {
                std::cerr << "[FAIL] AttackAndReleaseConsistency 2A tau drop fs=" << fs
                          << " norm_drop=" << norm_drop << "\n";
                return false;
            }
        }

        // Subtest 2B: 80 ms time-domain release consistency.
        {
            SoftwareLimiter lim;
            lim.SetSamplingRate(fs);
            lim.SetGate(0.5f);
            lim.Reset();

            const uint32_t total = 301U + fs;
            std::vector<float> out(total, 0.0f);
            for (uint32_t t = 0; t < total; ++t) {
                const float in = (t == 300U) ? 2.0f : 0.1f;
                out[t] = lim.Process(in);
            }

            const uint32_t t_rel0 = 300U + kLookahead;
            if (std::fabs(out[t_rel0] / 2.0f - 0.25f) > 1e-6f) {
                std::cerr << "[FAIL] AttackAndReleaseConsistency 2B t_rel0 gain fs=" << fs
                          << " gain=" << (out[t_rel0] / 2.0f) << "\n";
                return false;
            }

            if (fs == 44100U)
                g44_at_2205 = static_cast<double>(out[t_rel0 + 2205U]) / 0.1;
            if (fs == 96000U)
                g96_at_2205 = static_cast<double>(out[t_rel0 + 2205U]) / 0.1;

            for (size_t ci = 0; ci < kCheckpointsSec.size(); ++ci) {
                const double t_sec = kCheckpointsSec[ci];
                const uint32_t idx =
                    t_rel0 + static_cast<uint32_t>(std::llround(t_sec * fs));
                const double gain_meas = static_cast<double>(out[idx]) / 0.1;
                const double g_theo = 1.0 - 0.75 * std::exp(-t_sec / kReleaseTauSec);
                gains_by_rate[ri][ci] = gain_meas;
                // Up to +400 ms stays within 2e-5; at +800 ms (~0.99997), float32
                // half-ULP quantization of gain_envelope_ stalls near ~0.99977..0.99990.
                const double tol = (t_sec <= 0.400) ? 2e-5 : 3e-4;
                if (std::fabs(gain_meas - g_theo) > tol) {
                    std::cerr << "[FAIL] AttackAndReleaseConsistency 2B fs=" << fs
                              << " t=" << t_sec << " meas=" << gain_meas
                              << " theo=" << g_theo << "\n";
                    return false;
                }
            }
        }
    }

    for (size_t ci = 0; ci < kCheckpointsSec.size(); ++ci) {
        double mn = gains_by_rate[0][ci];
        double mx = gains_by_rate[0][ci];
        for (size_t ri = 1; ri < kSampleRates.size(); ++ri) {
            mn = std::min(mn, gains_by_rate[ri][ci]);
            mx = std::max(mx, gains_by_rate[ri][ci]);
        }
        const double spread_tol = (kCheckpointsSec[ci] <= 0.400) ? 1e-5 : 2e-4;
        if (mx - mn > spread_tol) {
            std::cerr << "[FAIL] AttackAndReleaseConsistency 2B cross-rate spread at cp="
                      << kCheckpointsSec[ci] << " spread=" << (mx - mn) << "\n";
            return false;
        }
    }

    if (std::fabs(g44_at_2205 - g96_at_2205) <= 0.15) {
        std::cerr << "[FAIL] AttackAndReleaseConsistency 2B sample-count divergence "
                     "failed g44="
                  << g44_at_2205 << " g96=" << g96_at_2205 << "\n";
        return false;
    }

    return true;
}

bool TestKickPlus1kHzCarrier() {
    constexpr float kGate = 0.5f;
    constexpr std::array<double, 5> kCheckpointsSec = {0.050, 0.100, 0.200, 0.400, 0.800};
    std::array<std::array<double, 5>, 4> gain_db_by_rate{};

    for (size_t ri = 0; ri < kSampleRates.size(); ++ri) {
        const uint32_t fs = kSampleRates[ri];
        SoftwareLimiter lim;
        lim.SetSamplingRate(fs);
        lim.SetGate(kGate);
        lim.Reset();

        const uint32_t n_pre = 512U;
        const uint32_t n_kick = static_cast<uint32_t>(std::llround(0.020 * fs));
        const uint32_t n_post = fs;
        const uint32_t n_flush = 512U;
        const uint32_t total = n_pre + n_kick + n_post + n_flush;

        std::vector<float> in(total, 0.0f);
        uint32_t t_last_over = 0;
        float input_peak = 0.0f;

        for (uint32_t t = 0; t < n_pre; ++t) {
            in[t] = 0.1f * static_cast<float>(std::sin(2.0 * kPi * 1000.0 * t / fs));
        }
        for (uint32_t k = 0; k < n_kick; ++k) {
            const double t_rel = static_cast<double>(k) / static_cast<double>(fs);
            const float v = static_cast<float>(
                2.0 * std::exp(-t_rel / 0.004) * std::cos(2.0 * kPi * 65.0 * t_rel)
            );
            in[n_pre + k] = v;
            if (std::fabs(v) > kGate) t_last_over = n_pre + k;
            input_peak = std::max(input_peak, std::fabs(v));
        }
        for (uint32_t k = 0; k < n_post; ++k) {
            in[n_pre + n_kick + k] =
                0.1f * static_cast<float>(std::sin(2.0 * kPi * 1000.0 * k / fs));
        }

        if (input_peak < 1.8f || t_last_over < n_pre) {
            std::cerr << "[FAIL] KickPlus1kHzCarrier invalid kick stimulus fs=" << fs
                      << "\n";
            return false;
        }

        std::vector<float> out(total, 0.0f);
        float max_out = 0.0f;
        for (uint32_t t = 0; t < total; ++t) {
            out[t] = lim.Process(in[t]);
            if (!std::isfinite(out[t])) {
                std::cerr << "[FAIL] KickPlus1kHzCarrier non-finite output fs=" << fs
                          << " t=" << t << "\n";
                return false;
            }
            max_out = std::max(max_out, std::fabs(out[t]));
        }

        if (max_out > kGate) {
            std::cerr << "[FAIL] KickPlus1kHzCarrier ceiling exceeded fs=" << fs
                      << " max_out=" << max_out << "\n";
            return false;
        }
        const double peak_atten_db = 20.0 * std::log10(input_peak / max_out);
        if (peak_atten_db < 12.0) {
            std::cerr << "[FAIL] KickPlus1kHzCarrier insufficient peak atten fs=" << fs
                      << " db=" << peak_atten_db << "\n";
            return false;
        }

        const uint32_t t_rel0 = t_last_over + kLookahead;
        const uint32_t n_win = fs / 100U;
        const double rms_ref = 0.1 / std::sqrt(2.0);

        for (size_t ci = 0; ci < kCheckpointsSec.size(); ++ci) {
            const uint32_t center =
                t_rel0 + static_cast<uint32_t>(std::llround(kCheckpointsSec[ci] * fs));
            const uint32_t start = center - n_win / 2U;
            const double rms_out = ComputeRms(&out[start], n_win);
            const double gain_db = 20.0 * std::log10(rms_out / rms_ref);
            gain_db_by_rate[ri][ci] = gain_db;

            if (ci > 0U && gain_db <= gain_db_by_rate[ri][ci - 1U]) {
                std::cerr << "[FAIL] KickPlus1kHzCarrier non-monotonic recovery fs=" << fs
                          << " ci=" << ci << " prev=" << gain_db_by_rate[ri][ci - 1U]
                          << " curr=" << gain_db << "\n";
                return false;
            }
        }

        if (gain_db_by_rate[ri][4] < -0.02) {
            std::cerr << "[FAIL] KickPlus1kHzCarrier +800ms incomplete recovery fs=" << fs
                      << " gain_db=" << gain_db_by_rate[ri][4] << "\n";
            return false;
        }
    }

    for (size_t ci = 0; ci < kCheckpointsSec.size(); ++ci) {
        double mn = gain_db_by_rate[0][ci];
        double mx = gain_db_by_rate[0][ci];
        for (size_t ri = 1; ri < kSampleRates.size(); ++ri) {
            mn = std::min(mn, gain_db_by_rate[ri][ci]);
            mx = std::max(mx, gain_db_by_rate[ri][ci]);
        }
        if (mx - mn > 0.08) {
            std::cerr << "[FAIL] KickPlus1kHzCarrier cross-rate spread at cp="
                      << kCheckpointsSec[ci] << " spread_db=" << (mx - mn) << "\n";
            return false;
        }
    }

    return true;
}

bool TestStrongBassTransients() {
    constexpr float kGate = 0.5f;

    // Subtest 4A: Strong 55 Hz bass transient burst across all 4 sample rates.
    for (const uint32_t fs : kSampleRates) {
        SoftwareLimiter lim;
        lim.SetSamplingRate(fs);
        lim.SetGate(kGate);
        lim.Reset();

        const uint32_t n_lead = 256U;
        // 0.20 s is an exact 11 cycles of 55 Hz, avoiding input discontinuity at tail.
        const uint32_t n_burst = static_cast<uint32_t>(std::llround(0.20 * fs));
        const uint32_t n_tail = static_cast<uint32_t>(std::llround(0.50 * fs));
        const uint32_t n_flush = 512U;
        const uint32_t total = n_lead + n_burst + n_tail + n_flush;

        std::vector<float> out(total, 0.0f);
        float max_abs = 0.0f;
        for (uint32_t t = 0; t < total; ++t) {
            float in = 0.0f;
            if (t >= n_lead && t < n_lead + n_burst) {
                const uint32_t k = t - n_lead;
                in = 1.8f * static_cast<float>(std::sin(2.0 * kPi * 55.0 * k / fs));
            } else if (t >= n_lead + n_burst && t < n_lead + n_burst + n_tail) {
                const uint32_t k = t - n_lead;
                in = 0.1f * static_cast<float>(std::sin(2.0 * kPi * 55.0 * k / fs));
            }
            out[t] = lim.Process(in);
            if (!std::isfinite(out[t])) {
                std::cerr << "[FAIL] StrongBassTransients 4A non-finite fs=" << fs
                          << "\n";
                return false;
            }
            max_abs = std::max(max_abs, std::fabs(out[t]));
        }

        if (max_abs > kGate) {
            std::cerr << "[FAIL] StrongBassTransients 4A ceiling violated fs=" << fs
                      << " max_abs=" << max_abs << "\n";
            return false;
        }

        const uint32_t burst_out_start = n_lead + kLookahead + 1U;
        const uint32_t burst_out_end = n_lead + n_burst + kLookahead;
        for (uint32_t t = burst_out_start; t < burst_out_end; ++t) {
            if (std::fabs(out[t] - out[t - 1U]) > 0.05f) {
                std::cerr << "[FAIL] StrongBassTransients 4A step glitch fs=" << fs
                          << " t=" << t << " step=" << std::fabs(out[t] - out[t - 1U])
                          << "\n";
                return false;
            }
        }

        const uint32_t final_start =
            n_lead + n_burst + kLookahead + static_cast<uint32_t>(0.45 * fs);
        const uint32_t final_end = n_lead + n_burst + kLookahead + n_tail;
        float tail_peak = 0.0f;
        for (uint32_t t = final_start; t < final_end; ++t) {
            tail_peak = std::max(tail_peak, std::fabs(out[t]));
        }
        if (tail_peak < 0.098f || tail_peak > 0.101f) {
            std::cerr << "[FAIL] StrongBassTransients 4A tail recovery fs=" << fs
                      << " tail_peak=" << tail_peak << "\n";
            return false;
        }
    }

    // Subtest 4B: Sustained over-threshold bass tone THD.
    auto check_sustained_thd = [&](uint32_t fs, double freq_hz, double max_thd) -> bool {
        SoftwareLimiter lim;
        lim.SetSamplingRate(fs);
        lim.SetGate(kGate);
        lim.Reset();

        const uint32_t n_sig = fs;
        const uint32_t total = n_sig + 512U;
        std::vector<float> out(total, 0.0f);
        for (uint32_t t = 0; t < total; ++t) {
            const float in =
                (t < n_sig)
                    ? 2.0f * static_cast<float>(std::sin(2.0 * kPi * freq_hz * t / fs))
                    : 0.0f;
            out[t] = lim.Process(in);
            if (!std::isfinite(out[t]) || std::fabs(out[t]) > kGate) {
                std::cerr << "[FAIL] StrongBassTransients 4B ceiling fs=" << fs
                          << " f=" << freq_hz << " out=" << out[t] << "\n";
                return false;
            }
        }

        const size_t settle_start = static_cast<size_t>(fs / 2U) + kLookahead;
        const size_t settle_count = static_cast<size_t>(fs / 2U);
        const double thd =
            ComputeSinusoidThd(&out[settle_start], settle_count, freq_hz, fs);
        if (!std::isfinite(thd) || thd >= max_thd) {
            std::cerr << "[FAIL] StrongBassTransients 4B THD fs=" << fs
                      << " f=" << freq_hz << " thd=" << thd << " limit=" << max_thd
                      << "\n";
            return false;
        }
        return true;
    };

    if (!check_sustained_thd(44100U, 100.0, 0.001)) return false;
    if (!check_sustained_thd(96000U, 200.0, 0.001)) return false;
    for (const uint32_t fs : kSampleRates) {
        if (!check_sustained_thd(fs, 60.0, 0.06)) return false;
    }

    // Subtest 4C: Steady DC overload zero-ripple check.
    {
        SoftwareLimiter lim;
        lim.SetSamplingRate(48000U);
        lim.SetGate(kGate);
        lim.Reset();

        for (uint32_t t = 0; t < 2000U; ++t) {
            const float out = lim.Process(2.0f);
            if (t >= 512U && std::fabs(out - kGate) > 1e-6f) {
                std::cerr << "[FAIL] StrongBassTransients 4C DC ripple t=" << t
                          << " out=" << out << "\n";
                return false;
            }
        }
    }

    return true;
}

bool TestBroadbandGainRecovery() {
    constexpr float kGate = 0.5f;
    constexpr std::array<double, 6> kFreqs = {
        100.0, 300.0, 1000.0, 3000.0, 6000.0, 11000.0
    };
    constexpr std::array<double, 5> kCheckpointsSec = {0.050, 0.100, 0.200, 0.400, 0.800};

    auto eval_carrier = [&](uint32_t sample_idx, uint32_t fs) -> float {
        double sum = 0.0;
        const double t = static_cast<double>(sample_idx) / static_cast<double>(fs);
        for (const double f : kFreqs) {
            sum += std::sin(2.0 * kPi * f * t);
        }
        return static_cast<float>(0.035 * sum);
    };

    const double rms_ref = 0.035 * std::sqrt(static_cast<double>(kFreqs.size()) * 0.5);
    std::array<std::array<double, 5>, 4> gr_db_by_rate{};

    for (size_t ri = 0; ri < kSampleRates.size(); ++ri) {
        const uint32_t fs = kSampleRates[ri];
        SoftwareLimiter lim;
        lim.SetSamplingRate(fs);
        lim.SetGate(kGate);
        lim.Reset();

        const uint32_t n_warm = fs / 10U;
        const uint32_t n_burst = static_cast<uint32_t>(std::llround(0.002 * fs));
        const uint32_t n_post = fs;
        const uint32_t n_flush = 512U;
        const uint32_t total = n_warm + n_burst + n_post + n_flush;

        std::vector<float> out(total, 0.0f);
        for (uint32_t t = 0; t < total; ++t) {
            float in = 0.0f;
            if (t < n_warm) {
                in = eval_carrier(t, fs);
            } else if (t < n_warm + n_burst) {
                in = 2.0f;
            } else if (t < n_warm + n_burst + n_post) {
                in = eval_carrier(t - (n_warm + n_burst), fs);
            }
            out[t] = lim.Process(in);
            if (!std::isfinite(out[t]) || std::fabs(out[t]) > kGate) {
                std::cerr << "[FAIL] BroadbandGainRecovery ceiling/finite fs=" << fs
                          << " t=" << t << " out=" << out[t] << "\n";
                return false;
            }
        }

        const uint32_t t_rel0 = n_warm + n_burst + kLookahead;
        const uint32_t n_win = fs / 100U;
        for (size_t ci = 0; ci < kCheckpointsSec.size(); ++ci) {
            const double t_sec = kCheckpointsSec[ci];
            const uint32_t center =
                t_rel0 + static_cast<uint32_t>(std::llround(t_sec * fs));
            const uint32_t start = center - n_win / 2U;
            const double rms_out = ComputeRms(&out[start], n_win);
            const double gain_meas = rms_out / rms_ref;
            const double gain_theo = 1.0 - 0.75 * std::exp(-t_sec / kReleaseTauSec);
            const double gr_db = 20.0 * std::log10(gain_meas);
            const double gr_theo_db = 20.0 * std::log10(gain_theo);
            gr_db_by_rate[ri][ci] = gr_db;

            if (std::fabs(gain_meas - gain_theo) > 0.005
                || std::fabs(gr_db - gr_theo_db) > 0.08) {
                std::cerr << "[FAIL] BroadbandGainRecovery fs=" << fs << " t=" << t_sec
                          << " gain_meas=" << gain_meas << " theo=" << gain_theo
                          << " gr_db=" << gr_db << "\n";
                return false;
            }
        }
    }

    for (size_t ci = 0; ci < kCheckpointsSec.size(); ++ci) {
        double mn = gr_db_by_rate[0][ci];
        double mx = gr_db_by_rate[0][ci];
        for (size_t ri = 1; ri < kSampleRates.size(); ++ri) {
            mn = std::min(mn, gr_db_by_rate[ri][ci]);
            mx = std::max(mx, gr_db_by_rate[ri][ci]);
        }
        if (mx - mn > 0.03) {
            std::cerr << "[FAIL] BroadbandGainRecovery cross-rate spread at cp="
                      << kCheckpointsSec[ci] << " spread_db=" << (mx - mn) << "\n";
            return false;
        }
    }

    return true;
}

bool TestRuntimeSampleRatePropagation() {
    constexpr double kTheo50ms = 0.598554;

    auto verify_limiter_50ms = [&](SoftwareLimiter &lim, uint32_t fs) -> bool {
        const uint32_t n_lead = 300U;
        const uint32_t n_tail = static_cast<uint32_t>(std::llround(0.100 * fs));
        const uint32_t total = n_lead + 1U + n_tail;
        std::vector<float> out(total, 0.0f);
        for (uint32_t t = 0; t < total; ++t) {
            out[t] = lim.Process((t == n_lead) ? 2.0f : 0.1f);
        }
        const uint32_t t_rel0 = n_lead + kLookahead;
        const uint32_t idx = t_rel0 + static_cast<uint32_t>(std::llround(0.050 * fs));
        const double gain_50ms = static_cast<double>(out[idx]) / 0.1;
        if (std::fabs(gain_50ms - kTheo50ms) > 2e-5) {
            std::cerr << "[FAIL] RuntimeSampleRatePropagation 6A fs=" << fs
                      << " gain_50ms=" << gain_50ms << "\n";
            return false;
        }
        return true;
    };

    // Subtest 6A: SoftwareLimiter SetSamplingRate cycle + SetSamplingRate(0).
    {
        SoftwareLimiter lim;
        lim.SetGate(0.5f);
        for (const uint32_t fs : {44100U, 48000U, 88200U, 96000U, 44100U}) {
            lim.SetSamplingRate(fs);
            lim.Reset();
            if (!verify_limiter_50ms(lim, fs)) return false;
        }
        // Without Reset() after settling to gain == 1.0f, plus SetSamplingRate(0).
        lim.SetSamplingRate(96000U);
        lim.SetSamplingRate(0U);
        for (uint32_t i = 0; i < 96000U; ++i) {
            (void) lim.Process(0.1f);
        }
        if (!verify_limiter_50ms(lim, 96000U)) return false;
    }

    // Subtest 6B: ViPER ctor, SetSamplingRate, SetSamplingRate(0), ResetAllEffects,
    // RequestEffectsReset.
    {
        ViPER viper;
        if (viper.GetSamplingRate() != 44100U) {
            std::cerr << "[FAIL] RuntimeSampleRatePropagation 6B initial fs="
                      << viper.GetSamplingRate() << "\n";
            return false;
        }
        viper.SetSamplingRate(0U);
        if (viper.GetSamplingRate() != 44100U) {
            std::cerr << "[FAIL] RuntimeSampleRatePropagation 6B fs(0) altered fs="
                      << viper.GetSamplingRate() << "\n";
            return false;
        }

        viper::ParamValue thresh{};
        thresh.type = viper::ParamValueType::kFloat;
        thresh.float_value = 0.5f;
        if (!viper.DispatchParamValue(
                viper::params::kParamMasterLimiterThreshold, thresh
            )) {
            std::cerr << "[FAIL] RuntimeSampleRatePropagation 6B DispatchParamValue\n";
            return false;
        }

        auto verify_viper_50ms = [&](uint32_t fs, const char *mode_name) -> bool {
            const uint32_t n_lead = 300U;
            const uint32_t n_tail = static_cast<uint32_t>(std::llround(0.100 * fs));
            const uint32_t total_frames = n_lead + 1U + n_tail;
            std::vector<float> buf(static_cast<size_t>(total_frames) * 2U, 0.1f);
            buf[static_cast<size_t>(n_lead) * 2U] = 2.0f;
            buf[static_cast<size_t>(n_lead) * 2U + 1U] = 2.0f;
            ProcessViPERBlocks(viper, buf, 512U);

            for (const float s : buf) {
                if (!std::isfinite(s) || std::fabs(s) > 0.5f) {
                    std::cerr << "[FAIL] RuntimeSampleRatePropagation 6B ceiling mode="
                              << mode_name << " fs=" << fs << " s=" << s << "\n";
                    return false;
                }
            }
            const uint32_t t_rel0 = n_lead + kLookahead;
            const uint32_t idx = t_rel0 + static_cast<uint32_t>(std::llround(0.050 * fs));
            const double gl =
                static_cast<double>(buf[static_cast<size_t>(idx) * 2U]) / 0.1;
            const double gr =
                static_cast<double>(buf[static_cast<size_t>(idx) * 2U + 1U]) / 0.1;
            if (std::fabs(gl - kTheo50ms) > 1e-4 || std::fabs(gr - kTheo50ms) > 1e-4) {
                std::cerr << "[FAIL] RuntimeSampleRatePropagation 6B mode=" << mode_name
                          << " fs=" << fs << " gl=" << gl << " gr=" << gr << "\n";
                return false;
            }
            return true;
        };

        for (const uint32_t fs : {44100U, 96000U, 88200U, 48000U, 44100U}) {
            // Direct SetSamplingRate (settle first).
            viper.SetSamplingRate(fs);
            if (!verify_viper_50ms(fs, "direct")) return false;

            // SetSamplingRate + ResetAllEffects.
            viper.SetSamplingRate(fs);
            viper.ResetAllEffects();
            viper.DispatchParamValue(viper::params::kParamMasterLimiterThreshold, thresh);
            if (!verify_viper_50ms(fs, "ResetAllEffects")) return false;

            // SetSamplingRate + RequestEffectsReset.
            viper.SetSamplingRate(fs);
            viper.RequestEffectsReset();
            std::vector<float> settle(512U * 2U, 0.0f);
            viper.Process(settle, 512U);
            viper.DispatchParamValue(viper::params::kParamMasterLimiterThreshold, thresh);
            if (!verify_viper_50ms(fs, "RequestEffectsReset")) return false;
        }
    }

    return true;
}

bool TestOutputCeilingEnforcement() {
    constexpr std::array<float, 6> kGates = {1e-6f, 0.1f, 0.3f, 0.5f, 0.7f, 0.999999f};

    // Subtest 7A: Extreme & 1-ULP stress across all 4 sample rates.
    for (const uint32_t fs : kSampleRates) {
        const uint32_t ulp_count = (fs == 44100U || fs == 96000U) ? 20000U : 2000U;
        for (const float gate : kGates) {
            SoftwareLimiter lim;
            lim.SetSamplingRate(fs);
            lim.SetGate(gate);
            lim.Reset();

            const std::array<float, 14> extremes = {
                10.0f,
                -10.0f,
                1e6f,
                -1e6f,
                std::numeric_limits<float>::max(),
                -std::numeric_limits<float>::max(),
                std::numeric_limits<float>::min(),
                -std::numeric_limits<float>::min(),
                1e-40f,
                -1e-40f,
                0.0f,
                -0.0f,
                std::nextafter(gate, 10.0f),
                -std::nextafter(gate, 10.0f)
            };

            auto check_sample = [&](float in) -> bool {
                const float out = lim.Process(in);
                if (!std::isfinite(out) || std::fabs(out) > gate) {
                    std::cerr << "[FAIL] OutputCeilingEnforcement 7A fs=" << fs
                              << " gate=" << gate << " in=" << in << " out=" << out
                              << "\n";
                    return false;
                }
                return true;
            };

            for (const float x : extremes) {
                if (!check_sample(x)) return false;
            }
            for (uint32_t i = 0; i < ulp_count; ++i) {
                const float mult = static_cast<float>(1U + (i % 16U));
                const float base = gate * mult;
                const int ulp_offset = static_cast<int>(i % 17U) - 8;
                float probe = base;
                for (int s = 0; s < std::abs(ulp_offset); ++s) {
                    probe = std::nextafter(
                        probe, ulp_offset >= 0 ? base * 2.0f + 1.0f : 0.0f
                    );
                }
                if ((i & 1U) != 0U) probe = -probe;
                if (!check_sample(probe)) return false;
            }
            for (uint32_t i = 0; i < kLookahead; ++i) {
                if (!check_sample(0.0f)) return false;
            }
        }
    }

    // Subtest 7B: Mid-stream SetGate drops across all 4 sample rates.
    for (const uint32_t fs : kSampleRates) {
        SoftwareLimiter lim;
        lim.SetSamplingRate(fs);
        lim.SetGate(0.9f);
        lim.Reset();

        for (uint32_t t = 0; t < 300U; ++t) {
            const float out = lim.Process(0.8f);
            if (!std::isfinite(out) || std::fabs(out) > 0.9f) {
                std::cerr << "[FAIL] OutputCeilingEnforcement 7B phase1 fs=" << fs
                          << " out=" << out << "\n";
                return false;
            }
        }

        lim.SetGate(0.25f);
        for (uint32_t t = 0; t < 512U; ++t) {
            const float out = lim.Process(0.8f);
            if (!std::isfinite(out) || std::fabs(out) > 0.25f) {
                std::cerr << "[FAIL] OutputCeilingEnforcement 7B drop 0.25 fs=" << fs
                          << " t=" << t << " out=" << out << "\n";
                return false;
            }
        }

        lim.SetGate(1e-6f);
        for (uint32_t t = 0; t < 512U; ++t) {
            const float out = lim.Process(0.8f);
            if (!std::isfinite(out) || std::fabs(out) > 1e-6f) {
                std::cerr << "[FAIL] OutputCeilingEnforcement 7B drop 1e-6 fs=" << fs
                          << " t=" << t << " out=" << out << "\n";
                return false;
            }
        }
    }

    return true;
}

bool TestNonFiniteAndInvalidInputs() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float snan = std::numeric_limits<float>::signaling_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();
    const float denorm = std::numeric_limits<float>::denorm_min();

    // Subtest 8A: Non-finite audio samples (SoftwareLimiter & ViPER).
    for (const uint32_t fs : {44100U, 96000U}) {
        SoftwareLimiter lim;
        lim.SetSamplingRate(fs);
        lim.SetGate(0.5f);
        lim.Reset();

        const uint32_t n_tail = static_cast<uint32_t>(std::llround(0.6 * fs));
        const uint32_t total = 307U + n_tail;
        std::vector<float> out(total, 0.0f);
        for (uint32_t t = 0; t < total; ++t) {
            float in = 0.2f;
            if (t == 300U)
                in = qnan;
            else if (t == 301U)
                in = -qnan;
            else if (t == 302U)
                in = snan;
            else if (t == 303U)
                in = pinf;
            else if (t == 304U)
                in = ninf;
            else if (t == 305U)
                in = -0.0f;
            else if (t == 306U)
                in = denorm;
            out[t] = lim.Process(in);
            if (!std::isfinite(out[t]) || std::fabs(out[t]) > 0.5f) {
                std::cerr << "[FAIL] NonFiniteAndInvalidInputs 8A fs=" << fs << " t=" << t
                          << " out=" << out[t] << "\n";
                return false;
            }
        }
        for (uint32_t t = 556U; t <= 560U; ++t) {
            if (out[t] != 0.0f) {
                std::cerr
                    << "[FAIL] NonFiniteAndInvalidInputs 8A non-zero sanitized slot "
                       "t="
                    << t << " out=" << out[t] << "\n";
                return false;
            }
        }
        if (std::fabs(out.back() - 0.2f) >= 1e-3f) {
            std::cerr << "[FAIL] NonFiniteAndInvalidInputs 8A tail recovery out="
                      << out.back() << "\n";
            return false;
        }

        ViPER viper;
        viper.SetSamplingRate(fs);
        viper.ResetAllEffects();
        viper.ApplyMasterLimiter({0.5f, 1.0f, 0.0f});

        std::vector<float> stereo(4096U * 2U, 0.2f);
        stereo[100U * 2U] = qnan;
        stereo[100U * 2U + 1U] = pinf;
        stereo[101U * 2U] = ninf;
        stereo[101U * 2U + 1U] = -qnan;
        ProcessViPERBlocks(viper, stereo, 512U);
        for (size_t i = 0; i < stereo.size(); ++i) {
            if (!std::isfinite(stereo[i]) || std::fabs(stereo[i]) > 0.5f) {
                std::cerr << "[FAIL] NonFiniteAndInvalidInputs 8A ViPER stereo i=" << i
                          << " val=" << stereo[i] << "\n";
                return false;
            }
        }
    }

    // Subtest 8B: Invalid SetGate arguments.
    {
        const std::array<float, 7> invalid_gates = {
            qnan, pinf, ninf, 0.0f, -0.5f, -std::numeric_limits<float>::max(), 1e-9f
        };
        for (const float g : invalid_gates) {
            SoftwareLimiter lim;
            lim.SetSamplingRate(48000U);
            lim.SetGate(g);
            lim.Reset();
            for (uint32_t t = 0; t < 600U; ++t) {
                const float out = lim.Process(1.0f);
                if (!std::isfinite(out) || std::fabs(out) > 1e-6f) {
                    std::cerr << "[FAIL] NonFiniteAndInvalidInputs 8B SetGate(" << g
                              << ") out=" << out << "\n";
                    return false;
                }
            }
        }
    }

    // Subtest 8C: Invalid & custom SetReleaseTauSec arguments.
    {
        auto run_tau_seq = [](float tau) -> std::vector<float> {
            SoftwareLimiter lim;
            lim.SetSamplingRate(48000U);
            lim.SetGate(0.5f);
            lim.SetReleaseTauSec(tau);
            lim.Reset();
            std::vector<float> seq(1000U, 0.0f);
            for (uint32_t t = 0; t < 1000U; ++t) {
                seq[t] = lim.Process((t == 300U) ? 2.0f : 0.1f);
            }
            return seq;
        };

        const std::vector<float> ref_min = run_tau_seq(0.0001f);
        for (const float bad_tau : {qnan, pinf, ninf, 0.0f, -1.0f, 5e-5f}) {
            const std::vector<float> got = run_tau_seq(bad_tau);
            for (size_t i = 0; i < got.size(); ++i) {
                if (!BitEqual(got[i], ref_min[i])) {
                    std::cerr << "[FAIL] NonFiniteAndInvalidInputs 8C tau=" << bad_tau
                              << " diff at i=" << i << "\n";
                    return false;
                }
            }
        }

        SoftwareLimiter lim;
        lim.SetSamplingRate(48000U);
        lim.SetGate(0.5f);
        lim.SetReleaseTauSec(0.250f);
        lim.Reset();
        const uint32_t n_lead = 300U;
        const uint32_t n_tail = 4800U;
        std::vector<float> out(n_lead + 1U + n_tail, 0.0f);
        for (size_t t = 0; t < out.size(); ++t) {
            out[t] = lim.Process((t == n_lead) ? 2.0f : 0.1f);
        }
        const uint32_t idx_50ms = n_lead + kLookahead + 2400U;
        const float gain_50ms = out[idx_50ms] / 0.1f;
        const float expected = 1.0f - 0.75f * std::exp(-0.050f / 0.250f);
        if (std::fabs(gain_50ms - expected) > 1e-5f) {
            std::cerr << "[FAIL] NonFiniteAndInvalidInputs 8C custom tau=0.250 gain="
                      << gain_50ms << " expected=" << expected << "\n";
            return false;
        }
    }

    return true;
}

bool TestStereoBehavior() {
    for (const uint32_t fs : {44100U, 96000U}) {
        // Subtest 9A: Channel independence (L overload, R quiet).
        {
            ViPER viper;
            viper.SetSamplingRate(fs);
            viper.ResetAllEffects();
            viper.ApplyMasterLimiter({0.5f, 1.0f, 0.0f});

            const uint32_t n_lead = 300U;
            const uint32_t n_tail = fs / 2U;
            const uint32_t total_frames = n_lead + 1U + n_tail;
            std::vector<float> buf(static_cast<size_t>(total_frames) * 2U, 0.1f);
            buf[static_cast<size_t>(n_lead) * 2U] = 2.0f;
            buf[static_cast<size_t>(n_lead) * 2U + 1U] = 0.1f;
            ProcessViPERBlocks(viper, buf, 512U);

            const uint32_t t_peak = n_lead + kLookahead;
            if (std::fabs(buf[static_cast<size_t>(t_peak) * 2U]) > 0.5f) {
                std::cerr << "[FAIL] StereoBehavior 9A L peak fs=" << fs << "\n";
                return false;
            }
            const uint32_t idx_50ms =
                t_peak + static_cast<uint32_t>(std::llround(0.050 * fs));
            const double gl_50ms =
                static_cast<double>(buf[static_cast<size_t>(idx_50ms) * 2U]) / 0.1;
            if (std::fabs(gl_50ms - 0.598554) > 1e-4) {
                std::cerr << "[FAIL] StereoBehavior 9A L recovery fs=" << fs
                          << " gl=" << gl_50ms << "\n";
                return false;
            }
            for (uint32_t f = kLookahead; f < total_frames; ++f) {
                const float r = buf[static_cast<size_t>(f) * 2U + 1U];
                if (std::fabs(r - 0.1f) > 1e-7f) {
                    std::cerr << "[FAIL] StereoBehavior 9A R pumping fs=" << fs
                              << " frame=" << f << " r=" << r << "\n";
                    return false;
                }
            }
        }

        // Subtest 9B: Stereo symmetry & pre-limiter output_volume / pan scaling.
        {
            ViPER viper;
            viper.SetSamplingRate(fs);
            viper.ResetAllEffects();
            viper.ApplyMasterLimiter({0.5f, 1.0f, 0.0f});

            const uint32_t total_frames = 1024U + fs / 4U;
            std::vector<float> buf(static_cast<size_t>(total_frames) * 2U, 0.1f);
            buf[300U * 2U] = 2.0f;
            buf[300U * 2U + 1U] = 2.0f;
            ProcessViPERBlocks(viper, buf, 512U);

            for (uint32_t f = 0; f < total_frames; ++f) {
                const float l = buf[static_cast<size_t>(f) * 2U];
                const float r = buf[static_cast<size_t>(f) * 2U + 1U];
                if (!BitEqual(l, r)) {
                    std::cerr << "[FAIL] StereoBehavior 9B symmetry fs=" << fs
                              << " frame=" << f << " l=" << l << " r=" << r << "\n";
                    return false;
                }
            }
        }
        {
            ViPER viper;
            viper.SetSamplingRate(fs);
            viper.ResetAllEffects();
            viper.ApplyMasterLimiter({0.4f, 1.5f, -0.5f});

            std::vector<float> buf(1024U * 2U, 0.8f);
            ProcessViPERBlocks(viper, buf, 512U);
            for (size_t i = 0; i < buf.size(); ++i) {
                if (!std::isfinite(buf[i]) || std::fabs(buf[i]) > 0.4f) {
                    std::cerr << "[FAIL] StereoBehavior 9B pan/vol ceiling fs=" << fs
                              << " i=" << i << " val=" << buf[i] << "\n";
                    return false;
                }
            }
        }
    }

    return true;
}

struct TestEntry {
    const char *name;
    bool (*fn)();
};

constexpr std::array<TestEntry, 9> kTests = {{
    {"LookaheadInvariant", &TestLookaheadInvariant},
    {"AttackAndReleaseConsistency", &TestAttackAndReleaseConsistency},
    {"KickPlus1kHzCarrier", &TestKickPlus1kHzCarrier},
    {"StrongBassTransients", &TestStrongBassTransients},
    {"BroadbandGainRecovery", &TestBroadbandGainRecovery},
    {"RuntimeSampleRatePropagation", &TestRuntimeSampleRatePropagation},
    {"OutputCeilingEnforcement", &TestOutputCeilingEnforcement},
    {"NonFiniteAndInvalidInputs", &TestNonFiniteAndInvalidInputs},
    {"StereoBehavior", &TestStereoBehavior},
}};

} // namespace

int main(int argc, char **argv) {
    if (argc == 2) {
        const std::string target = argv[1];
        for (const auto &entry : kTests) {
            if (target == entry.name) {
                const bool ok = entry.fn();
                std::cout << (ok ? "[PASS] " : "[FAIL] ") << entry.name << "\n";
                return ok ? 0 : 1;
            }
        }
        std::cerr << "Unknown test case: " << target << "\n";
        return 1;
    }

    if (argc != 1) {
        std::cerr << "Usage: software_limiter_test [TestCaseName]\n";
        return 1;
    }

    int passed = 0;
    for (const auto &entry : kTests) {
        const bool ok = entry.fn();
        std::cout << (ok ? "[PASS] " : "[FAIL] ") << entry.name << "\n";
        if (ok) ++passed;
    }
    std::cout << "Summary: " << passed << "/" << kTests.size() << " passed\n";
    return (passed == static_cast<int>(kTests.size())) ? 0 : 1;
}
