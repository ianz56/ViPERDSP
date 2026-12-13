#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "viper/ViPER.h"

namespace {

constexpr std::array<uint32_t, 4> kSampleRates = {44100U, 48000U, 88200U, 96000U};
constexpr uint32_t kLookahead = 256U;
constexpr double kPi = 3.14159265358979323846;

void ConfigureEngine(ViPER &engine, uint32_t fs, float gate) {
    engine.SetSamplingRate(fs);
    engine.ResetAllEffects();
    viper::MasterLimiterParams lp{};
    lp.threshold = gate;
    lp.output_volume = 1.0f;
    lp.channel_pan = 0.0f;
    engine.ApplyMasterLimiter(lp);
}

void ProcessStereoMonoSignal(
    ViPER &engine,
    const std::vector<float> &mono_in,
    std::vector<float> &mono_out,
    uint64_t &non_finite_count,
    uint64_t &stereo_mismatch_count
) {
    const uint32_t total_frames = static_cast<uint32_t>(mono_in.size());
    mono_out.resize(total_frames);

    constexpr uint32_t kChunkFrames = 512U;
    std::vector<float> block(static_cast<size_t>(kChunkFrames) * 2U, 0.0f);

    uint32_t offset = 0;
    while (offset < total_frames) {
        const uint32_t count = std::min(kChunkFrames, total_frames - offset);
        for (uint32_t i = 0; i < count; ++i) {
            const float x = mono_in[offset + i];
            block[static_cast<size_t>(i) * 2U] = x;
            block[static_cast<size_t>(i) * 2U + 1U] = x;
        }
        engine.Process(block, count);
        for (uint32_t i = 0; i < count; ++i) {
            const float l = block[static_cast<size_t>(i) * 2U];
            const float r = block[static_cast<size_t>(i) * 2U + 1U];
            if (!std::isfinite(l)) ++non_finite_count;
            if (!std::isfinite(r)) ++non_finite_count;
            uint32_t ul = 0;
            uint32_t ur = 0;
            std::memcpy(&ul, &l, sizeof(ul));
            std::memcpy(&ur, &r, sizeof(ur));
            if (ul != ur) ++stereo_mismatch_count;
            mono_out[offset + i] = l;
        }
        offset += count;
    }
}

double ComputeRms(const float *data, uint32_t count) {
    if (count == 0U) return 0.0;
    double sum_sq = 0.0;
    for (uint32_t i = 0; i < count; ++i) {
        const double v = static_cast<double>(data[i]);
        sum_sq += v * v;
    }
    return std::sqrt(sum_sq / static_cast<double>(count));
}

struct ThdResult {
    double thd_pct;
    double thd_db;
};

ThdResult ComputeHarmonicThd(
    const float *samples, uint32_t count, double freq_hz, uint32_t fs
) {
    double fund_power = 0.0;
    double harm_power = 0.0;
    for (int h = 1; h <= 10; ++h) {
        const double f_h = freq_hz * static_cast<double>(h);
        if (f_h >= 0.5 * static_cast<double>(fs)) break;
        const double w = 2.0 * kPi * f_h / static_cast<double>(fs);
        double re = 0.0;
        double im = 0.0;
        for (uint32_t n = 0; n < count; ++n) {
            const double x = static_cast<double>(samples[n]);
            const double ang = w * static_cast<double>(n);
            re += x * std::cos(ang);
            im -= x * std::sin(ang);
        }
        const double p = re * re + im * im;
        if (h == 1) {
            fund_power = p;
        } else {
            harm_power += p;
        }
    }
    const double ratio = (fund_power > 0.0) ? std::sqrt(harm_power / fund_power) : 0.0;
    const double thd_db = (ratio > 0.0) ? 20.0 * std::log10(ratio) : -300.0;
    return {ratio * 100.0, thd_db};
}

struct RateMeasurement {
    uint32_t fs = 0;

    // Test A: Broadband gain reduction at +50, +100, +200, +400, +800 ms
    std::array<double, 5> gr_db{};
    std::array<double, 5> gain_lin{};
    double tau_eff_ms = 0.0;
    uint32_t non_monotonic_steps = 0;

    // Test B: Peak attenuation & ceiling compliance
    float kick_max_out = 0.0f;
    double kick_peak_atten_db = 0.0;
    double kick_overshoot_db = 0.0;
    uint64_t kick_violations = 0;

    float bass60_max_out = 0.0f;
    double bass60_peak_atten_db = 0.0;
    double bass60_overshoot_db = 0.0;
    uint64_t bass60_violations = 0;

    float drop_max_out = 0.0f;
    double drop_overshoot_db = 0.0;
    uint64_t drop_violations = 0;

    // Test C: Low-frequency distortion (50 Hz)
    ThdResult thd_50hz_1x{};
    ThdResult thd_50hz_2x{};

    // Test D: Stability
    float steady_ripple_pp = 0.0f;
    uint64_t alt_sign_flips = 0;
    uint64_t non_finite_count = 0;
    uint64_t stereo_mismatch_count = 0;
};

RateMeasurement RunMeasurementsForRate(uint32_t fs) {
    RateMeasurement res{};
    res.fs = fs;

    // -------------------------------------------------------------------------
    // Test A & Test D (tau_eff, non_monotonic_steps): Kick + 1 kHz carrier
    // -------------------------------------------------------------------------
    {
        constexpr float kGate = 0.5f;
        constexpr float kKickAmp = 4.0f;
        constexpr float kCarrierAmp = 0.25f;

        const uint32_t n_lead = fs / 10U;
        const uint32_t n_kick = static_cast<uint32_t>(std::llround(0.020 * fs));
        const uint32_t n_post = fs;
        const uint32_t n_flush = 512U;
        const uint32_t total = n_lead + n_kick + n_post + n_flush;

        std::vector<float> in(total, 0.0f);
        std::vector<float> ref(n_post, 0.0f);

        for (uint32_t n = 0; n < n_lead; ++n) {
            in[n] =
                kCarrierAmp * static_cast<float>(std::sin(2.0 * kPi * 1000.0 * n / fs));
        }
        for (uint32_t n = 0; n < n_kick; ++n) {
            in[n_lead + n] =
                kKickAmp * static_cast<float>(std::sin(2.0 * kPi * 250.0 * n / fs));
        }
        for (uint32_t n = 0; n < n_post; ++n) {
            const float s =
                kCarrierAmp * static_cast<float>(std::sin(2.0 * kPi * 1000.0 * n / fs));
            in[n_lead + n_kick + n] = s;
            ref[n] = s;
        }

        ViPER engine;
        ConfigureEngine(engine, fs, kGate);
        std::vector<float> out;
        ProcessStereoMonoSignal(
            engine, in, out, res.non_finite_count, res.stereo_mismatch_count
        );

        const uint32_t k_rel = n_lead + n_kick + kLookahead;
        const uint32_t w = static_cast<uint32_t>(std::llround(0.010 * fs));
        constexpr std::array<uint32_t, 5> kOffsetsMs = {50U, 100U, 200U, 400U, 800U};

        for (size_t i = 0; i < kOffsetsMs.size(); ++i) {
            const uint32_t m_c =
                static_cast<uint32_t>(std::llround(kOffsetsMs[i] * 0.001 * fs));
            const uint32_t start = m_c - w / 2U;
            const double rms_out = ComputeRms(&out[k_rel + start], w);
            const double rms_ref = ComputeRms(&ref[start], w);
            res.gain_lin[i] = rms_out / rms_ref;
            res.gr_db[i] = 20.0 * std::log10(rms_ref / rms_out);
        }

        // Tau_eff between t1 = 20 ms and t2 = 150 ms
        auto gain_at_ms = [&](double t_ms) -> double {
            const uint32_t m_c = static_cast<uint32_t>(std::llround(t_ms * 0.001 * fs));
            const uint32_t start = m_c - w / 2U;
            return ComputeRms(&out[k_rel + start], w) / ComputeRms(&ref[start], w);
        };
        const double g_20 = gain_at_ms(20.0);
        const double g_150 = gain_at_ms(150.0);
        if (g_20 < 1.0 && g_150 < 1.0 && g_150 > g_20) {
            res.tau_eff_ms = (150.0 - 20.0) / std::log((1.0 - g_20) / (1.0 - g_150));
        }

        // Monotonic recovery check across 10 ms steps up to +400 ms
        double prev_g = -1.0;
        for (uint32_t m = 0U; m + w <= static_cast<uint32_t>(std::llround(0.400 * fs));
             m += w) {
            const double g = ComputeRms(&out[k_rel + m], w) / ComputeRms(&ref[m], w);
            if (prev_g >= 0.0 && g + 1e-6 < prev_g) {
                ++res.non_monotonic_steps;
            }
            prev_g = g;
        }

        // Test B1: Kick transient peak attenuation & ceiling
        float max_abs = 0.0f;
        uint64_t violations = 0;
        for (const float y : out) {
            const float ay = std::fabs(y);
            if (ay > max_abs) max_abs = ay;
            if (ay > kGate) ++violations;
        }
        res.kick_max_out = max_abs;
        res.kick_peak_atten_db =
            20.0 * std::log10(static_cast<double>(kKickAmp) / max_abs);
        res.kick_overshoot_db = 20.0 * std::log10(static_cast<double>(max_abs) / kGate);
        res.kick_violations = violations;
    }

    // -------------------------------------------------------------------------
    // Test B2: Strong 60 Hz bass burst (200 ms at A = 2.0f, gate = 0.5f)
    // -------------------------------------------------------------------------
    {
        constexpr float kGate = 0.5f;
        constexpr float kAmp = 2.0f;
        const uint32_t n_burst = static_cast<uint32_t>(std::llround(0.200 * fs));
        const uint32_t total = n_burst + 512U;

        std::vector<float> in(total, 0.0f);
        for (uint32_t n = 0; n < n_burst; ++n) {
            in[n] = kAmp * static_cast<float>(std::sin(2.0 * kPi * 60.0 * n / fs));
        }

        ViPER engine;
        ConfigureEngine(engine, fs, kGate);
        std::vector<float> out;
        ProcessStereoMonoSignal(
            engine, in, out, res.non_finite_count, res.stereo_mismatch_count
        );

        float max_abs = 0.0f;
        uint64_t violations = 0;
        for (const float y : out) {
            const float ay = std::fabs(y);
            if (ay > max_abs) max_abs = ay;
            if (ay > kGate) ++violations;
        }
        res.bass60_max_out = max_abs;
        res.bass60_peak_atten_db = 20.0 * std::log10(static_cast<double>(kAmp) / max_abs);
        res.bass60_overshoot_db = 20.0 * std::log10(static_cast<double>(max_abs) / kGate);
        res.bass60_violations = violations;
    }

    // -------------------------------------------------------------------------
    // Test B3: 1-ULP & mid-stream SetGate drop (0.7f -> 0.25f)
    // -------------------------------------------------------------------------
    {
        constexpr float kGateHigh = 0.7f;
        constexpr float kGateLow = 0.25f;
        const uint32_t n_seg = static_cast<uint32_t>(std::llround(0.020 * fs));

        ViPER engine;
        ConfigureEngine(engine, fs, kGateHigh);

        std::vector<float> seg1_in(n_seg, 0.0f);
        for (uint32_t n = 0; n < n_seg; ++n) {
            seg1_in[n] =
                1.25f * static_cast<float>(std::sin(2.0 * kPi * 1000.0 * n / fs));
        }
        std::vector<float> seg1_out;
        ProcessStereoMonoSignal(
            engine, seg1_in, seg1_out, res.non_finite_count, res.stereo_mismatch_count
        );

        viper::MasterLimiterParams lp{};
        lp.threshold = kGateLow;
        lp.output_volume = 1.0f;
        lp.channel_pan = 0.0f;
        engine.ApplyMasterLimiter(lp);

        std::vector<float> seg2_in(n_seg + 512U, 0.0f);
        for (uint32_t n = 0; n < n_seg; ++n) {
            seg2_in[n] =
                1.25f
                * static_cast<float>(std::sin(2.0 * kPi * 1000.0 * (n_seg + n) / fs));
        }
        std::vector<float> seg2_out;
        ProcessStereoMonoSignal(
            engine, seg2_in, seg2_out, res.non_finite_count, res.stereo_mismatch_count
        );

        float max_drop_out = 0.0f;
        double max_over_db = -300.0;
        uint64_t violations = 0;

        for (const float y : seg1_out) {
            const float ay = std::fabs(y);
            if (ay > kGateHigh) {
                ++violations;
                max_over_db = std::max(
                    max_over_db, 20.0 * std::log10(static_cast<double>(ay) / kGateHigh)
                );
            }
        }
        for (const float y : seg2_out) {
            const float ay = std::fabs(y);
            if (ay > max_drop_out) max_drop_out = ay;
            if (ay > kGateLow) {
                ++violations;
                max_over_db = std::max(
                    max_over_db, 20.0 * std::log10(static_cast<double>(ay) / kGateLow)
                );
            }
        }
        if (violations == 0U) {
            max_over_db = 20.0 * std::log10(static_cast<double>(max_drop_out) / kGateLow);
        }
        res.drop_max_out = max_drop_out;
        res.drop_overshoot_db = max_over_db;
        res.drop_violations = violations;
    }

    // -------------------------------------------------------------------------
    // Test C: Low-frequency distortion (50 Hz @ 1.0f and 2.0f, gate = 0.5f)
    // -------------------------------------------------------------------------
    auto run_50hz_thd = [&](float amp) -> ThdResult {
        constexpr float kGate = 0.5f;
        const uint32_t n_sig = (fs * 3U) / 2U;
        const uint32_t total = n_sig + 512U;
        std::vector<float> in(total, 0.0f);
        for (uint32_t n = 0; n < n_sig; ++n) {
            in[n] = amp * static_cast<float>(std::sin(2.0 * kPi * 50.0 * n / fs));
        }

        ViPER engine;
        ConfigureEngine(engine, fs, kGate);
        std::vector<float> out;
        ProcessStereoMonoSignal(
            engine, in, out, res.non_finite_count, res.stereo_mismatch_count
        );

        const uint32_t k_start = fs / 2U + kLookahead;
        return ComputeHarmonicThd(&out[k_start], fs, 50.0, fs);
    };
    res.thd_50hz_1x = run_50hz_thd(1.0f);
    res.thd_50hz_2x = run_50hz_thd(2.0f);

    // -------------------------------------------------------------------------
    // Test D (Stability): Sustained 2.0f DC overload ripple & sign flips
    // -------------------------------------------------------------------------
    {
        constexpr float kGate = 0.5f;
        const uint32_t total = fs / 5U;
        std::vector<float> in(total, 2.0f);

        ViPER engine;
        ConfigureEngine(engine, fs, kGate);
        std::vector<float> out;
        ProcessStereoMonoSignal(
            engine, in, out, res.non_finite_count, res.stereo_mismatch_count
        );

        const uint32_t start = fs / 20U + kLookahead;
        float mn = out[start];
        float mx = out[start];
        int prev_dir = 0;
        for (uint32_t k = start + 1U; k < total; ++k) {
            mn = std::min(mn, out[k]);
            mx = std::max(mx, out[k]);
            const float dy = out[k] - out[k - 1U];
            int dir = 0;
            if (dy > 1e-7f)
                dir = 1;
            else if (dy < -1e-7f)
                dir = -1;
            if (dir != 0 && prev_dir != 0 && dir != prev_dir) {
                ++res.alt_sign_flips;
            }
            if (dir != 0) prev_dir = dir;
        }
        res.steady_ripple_pp = mx - mn;
    }

    return res;
}

} // namespace

int main(int argc, char **argv) {
    std::string label = "measurement";
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--label" && i + 1 < argc) {
            label = argv[++i];
        } else {
            std::fprintf(stderr, "Usage: limiter_measurement [--label <name>]\n");
            return 1;
        }
    }

    std::array<RateMeasurement, 4> all{};
    for (size_t i = 0; i < kSampleRates.size(); ++i) {
        all[i] = RunMeasurementsForRate(kSampleRates[i]);
    }

    std::printf("=== ViPERDSP Limiter Measurement [%s] ===\n\n", label.c_str());

    std::printf(
        "Test A: Broadband Gain Reduction (GR_dB / Gain_lin) [Kick 4.0 + 1 kHz 0.25, "
        "gate=0.5]\n"
    );
    std::printf(
        "%-8s | %-18s | %-18s | %-18s | %-18s | %-18s\n",
        "Rate",
        "+50 ms",
        "+100 ms",
        "+200 ms",
        "+400 ms",
        "+800 ms"
    );
    std::printf(
        "---------+--------------------+--------------------+--------------------+-------"
        "-"
        "------------+-------------------\n"
    );
    for (const auto &r : all) {
        std::printf(
            "%-8u | %7.4f (%8.6f) | %7.4f (%8.6f) | %7.4f (%8.6f) | %7.4f (%8.6f) | "
            "%7.4f (%8.6f)\n",
            r.fs,
            r.gr_db[0],
            r.gain_lin[0],
            r.gr_db[1],
            r.gain_lin[1],
            r.gr_db[2],
            r.gain_lin[2],
            r.gr_db[3],
            r.gain_lin[3],
            r.gr_db[4],
            r.gain_lin[4]
        );
    }
    std::printf("Spread   |");
    for (size_t ci = 0; ci < 5; ++ci) {
        double mn_db = all[0].gr_db[ci];
        double mx_db = all[0].gr_db[ci];
        double mn_lin = all[0].gain_lin[ci];
        double mx_lin = all[0].gain_lin[ci];
        for (size_t ri = 1; ri < all.size(); ++ri) {
            mn_db = std::min(mn_db, all[ri].gr_db[ci]);
            mx_db = std::max(mx_db, all[ri].gr_db[ci]);
            mn_lin = std::min(mn_lin, all[ri].gain_lin[ci]);
            mx_lin = std::max(mx_lin, all[ri].gain_lin[ci]);
        }
        std::printf(" %7.4f (%8.6f) |", mx_db - mn_db, mx_lin - mn_lin);
    }
    std::printf("\n\n");

    std::printf("Test B: Peak Attenuation & Output Ceiling Compliance\n");
    std::printf(
        "%-8s | %-10s %-10s %-10s %-6s | %-10s %-10s %-10s %-6s | %-10s %-10s %-6s\n",
        "Rate",
        "KickMax",
        "KickAttdB",
        "KickOvr",
        "Viol",
        "B60Max",
        "B60AttdB",
        "B60Ovr",
        "Viol",
        "DropMax",
        "DropOvr",
        "Viol"
    );
    std::printf(
        "---------+---------------------------------------+------------------------------"
        "--"
        "-------+-----------------------------\n"
    );
    for (const auto &r : all) {
        std::printf(
            "%-8u | %10.7f %10.4f %+10.5f %-6llu | %10.7f %10.4f %+10.5f %-6llu | "
            "%10.7f %+10.5f %-6llu\n",
            r.fs,
            static_cast<double>(r.kick_max_out),
            r.kick_peak_atten_db,
            r.kick_overshoot_db,
            static_cast<unsigned long long>(r.kick_violations),
            static_cast<double>(r.bass60_max_out),
            r.bass60_peak_atten_db,
            r.bass60_overshoot_db,
            static_cast<unsigned long long>(r.bass60_violations),
            static_cast<double>(r.drop_max_out),
            r.drop_overshoot_db,
            static_cast<unsigned long long>(r.drop_violations)
        );
    }
    std::printf("\n");

    std::printf("Test C: Low-Frequency Distortion (50 Hz Settled Harmonics h=1..10)\n");
    std::printf(
        "%-8s | %-12s %-12s | %-12s %-12s\n",
        "Rate",
        "1.0x THD(%)",
        "1.0x THD(dB)",
        "2.0x THD(%)",
        "2.0x THD(dB)"
    );
    std::printf("---------+---------------------------+--------------------------\n");
    for (const auto &r : all) {
        std::printf(
            "%-8u | %12.6f %12.4f | %12.6f %12.4f\n",
            r.fs,
            r.thd_50hz_1x.thd_pct,
            r.thd_50hz_1x.thd_db,
            r.thd_50hz_2x.thd_pct,
            r.thd_50hz_2x.thd_db
        );
    }
    std::printf("\n");

    std::printf("Test D: Gain Recovery Envelope & Limiter Stability\n");
    std::printf(
        "%-8s | %-12s | %-10s | %-14s | %-10s | %-10s | %-10s\n",
        "Rate",
        "tau_eff(ms)",
        "NonMono",
        "RipplePP",
        "AltFlips",
        "NonFinite",
        "LRDiff"
    );
    std::printf(
        "---------+--------------+------------+----------------+------------+------------"
        "+--"
        "--------\n"
    );
    for (const auto &r : all) {
        std::printf(
            "%-8u | %12.4f | %-10u | %14.8e | %-10llu | %-10llu | %-10llu\n",
            r.fs,
            r.tau_eff_ms,
            r.non_monotonic_steps,
            static_cast<double>(r.steady_ripple_pp),
            static_cast<unsigned long long>(r.alt_sign_flips),
            static_cast<unsigned long long>(r.non_finite_count),
            static_cast<unsigned long long>(r.stereo_mismatch_count)
        );
    }
    std::printf("\n");

    uint64_t total_non_finite = 0;
    for (const auto &r : all) {
        total_non_finite += r.non_finite_count;
    }
    return total_non_finite == 0U ? 0 : 1;
}
