add_executable(software_limiter_test
    software_limiter_test.cpp
)

target_link_libraries(software_limiter_test PRIVATE ViPERDSP)
target_compile_features(software_limiter_test PRIVATE cxx_std_17)

add_executable(limiter_measurement
    limiter_measurement.cpp
)

target_link_libraries(limiter_measurement PRIVATE ViPERDSP)
target_compile_features(limiter_measurement PRIVATE cxx_std_17)

if (MSVC)
    target_compile_options(software_limiter_test PRIVATE /W4 /WX)
    target_compile_options(limiter_measurement PRIVATE /W4 /WX)
else ()
    set(VIPERDSP_TEST_WARNINGS
        -Wall
        -Wextra
        -Wpedantic
        -Werror
        "SHELL:-include cstdint"
        "SHELL:-include cstddef"
        "SHELL:-include cstring"
        "SHELL:-include cmath"
        "SHELL:-include algorithm"
    )
    target_compile_options(software_limiter_test PRIVATE ${VIPERDSP_TEST_WARNINGS})
    target_compile_options(limiter_measurement PRIVATE ${VIPERDSP_TEST_WARNINGS})
endif ()

set(VIPERDSP_LIMITER_TEST_CASES
    LookaheadInvariant
    AttackAndReleaseConsistency
    KickPlus1kHzCarrier
    StrongBassTransients
    BroadbandGainRecovery
    RuntimeSampleRatePropagation
    OutputCeilingEnforcement
    NonFiniteAndInvalidInputs
    StereoBehavior
)

foreach (TEST_CASE IN LISTS VIPERDSP_LIMITER_TEST_CASES)
    add_test(
        NAME "SoftwareLimiter.${TEST_CASE}"
        COMMAND software_limiter_test "${TEST_CASE}"
    )
endforeach ()
