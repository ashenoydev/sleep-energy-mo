/*
 * SleepEnergyMO v2.4 — Nordic nRF52840 PPK2 Physical Bench Harness
 *
 * Minimal, dependency-free C99 harness for measuring real Cortex-M4F:
 *   1. DWT->CYCCNT mean & worst-case inference cycles (Tier 0, Tier 2, 2-tier step)
 *   2. GPIO marker pins synchronized with Nordic Power Profiler Kit II (PPK2)
 *      logic inputs (D0..D2) across 3 benchmark modes:
 *        MODE_ALL_ON           (0): Tier 0 + Tier 2 every epoch (static always-on)
 *        MODE_STATIC_SELECTED  (1): Tier 0 only (ACC-only static baseline)
 *        MODE_V21_DYNAMIC      (2): v2.1.0 2-tier cascade (D_min=40, min_off=10, HMM)
 *
 * Build: see Makefile (arm-none-eabi-gcc -Os -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard).
 */
#include <stdint.h>
#include "cascade_2tier_runtime.h"
#include "tier0_soa_int16.h"
#include "tier2_soa_int16.h"

/* Cortex-M4 DWT cycle counter registers */
#define DEMCR_ADDR       (*(volatile uint32_t *)0xE000EDFCu)
#define DWT_CTRL_ADDR    (*(volatile uint32_t *)0xE0001000u)
#define DWT_CYCCNT_ADDR  (*(volatile uint32_t *)0xE0001004u)
#define DEMCR_TRCENA     (1u << 24)
#define DWT_CTRL_CYCCNT  (1u << 0)

/* nRF52840 GPIO P0 register offsets (bare-metal, no SDK dependency) */
#define NRF_P0_OUTSET    (*(volatile uint32_t *)0x50000508u)
#define NRF_P0_OUTCLR    (*(volatile uint32_t *)0x5000050Cu)
#define NRF_P0_DIRSET    (*(volatile uint32_t *)0x50000518u)

/* PPK2 Logic-Channel Trigger Pins (P0.11 = D0, P0.12 = D1, P0.13 = D2) */
#define PIN_MODE_BIT0    (1u << 11)
#define PIN_MODE_BIT1    (1u << 12)
#define PIN_INFER_ACTIVE (1u << 13)

typedef enum {
    MODE_ALL_ON          = 0,
    MODE_STATIC_SELECTED = 1,
    MODE_V21_DYNAMIC     = 2
} bench_mode_t;

typedef struct {
    uint32_t n_iters;
    uint64_t total_cycles;
    uint32_t min_cycles;
    uint32_t max_cycles;
    uint32_t mean_cycles;
} dwt_stats_t;

static inline void dwt_init(void) {
    DEMCR_ADDR |= DEMCR_TRCENA;
    DWT_CYCCNT_ADDR = 0u;
    DWT_CTRL_ADDR |= DWT_CTRL_CYCCNT;
}

static inline uint32_t dwt_cycles(void) {
    return DWT_CYCCNT_ADDR;
}

static inline void gpio_init(void) {
    NRF_P0_DIRSET = PIN_MODE_BIT0 | PIN_MODE_BIT1 | PIN_INFER_ACTIVE;
    NRF_P0_OUTCLR = PIN_MODE_BIT0 | PIN_MODE_BIT1 | PIN_INFER_ACTIVE;
}

static inline void gpio_set_mode(bench_mode_t mode) {
    NRF_P0_OUTCLR = PIN_MODE_BIT0 | PIN_MODE_BIT1;
    if ((uint32_t)mode & 1u) NRF_P0_OUTSET = PIN_MODE_BIT0;
    if ((uint32_t)mode & 2u) NRF_P0_OUTSET = PIN_MODE_BIT1;
}

static inline void dwt_record(dwt_stats_t *st, uint32_t cyc) {
    if (st->n_iters == 0u) {
        st->min_cycles = cyc;
        st->max_cycles = cyc;
    } else {
        if (cyc < st->min_cycles) st->min_cycles = cyc;
        if (cyc > st->max_cycles) st->max_cycles = cyc;
    }
    st->total_cycles += (uint64_t)cyc;
    st->n_iters++;
    st->mean_cycles = (uint32_t)(st->total_cycles / (uint64_t)st->n_iters);
}

/* Global results inspectable over SWD/GDB or RTT */
volatile dwt_stats_t g_stats_all_on = {0};
volatile dwt_stats_t g_stats_static = {0};
volatile dwt_stats_t g_stats_dynamic = {0};
volatile int g_last_stage = 0;

void bench_run_mode(
    bench_mode_t mode,
    uint32_t n_epochs,
    const float *x_t0_stream,
    const float *x_t2_stream,
    const uint8_t *ppg_valid_stream,
    float entropy_threshold,
    dwt_stats_t *out_stats
) {
    cascade_2tier_state_t st;
    float probs[CASCADE_N_CLASSES];
    cascade_2tier_init(&st);
    gpio_set_mode(mode);

    for (uint32_t e = 0u; e < n_epochs; ++e) {
        const float *x0 = &x_t0_stream[e * (uint32_t)CASCADE_T0_N_FEATURES];
        const float *x2 = &x_t2_stream[e * (uint32_t)CASCADE_T2_N_FEATURES];
        const uint8_t valid = ppg_valid_stream ? ppg_valid_stream[e] : 1u;

        NRF_P0_OUTSET = PIN_INFER_ACTIVE;
        const uint32_t t0 = dwt_cycles();
        int pred = 0;

        if (mode == MODE_ALL_ON) {
            float p0[CASCADE_N_CLASSES];
            float p2[CASCADE_N_CLASSES];
            tier0_soa_int16_predict_proba(x0, p0);
            tier2_soa_int16_predict_proba(x2, p2);
            cascade_2tier_hmm_update(&st, p2, probs);
            for (int c = 1; c < CASCADE_N_CLASSES; ++c) {
                if (probs[c] > probs[pred]) pred = c;
            }
        } else if (mode == MODE_STATIC_SELECTED) {
            float p0[CASCADE_N_CLASSES];
            tier0_soa_int16_predict_proba(x0, p0);
            cascade_2tier_hmm_update(&st, p0, probs);
            for (int c = 1; c < CASCADE_N_CLASSES; ++c) {
                if (probs[c] > probs[pred]) pred = c;
            }
        } else {
            pred = cascade_2tier_step(&st, x0, x2, valid, entropy_threshold, probs);
        }

        const uint32_t dt = dwt_cycles() - t0;
        NRF_P0_OUTCLR = PIN_INFER_ACTIVE;

        g_last_stage = pred;
        dwt_record(out_stats, dt);
    }
}

/* Host/standalone entry point: compile with -DBENCH_PROVIDE_MAIN when linking on target. */
#ifdef BENCH_PROVIDE_MAIN
static float s_dummy_t0[CASCADE_T0_N_FEATURES];
static float s_dummy_t2[CASCADE_T2_N_FEATURES];

int main(void) {
    dwt_init();
    gpio_init();
    const uint8_t valid_one = 1u;

    /* Run 100 iterations per mode for PPK2 capture & DWT cycle logging */
    bench_run_mode(MODE_ALL_ON, 1u, s_dummy_t0, s_dummy_t2, &valid_one, 0.70f, (dwt_stats_t *)&g_stats_all_on);
    bench_run_mode(MODE_STATIC_SELECTED, 1u, s_dummy_t0, s_dummy_t2, &valid_one, 0.70f, (dwt_stats_t *)&g_stats_static);
    bench_run_mode(MODE_V21_DYNAMIC, 1u, s_dummy_t0, s_dummy_t2, &valid_one, 0.70f, (dwt_stats_t *)&g_stats_dynamic);

    while (1) {
        __asm__ volatile("wfi");
    }
}
#endif
