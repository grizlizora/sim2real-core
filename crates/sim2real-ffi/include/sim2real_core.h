/* Generated thin C/C++ ABI header for libsim2real_core (zero physics duplication). */
#ifndef SIM2REAL_CORE_H
#define SIM2REAL_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Sim2RealHandle Sim2RealHandle;

typedef struct ContactState {
    double pga_q[8];
    double gap_n;
    double vel_n;
    double vel_t[2];
    double theta_age;
    double oust_n[4];
    double oust_t[4];
    double psi_damage[2];
    double wear;
    double delta_temp;
    double plastic_strain;
    double chi_precursor;
    double alpha_hertz;
    double mu_hat;
    double stiff_hat;
    double tank_energy;
} ContactState;

typedef struct WrenchSplit {
    double cons_n;
    double diss_t[2];
    double mem_n;
    double mem_t[2];
    double res_perp[4];
} WrenchSplit;

typedef struct TactileSample {
    double c_norm;
    double c_shear[2];
    double edge_ratio;
    double hf_energy;
    double lf_energy;
} TactileSample;

typedef struct ControlStepInput {
    double dt;
    double pos_t[2];
    double vel_t[2];
    double target_pos_t[2];
    double target_vel_t[2];
    double indent_n;
    double vel_n;
    double target_force_n;
    double meas_force_n;
    double meas_force_t[2];
    double temperature_c;
    TactileSample tactile;
    uint8_t contact_active;
} ControlStepInput;

typedef struct ControlStepOutput {
    double cmd_force_n;
    double cmd_force_t[2];
    WrenchSplit wrench;
    double chi_precursor;
    double yield_index;
    double abf_index;
    double ep2_kappa;
    uint8_t probing_active;
    uint8_t lex_level;
    double passivity_violation;
} ControlStepOutput;

typedef struct Sim2RealM4Summary {
    uint32_t episodes;
    double risk_p999;
    double k1_max_slip;
    double k1_lead_ms;
    double k2_stress_p999;
    double k3_chattering_rms;
    double k4_drift_ratio;
    double prod_efficiency;
    double passivity_violation;
    double fisher_rho_leak;
    double rg_invariance_err;
    int64_t max_reflux_ulp;
    uint64_t hash_digest;
} Sim2RealM4Summary;

size_t sim2real_contact_state_size(void);
Sim2RealHandle *sim2real_core_new(double m_ref, double l_ref, double t_ref);
int32_t sim2real_core_reset(Sim2RealHandle *handle, double m_ref, double l_ref, double t_ref);
int32_t sim2real_core_set_ablations(Sim2RealHandle *handle, uint8_t m1, uint8_t m2, uint8_t m3, uint8_t m4, uint8_t m5, uint8_t m6, uint8_t m7_m8);
void sim2real_core_free(Sim2RealHandle *handle);
int32_t sim2real_core_step(Sim2RealHandle *handle, const ControlStepInput *inp, ControlStepOutput *out);
int32_t sim2real_core_state(const Sim2RealHandle *handle, ContactState *state_out);
double sim2real_fisher_leak(void);
Sim2RealM4Summary sim2real_run_m4_summary(void);

#ifdef __cplusplus
}
#endif
#endif /* SIM2REAL_CORE_H */
