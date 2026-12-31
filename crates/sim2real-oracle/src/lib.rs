//! sim2real-oracle: M4 Hermetic Anti-Inverse-Crime Benchmark Suite (< 10 s, L7).

pub mod baselines;
pub mod core_adapter;
pub mod episode_spec;
pub mod evaluator;
pub mod hidden_physics;
pub mod hidden_real;
pub mod kill_tests;
pub mod prng_sobol;

pub use baselines::{AsapMarkovDelta, BlackBoxController, DrRobustPd, Rma10Hz};
pub use core_adapter::{
    run_full_benchmark_and_ablations, run_full_benchmark_and_ablations_with_config, CoreBlackBox,
};
pub use episode_spec::{EpisodeKind, EpisodeSpec};
pub use evaluator::{
    buckingham_pi_rg_invariance, buckingham_pi_rg_invariance_on_specs, evaluate_m4_suite, SuiteReport,
};
pub use hidden_real::{HiddenRealPlant, HiddenStepDiag};
pub use kill_tests::{evt_quantile_p999, run_episode, EpisodeResult};

#[cfg(test)]
mod tests {
    use super::*;
    use sim2real_core::ScaleConfig;

    #[test]
    fn oracle_is_bit_deterministic_and_zero_ulp_reflux() {
        let mut dr1 = DrRobustPd::new();
        let mut dr2 = DrRobustPd::new();
        let r1 = evaluate_m4_suite(&mut dr1, ScaleConfig::nominal());
        let r2 = evaluate_m4_suite(&mut dr2, ScaleConfig::nominal());
        assert_eq!(r1.episodes, 92);
        assert_eq!(r1.hash_digest, r2.hash_digest);
        assert_eq!(r1.max_reflux_ulp, 0);
        assert!(!r1.any_nan_inf);
    }

    #[test]
    fn core_and_baselines_are_buckingham_pi_consistent() {
        let mut core = CoreBlackBox::full();
        let rg_core = buckingham_pi_rg_invariance(&mut core);
        assert!(rg_core < 1e-8, "Core RG error across K1..K4 too large: {rg_core}");
        let mut dr = DrRobustPd::new();
        let rg_dr = buckingham_pi_rg_invariance(&mut dr);
        assert!(rg_dr < 1e-8, "DR RG error across K1..K4 too large: {rg_dr}");
    }
}
