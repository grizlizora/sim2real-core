//! BlackBoxController adapter for CoreController + full 7-module GS-4 ablation suite.

use crate::baselines::{AsapMarkovDelta, BlackBoxController, DrRobustPd, Rma10Hz};
use crate::evaluator::{evaluate_m4_suite, SuiteReport};
use sim2real_core::{AblationFlags, ControlStepInput, ControlStepOutput, CoreConfig, CoreController, ScaleConfig};

#[derive(Debug, Clone)]
pub struct CoreBlackBox {
    label: &'static str,
    base_cfg: CoreConfig,
    ctrl: CoreController,
}

impl CoreBlackBox {
    pub fn full() -> Self {
        Self::with_ablation("Sim2Real_Core_M5", AblationFlags::all())
    }

    pub fn with_config(label: &'static str, base_cfg: CoreConfig) -> Self {
        Self { label, base_cfg, ctrl: CoreController::new(base_cfg) }
    }

    pub fn with_ablation(label: &'static str, ablation: AblationFlags) -> Self {
        let mut cfg = CoreConfig::nominal();
        cfg.ablation = ablation;
        Self::with_config(label, cfg)
    }
}

impl BlackBoxController for CoreBlackBox {
    fn name(&self) -> &'static str { self.label }

    fn reset(&mut self, scale: ScaleConfig, _dt: f64) {
        let mut cfg = self.base_cfg;
        cfg.scale = scale;
        self.ctrl.reset(cfg);
    }

    fn step(&mut self, inp: &ControlStepInput) -> ControlStepOutput {
        self.ctrl.step(inp)
    }
}

/// Run full 1:1 comparison (Core vs DR/RMA/ASAP) + ALL 7 module ablations with custom CoreConfig.
pub fn run_full_benchmark_and_ablations_with_config(scale: ScaleConfig, base_cfg: CoreConfig) -> Vec<SuiteReport> {
    let mut reports = Vec::with_capacity(11);
    let mut core = CoreBlackBox::with_config("Sim2Real_Core_M5", base_cfg);
    let mut dr = DrRobustPd::new();
    let mut rma = Rma10Hz::new();
    let mut asap = AsapMarkovDelta::new();
    reports.push(evaluate_m4_suite(&mut core, scale));
    reports.push(evaluate_m4_suite(&mut dr, scale));
    reports.push(evaluate_m4_suite(&mut rma, scale));
    reports.push(evaluate_m4_suite(&mut asap, scale));

    let ablations: [(&'static str, AblationFlags); 7] = [
        ("Ablation_No_M1_Tactile", AblationFlags { enable_m1_tactile: false, ..AblationFlags::all() }),
        ("Ablation_No_M2_Probing", AblationFlags { enable_m2_probing: false, ..AblationFlags::all() }),
        ("Ablation_No_M3_Drift_ABF", AblationFlags { enable_m3_drift_abf: false, ..AblationFlags::all() }),
        ("Ablation_No_M4_Oustaloup", AblationFlags { enable_m4_oustaloup: false, ..AblationFlags::all() }),
        ("Ablation_No_M5_Solver", AblationFlags { enable_m5_solver: false, ..AblationFlags::all() }),
        ("Ablation_No_M6_Tank_Guard", AblationFlags { enable_m6_tank_guard: false, ..AblationFlags::all() }),
        ("Ablation_No_M7_M8_TopoHom", AblationFlags { enable_m7_m8_topo_hom: false, ..AblationFlags::all() }),
    ];
    for (name, flags) in ablations {
        let mut cfg = base_cfg;
        cfg.ablation = flags;
        let mut ab = CoreBlackBox::with_config(name, cfg);
        reports.push(evaluate_m4_suite(&mut ab, scale));
    }
    reports
}

/// Run full 1:1 comparison (Core vs DR/RMA/ASAP) + ALL 7 module ablations (nominal config).
pub fn run_full_benchmark_and_ablations(scale: ScaleConfig) -> Vec<SuiteReport> {
    run_full_benchmark_and_ablations_with_config(scale, CoreConfig::nominal())
}
