//! ASCII table, JSON formatter, and STRICT GS-1..GS-5 + GS-4 ablation enforcement (K8).

use sim2real_core::FisherAuditReport;
use sim2real_oracle::SuiteReport;

#[derive(Debug, Clone)]
pub struct BenchSummary {
    pub reports: Vec<SuiteReport>,
    pub fisher: FisherAuditReport,
    pub rg_err: f64,
    pub step_10c_us: f64,
    pub wall_ms: f64,
    pub det_diff_zero: bool,
}

impl BenchSummary {
    /// Enforce GS-4 ablation monotonicity: EVERY ablated module must measurably degrade
    /// at least one target metric relative to full Sim2Real_Core_M5!
    pub fn ablations_justified(&self) -> (bool, Vec<&str>) {
        if self.reports.len() < 11 { return (false, vec!["missing_ablations"]); }
        let c = &self.reports[0];
        let mut failed = Vec::new();
        for ab in &self.reports[4..] {
            let degraded = ab.risk_p999 > c.risk_p999 * 1.002
                || ab.k1_max_slip > c.k1_max_slip * 1.01
                || ab.k1_lead_ms + 0.5 < c.k1_lead_ms
                || ab.k2_stress_p999 > c.k2_stress_p999 * 1.01
                || ab.k3_chattering_rms > c.k3_chattering_rms * 1.02
                || ab.k4_drift_ratio > c.k4_drift_ratio * 1.02
                || ab.prod_efficiency + 0.005 < c.prod_efficiency
                || ab.passivity_violation > c.passivity_violation + 1e-9;
            if !degraded { failed.push(ab.controller_name.as_str()); }
        }
        (failed.is_empty(), failed)
    }

    pub fn all_gates_pass(&self) -> bool {
        if self.reports.len() < 11 { return false; }
        let (core, dr, rma, asap) = (&self.reports[0], &self.reports[1], &self.reports[2], &self.reports[3]);
        let (abl_ok, _) = self.ablations_justified();
        let gs1 = core.passivity_violation == 0.0 && self.fisher.passivity_violation == 0.0
            && !core.any_nan_inf && core.max_reflux_ulp == 0 && self.fisher.energy_balance_err <= 1e-10;
        let gs2 = core.k1_lead_ms >= 5.0 && core.k1_max_slip < dr.k1_max_slip;
        let gs3 = core.k2_stress_p999 < 1.0 && core.k3_chattering_rms < dr.k3_chattering_rms
            && core.k4_drift_ratio < dr.k4_drift_ratio;
        let gs4 = core.prod_pass && core.risk_p999 < dr.risk_p999
            && core.risk_p999 < rma.risk_p999 && core.risk_p999 < asap.risk_p999
            && self.fisher.rho_leak < 1e-6 && abl_ok;
        let gs5 = self.det_diff_zero && self.wall_ms < 10_000.0 && self.rg_err < 1e-8 && self.step_10c_us < 100.0;
        gs1 && gs2 && gs3 && gs4 && gs5
    }

    pub fn print_table(&self) {
        let ep_n = self.reports.first().map(|r| r.episodes).unwrap_or(0);
        println!("=== SIM2REAL-CORE M4 BENCHMARK & ABLATION REPORT ({ep_n} EPISODES) ===");
        println!("{:<26} {:>8} {:>7} {:>7} {:>7} {:>7} {:>7} {:>6} {:>5} {:>6}",
            "Controller", "p99.9", "K1Slip", "K1Lead", "K2Strs", "K3Chat", "K4Drft", "PROD", "Pass", "Reflx");
        for r in &self.reports {
            println!("{:<26} {:>8.4} {:>7.4} {:>5.1}ms {:>7.4} {:>7.4} {:>7.4} {:>6.3} {:>5} {:>6}",
                r.controller_name, r.risk_p999, r.k1_max_slip, r.k1_lead_ms, r.k2_stress_p999,
                r.k3_chattering_rms, r.k4_drift_ratio, r.prod_efficiency,
                if r.prod_pass { "OK" } else { "FAIL" }, r.max_reflux_ulp);
        }
        if self.reports.len() < 4 {
            println!("OVERALL VERDICT       : FAIL (insufficient reports: {})", self.reports.len());
            return;
        }
        let (abl_ok, abl_bad) = self.ablations_justified();
        println!("\n=== GOLDEN ORACLES (GS-1..GS-5) ===");
        println!("GS-1 Passivity/Reflux : V_pass={:.2e} (live={:.2e}) SimpsonErr={:.2e} Reflux={} ULP NaN={}",
            self.reports[0].passivity_violation, self.fisher.passivity_violation,
            self.fisher.energy_balance_err, self.reports[0].max_reflux_ulp, self.reports[0].any_nan_inf);
        println!("GS-2 K1 Oil Transfer  : lead={:.1} ms | Core slip={:.4} vs DR={:.4} RMA={:.4} ASAP={:.4}",
            self.reports[0].k1_lead_ms, self.reports[0].k1_max_slip,
            self.reports[1].k1_max_slip, self.reports[2].k1_max_slip, self.reports[3].k1_max_slip);
        println!("GS-3 K2/K3/K4 Stress  : K2_p99.9(16ep)={:.4} (<1.0) | K3_chat={:.4} | K4_drift={:.4}",
            self.reports[0].k2_stress_p999, self.reports[0].k3_chattering_rms, self.reports[0].k4_drift_ratio);
        println!("GS-4 Fisher/Base/Abl  : rho_leak={:.3e} (<1e-6) | p99.9 Core={:.4} < DR={:.4} RMA={:.4} ASAP={:.4} | ablations_ok={} {:?}",
            self.fisher.rho_leak, self.reports[0].risk_p999, self.reports[1].risk_p999,
            self.reports[2].risk_p999, self.reports[3].risk_p999, abl_ok, abl_bad);
        println!("GS-5 L7 & RG (K1..K4) : wall={:.1} ms (<10000 ms) | det_diff_zero={} | RG_err={:.3e} | 10-contact={:.2} us",
            self.wall_ms, self.det_diff_zero, self.rg_err, self.step_10c_us);
        println!("OVERALL VERDICT       : {}", if self.all_gates_pass() { "PASS" } else { "FAIL" });
    }

    pub fn to_json(&self) -> String {
        let items: Vec<String> = self.reports.iter().map(|r| format!(
            "{{\"name\":\"{}\",\"episodes\":{},\"risk_p999\":{:.6},\"k1_max_slip\":{:.6},\"k1_lead_ms\":{:.3},\"k2_stress_p999\":{:.6},\"k3_chattering_rms\":{:.6},\"k4_drift_ratio\":{:.6},\"prod_efficiency\":{:.6},\"prod_pass\":{},\"passivity_violation\":{:.6},\"max_reflux_ulp\":{},\"digest\":\"{:016x}\"}}",
            r.controller_name, r.episodes, r.risk_p999, r.k1_max_slip, r.k1_lead_ms, r.k2_stress_p999,
            r.k3_chattering_rms, r.k4_drift_ratio, r.prod_efficiency, r.prod_pass,
            r.passivity_violation, r.max_reflux_ulp, r.hash_digest
        )).collect();
        let (abl_ok, _) = self.ablations_justified();
        format!(
            "{{\"verdict\":\"{}\",\"ablations_ok\":{},\"wall_ms\":{:.3},\"det_diff_zero\":{},\"rg_err\":{:.3e},\"step_10c_us\":{:.3},\"fisher_rho_leak\":{:.3e},\"energy_balance_err\":{:.3e},\"reports\":[{}]}}",
            if self.all_gates_pass() { "PASS" } else { "FAIL" }, abl_ok,
            self.wall_ms, self.det_diff_zero, self.rg_err, self.step_10c_us,
            self.fisher.rho_leak, self.fisher.energy_balance_err, items.join(",")
        )
    }
}
