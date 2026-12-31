//! Zero-heap Multi-Contact M7 Runtime Orchestrator:
//! Unified SIMD SoA dispatch: N <= 12 uses stack `ContactBatchSoA<12>` (~2.7 KiB, zero CoreController clones),
//! N = 13..=128 uses `ContactBatchSoA<MAX_CONTACTS>`, both with persistent `SectorHeteroCache` & load redistribution.

pub use crate::load_redistribution::aggregate_sectors_12;
use crate::{
    contracts::{ContactState, ControlStepInput},
    simd_batch::{ContactBatchSoA, MAX_CONTACTS},
    step::CoreController,
    topology_m7::caratheodory_reduce_6d,
};

#[derive(Debug, Clone, Copy)]
pub struct MultiContactOutput {
    pub net_cmd_n: f64, pub net_cmd_t: [f64; 2], pub active_reduced_count: usize,
    pub hodge_squeeze_energy: f64, pub decompressed: bool,
    pub merged_state: ContactState, pub passivity_violation: f64,
    pub offloaded_shear_norm: f64, pub max_cone_utilization: f64,
}

#[inline]
fn contact_centroid(inputs: &[ControlStepInput]) -> (f64, f64) {
    let fin = |x: f64| if x.is_finite() { x } else { 0.0 };
    let (mut cx, mut cy, mut cnt) = (0.0_f64, 0.0_f64, 0.0_f64);
    for inp in inputs {
        if inp.contact_active != 0 { (cx, cy, cnt) = (cx + fin(inp.pos_t[0]), cy + fin(inp.pos_t[1]), cnt + 1.0); }
    }
    if cnt > 0.0 { (cx / cnt, cy / cnt) } else { (0.0, 0.0) }
}

impl CoreController {
    fn empty_multi(&self) -> MultiContactOutput {
        MultiContactOutput {
            net_cmd_n: 0.0, net_cmd_t: [0.0, 0.0], active_reduced_count: 0,
            hodge_squeeze_energy: 0.0, decompressed: false, merged_state: self.state,
            passivity_violation: 0.0, offloaded_shear_norm: 0.0, max_cone_utilization: 0.0,
        }
    }

    /// Zero-heap multi-contact 1 kHz step using caller-owned `ContactBatchSoA<C>` (zero stack overhead).
    pub fn step_multi_contact_with<const C: usize>(
        &mut self, batch: &mut ContactBatchSoA<C>, inputs: &[ControlStepInput], count: usize,
    ) -> MultiContactOutput {
        let n = count.min(inputs.len()).min(C);
        if n == 0 { return self.empty_multi(); }
        batch.config = self.config;
        let res = batch.step_batch(&inputs[..n], n);
        let (w12, wt12) = if n <= 12 {
            let fin = |x: f64| if x.is_finite() { x } else { 0.0 };
            let (mut w, mut wt) = ([[0.0_f64; 6]; 12], [0.0_f64; 12]);
            for i in 0..n {
                if batch.active_w[i] <= 0.0 { continue; }
                let (px, py, pz) = (fin(inputs[i].pos_t[0]), fin(inputs[i].pos_t[1]), fin(inputs[i].indent_n).max(0.0));
                let f = [fin(batch.cmd_ftx[i]), fin(batch.cmd_fty[i]), fin(batch.cmd_fn[i] * res.decomp_scale)];
                w[i] = [f[0], f[1], f[2], py * f[2] - pz * f[1], pz * f[0] - px * f[2], px * f[1] - py * f[0]];
                wt[i] = 1.0;
            }
            (w, wt)
        } else {
            aggregate_sectors_12(&inputs[..n], &batch.cmd_fn[..n], &batch.cmd_ftx[..n], &batch.cmd_fty[..n], &batch.active_w[..n], res.decomp_scale)
        };
        let (_w_red, active_reduced_count) = caratheodory_reduce_6d(&w12, &wt12);
        batch.bary_aux(self, &res);
        MultiContactOutput {
            net_cmd_n: res.net_cmd_n, net_cmd_t: res.net_cmd_t, active_reduced_count,
            hodge_squeeze_energy: res.hodge_squeeze_energy, decompressed: res.decompressed,
            merged_state: self.state, passivity_violation: res.passivity_violation,
            offloaded_shear_norm: res.offloaded_shear_norm, max_cone_utilization: res.max_cone_utilization,
        }
    }

    #[inline(never)]
    fn step_multi_contact_small(&mut self, inputs: &[ControlStepInput], n: usize) -> MultiContactOutput {
        let (cx, cy) = contact_centroid(&inputs[..n]);
        let mut batch = ContactBatchSoA::<12>::from_controller(self);
        self.sector_cache.seed_batch(&mut batch, inputs, n, cx, cy);
        let out = self.step_multi_contact_with(&mut batch, inputs, n);
        self.sector_cache.update_from_batch(&batch, inputs, n, cx, cy);
        out
    }

    #[inline(never)]
    fn step_multi_contact_large(&mut self, inputs: &[ControlStepInput], n: usize) -> MultiContactOutput {
        let (cx, cy) = contact_centroid(&inputs[..n]);
        let mut batch = ContactBatchSoA::<MAX_CONTACTS>::from_controller(self);
        self.sector_cache.seed_batch(&mut batch, inputs, n, cx, cy);
        let out = self.step_multi_contact_with(&mut batch, inputs, n);
        self.sector_cache.update_from_batch(&batch, inputs, n, cx, cy);
        out
    }

    /// Zero-heap multi-contact 1 kHz step: exact SIMD SoA for both N <= 12 and 13..=128.
    pub fn step_multi_contact(&mut self, inputs: &[ControlStepInput], count: usize) -> MultiContactOutput {
        let total_n = count.min(inputs.len());
        if total_n == 0 { return self.empty_multi(); }
        if total_n <= 12 { self.step_multi_contact_small(inputs, total_n) }
        else { self.step_multi_contact_large(inputs, total_n.min(MAX_CONTACTS)) }
    }
}
