//! sim2real-core: 8-module orthogonal 1 kHz Sim-to-Real contact control kernel.
//! Orthogonal M1-M8 architecture — zero heap allocations, zero unsafe, zero external dependencies.

pub mod config;
pub mod conservative;
pub mod contact_solver;
pub mod contracts;
pub mod even_pga;
pub mod fisher_audit;
pub mod homotopy_m8;
pub mod load_redistribution;
pub mod multi_contact;
pub mod oustaloup_wlf;
pub mod params;
pub mod probing_m2;
pub mod residual_tank;
pub mod rsf_friction;
pub mod safety_drift;
mod safety_drift_aux;
pub mod simd_batch;
pub mod simd_kernel;
pub mod simd_math;
pub mod simd_passivity;
pub mod step;
pub mod step_io;
pub mod step_laws;
pub mod tactile_m1;
pub mod tactile_precursor;
pub mod topology_m7;

pub use config::{AblationFlags, CoreConfig, ScaleConfig};
pub use contracts::{ContactState, ControlStepInput, ControlStepOutput, TactileSample, WrenchSplit};
pub use fisher_audit::{run_fisher_and_energy_audit, FisherAuditReport};
pub use load_redistribution::{aggregate_sectors_12, redistribute_tangential_loads, RedistributionReport, SectorHeteroCache};
pub use multi_contact::MultiContactOutput;
pub use params::CalibratedParams;
pub use simd_batch::{hodge_h1_squeeze_linear, BatchStepSummary, ContactBatchSoA, MAX_CONTACTS};
pub use step::CoreController;
pub use step_io::{detect_sensor_tier, detect_sensor_tier_scaled, substeps_for_dt, SensorTier};
