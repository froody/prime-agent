//! Operational utilities: offline environment/security `doctor`, safe
//! storage `gc`, and cross-harness token/cost `stats`.

pub mod doctor;
pub mod gc;
pub mod stats;

pub use doctor::{
    format_bytes, redact_proxy_url, run_env_doctor, DoctorCheck, DoctorReport, DoctorStatus,
};
pub use gc::{run_gc, GcAction, GcOptions, GcReport};
pub use stats::{collect_stats, HarnessTotals, StatsOptions, StatsReport};
