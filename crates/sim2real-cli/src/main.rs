//! 1-command CLI for sim2real-core with fail-closed `--suite` & `--proto` validation.

use sim2real_cli::params_io::load_params_file;
use sim2real_cli::report::BenchSummary;
use sim2real_cli::serve;
use sim2real_core::{
    run_fisher_and_energy_audit, ContactState, ControlStepInput, CoreConfig, CoreController,
    ScaleConfig, TactileSample,
};
use sim2real_oracle::{
    buckingham_pi_rg_invariance, evaluate_m4_suite, run_full_benchmark_and_ablations_with_config,
    CoreBlackBox,
};
use std::env;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let (cmd, json_mode) = (args.first().map(String::as_str).unwrap_or("bench"), args.iter().any(|a| a == "--json"));
    match cmd {
        "bench" => cmd_bench(&args, json_mode),
        "audit" => cmd_audit(&args, json_mode),
        "step" => cmd_step(&args),
        "serve" => {
            let cfg = match load_cfg_arg(&args) { Ok(c) => c, Err(e) => { eprintln!("params error: {e}"); return ExitCode::from(2); } };
            let (proto, bind) = (arg_val(&args, "--proto").unwrap_or("udp,http,ws"), arg_val(&args, "--bind").unwrap_or("127.0.0.1"));
            let rate: u32 = arg_val(&args, "--rate").and_then(|v| v.parse().ok()).unwrap_or(1000);
            let port: u16 = arg_val(&args, "--port").and_then(|v| v.parse().ok()).unwrap_or(9100);
            match serve::run_serve(proto, bind, port, rate, arg_val(&args, "--shm-path"), args.iter().any(|a| a == "--once"), cfg) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => { eprintln!("serve error: {e}"); ExitCode::from(2) }
            }
        }
        other => { eprintln!("Unknown command '{other}'. Usage: sim2real <bench|audit|step|serve>"); ExitCode::from(2) }
    }
}

fn arg_val<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].as_str())
}

fn load_cfg_arg(args: &[String]) -> Result<CoreConfig, String> {
    match arg_val(args, "--params") {
        Some(p) => load_params_file(Path::new(p)),
        None => Ok(CoreConfig::nominal()),
    }
}

fn measure_10_contact_step_us(cfg: CoreConfig) -> f64 {
    let mut ctrls: [CoreController; 10] = core::array::from_fn(|_| CoreController::new(cfg));
    let inp = ControlStepInput {
        dt: 0.001, target_pos_t: [0.003, 0.001], indent_n: 0.0001, target_force_n: 0.75,
        meas_force_n: 0.72, contact_active: 1, temperature_c: 25.0,
        tactile: TactileSample { c_norm: 0.72, c_shear: [0.1, 0.0], edge_ratio: 0.12, hf_energy: 0.06, lf_energy: 1.0 },
        ..Default::default()
    };
    let iters = 1000usize;
    let t0 = Instant::now();
    let mut sink = 0.0_f64;
    for _ in 0..iters { for c in &mut ctrls { sink += c.step(&inp).cmd_force_n; } }
    let _ = std::hint::black_box(sink);
    (t0.elapsed().as_secs_f64() * 1.0e6) / (iters as f64)
}

fn cmd_bench(args: &[String], json_mode: bool) -> ExitCode {
    let suite = arg_val(args, "--suite").unwrap_or("m4");
    if suite != "m4" {
        eprintln!("Unsupported suite '{suite}': compiled CLI supports only --suite m4 (fail-closed)");
        return ExitCode::from(2);
    }
    let cfg = match load_cfg_arg(args) {
        Ok(c) => c,
        Err(e) => { eprintln!("params error: {e}"); return ExitCode::from(2); }
    };
    let t0 = Instant::now();
    let scale = ScaleConfig::nominal();
    let reports = run_full_benchmark_and_ablations_with_config(scale, cfg);
    let mut core_check = CoreBlackBox::with_config("Sim2Real_Core_M5", cfg);
    let rep_check = evaluate_m4_suite(&mut core_check, scale);
    let det_diff_zero = rep_check.hash_digest == reports[0].hash_digest;
    let fisher = run_fisher_and_energy_audit();
    let rg_err = buckingham_pi_rg_invariance(&mut core_check);
    let step_10c_us = measure_10_contact_step_us(cfg);
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let summary = BenchSummary { reports, fisher, rg_err, step_10c_us, wall_ms, det_diff_zero };
    if json_mode { println!("{}", summary.to_json()); } else { summary.print_table(); }
    if summary.all_gates_pass() { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

fn cmd_audit(args: &[String], json_mode: bool) -> ExitCode {
    let cfg = match load_cfg_arg(args) {
        Ok(c) => c,
        Err(e) => { eprintln!("params error: {e}"); return ExitCode::from(2); }
    };
    let (fisher, mut core) = (run_fisher_and_energy_audit(), CoreBlackBox::with_config("Sim2Real_Core_M5", cfg));
    let (rg_err, step_10c_us) = (buckingham_pi_rg_invariance(&mut core), measure_10_contact_step_us(cfg));
    let ok = fisher.rho_leak < 1e-6 && fisher.energy_balance_err <= 1e-10
        && fisher.passivity_violation == 0.0 && rg_err < 1e-8 && step_10c_us < 100.0;
    let st = if ok { "PASS" } else { "FAIL" };
    if json_mode {
        println!("{{\"status\":\"{st}\",\"contact_state_bytes\":{},\"fisher_rho_leak\":{:.3e},\"energy_balance_err\":{:.3e},\"passivity_violation\":{:.3e},\"rg_err\":{:.3e},\"step_10c_us\":{:.3}}}",
            core::mem::size_of::<ContactState>(), fisher.rho_leak, fisher.energy_balance_err, fisher.passivity_violation, rg_err, step_10c_us);
    } else {
        println!("AUDIT {st} | state={}B | rho_leak={:.3e} | simpson_err={:.3e} | v_pass={:.2e} | rg_err={:.3e} | 10c={:.2}us",
            core::mem::size_of::<ContactState>(), fisher.rho_leak, fisher.energy_balance_err, fisher.passivity_violation, rg_err, step_10c_us);
    }
    if ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

fn cmd_step(args: &[String]) -> ExitCode {
    let cfg = match load_cfg_arg(args) {
        Ok(c) => c,
        Err(e) => { eprintln!("params error: {e}"); return ExitCode::from(2); }
    };
    let mut ctrl = CoreController::new(cfg);
    let tx: f64 = arg_val(args, "--tx").and_then(|v| v.parse().ok()).unwrap_or(0.003);
    let fn_t: f64 = arg_val(args, "--fn").and_then(|v| v.parse().ok()).unwrap_or(0.75);
    let inp = ControlStepInput {
        dt: 0.001, target_pos_t: [tx, 0.0], indent_n: 0.0001, target_force_n: fn_t,
        meas_force_n: fn_t * 0.95, contact_active: 1, temperature_c: 25.0,
        tactile: TactileSample { c_norm: fn_t, c_shear: [0.1, 0.0], edge_ratio: 0.1, hf_energy: 0.05, lf_energy: 1.0 },
        ..Default::default()
    };
    let o = ctrl.step(&inp);
    println!("{{\"cmd_force_n\":{:.6},\"cmd_force_t\":[{:.6},{:.6}],\"chi_precursor\":{:.6},\"yield_index\":{:.6},\"abf_index\":{:.6},\"lex_level\":{},\"passivity_violation\":{:.6}}}",
        o.cmd_force_n, o.cmd_force_t[0], o.cmd_force_t[1], o.chi_precursor, o.yield_index, o.abf_index, o.lex_level, o.passivity_violation);
    ExitCode::SUCCESS
}
