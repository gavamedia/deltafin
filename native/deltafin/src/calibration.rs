//! Machine calibration: measure the settings whose best value depends on the
//! host rather than on the model, keep a winner only when it clearly beats the
//! default, and reapply it on later starts of the same machine.
//!
//! The method follows Strata's `--calibrate`. Every candidate runs once per
//! round, in forward order on even rounds and reversed on odd ones, so drift
//! between starts lands on every value alike; the median over the rounds
//! decides; a candidate must beat the default by more than [`MIN_GAIN`]; and a
//! start that fails is a candidate that loses, never a failed calibration.
//! Unlike Strata, every run must also reproduce the reference completion
//! exactly: a setting that changes output is a bug, not a trade-off.
//!
//! Every knob here is read at startup, so each value costs a start. The runs
//! are plain `deltafin run --events-jsonl` children of this very binary, in
//! place, because a Windows runner copied elsewhere cannot find its DLLs (the
//! reason `deltafin benchmark` is not available there).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};

use crate::error::{DeltafinError, Result};

pub(crate) const CALIBRATION_RELATIVE_PATH: &str = "k3-meta/calibration.v1.json";
const CALIBRATION_SCHEMA: &str = "deltafin.calibration.v1";
/// A candidate must beat the default by more than this to be kept.
pub(crate) const MIN_GAIN: f64 = 0.03;

/// The only settings a calibration file may set. A saved file can never
/// inject anything else into a run's environment.
const CALIBRATED_SETTINGS: &[&str] = &[
    "K3_CUDA_EXPERT_TIER",
    "K3_CUDA_EXPERT_TIER_PIN_GB",
    "K3_SPINE_READ_THREADS",
    "K3_EXPERT_READ_THREADS",
    "K3_CUDA_SPINE_STAGE",
    "K3_CUDA_EXPERT_PREFETCH",
    "K3_CUDA_EXPERTS",
    "K3_GEMV_THREADS",
];

/// What a calibration is valid for: platform, accelerator kind, card memory,
/// host memory and CPU count. The GPU's name is not visible before a provider
/// session exists, so two different cards with the same memory share a key.
pub(crate) fn host_key(
    device: &str,
    device_total_bytes: Option<u64>,
    host_physical_bytes: Option<u64>,
) -> String {
    let gib = |bytes: Option<u64>| {
        bytes.map_or_else(
            || "?".to_owned(),
            |bytes| format!("{}", (bytes as f64 / f64::from(1_u32 << 30)).round() as u64),
        )
    };
    let cpus = std::thread::available_parallelism().map_or(0, |count| count.get());
    format!(
        "{}-{} {device} vram={}GiB ram={}GiB cpus={cpus}",
        std::env::consts::OS,
        std::env::consts::ARCH,
        gib(device_total_bytes),
        gib(host_physical_bytes),
    )
}

/// Settings an earlier calibration chose for one host key.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct SavedCalibration {
    pub(crate) settings: BTreeMap<String, String>,
    pub(crate) date: String,
}

/// The calibration saved for `key`, if any. An unreadable or malformed file is
/// reported and ignored: a calibration only ever replaces a default.
pub(crate) fn load(model_root: &Path, key: &str) -> Option<SavedCalibration> {
    let path = model_root.join(CALIBRATION_RELATIVE_PATH);
    let document = match read_document(&path) {
        Ok(document) => document,
        Err(error) => {
            eprintln!("[native] calibration ignored: {error}");
            return None;
        }
    };
    saved_for_key(&document, key)
}

fn saved_for_key(document: &Map<String, Value>, key: &str) -> Option<SavedCalibration> {
    let host = document.get("hosts")?.get(key)?;
    let settings = host
        .get("settings")?
        .as_object()?
        .iter()
        .filter(|(name, _)| CALIBRATED_SETTINGS.contains(&name.as_str()))
        .filter_map(|(name, value)| Some((name.clone(), value.as_str()?.to_owned())))
        .filter(|(name, value)| offered(name, value))
        .collect::<BTreeMap<_, _>>();
    let date = host.get("date").and_then(Value::as_str).unwrap_or("?").to_owned();
    Some(SavedCalibration { settings, date })
}

/// Whether a current knob still offers `value` for `name`. A value an older
/// calibration chose and later withdrawn (a page-locked tier share that
/// proved unsafe) falls back to the default instead of being reapplied.
fn offered(name: &str, value: &str) -> bool {
    knobs().iter().any(|knob| {
        knob.candidates.iter().any(|candidate| {
            candidate.environment.iter().any(|(setting, offered)| *setting == name && *offered == value)
        })
    })
}

/// The value of `name`: the environment when it is set, else the saved
/// calibration. An explicit environment value always wins.
pub(crate) fn setting(saved: Option<&SavedCalibration>, name: &str) -> Result<Option<String>> {
    if let Some(raw) = std::env::var_os(name) {
        return raw
            .into_string()
            .map(Some)
            .map_err(|_| DeltafinError::new(format!("{name} must be valid UTF-8")));
    }
    Ok(saved.and_then(|saved| saved.settings.get(name).cloned()))
}

/// Print the saved settings that this start takes, naming those the
/// environment overrides.
pub(crate) fn report_applied(saved: Option<&SavedCalibration>, key: &str) {
    let Some(saved) = saved.filter(|saved| !saved.settings.is_empty()) else {
        return;
    };
    let applied = saved
        .settings
        .iter()
        .map(|(name, value)| {
            if std::env::var_os(name).is_some() {
                format!("{name}={value} (overridden by the environment)")
            } else {
                format!("{name}={value}")
            }
        })
        .collect::<Vec<_>>()
        .join(", ");
    eprintln!("[native] calibration ({}, {key}): {applied}", saved.date);
}

fn read_document(path: &Path) -> Result<Map<String, Value>> {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Map::new()),
        Err(error) => {
            return Err(DeltafinError::new(format!("read {}: {error}", path.display())));
        }
    };
    let value: Value = serde_json::from_str(&text)
        .map_err(|error| DeltafinError::new(format!("parse {}: {error}", path.display())))?;
    match value {
        Value::Object(document)
            if document.get("schema").and_then(Value::as_str) == Some(CALIBRATION_SCHEMA) =>
        {
            Ok(document)
        }
        _ => Err(DeltafinError::new(format!(
            "{} is not a {CALIBRATION_SCHEMA} document",
            path.display()
        ))),
    }
}

fn write_document(path: &Path, document: &Map<String, Value>) -> Result<()> {
    let text = serde_json::to_string_pretty(document)
        .map_err(|error| DeltafinError::new(format!("serialize calibration: {error}")))?;
    let temporary = path.with_extension("json.tmp");
    fs::write(&temporary, format!("{text}\n"))
        .map_err(|error| DeltafinError::new(format!("write {}: {error}", temporary.display())))?;
    fs::rename(&temporary, path).map_err(|error| {
        DeltafinError::new(format!("replace {}: {error}", path.display()))
    })
}

/// One value of a knob: the complete environment the knob owns, so a run
/// never inherits a saved choice for the setting being measured.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Candidate {
    label: &'static str,
    environment: Vec<(&'static str, &'static str)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Knob {
    name: &'static str,
    description: &'static str,
    /// The first candidate is the product default the others must beat.
    candidates: Vec<Candidate>,
}

impl Knob {
    fn owned_settings(&self) -> Vec<&'static str> {
        let mut names = self
            .candidates
            .iter()
            .flat_map(|candidate| candidate.environment.iter().map(|(name, _)| *name))
            .collect::<Vec<_>>();
        names.sort_unstable();
        names.dedup();
        names
    }
}

/// Knobs in the order they are calibrated. Each knob's winner is saved
/// before the next starts, so later knobs are measured on top of it.
fn knobs() -> Vec<Knob> {
    let tier = |label, pin_gb| Candidate {
        label,
        environment: vec![
            ("K3_CUDA_EXPERT_TIER", "on"),
            ("K3_CUDA_EXPERT_TIER_PIN_GB", pin_gb),
        ],
    };
    let experts = |label, place, threads| Candidate {
        label,
        environment: vec![("K3_CUDA_EXPERTS", place), ("K3_GEMV_THREADS", threads)],
    };
    let mut knobs = vec![Knob {
        name: "cuda-experts",
        description: "computing routed experts on the GPU or on the CPU pool, and its thread count",
        // The CPU pool rounds differently from the GPU kernels; the
        // completion check below rejects any candidate that changes output.
        candidates: vec![
            experts("gpu", "gpu", "4"),
            experts("cpu-8", "cpu", "8"),
            experts("cpu-16", "cpu", "16"),
            experts("cpu-24", "cpu", "24"),
        ],
    }];
    knobs.push(Knob {
        name: "cuda-tier",
        description: "the host-RAM expert tier on CUDA and its page-locked share",
        candidates: vec![
            Candidate {
                label: "off",
                environment: vec![
                    ("K3_CUDA_EXPERT_TIER", "off"),
                    ("K3_CUDA_EXPERT_TIER_PIN_GB", "32"),
                ],
            },
            // Locking more fails in `--chat`: 41 GiB locked made a pageable
            // copy run out of memory at the first draft verifies on a 255 GB
            // Windows host, while the short calibration run passed. Keep the
            // candidates below that bound.
            tier("on-16gb", "16"),
            tier("on-32gb", "32"),
        ],
    });
    // Reads move bytes only, so the thread count cannot change output; the
    // automatic count depends on the host and the drives, hence `auto`.
    let threads = |knob: &'static str,
                   setting: &'static str,
                   description: &'static str,
                   values: &[&'static str]| Knob {
        name: knob,
        description,
        candidates: values
            .iter()
            .map(|&value| Candidate { label: value, environment: vec![(setting, value)] })
            .collect(),
    };
    // On the reference host spine readers plateau from 8 to 32 and 2 lost by
    // 25 %; 32 stays offered for hosts with more drive parallelism.
    knobs.push(Knob {
        name: "cuda-spine-stage",
        description: "uploading each spine layer on a side stream while the previous one computes",
        candidates: ["off", "on"]
            .into_iter()
            .map(|value| Candidate {
                label: value,
                environment: vec![("K3_CUDA_SPINE_STAGE", value)],
            })
            .collect(),
    });
    knobs.push(Knob {
        name: "cuda-expert-prefetch",
        description: "reading the next layer's likely expert misses during the current layer",
        candidates: ["off", "on"]
            .into_iter()
            .map(|value| Candidate {
                label: value,
                environment: vec![("K3_CUDA_EXPERT_PREFETCH", value)],
            })
            .collect(),
    });
    knobs.push(threads(
        "spine-read-threads",
        "K3_SPINE_READ_THREADS",
        "readers streaming the non-resident spine layers",
        &["auto", "8", "16", "32"],
    ));
    knobs.push(threads(
        "expert-read-threads",
        "K3_EXPERT_READ_THREADS",
        "readers loading expert spans from disk",
        &["auto", "2", "8", "16"],
    ));
    knobs
}

#[derive(Debug, Clone)]
pub struct CalibrateOptions {
    pub model_root: PathBuf,
    pub device: Option<String>,
    pub prompt: String,
    pub max_new_tokens: u64,
    pub warmup_steps: usize,
    pub rounds: usize,
    pub timeout: Duration,
    pub knobs: Vec<String>,
    pub dry_run: bool,
}

impl CalibrateOptions {
    pub fn new(model_root: PathBuf) -> Self {
        Self {
            model_root,
            device: None,
            prompt: "The largest planet in our solar system is".into(),
            max_new_tokens: 48,
            warmup_steps: 8,
            rounds: 3,
            timeout: Duration::from_secs(3600),
            knobs: Vec::new(),
            dry_run: false,
        }
    }
}

pub fn known_knobs() -> Vec<&'static str> {
    knobs().iter().map(|knob| knob.name).collect()
}

/// One child run of this binary.
struct ChildRun {
    s_per_token: f64,
    completion: Vec<u64>,
    host_key: Option<String>,
    /// The run's last `--stats` load summary, without its tag.
    load: Option<String>,
}

pub fn run(options: &CalibrateOptions) -> Result<()> {
    let selected = knobs()
        .into_iter()
        .filter(|knob| options.knobs.is_empty() || options.knobs.iter().any(|name| name == knob.name))
        .collect::<Vec<_>>();
    if selected.is_empty() {
        return Err(DeltafinError::new(format!(
            "no such calibration knob; known: {}",
            known_knobs().join(", ")
        )));
    }
    let model_root = crate::sys::fs::canonicalize(&options.model_root).map_err(|error| {
        DeltafinError::new(format!("resolve model root {}: {error}", options.model_root.display()))
    })?;
    let options = &CalibrateOptions {
        model_root,
        ..options.clone()
    };
    let executable = std::env::current_exe()
        .map_err(|error| DeltafinError::new(format!("resolve this executable: {error}")))?;
    let stamp = crate::benchmark::utc_now()?.replace([':', '-'], "").replace('.', "_");
    let output_dir = options.model_root.join("bench-results").join(format!("calibrate-{stamp}"));
    fs::create_dir_all(&output_dir)
        .map_err(|error| DeltafinError::new(format!("create {}: {error}", output_dir.display())))?;
    println!("evidence: {}", output_dir.display());

    let mut reference: Option<Vec<u64>> = None;
    for knob in &selected {
        let runs = options.rounds * knob.candidates.len();
        println!(
            "calibrating {} ({}): {} values x {} rounds = {runs} runs of {} tokens",
            knob.name,
            knob.description,
            knob.candidates.len(),
            options.rounds,
            options.max_new_tokens,
        );
        let mut measured: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
        let mut failed: BTreeMap<&str, String> = BTreeMap::new();
        let mut key: Option<String> = None;
        let mut number = 0_usize;
        for round in 0..options.rounds {
            let order = rotation(&knob.candidates, round);
            for candidate in order {
                if failed.contains_key(candidate.label) {
                    continue;
                }
                number += 1;
                let run_dir = output_dir.join(format!("{}-{number:03}-{}", knob.name, candidate.label));
                fs::create_dir_all(&run_dir).map_err(|error| {
                    DeltafinError::new(format!("create {}: {error}", run_dir.display()))
                })?;
                let started = Instant::now();
                match run_child(&executable, options, candidate, &run_dir) {
                    Ok(child) => {
                        match &reference {
                            None => reference = Some(child.completion.clone()),
                            Some(expected) if *expected != child.completion => {
                                let error = format!(
                                    "changed the completion; a calibrated setting must never change output (logs: {})",
                                    run_dir.display()
                                );
                                if candidate.label == knob.candidates[0].label {
                                    return Err(DeltafinError::new(format!(
                                        "the default of {} {error}",
                                        knob.name
                                    )));
                                }
                                println!(
                                    "  round {}/{} {:<10} {error}",
                                    round + 1,
                                    options.rounds,
                                    candidate.label
                                );
                                measured.remove(candidate.label);
                                failed.insert(candidate.label, error);
                                continue;
                            }
                            Some(_) => {}
                        }
                        if key.is_none() {
                            key = child.host_key.clone();
                        }
                        println!(
                            "  round {}/{} {:<10} {:.3} s/token  ({:.0} s)",
                            round + 1,
                            options.rounds,
                            candidate.label,
                            child.s_per_token,
                            started.elapsed().as_secs_f64(),
                        );
                        if let Some(load) = &child.load {
                            println!("      {load}");
                        }
                        measured.entry(candidate.label).or_default().push(child.s_per_token);
                    }
                    Err(error) => {
                        println!(
                            "  round {}/{} {:<10} failed: {error}",
                            round + 1,
                            options.rounds,
                            candidate.label
                        );
                        if candidate.label == knob.candidates[0].label {
                            return Err(DeltafinError::new(format!(
                                "the default of {} did not run, so there is nothing to compare against: {error}",
                                knob.name
                            )));
                        }
                        measured.remove(candidate.label);
                        failed.insert(candidate.label, error.to_string());
                    }
                }
            }
        }
        let medians = measured
            .iter()
            .map(|(label, values)| (*label, median(values)))
            .collect::<BTreeMap<_, _>>();
        let default = knob.candidates[0].label;
        let chosen = choose(default, &medians);
        for candidate in &knob.candidates {
            match (medians.get(candidate.label), failed.get(candidate.label)) {
                (Some(value), _) => println!(
                    "  {:<10} median {:.3} s/token{}",
                    candidate.label,
                    value,
                    if candidate.label == chosen { "  <- chosen" } else { "" }
                ),
                (None, Some(error)) => println!("  {:<10} lost: {error}", candidate.label),
                (None, None) => {}
            }
        }
        let Some(key) = key else {
            return Err(DeltafinError::new(
                "no run reported its calibration host key; this binary predates calibration",
            ));
        };
        if options.dry_run {
            println!("  dry run: nothing saved");
            continue;
        }
        let winner = knob
            .candidates
            .iter()
            .find(|candidate| candidate.label == chosen)
            .expect("the chosen label is one of the knob's candidates");
        save_choice(&options.model_root, &key, knob, winner, default, &medians, &failed, options)?;
        println!(
            "  saved for {key}: {} = {chosen}",
            knob.name,
        );
    }
    Ok(())
}

/// Forward on even rounds, reversed on odd ones.
fn rotation(candidates: &[Candidate], round: usize) -> Vec<&Candidate> {
    if round % 2 == 0 {
        candidates.iter().collect()
    } else {
        candidates.iter().rev().collect()
    }
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    if sorted.len() % 2 == 0 {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    } else {
        sorted[middle]
    }
}

/// The fastest candidate by median s/token, or the default unless the
/// fastest decodes more than [`MIN_GAIN`] faster.
fn choose<'a>(default: &'a str, medians: &BTreeMap<&'a str, f64>) -> &'a str {
    let Some(&default_s) = medians.get(default) else {
        return default;
    };
    let Some((&best, &best_s)) = medians.iter().min_by(|left, right| left.1.total_cmp(right.1)) else {
        return default;
    };
    if best_s > 0.0 && default_s / best_s > 1.0 + MIN_GAIN {
        best
    } else {
        default
    }
}

#[allow(clippy::too_many_arguments)]
fn save_choice(
    model_root: &Path,
    key: &str,
    knob: &Knob,
    winner: &Candidate,
    default: &str,
    medians: &BTreeMap<&str, f64>,
    failed: &BTreeMap<&str, String>,
    options: &CalibrateOptions,
) -> Result<()> {
    let path = model_root.join(CALIBRATION_RELATIVE_PATH);
    let mut document = read_document(&path)?;
    document.insert("schema".into(), json!(CALIBRATION_SCHEMA));
    let hosts = document
        .entry("hosts")
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .ok_or_else(|| DeltafinError::new("calibration hosts must be an object"))?;
    let host = hosts
        .entry(key)
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .ok_or_else(|| DeltafinError::new("a calibration host entry must be an object"))?;
    let date = crate::benchmark::utc_now()?;
    let settings = host
        .entry("settings")
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .ok_or_else(|| DeltafinError::new("calibration settings must be an object"))?;
    // A choice that is the default goes back to the default, so an older
    // calibration's value never lingers.
    for name in knob.owned_settings() {
        settings.remove(name);
    }
    if winner.label != default {
        for (name, value) in &winner.environment {
            settings.insert((*name).to_owned(), json!(value));
        }
    }
    host.insert("date".into(), json!(date));
    let knobs = host
        .entry("knobs")
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .ok_or_else(|| DeltafinError::new("calibration knobs must be an object"))?;
    knobs.insert(
        knob.name.to_owned(),
        json!({
            "chosen": winner.label,
            "default": default,
            "median_s_per_token": medians,
            "lost": failed,
            "rounds": options.rounds,
            "max_new_tokens": options.max_new_tokens,
            "warmup_steps": options.warmup_steps,
            "min_gain": MIN_GAIN,
            "date": date,
        }),
    );
    write_document(&path, &document)
}

fn run_child(
    executable: &Path,
    options: &CalibrateOptions,
    candidate: &Candidate,
    run_dir: &Path,
) -> Result<ChildRun> {
    let events = run_dir.join("events.jsonl");
    let stderr_path = run_dir.join("stderr.log");
    let open = |path: &Path| {
        fs::File::create(path)
            .map_err(|error| DeltafinError::new(format!("create {}: {error}", path.display())))
    };
    let mut command = Command::new(executable);
    command
        .arg("run")
        .arg("--prompt")
        .arg(&options.prompt)
        .arg("--max-new")
        .arg(options.max_new_tokens.to_string())
        .arg("--events-jsonl")
        .arg(&events)
        .arg("--model-root")
        .arg(&options.model_root)
        .arg("--stats")
        // One position per pass: the drafters' acceptance would otherwise
        // set the pace and hide the setting being measured.
        .env("K3_UAG_DRAFT", "off")
        .env("K3_DSPARK", "off")
        .stdin(Stdio::null())
        .stdout(open(&run_dir.join("stdout.log"))?)
        .stderr(open(&stderr_path)?);
    if let Some(device) = &options.device {
        command.arg("--device").arg(device);
    }
    for (name, value) in &candidate.environment {
        command.env(name, value);
    }
    let mut child = command
        .spawn()
        .map_err(|error| DeltafinError::new(format!("start {}: {error}", executable.display())))?;
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child
            .try_wait()
            .map_err(|error| DeltafinError::new(format!("wait for the run: {error}")))?
        {
            break status;
        }
        if started.elapsed() > options.timeout {
            let _ = child.kill();
            let _ = child.wait();
            return Err(DeltafinError::new(format!(
                "timed out after {} s",
                options.timeout.as_secs()
            )));
        }
        std::thread::sleep(Duration::from_millis(500));
    };
    if !status.success() {
        return Err(DeltafinError::new(
            last_error_line(&stderr_path).unwrap_or_else(|| format!("exited with {status}")),
        ));
    }
    let measurement = crate::benchmark::measure_event_stream(&events, options.warmup_steps);
    if let Some(error) = measurement.errors.first() {
        return Err(DeltafinError::new(format!("invalid event stream: {error}")));
    }
    let (Some(s_per_token), Some(completion)) =
        (measurement.steady_s_per_token, measurement.completion_token_ids)
    else {
        return Err(DeltafinError::new(
            "the run reported no steady decode speed or completion (raise --max-new above --warmup-steps)",
        ));
    };
    let host_key = measurement
        .runtime
        .as_ref()
        .and_then(|runtime| runtime.get("calibration_host_key"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    Ok(ChildRun {
        s_per_token,
        completion,
        host_key,
        load: last_load_line(&stderr_path),
    })
}

fn last_load_line(path: &Path) -> Option<String> {
    let text = fs::read_to_string(path).ok()?;
    text.lines()
        .rev()
        .find_map(|line| line.strip_prefix("[load] "))
        .map(str::to_owned)
}

/// The run's own reason for failing: its last `deltafin:` line.
fn last_error_line(path: &Path) -> Option<String> {
    let text = fs::read_to_string(path).ok()?;
    text.lines()
        .rev()
        .find(|line| line.starts_with("deltafin:"))
        .map(|line| line.chars().take(400).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_candidate_must_beat_the_default_by_the_margin() {
        let medians = BTreeMap::from([("off", 10.0), ("a", 9.8), ("b", 9.9)]);
        assert_eq!(choose("off", &medians), "off");
        let medians = BTreeMap::from([("off", 10.0), ("a", 9.5), ("b", 9.9)]);
        assert_eq!(choose("off", &medians), "a");
        // A default slower than nothing still needs a measured rival.
        assert_eq!(choose("off", &BTreeMap::from([("off", 10.0)])), "off");
        assert_eq!(choose("off", &BTreeMap::from([("a", 1.0)])), "off");
    }

    #[test]
    fn the_help_names_every_knob() {
        let line = crate::cli::HELP
            .lines()
            .find(|line| line.trim_start().starts_with("--knob NAME"))
            .unwrap();
        let listed = line.split("known: ").nth(1).unwrap().trim_end_matches(')');
        assert_eq!(listed.split(", ").collect::<Vec<_>>(), known_knobs());
    }

    #[test]
    fn rounds_alternate_direction() {
        let knob = &knobs()[0];
        let forward = rotation(&knob.candidates, 0)
            .iter()
            .map(|candidate| candidate.label)
            .collect::<Vec<_>>();
        let backward = rotation(&knob.candidates, 1)
            .iter()
            .map(|candidate| candidate.label)
            .collect::<Vec<_>>();
        assert_eq!(forward.first(), Some(&knob.candidates[0].label));
        assert_eq!(backward, forward.iter().rev().copied().collect::<Vec<_>>());
    }

    #[test]
    fn every_candidate_sets_every_setting_its_knob_owns() {
        for knob in knobs() {
            let owned = knob.owned_settings();
            assert!(owned.iter().all(|name| CALIBRATED_SETTINGS.contains(name)));
            for candidate in &knob.candidates {
                let mut names = candidate.environment.iter().map(|(name, _)| *name).collect::<Vec<_>>();
                names.sort_unstable();
                assert_eq!(names, owned, "{} {}", knob.name, candidate.label);
            }
        }
    }

    #[test]
    fn saved_settings_are_filtered_to_calibrated_names() {
        let document = json!({
            "schema": CALIBRATION_SCHEMA,
            "hosts": {
                "k": {
                    "date": "2026-10-19",
                    "settings": {
                        "K3_CUDA_EXPERT_TIER": "on",
                        "K3_CUDA_EXPERT_TIER_PIN_GB": "32",
                        "PATH": "evil",
                        "K3_CUDA_EXPERT_CACHE": 7,
                    }
                }
            }
        });
        let saved = saved_for_key(document.as_object().unwrap(), "k").unwrap();
        assert_eq!(
            saved.settings,
            BTreeMap::from([
                ("K3_CUDA_EXPERT_TIER".to_owned(), "on".to_owned()),
                ("K3_CUDA_EXPERT_TIER_PIN_GB".to_owned(), "32".to_owned()),
            ])
        );
        assert_eq!(saved.date, "2026-10-19");
        assert!(saved_for_key(document.as_object().unwrap(), "other").is_none());
    }

    #[test]
    fn withdrawn_saved_values_fall_back_to_the_default() {
        let document = json!({
            "schema": CALIBRATION_SCHEMA,
            "hosts": {
                "k": {
                    "settings": {
                        "K3_CUDA_EXPERT_TIER": "on",
                        "K3_CUDA_EXPERT_TIER_PIN_GB": "64",
                        "K3_SPINE_READ_THREADS": "16",
                    }
                }
            }
        });
        let saved = saved_for_key(document.as_object().unwrap(), "k").unwrap();
        assert_eq!(
            saved.settings,
            BTreeMap::from([
                ("K3_CUDA_EXPERT_TIER".to_owned(), "on".to_owned()),
                ("K3_SPINE_READ_THREADS".to_owned(), "16".to_owned()),
            ])
        );
    }

    #[test]
    fn knob_settings_are_all_calibrated_names() {
        for knob in knobs() {
            for name in knob.owned_settings() {
                assert!(CALIBRATED_SETTINGS.contains(&name), "{} owns {name}", knob.name);
            }
        }
    }

    #[test]
    fn host_key_names_the_memory_sizes() {
        let gib = 1_u64 << 30;
        let key = host_key("cuda", Some(16 * gib), Some(255 * gib + gib / 3));
        assert!(key.contains(" cuda vram=16GiB ram=255GiB cpus="), "{key}");
        assert!(host_key("cpu", None, None).contains("vram=?GiB ram=?GiB"));
    }

    #[test]
    fn median_handles_even_and_odd_counts() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 2.0, 3.0]), 2.5);
    }
}
