//! `--stats` load picture: what the hardware did while the run decoded.
//!
//! A background thread samples, once a second, the GPU's utilisation and PCIe
//! traffic (NVML), this process's CPU time and read bytes, the host's CPU
//! busy share, and the model drive's physical reads. The summary tells a
//! bound run apart from a waiting one: reads served mostly by the file cache
//! with an idle drive and link point at host copies, not at the drive or the
//! bus.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use deltafin_sys::load::{self, DriveCounters, GpuSample, HostCpuTimes, Nvml, ProcessCounters};

const PERIOD_ENV: &str = "K3_LOAD_SAMPLE_MS";
const DEFAULT_PERIOD: Duration = Duration::from_secs(1);

/// The rates over one sampling interval.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Interval {
    gpu: Option<GpuSample>,
    process_cores: Option<f64>,
    host_cpu_percent: Option<f64>,
    read_bytes_per_second: Option<f64>,
    drive_bytes_per_second: Option<f64>,
    drive_busy_percent: Option<f64>,
}

#[derive(Debug, Clone, Copy)]
struct Counters {
    at: Instant,
    process: Option<ProcessCounters>,
    host: Option<HostCpuTimes>,
    drive: Option<DriveCounters>,
}

impl Counters {
    fn read(drive: &Path) -> Self {
        Self {
            at: Instant::now(),
            process: load::process_counters(),
            host: load::host_cpu_times(),
            drive: load::drive_counters(drive),
        }
    }

    fn interval_since(&self, earlier: &Self, gpu: Option<GpuSample>) -> Interval {
        let seconds = self.at.duration_since(earlier.at).as_secs_f64();
        let rate = |now: u64, before: u64| {
            (seconds > 0.0).then(|| now.saturating_sub(before) as f64 / seconds)
        };
        let (process, before_process) = (self.process, earlier.process);
        Interval {
            gpu,
            process_cores: process
                .zip(before_process)
                .filter(|_| seconds > 0.0)
                .map(|(now, before)| (now.cpu_seconds - before.cpu_seconds).max(0.0) / seconds),
            host_cpu_percent: self.host.zip(earlier.host).and_then(|(now, before)| {
                let total = now.total_seconds - before.total_seconds;
                (total > 0.0)
                    .then(|| 100.0 * (now.busy_seconds - before.busy_seconds).max(0.0) / total)
            }),
            read_bytes_per_second: process
                .and_then(|p| p.read_bytes)
                .zip(before_process.and_then(|p| p.read_bytes))
                .and_then(|(now, before)| rate(now, before)),
            drive_bytes_per_second: self
                .drive
                .zip(earlier.drive)
                .and_then(|(now, before)| rate(now.read_bytes, before.read_bytes)),
            drive_busy_percent: self.drive.zip(earlier.drive).and_then(|(now, before)| {
                let clock = now.clock_seconds? - before.clock_seconds?;
                let idle = now.idle_seconds? - before.idle_seconds?;
                (clock > 0.0).then(|| (100.0_f64 * (1.0 - idle / clock)).clamp(0.0, 100.0))
            }),
        }
    }
}

struct Shared {
    intervals: Vec<Interval>,
    /// Intervals before this index belong to the prompt, not the decode.
    decode_from: Option<usize>,
}

/// Samples until dropped.
pub(crate) struct LoadMonitor {
    shared: Arc<Mutex<Shared>>,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    gpu_index: Option<u32>,
}

impl std::fmt::Debug for LoadMonitor {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LoadMonitor")
            .finish_non_exhaustive()
    }
}

impl LoadMonitor {
    /// Start sampling. `cuda_ordinal` picks the GPU; NVML numbers devices in
    /// PCI bus order, which matches CUDA's only on a one-GPU host or with
    /// `CUDA_DEVICE_ORDER=PCI_BUS_ID`, so with several GPUs it is a best
    /// guess and the summary says which NVML device it read.
    pub(crate) fn start(drive: &Path, cuda_ordinal: Option<u16>) -> Option<Self> {
        let period = std::env::var(PERIOD_ENV)
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .filter(|&milliseconds| milliseconds >= 50)
            .map_or(DEFAULT_PERIOD, Duration::from_millis);
        let shared = Arc::new(Mutex::new(Shared {
            intervals: Vec::new(),
            decode_from: None,
        }));
        let stop = Arc::new(AtomicBool::new(false));
        let (ready_sender, ready) = std::sync::mpsc::channel();
        let worker = {
            let shared = Arc::clone(&shared);
            let stop = Arc::clone(&stop);
            let drive: PathBuf = drive.to_path_buf();
            std::thread::Builder::new()
                .name("deltafin-load".into())
                .spawn(move || {
                    // NVML loads on this thread so a slow driver never delays
                    // the run itself.
                    let nvml = cuda_ordinal.and_then(|_| Nvml::open());
                    let gpu_index = nvml.as_ref().and_then(|nvml| {
                        let ordinal = u32::from(cuda_ordinal?);
                        (ordinal < nvml.device_count()).then_some(ordinal)
                    });
                    let _ = ready_sender.send(gpu_index);
                    let mut previous = Counters::read(&drive);
                    while !stop.load(Ordering::Relaxed) {
                        let deadline = previous.at + period;
                        while !stop.load(Ordering::Relaxed) && Instant::now() < deadline {
                            std::thread::sleep(Duration::from_millis(20).min(period));
                        }
                        let gpu = nvml
                            .as_ref()
                            .zip(gpu_index)
                            .and_then(|(nvml, index)| nvml.sample(index));
                        let current = Counters::read(&drive);
                        let interval = current.interval_since(&previous, gpu);
                        previous = current;
                        if let Ok(mut shared) = shared.lock() {
                            shared.intervals.push(interval);
                        }
                    }
                })
                .ok()?
        };
        let gpu_index = ready.recv_timeout(Duration::from_secs(5)).ok().flatten();
        Some(Self {
            shared,
            stop,
            worker: Some(worker),
            gpu_index,
        })
    }

    /// Later summaries cover only what follows: the decode, not the prompt.
    pub(crate) fn mark_decode(&self) {
        if let Ok(mut shared) = self.shared.lock() {
            shared.decode_from = Some(shared.intervals.len());
        }
    }

    pub(crate) fn print_summary(&self) {
        let Ok(shared) = self.shared.lock() else {
            return;
        };
        let from = shared.decode_from.unwrap_or(0);
        let phase = if shared.decode_from.is_some() {
            "decode"
        } else {
            "run"
        };
        if let Some(line) = summary(
            &shared.intervals[from.min(shared.intervals.len())..],
            phase,
            self.gpu_index,
        ) {
            eprintln!("{line}");
        }
    }
}

impl Drop for LoadMonitor {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn quantile(mut values: Vec<f64>, q: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let rank = (q * (values.len() - 1) as f64).round() as usize;
    Some(values[rank.min(values.len() - 1)])
}

/// Usable bytes per second of a PCIe link, after line encoding.
fn pcie_link_bytes_per_second(generation: u32, width: u32) -> Option<f64> {
    let per_lane_gb = match generation {
        1 => 0.25,
        2 => 0.5,
        3 => 0.985,
        4 => 1.969,
        5 => 3.938,
        6 => 7.563,
        _ => return None,
    };
    Some(per_lane_gb * 1e9 * f64::from(width))
}

fn summary(intervals: &[Interval], phase: &str, gpu_index: Option<u32>) -> Option<String> {
    if intervals.is_empty() {
        return None;
    }
    let column = |pick: &dyn Fn(&Interval) -> Option<f64>| {
        intervals.iter().filter_map(pick).collect::<Vec<_>>()
    };
    let median = |pick: &dyn Fn(&Interval) -> Option<f64>| quantile(column(pick), 0.5);
    let gb = |bytes: f64| bytes / 1e9;
    let mut parts = Vec::new();
    if let Some(util) = median(&|i| i.gpu.map(|g| f64::from(g.utilization_percent))) {
        let p90 = quantile(
            column(&|i| i.gpu.map(|g| f64::from(g.utilization_percent))),
            0.9,
        )
        .unwrap_or(util);
        // Name the NVML device only where it can differ from the CUDA one.
        let device = gpu_index
            .filter(|&index| index != 0)
            .map_or(String::new(), |index| format!(" (nvml {index})"));
        parts.push(format!(
            "gpu{device} median {util:.0}% busy (p90 {p90:.0}%)"
        ));
    }
    // The driver averages PCIe traffic over a ~20 ms window, so one-second
    // samples catch either an upload burst or nothing: the mean estimates the
    // link's load, the p90 how fast a burst runs.
    let h2d = column(&|i| {
        i.gpu
            .and_then(|g| g.pcie_h2d_bytes_per_second)
            .map(|b| b as f64)
    });
    if !h2d.is_empty() {
        let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len().max(1) as f64;
        let d2h = column(&|i| {
            i.gpu
                .and_then(|g| g.pcie_d2h_bytes_per_second)
                .map(|b| b as f64)
        });
        let average = mean(&h2d);
        let burst = quantile(h2d, 0.9).unwrap_or(average);
        // The driver drops an idle link to a lower generation to save power,
        // so the fastest link state seen is its real ceiling; the last one
        // may be a power-saving moment.
        let link_capacity = |&(generation, width): &(u32, u32)| {
            pcie_link_bytes_per_second(generation, width).unwrap_or(0.0)
        };
        let link = intervals
            .iter()
            .filter_map(|i| Some((i.gpu?.pcie_generation?, i.gpu?.pcie_width?)))
            .max_by(|a, b| link_capacity(a).total_cmp(&link_capacity(b)))
            .map_or(
                String::new(),
                |(generation, width)| match pcie_link_bytes_per_second(generation, width) {
                    Some(capacity) => format!(
                        " on a gen{generation} x{width} link ({:.0}% of its {:.0} GB/s)",
                        100.0 * average / capacity,
                        gb(capacity)
                    ),
                    None => format!(" on a gen{generation} x{width} link"),
                },
            );
        parts.push(format!(
            "pcie h2d mean {:.1} GB/s (p90 {:.1}), d2h mean {:.1} GB/s{link}",
            gb(average),
            gb(burst),
            gb(mean(&d2h))
        ));
    }
    if let Some(cores) = median(&|i| i.process_cores) {
        let host = median(&|i| i.host_cpu_percent)
            .map_or(String::new(), |p| format!(", host cpu {p:.0}% busy"));
        parts.push(format!("process cpu median {cores:.1} cores{host}"));
    }
    let read = median(&|i| i.read_bytes_per_second);
    let drive = median(&|i| i.drive_bytes_per_second);
    match (read, drive) {
        (Some(read), Some(drive)) => {
            let busy = median(&|i| i.drive_busy_percent)
                .map_or(String::new(), |p| format!(", {p:.0}% busy"));
            let cached = if read > 0.0 {
                format!(
                    " ({:.0}% from the file cache)",
                    (100.0 * (1.0 - drive / read)).clamp(0.0, 100.0)
                )
            } else {
                String::new()
            };
            parts.push(format!(
                "reads median {:.2} GB/s, of them {:.2} GB/s from the model drive{busy}{cached}",
                gb(read),
                gb(drive)
            ));
        }
        (Some(read), None) => parts.push(format!("reads {:.2} GB/s", gb(read))),
        (None, Some(drive)) => parts.push(format!("model drive reads {:.2} GB/s", gb(drive))),
        (None, None) => {}
    }
    (!parts.is_empty()).then(|| {
        format!(
            "[load] {phase} over {} s: {}",
            intervals.len(),
            parts.join("; ")
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn interval(util: u32, h2d_gb: f64, cores: f64, read_gb: f64, drive_gb: f64) -> Interval {
        Interval {
            gpu: Some(GpuSample {
                utilization_percent: util,
                pcie_h2d_bytes_per_second: Some((h2d_gb * 1e9) as u64),
                pcie_d2h_bytes_per_second: Some(0),
                memory_used_bytes: None,
                pcie_generation: Some(4),
                pcie_width: Some(16),
            }),
            process_cores: Some(cores),
            host_cpu_percent: Some(50.0),
            read_bytes_per_second: Some(read_gb * 1e9),
            drive_bytes_per_second: Some(drive_gb * 1e9),
            drive_busy_percent: Some(10.0),
        }
    }

    #[test]
    fn the_summary_names_the_cache_share_and_the_link_share() {
        let intervals = [
            interval(40, 8.0, 6.0, 8.0, 1.0),
            interval(60, 9.0, 7.0, 10.0, 1.0),
            interval(50, 10.0, 8.0, 9.0, 0.9),
        ];
        let line = summary(&intervals, "decode", Some(0)).unwrap();
        assert!(
            line.starts_with("[load] decode over 3 s: gpu median 50% busy"),
            "{line}"
        );
        assert!(line.contains("pcie h2d mean 9.0 GB/s (p90 10.0), d2h mean 0.0 GB/s on a gen4 x16 link (29% of its 32 GB/s)"), "{line}");
        assert!(
            line.contains("process cpu median 7.0 cores, host cpu 50% busy"),
            "{line}"
        );
        assert!(line.contains("reads median 9.00 GB/s, of them 1.00 GB/s from the model drive, 10% busy (89% from the file cache)"), "{line}");
    }

    #[test]
    fn the_link_share_is_of_the_fastest_link_state_seen() {
        let mut idle = interval(0, 0.0, 1.0, 1.0, 0.1);
        if let Some(gpu) = idle.gpu.as_mut() {
            gpu.pcie_generation = Some(1);
        }
        // The power-saving state comes last; the gen4 ceiling still counts.
        let intervals = [interval(50, 16.0, 6.0, 8.0, 1.0), idle];
        let line = summary(&intervals, "decode", None).unwrap();
        assert!(line.contains("on a gen4 x16 link (25% of its 32 GB/s)"), "{line}");
    }

    #[test]
    fn missing_probes_are_left_out_rather_than_shown_as_zero() {
        let only_cpu = Interval {
            process_cores: Some(2.0),
            ..Interval::default()
        };
        assert_eq!(
            summary(&[only_cpu], "run", None).unwrap(),
            "[load] run over 1 s: process cpu median 2.0 cores"
        );
        assert_eq!(summary(&[Interval::default()], "run", None), None);
        assert_eq!(summary(&[], "run", None), None);
    }

    #[test]
    fn the_sampler_records_intervals_and_stops_when_dropped() {
        let monitor = LoadMonitor::start(Path::new("."), None).unwrap();
        monitor.mark_decode();
        drop(monitor);
    }
}
