//! Host load counters: this process's CPU time and read bytes, the host's CPU
//! busy time, a drive's physical reads, and an NVIDIA GPU's utilisation and
//! PCIe traffic.
//!
//! Every counter is cumulative (except the GPU rates, which the driver
//! averages itself), so a caller samples twice and divides by the interval.
//! Every probe is best-effort: a host that will not say returns `None`, and
//! nothing here can fail a run.

use std::path::Path;

/// Cumulative counters of the calling process.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ProcessCounters {
    /// User plus kernel CPU time over all threads, in seconds.
    pub cpu_seconds: f64,
    /// Bytes returned by read calls, whether the OS file cache or the drive
    /// served them. `None` where the host does not count them.
    pub read_bytes: Option<u64>,
}

/// Cumulative CPU time of the whole host, summed over its logical CPUs.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HostCpuTimes {
    pub busy_seconds: f64,
    pub total_seconds: f64,
}

/// Cumulative physical reads of the drive behind a path.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DriveCounters {
    pub read_bytes: u64,
    /// Time the drive had no request outstanding, in seconds, when the host
    /// reports it.
    pub idle_seconds: Option<f64>,
    /// The drive counters' own clock, in seconds, matching `idle_seconds`.
    pub clock_seconds: Option<f64>,
}

/// One instantaneous reading of a GPU.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GpuSample {
    /// Percent of the last sample period a kernel was running.
    pub utilization_percent: u32,
    /// Host-to-device and device-to-host PCIe traffic, bytes per second, as
    /// the driver averaged it over its last short window.
    pub pcie_h2d_bytes_per_second: Option<u64>,
    pub pcie_d2h_bytes_per_second: Option<u64>,
    pub memory_used_bytes: Option<u64>,
    pub pcie_generation: Option<u32>,
    pub pcie_width: Option<u32>,
}

pub fn process_counters() -> Option<ProcessCounters> {
    platform::process_counters()
}

pub fn host_cpu_times() -> Option<HostCpuTimes> {
    platform::host_cpu_times()
}

/// Physical reads of the volume holding `path` on Windows, which counts every
/// process reading that volume; on Linux this process's own reads that
/// reached a block device, wherever they went.
pub fn drive_counters(path: &Path) -> Option<DriveCounters> {
    platform::drive_counters(path)
}

/// NVIDIA's management library, loaded from the driver's own install.
pub struct Nvml {
    api: nvml::Api,
}

impl Nvml {
    /// Load and initialise NVML, or `None` without an NVIDIA driver.
    pub fn open() -> Option<Self> {
        nvml::Api::open().map(|api| Self { api })
    }

    pub fn device_count(&self) -> u32 {
        self.api.device_count()
    }

    /// Read one device by NVML index (PCI bus order). Querying PCIe
    /// throughput blocks for the driver's ~20 ms window.
    pub fn sample(&self, index: u32) -> Option<GpuSample> {
        self.api.sample(index)
    }
}

mod nvml {
    use std::ffi::c_void;

    use super::GpuSample;

    type Device = *mut c_void;
    type Status = i32;

    #[repr(C)]
    struct Utilization {
        gpu: u32,
        memory: u32,
    }

    #[repr(C)]
    struct Memory {
        total: u64,
        free: u64,
        used: u64,
    }

    const PCIE_TX_BYTES: i32 = 0;
    const PCIE_RX_BYTES: i32 = 1;

    pub(super) struct Api {
        // Keeps the entry points below loaded; dropped after `shutdown` runs.
        _library: super::platform::Library,
        shutdown: unsafe extern "C" fn() -> Status,
        count: unsafe extern "C" fn(*mut u32) -> Status,
        handle: unsafe extern "C" fn(u32, *mut Device) -> Status,
        utilization: unsafe extern "C" fn(Device, *mut Utilization) -> Status,
        throughput: unsafe extern "C" fn(Device, i32, *mut u32) -> Status,
        memory: unsafe extern "C" fn(Device, *mut Memory) -> Status,
        generation: unsafe extern "C" fn(Device, *mut u32) -> Status,
        width: unsafe extern "C" fn(Device, *mut u32) -> Status,
    }

    // SAFETY: NVML is documented thread-safe; the struct holds only the
    // library handle and its entry points.
    unsafe impl Send for Api {}
    unsafe impl Sync for Api {}

    impl Api {
        pub(super) fn open() -> Option<Self> {
            let library = super::platform::Library::nvml()?;
            macro_rules! entry {
                ($name:literal) => {{
                    let address = library.symbol($name)?;
                    // SAFETY: the symbol is NVML's exported function of this
                    // name, whose C signature the field type spells out.
                    unsafe { std::mem::transmute::<*const c_void, _>(address) }
                }};
            }
            let init: unsafe extern "C" fn() -> Status = entry!(c"nvmlInit_v2");
            let api = Self {
                shutdown: entry!(c"nvmlShutdown"),
                count: entry!(c"nvmlDeviceGetCount_v2"),
                handle: entry!(c"nvmlDeviceGetHandleByIndex_v2"),
                utilization: entry!(c"nvmlDeviceGetUtilizationRates"),
                throughput: entry!(c"nvmlDeviceGetPcieThroughput"),
                memory: entry!(c"nvmlDeviceGetMemoryInfo"),
                generation: entry!(c"nvmlDeviceGetCurrPcieLinkGeneration"),
                width: entry!(c"nvmlDeviceGetCurrPcieLinkWidth"),
                _library: library,
            };
            // SAFETY: nvmlInit_v2 takes no arguments.
            (unsafe { init() } == 0).then_some(api)
        }

        pub(super) fn device_count(&self) -> u32 {
            let mut count = 0;
            // SAFETY: `count` is writable.
            if unsafe { (self.count)(&mut count) } == 0 {
                count
            } else {
                0
            }
        }

        pub(super) fn sample(&self, index: u32) -> Option<GpuSample> {
            let mut device: Device = std::ptr::null_mut();
            // SAFETY: every out pointer below is writable storage of the type
            // the NVML entry point fills; `device` is the handle NVML gave.
            unsafe {
                if (self.handle)(index, &mut device) != 0 {
                    return None;
                }
                let mut utilization = Utilization { gpu: 0, memory: 0 };
                if (self.utilization)(device, &mut utilization) != 0 {
                    return None;
                }
                let read = |counter| {
                    let mut kilobytes = 0_u32;
                    ((self.throughput)(device, counter, &mut kilobytes) == 0).then(|| u64::from(kilobytes) * 1024)
                };
                let scalar = |entry: unsafe extern "C" fn(Device, *mut u32) -> Status| {
                    let mut value = 0_u32;
                    (entry(device, &mut value) == 0).then_some(value)
                };
                let mut memory = Memory {
                    total: 0,
                    free: 0,
                    used: 0,
                };
                let memory_used = ((self.memory)(device, &mut memory) == 0).then_some(memory.used);
                Some(GpuSample {
                    utilization_percent: utilization.gpu,
                    pcie_h2d_bytes_per_second: read(PCIE_RX_BYTES),
                    pcie_d2h_bytes_per_second: read(PCIE_TX_BYTES),
                    memory_used_bytes: memory_used,
                    pcie_generation: scalar(self.generation),
                    pcie_width: scalar(self.width),
                })
            }
        }
    }

    impl Drop for Api {
        fn drop(&mut self) {
            // SAFETY: balances the successful nvmlInit_v2 in `open`; the
            // library stays loaded until `library` drops after this.
            unsafe { (self.shutdown)() };
        }
    }
}

#[cfg(windows)]
mod platform {
    use std::ffi::{CStr, c_void};
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, FreeLibrary, HMODULE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_SHARE_READ, FILE_SHARE_WRITE, GetVolumeNameForVolumeMountPointW, GetVolumePathNameW,
        OPEN_EXISTING,
    };
    use windows_sys::Win32::System::IO::DeviceIoControl;
    use windows_sys::Win32::System::Ioctl::{DISK_PERFORMANCE, IOCTL_DISK_PERFORMANCE};
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW};
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetProcessIoCounters, GetProcessTimes, GetSystemTimes, IO_COUNTERS,
    };

    use super::{DriveCounters, HostCpuTimes, ProcessCounters};

    /// FILETIME and the disk counters tick in 100 ns units.
    fn ticks(value: i64) -> f64 {
        value as f64 / 1e7
    }

    fn filetime(time: FILETIME) -> f64 {
        ticks(((u64::from(time.dwHighDateTime) << 32) | u64::from(time.dwLowDateTime)) as i64)
    }

    pub(super) fn process_counters() -> Option<ProcessCounters> {
        let zero = FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        let (mut creation, mut exit, mut kernel, mut user) = (zero, zero, zero, zero);
        // SAFETY: the pseudo-handle of the current process needs no closing,
        // and every out pointer is writable storage of the filled type.
        unsafe {
            if GetProcessTimes(GetCurrentProcess(), &mut creation, &mut exit, &mut kernel, &mut user) == 0 {
                return None;
            }
            let mut io: IO_COUNTERS = std::mem::zeroed();
            let read_bytes = (GetProcessIoCounters(GetCurrentProcess(), &mut io) != 0).then_some(io.ReadTransferCount);
            Some(ProcessCounters {
                cpu_seconds: filetime(kernel) + filetime(user),
                read_bytes,
            })
        }
    }

    pub(super) fn host_cpu_times() -> Option<HostCpuTimes> {
        let zero = FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        let (mut idle, mut kernel, mut user) = (zero, zero, zero);
        // SAFETY: three writable FILETIME out values.
        if unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) } == 0 {
            return None;
        }
        // Kernel time includes the idle time.
        let total = filetime(kernel) + filetime(user);
        Some(HostCpuTimes {
            busy_seconds: total - filetime(idle),
            total_seconds: total,
        })
    }

    pub(super) fn drive_counters(path: &Path) -> Option<DriveCounters> {
        let mut file: Vec<u16> = path.as_os_str().encode_wide().collect();
        file.push(0);
        let mut mount = [0_u16; 1024];
        let mut volume = [0_u16; 64];
        // SAFETY: NUL-terminated input and writable buffers of the lengths
        // passed; both calls write NUL-terminated paths.
        unsafe {
            if GetVolumePathNameW(file.as_ptr(), mount.as_mut_ptr(), mount.len() as u32) == 0
                || GetVolumeNameForVolumeMountPointW(mount.as_ptr(), volume.as_mut_ptr(), volume.len() as u32) == 0
            {
                return None;
            }
        }
        // `\\?\Volume{GUID}\` names the root directory; without the final
        // separator it names the volume device the counters belong to.
        let length = volume.iter().position(|&unit| unit == 0)?;
        if length == 0 || volume[length - 1] != u16::from(b'\\') {
            return None;
        }
        volume[length - 1] = 0;
        // SAFETY: a NUL-terminated device path; zero access rights are enough
        // for this query and need no elevation.
        let handle = unsafe {
            CreateFileW(
                volume.as_ptr(),
                0,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                std::ptr::null(),
                OPEN_EXISTING,
                0,
                std::ptr::null_mut(),
            )
        };
        if handle == INVALID_HANDLE_VALUE {
            return None;
        }
        // SAFETY: plain data out value of the size passed; `handle` is open
        // and closed exactly once.
        let counters = unsafe {
            let mut performance: DISK_PERFORMANCE = std::mem::zeroed();
            let mut returned = 0_u32;
            let ok = DeviceIoControl(
                handle,
                IOCTL_DISK_PERFORMANCE,
                std::ptr::null(),
                0,
                std::ptr::from_mut(&mut performance).cast::<c_void>(),
                size_of::<DISK_PERFORMANCE>() as u32,
                &mut returned,
                std::ptr::null_mut(),
            );
            CloseHandle(handle);
            (ok != 0).then_some(performance)
        }?;
        Some(DriveCounters {
            read_bytes: counters.BytesRead.max(0) as u64,
            idle_seconds: Some(ticks(counters.IdleTime)),
            clock_seconds: Some(ticks(counters.QueryTime)),
        })
    }

    pub(super) struct Library(HMODULE);

    impl Library {
        /// The display driver installs nvml.dll into System32; searching only
        /// there keeps a planted copy beside the executable out.
        pub(super) fn nvml() -> Option<Self> {
            let name: Vec<u16> = "nvml.dll".encode_utf16().chain([0]).collect();
            // SAFETY: NUL-terminated name, no file handle, documented flag.
            let module = unsafe { LoadLibraryExW(name.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) };
            (!module.is_null()).then_some(Self(module))
        }

        pub(super) fn symbol(&self, name: &CStr) -> Option<*const c_void> {
            // SAFETY: a loaded module and a NUL-terminated export name.
            unsafe { GetProcAddress(self.0, name.as_ptr().cast()) }.map(|entry| entry as *const c_void)
        }
    }

    impl Drop for Library {
        fn drop(&mut self) {
            // SAFETY: the module was loaded by `nvml` and is freed once.
            unsafe { FreeLibrary(self.0) };
        }
    }
}

#[cfg(unix)]
mod platform {
    use std::ffi::{CStr, c_void};
    use std::path::Path;

    use super::{DriveCounters, HostCpuTimes, ProcessCounters};

    fn proc_io_field(name: &str) -> Option<u64> {
        let text = std::fs::read_to_string("/proc/self/io").ok()?;
        text.lines()
            .find_map(|line| line.strip_prefix(name)?.strip_prefix(':'))
            .and_then(|value| value.trim().parse().ok())
    }

    pub(super) fn process_counters() -> Option<ProcessCounters> {
        // SAFETY: an all-zero rusage is a valid out value for getrusage.
        let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
        // SAFETY: RUSAGE_SELF with writable storage.
        if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) } != 0 {
            return None;
        }
        let seconds = |time: libc::timeval| time.tv_sec as f64 + time.tv_usec as f64 / 1e6;
        Some(ProcessCounters {
            cpu_seconds: seconds(usage.ru_utime) + seconds(usage.ru_stime),
            read_bytes: proc_io_field("rchar"),
        })
    }

    pub(super) fn host_cpu_times() -> Option<HostCpuTimes> {
        let text = std::fs::read_to_string("/proc/stat").ok()?;
        let fields = text
            .lines()
            .next()?
            .strip_prefix("cpu ")?
            .split_whitespace()
            .map(str::parse::<u64>)
            .collect::<Result<Vec<_>, _>>()
            .ok()?;
        // user nice system idle iowait irq softirq steal; guest time is
        // already inside user.
        let total: u64 = fields.iter().take(8).sum();
        let idle = fields.get(3)? + fields.get(4).copied().unwrap_or(0);
        // SAFETY: sysconf takes a scalar name.
        let hz = unsafe { libc::sysconf(libc::_SC_CLK_TCK) }.max(1) as f64;
        Some(HostCpuTimes {
            busy_seconds: (total - idle) as f64 / hz,
            total_seconds: total as f64 / hz,
        })
    }

    pub(super) fn drive_counters(_path: &Path) -> Option<DriveCounters> {
        proc_io_field("read_bytes").map(|read_bytes| DriveCounters {
            read_bytes,
            idle_seconds: None,
            clock_seconds: None,
        })
    }

    pub(super) struct Library(*mut c_void);

    impl Library {
        pub(super) fn nvml() -> Option<Self> {
            if cfg!(target_os = "macos") {
                return None;
            }
            // SAFETY: a NUL-terminated soname; RTLD_NOW resolves it whole.
            let handle = unsafe { libc::dlopen(c"libnvidia-ml.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            (!handle.is_null()).then_some(Self(handle))
        }

        pub(super) fn symbol(&self, name: &CStr) -> Option<*const c_void> {
            // SAFETY: an open handle and a NUL-terminated symbol name.
            let address = unsafe { libc::dlsym(self.0, name.as_ptr()) };
            (!address.is_null()).then_some(address.cast_const())
        }
    }

    impl Drop for Library {
        fn drop(&mut self) {
            // SAFETY: the handle was opened by `nvml` and is closed once.
            unsafe { libc::dlclose(self.0) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn process_cpu_time_advances_with_work() {
        let before = process_counters().expect("this host reports process CPU time");
        let started = std::time::Instant::now();
        let mut spin = 0_u64;
        while started.elapsed().as_millis() < 50 {
            spin = std::hint::black_box(spin.wrapping_add(1));
        }
        let after = process_counters().unwrap();
        assert!(after.cpu_seconds > before.cpu_seconds);
    }

    #[cfg(any(windows, target_os = "linux"))]
    #[test]
    fn host_cpu_busy_time_is_within_the_total() {
        let times = host_cpu_times().expect("this host reports CPU time");
        assert!(times.busy_seconds >= 0.0 && times.busy_seconds <= times.total_seconds);
    }
}
