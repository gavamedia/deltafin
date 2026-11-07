#ifndef DELTAFIN_PROVIDER_CUDA_MOE_H
#define DELTAFIN_PROVIDER_CUDA_MOE_H

#include "provider_moe.h"

#include <ATen/ATen.h>

#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace deltafin::provider_internal {

enum class CudaMoeCacheReserveKind : std::uint32_t {
  Auto = 0,
  Bytes = 1,
  RatioPpm = 2,
};

struct CudaMoeCachePolicy {
  bool automatic_capacity = true;
  std::uint64_t capacity_experts = 0;
  CudaMoeCacheReserveKind reserve_kind = CudaMoeCacheReserveKind::Auto;
  std::uint64_t reserve_value = 0;
};

struct CudaMoeResidencyPlanReport {
  std::vector<std::uint16_t> missing_experts;
  std::size_t capacity_experts = 0;
  bool residency_enabled = false;
};

struct CudaMoeHostExpert {
  std::uint16_t expert = 0;
  at::Tensor bytes;
};

struct CudaMoeHostFallback {
  std::vector<std::uint16_t> canonical_experts;
  std::vector<CudaMoeHostExpert> resident_experts;
};

/*
 * Live device/allocator accounting used by Rust's memory-admission policy.
 * Every qualified CUDA LibTorch build exposes this accounting, even when the
 * optional NVCC MXFP4 kernel is absent. A CPU-only build reports every field
 * unknown; it never substitutes host RAM for discrete VRAM.
 */
struct CudaProviderMemorySnapshot {
  bool active_valid = false;
  bool reserved_valid = false;
  bool total_valid = false;
  bool available_valid = false;
  bool cache_trimmed = false;
  std::uint64_t active_bytes = 0;
  std::uint64_t reserved_bytes = 0;
  std::uint64_t total_bytes = 0;
  std::uint64_t available_bytes = 0;
};

[[nodiscard]] CudaProviderMemorySnapshot cuda_provider_memory_snapshot(
    const at::Device& device, bool trim_unused);

/*
 * Page-locked host memory for the CUDA storage arena. A pinned source turns
 * every H2D spine/expert transfer into a direct DMA instead of a staged
 * pageable copy. Unavailable without the CUDA provider; callers then keep the
 * ordinary Rust-allocated (pageable) arena.
 */
bool cuda_pinned_available() noexcept;
/* `kind` 0 = spine arena, 1 = expert arena. */
void* cuda_alloc_pinned(std::size_t alignment, std::size_t bytes,
                        std::uint32_t kind);
void cuda_free_pinned(void* pointer) noexcept;

/*
 * Host->device bandwidth of this machine's link, measured at startup: the same
 * bytes copied from page-locked and from pageable host memory. Each source is
 * copied as several bursts and the fastest burst is the figure, because a
 * disturbance (a link still in a low-power state, other DMA) only ever slows a
 * correctly timed copy. A rate of zero means that source could not be measured.
 */
struct CudaLinkProbe {
  double pinned_bytes_per_second = 0.0;
  double pageable_bytes_per_second = 0.0;
  std::uint64_t burst_bytes = 0;
  std::uint32_t bursts = 0;
};

[[nodiscard]] CudaLinkProbe cuda_probe_host_to_device(const at::Device& device);

/*
 * Host-to-device copies on a pooled side stream, so a background thread's
 * uploads run beside the compute stream instead of queueing behind it. The
 * target stays allocated from the calling thread's current stream, whose
 * cached memory it then reuses; each copy therefore first waits until that
 * stream has passed everything queued so far, after which no queued kernel
 * can still read memory the target reuses.
 */
class CudaCopyStream {
 public:
  virtual ~CudaCopyStream() = default;
  /* Copies `source` into `target` and returns once the copy is complete. */
  virtual void copy_blocking(at::Tensor& target, const at::Tensor& source) = 0;
};

[[nodiscard]] std::unique_ptr<CudaCopyStream> cuda_copy_stream(
    const at::Device& device);

/*
 * True once this process has handed out at least one pinned slab for the given
 * arena, so a borrowed reader-arena view can be marked pinned and its H2D copy
 * becomes a direct DMA instead of a staged pageable transfer. The spine and
 * expert arenas are tracked separately.
 */
bool cuda_spine_arena_pinned() noexcept;
bool cuda_expert_arena_pinned() noexcept;

/*
 * Emitted only after a classified allocator failure and a successful stream
 * drain. Callers must still require an automatic backend request before using
 * the pinned plan for an exact CPU reconstruction.
 */
class CudaMoeRecoverableError final : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

/*
 * One provider session owns one CUDA expert cache.  Expert bytes enter through
 * the authenticated Rust reader, are copied into ATen-owned device storage,
 * and never leave an allocation or stream lifetime hidden behind a raw global
 * pointer.  The implementation is a fail-closed stub when this provider was
 * built without both CUDA LibTorch and NVCC.
 */
class CudaMoeExpertCache final {
 public:
  explicit CudaMoeExpertCache(const at::Device& device);
  ~CudaMoeExpertCache();

  CudaMoeExpertCache(const CudaMoeExpertCache&) = delete;
  CudaMoeExpertCache& operator=(const CudaMoeExpertCache&) = delete;
  CudaMoeExpertCache(CudaMoeExpertCache&&) = delete;
  CudaMoeExpertCache& operator=(CudaMoeExpertCache&&) = delete;

  /* Runs the ABI/shape/device and generated-weight known-answer gates once. */
  [[nodiscard]] bool available();
  [[nodiscard]] const std::string& detail() const;

  /* Must be called before capability/budget use; the policy is then frozen. */
  void configure(const CudaMoeCachePolicy& policy);

  /*
   * Pin every initial hit before any miss can be admitted. `plan_id` is owned
   * by the provider session and must be completed or cancelled exactly once.
   */
  [[nodiscard]] CudaMoeResidencyPlanReport plan(
      std::uint64_t plan_id, std::uint32_t layer_index,
      std::span<const std::uint16_t> canonical_experts);
  void cancel_plan(std::uint64_t plan_id) noexcept;

  /* Bounded D2H materialization of the plan's pinned hits only. */
  [[nodiscard]] CudaMoeHostFallback materialize_plan_for_cpu(
      std::uint64_t plan_id);

  /* Marks the adapter terminal; this operation is allocation-failure safe. */
  void poison_external(const char* failure) noexcept;

  [[nodiscard]] at::Tensor execute_t1(
      const PreparedMoeT1& prepared,
      const CanonicalExpertBatchT1& experts);

  [[nodiscard]] at::Tensor execute_positions_t1(
      std::span<const PreparedMoeT1* const> prepared_rows,
      const CanonicalExpertPositionTileT1& experts);

  [[nodiscard]] at::Tensor execute_positions_plan_t1(
      std::uint64_t plan_id,
      std::span<const PreparedMoeT1* const> prepared_rows,
      const CanonicalExpertPositionTileT1& missing_experts);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/* Compile-time capability only; `available()` is the runtime authority. */
[[nodiscard]] bool cuda_moe_compiled() noexcept;

}  // namespace deltafin::provider_internal

#endif
