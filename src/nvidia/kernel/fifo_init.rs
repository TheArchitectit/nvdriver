//! Owned kernel bridge for recovered GV100 FIFO initialization leaves.
//! Capacity and completed leaf writes are not initialized-engine capabilities.
use crate::{
    fifo_ids::{self, FifoNamespace},
    gpu::{GpuLease, LockedGpuRegisters},
    pci::LinuxPci,
};
use core::num::NonZeroU32;
use nv_rs_abi::NvStatus;
use nv_rs_core::fifo::init::{self, Capacity, InterruptMasks, RegisterOverride, Scheduling};
use nv_rs_core::fifo::preempt;
use nv_rs_core::fifo::{switch, timeslice};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Gpu(i32),
    ForeignGpu,
    Executed(NvStatus),
    UnsupportedCapacity,
}
/// Actual selected BIF+318 body, selected BAR0 config-shadow reads and BAR0
/// store under the existing operation guard. No raw PCI access escapes.
///
/// # Safety
/// pci is the genuine driver-owned lease for gpu. Actual selected GV100 PF
/// constructor/StateLoad and controller ownership remains held by the caller;
/// this leaf does not admit a device/channel or replace engine initialization.
pub unsafe fn initialize_bif_fifo(
    gpu: &GpuLease,
    operation: &mut LockedGpuRegisters,
    pci: *mut core::ffi::c_void,
) -> Result<(), Error> {
    validate(gpu, operation)?;
    if !gpu.matches_pci(pci) {
        return Err(Error::ForeignGpu);
    }
    init::initialize_bif_fifo_shadow(operation).map_err(Error::Executed)
}
/// Actual one-time CHID/TSG count discovery tied to the retained GPU owner.
/// No fabricated count is accepted by the namespace factory below.
pub struct DiscoveredCapacity {
    gpu: GpuLease,
    capacity: Capacity,
}
impl DiscoveredCapacity {
    /// # Safety
    /// The factory has selected actual GV100 monolithic PF KernelFifo/OBJFIFO
    /// shared CHRAM (005912/005970 runtime2/chip35). BAR0 is accessible under
    /// this borrowed operation guard, and registry_override is the actual
    /// completed RmNumFifos lookup, not guessed absence. This must be the one
    /// uncached CHID-manager count calculation before namespace publication.
    /// Chip identity alone proves none of those runtime prerequisites.
    pub unsafe fn discover(
        gpu: &GpuLease,
        operation: &mut LockedGpuRegisters,
        registry_override: Option<u32>,
    ) -> Result<Self, Error> {
        validate(gpu, operation)?;
        let capacity =
            init::read_capacity(operation, registry_override).map_err(Error::Executed)?;
        // Existing first-native ID owner represents at most2048 channels. Do
        // not clamp a larger actual count or substitute the Nouveau4096 count.
        if capacity.channels > 2048 {
            return Err(Error::UnsupportedCapacity);
        }
        Ok(Self {
            gpu: gpu.try_clone().map_err(Error::Gpu)?,
            capacity,
        })
    }
    pub fn capacity(&self) -> Capacity {
        self.capacity
    }
    pub fn matches_gpu(&self, gpu: &GpuLease) -> bool {
        self.gpu.same_owner(gpu)
    }
    /// # Safety
    /// Exactly one namespace is installed for this actual initialized FIFO.
    /// All driver-internal/native channels reserve IDs in it before use; there
    /// are no independently allocated live channels/TSGs. The external owner
    /// must close this self-pinning child before releasing its driver base ref.
    /// Caller must release the borrowed discovery operation guard first.
    pub unsafe fn into_namespace(self) -> Result<FifoNamespace, fifo_ids::CreationFailure> {
        // SAFETY: Caller upholds the `# Safety` contract above (single namespace for this
        // initialized FIFO, no borrowed discovery operation guard held).
        unsafe { FifoNamespace::attach_gv100(self.gpu, self.capacity.groups as u16) }
    }
}
fn validate(gpu: &GpuLease, operation: &LockedGpuRegisters) -> Result<(), Error> {
    if !operation.matches_gpu(gpu) {
        return Err(Error::ForeignGpu);
    }
    if gpu.identity().map_err(Error::Gpu)? != (0x14, 0) {
        return Err(Error::Gpu(-95));
    }
    Ok(())
}

/// # Safety
/// The actual selected GV100 PF runlist and timeout are caller-owned. Pin
/// D0 and BAR0, serialize command issue and polling against reset/removal,
/// and admit direct BAR routing. Any recovery provider must be IRQ-safe and
/// reuse this register route. Use the same request, services and owner when
/// polling after an issue-only call or a bounded Pending result.
pub(crate) unsafe fn preempt_runlist(
    gpu: &GpuLease,
    pci: &LinuxPci,
    request: &mut preempt::Request,
    policy: &preempt::Policy,
    services: &mut dyn preempt::Services,
    poll_limit: Option<NonZeroU32>,
) -> Result<preempt::Wait, NvStatus> {
    // SAFETY: Caller upholds the `# Safety` contract above (D0/BAR0 pinned, serialized against
    // reset/removal, direct BAR routing admitted), and `gpu.matches_pci` is verified before access.
    unsafe {
        if gpu.identity() != Ok((0x14, 0)) || !gpu.matches_pci(pci.token()) {
            return Err(NvStatus(0x40));
        }
        let mut registers = pci.irq_registers();
        match request.phase() {
            preempt::Phase::New => {
                let issued = request.issue(&mut registers, policy, services)?;
                if issued.status() != NvStatus::OK {
                    return Ok(preempt::Wait::Complete(issued));
                }
            }
            preempt::Phase::Issued => {}
            _ => return Err(NvStatus(0x40)),
        }
        match poll_limit {
            Some(limit) => request.wait(&mut registers, services, limit),
            None => Ok(preempt::Wait::Pending),
        }
    }
}

/// # Safety
/// Only the actual GV100 PF TSG and the serialized admitted direct BAR route
/// may enter here. Keep its lock when required by GPU policy, its member and
/// fallback storage, runlist, D0 lease and IRQ-safe operations live. A Rearm
/// result transfers control to the rearm callback after unlocking the group.
pub(crate) unsafe fn expire_group(
    gpu: &GpuLease,
    pci: &LinuxPci,
    ops: &mut dyn switch::Operations,
    group: &mut switch::Group,
    members: &mut [timeslice::Member],
    fallback: &mut timeslice::Member,
) -> Result<switch::Outcome, NvStatus> {
    // SAFETY: Caller upholds the `# Safety` contract above (serialized admitted direct BAR route
    // with live D0 lease and TSG state), and `gpu.matches_pci` is verified before access.
    unsafe {
        if gpu.identity() != Ok((0x14, 0)) || !gpu.matches_pci(pci.token()) {
            return Err(NvStatus(0x40));
        }
        switch::expire(&mut pci.irq_registers(), ops, group, members, fallback)
    }
}
/// Actual selected028025 register children +660/1d0/128. This does not execute
/// the global interrupt-tree reset helpers or establish controller readiness.
///
/// # Safety
/// Actual selected PF runtime plus exclusive reset ownership and initialized
/// interrupt-controller/removal synchronization are retained by the caller.
/// Masks are027874's actual GPU911/93b policy; pbdmas is actual KernelFifo+288
/// metadata; overrides borrows the genuine owned GPU6a38/6a40 table. Hardware
/// IRQ consumers and producers remain masked/stopped as required by that owner.
/// No default empty table, count2 or physical-GPU profile is inferred here.
/// A failed write may have reached hardware: caller must retain the reset graph
/// and recover before exposing any channel. Guard is reused, never reacquired.
pub unsafe fn reset_register_children(
    gpu: &GpuLease,
    operation: &mut LockedGpuRegisters,
    masks: InterruptMasks,
    pbdmas: u8,
    overrides: &[RegisterOverride],
) -> Result<(), Error> {
    validate(gpu, operation)?;
    init::initialize_interrupts(operation, masks).map_err(Error::Executed)?;
    init::initialize_pbdma_interrupts(operation, pbdmas).map_err(Error::Executed)?;
    init::apply_register_overrides(operation, overrides).map_err(Error::Executed)
}
/// # Safety
/// Enclosing028308 reset/runlist/interrupt-controller stages are complete and
/// held by the caller, on this exact selected GPU; actual PBDMA count and
/// constructor timeout fields supplied. This is only the concrete +640/508/518
/// tail, not completion of the whole FIFO StateLoad or GR/TSG initialization.
pub unsafe fn load_timeout_tail(
    gpu: &GpuLease,
    operation: &mut LockedGpuRegisters,
    pbdmas: u8,
    timeout: u32,
    flag_7c7: bool,
) -> Result<(), Error> {
    validate(gpu, operation)?;
    init::initialize_timeouts(operation, pbdmas, timeout, flag_7c7).map_err(Error::Executed)
}
/// # Safety
/// Scheduling owns the actual engine-list and runlist stop/wait/resume graph.
/// Its methods must reuse this operation guard or equivalent already-held
/// serialization; they may not recursively acquire the GPU operation mutex.
/// The graph must remain retained on either scheduling or MMIO failure.
pub unsafe fn set_timeslice(
    gpu: &GpuLease,
    operation: &mut LockedGpuRegisters,
    scheduling: &mut impl Scheduling,
    enabled: bool,
    count: u32,
) -> Result<(), Error> {
    validate(gpu, operation)?;
    init::set_timeslice(operation, scheduling, enabled, count).map_err(Error::Executed)
}

#[cfg(test)]
#[cfg(feature = "host")]
mod tests {
    use super::*;
    use crate::gpu::{self, KernelGpu, ProbeInfo};
    use core::ffi::c_void;
    use core::mem::MaybeUninit;
    use nv_rs_core::gpu::registers::RegisterIo;
    use std::boxed::Box;
    use std::vec::Vec;

    unsafe extern "C" {
        fn fixture_pci_create() -> *mut c_void;
        fn fixture_pci_remove(pci: *mut c_void);
        fn fixture_pci_close(pci: *mut c_void) -> i32;
        fn fixture_mmio_enable();
        fn fixture_mmio_disable();
        fn fixture_mmio_set(offset: u64, value: u32);
        fn fixture_mmio_get(offset: u64) -> u32;
        fn fixture_gpu_owner_destroy(owner: *mut c_void);
        fn fixture_gpu_owner_retry(owner: *mut c_void);
        fn fixture_gpu_owner_lock(owner: *mut c_void) -> i32;
        fn fixture_gpu_owner_unlock(owner: *mut c_void);
    }

    struct GpuFixture {
        pci: *mut c_void,
        raw: *mut KernelGpu,
        disable_mmio: bool,
    }

    impl GpuFixture {
        fn new(boot_family: u32, device: u16, init_mmio: bool) -> Self {
            // SAFETY: Single-threaded host test allocates fresh PCI and pinned `KernelGpu`
            // storage with matching `ProbeInfo`.
            unsafe {
                if init_mmio {
                    fixture_mmio_enable();
                }
                let boot0 = boot_family | 0xa1;
                fixture_mmio_set(0, boot0);
                let pci = fixture_pci_create();
                assert!(!pci.is_null());
                let storage = Box::into_raw(Box::new(MaybeUninit::<KernelGpu>::uninit()));
                let info = ProbeInfo {
                    vendor: 0x10de,
                    device,
                    subvendor: 0x10de,
                    subdevice: 0,
                    boot0,
                    boot1: 0,
                    boot42: boot_family,
                };
                assert_eq!(
                    gpu::nv_rs_gpu_prepare_owned(
                        pci,
                        &info,
                        storage.cast(),
                        storage.cast(),
                        Some(fixture_gpu_owner_destroy),
                        Some(fixture_gpu_owner_retry),
                        Some(fixture_gpu_owner_lock),
                        Some(fixture_gpu_owner_unlock),
                    ),
                    0
                );
                Self {
                    pci,
                    raw: storage.cast(),
                    disable_mmio: init_mmio,
                }
            }
        }

        fn lease(&self) -> GpuLease {
            // SAFETY: `self.raw` remains prepared and pinned for the lifetime of `GpuFixture`.
            unsafe { GpuLease::acquire_pinned(self.raw).unwrap() }
        }
    }

    impl Drop for GpuFixture {
        fn drop(&mut self) {
            // SAFETY: Releases the mock GPU and PCI storage once all leases are dropped; skips
            // double-panic during unwinding.
            unsafe {
                gpu::nv_rs_gpu_mark_removed(self.raw);
                fixture_pci_remove(self.pci);
                gpu::nv_rs_gpu_release_driver(self.raw);
                let rc = fixture_pci_close(self.pci);
                if rc == 0 {
                    drop(Box::from_raw(self.raw.cast::<MaybeUninit<KernelGpu>>()));
                } else if !std::thread::panicking() {
                    panic!("fixture_pci_close failed with {rc}");
                }
                if self.disable_mmio {
                    fixture_mmio_disable();
                }
            }
        }
    }

    struct MockScheduling {
        events: Vec<(&'static str, u32)>,
    }

    impl Scheduling for MockScheduling {
        fn disable_and_wait(&mut self, io: &mut impl RegisterIo) -> Result<(), NvStatus> {
            self.events.push(("disable", io.read32(0x2a0c).unwrap()));
            Ok(())
        }
        fn enable(&mut self, io: &mut impl RegisterIo) -> Result<(), NvStatus> {
            self.events.push(("enable", io.read32(0x2a0c).unwrap()));
            Ok(())
        }
    }

    #[test]
    fn bif_fifo_and_capacity_discovery_enforce_identity_pci_and_limits() {
        let gv100 = GpuFixture::new(0x1400_0000, 0x1db5, true);
        let gp106 = GpuFixture::new(0x1360_0000, 0x1c03, false);

        let gv_lease = gv100.lease();
        let gp_lease = gp106.lease();
        // SAFETY: Single-threaded test acquires disjoint GPU operation guards exclusively.
        let mut gv_op = unsafe { gv_lease.lock_register_io().unwrap() };
        // SAFETY: Single-threaded test acquires disjoint GPU operation guards exclusively.
        let mut gp_op = unsafe { gp_lease.lock_register_io().unwrap() };

        // Foreign guard, non-GV100 GPU, and foreign PCI token are rejected.
        assert_eq!(
            // SAFETY: Verifies foreign operation guard rejection.
            unsafe { initialize_bif_fifo(&gv_lease, &mut gp_op, gv100.pci) },
            Err(Error::ForeignGpu)
        );
        assert_eq!(
            // SAFETY: Verifies non-GV100 GPU rejection.
            unsafe { initialize_bif_fifo(&gp_lease, &mut gp_op, gp106.pci) },
            Err(Error::Gpu(-95))
        );
        assert_eq!(
            // SAFETY: Verifies foreign PCI pointer rejection.
            unsafe { initialize_bif_fifo(&gv_lease, &mut gv_op, gp106.pci) },
            Err(Error::ForeignGpu)
        );

        // Matching GV100 GPU reads BAR0 config shadow 0x88014/0x88018 and writes 0x12d0.
        // SAFETY: Configures single-threaded MMIO mock registers for BIF FIFO shadow setup.
        unsafe {
            fixture_mmio_set(0x88014, 0xfc00_0000);
            fixture_mmio_set(0x88018, 0x0000_00ab);
        }
        // SAFETY: Test owns mock GV100 GPU, matching operation guard, and PCI token.
        assert_eq!(
            unsafe { initialize_bif_fifo(&gv_lease, &mut gv_op, gv100.pci) },
            Ok(())
        );
        // SAFETY: Reads back single-threaded MMIO mock register 0x12d0.
        assert_eq!(
            unsafe { fixture_mmio_get(0x12d0) },
            (0xfc00_0000u32 >> 26) | (0xab << 6)
        );

        // Capacity discovery: 0 -> Executed(0x40), >2048 -> UnsupportedCapacity, override -> Ok.
        // SAFETY: Sets mock CHRAM capacity register 0x2008 to 0.
        unsafe { fixture_mmio_set(0x2008, 0) };
        assert_eq!(
            // SAFETY: Exercises zero-capacity error path.
            unsafe { DiscoveredCapacity::discover(&gv_lease, &mut gv_op, None) }.err(),
            Some(Error::Executed(NvStatus(0x40)))
        );

        // SAFETY: Sets mock CHRAM capacity register 0x2008 above 2048-channel ceiling.
        unsafe { fixture_mmio_set(0x2008, 4096) };
        assert_eq!(
            // SAFETY: Exercises >2048 channel ceiling rejection.
            unsafe { DiscoveredCapacity::discover(&gv_lease, &mut gv_op, None) }.err(),
            Some(Error::UnsupportedCapacity)
        );

        // SAFETY: Exercises registry_override clamping 4096 down to 64 channels.
        let discovered = unsafe { DiscoveredCapacity::discover(&gv_lease, &mut gv_op, Some(64)) }
            .expect("override to 64 must succeed");
        assert_eq!(discovered.capacity().channels, 64);
        assert_eq!(discovered.capacity().groups, 64);
        assert!(discovered.matches_gpu(&gv_lease));
        assert!(!discovered.matches_gpu(&gp_lease));
    }

    #[test]
    fn reset_children_timeout_tail_and_timeslice_program_expected_registers() {
        let gv100 = GpuFixture::new(0x1400_0000, 0x1db5, true);
        let gv_lease = gv100.lease();
        // SAFETY: Single-threaded test acquires mock GV100 operation guard exclusively.
        let mut op = unsafe { gv_lease.lock_register_io().unwrap() };

        // SAFETY: Seeds MMIO mock registers read by override and timeout paths.
        unsafe {
            fixture_mmio_set(0x2800, 0x00ff_00ff);
            fixture_mmio_set(0x4000, 0x1111_1111);
            fixture_mmio_set(0x2a04, 0xc000_0012);
        }

        let masks = init::interrupt_masks(true, true);
        let overrides = [
            RegisterOverride {
                encoded_address: 0x2800,
                mask: 0x0000_00ff,
                value: 0x0000_005a,
            },
            RegisterOverride {
                encoded_address: 0x4000,
                mask: 0xffff_ffff,
                value: 0x2222_2222,
            },
        ];
        // SAFETY: Test owns mock GV100 GPU and matching operation guard.
        assert_eq!(
            unsafe { reset_register_children(&gv_lease, &mut op, masks, 1, &overrides) },
            Ok(())
        );
        // SAFETY: Reads back mock MMIO registers written by `reset_register_children`.
        unsafe {
            assert_eq!(fixture_mmio_get(0x2528), masks.scheduler);
            assert_eq!(fixture_mmio_get(0x2100), u32::MAX);
            assert_eq!(fixture_mmio_get(0x2140), masks.fifo);
            assert_eq!(fixture_mmio_get(0x2800), 0x00ff_005a);
            assert_eq!(fixture_mmio_get(0x4000), 0x1111_1111);
        }

        // SAFETY: Test owns mock GV100 GPU and matching operation guard.
        assert_eq!(
            unsafe { load_timeout_tail(&gv_lease, &mut op, 2, 0, false) },
            Ok(())
        );
        // SAFETY: Reads back mock MMIO registers written by `load_timeout_tail`.
        unsafe {
            assert_eq!(fixture_mmio_get(0x2a04), 0xc000_0000 | 1_000_000);
            assert_eq!(fixture_mmio_get(0x4012c), 1_000_000);
            assert_eq!(fixture_mmio_get(0x4212c), 1_000_000);
        }

        // SAFETY: Seeds distinct pre-write value at 0x2a0c to prove write ordering.
        unsafe { fixture_mmio_set(0x2a0c, 0x1234_5678) };
        let mut sched = MockScheduling { events: Vec::new() };
        assert_eq!(
            // SAFETY: Verifies invalid enabled+zero timeslice rejection before scheduling.
            unsafe { set_timeslice(&gv_lease, &mut op, &mut sched, true, 0) },
            Err(Error::Executed(NvStatus(0x1f)))
        );
        assert!(sched.events.is_empty());

        // SAFETY: Test owns mock GV100 GPU, matching operation guard, and mock scheduler.
        assert_eq!(
            unsafe { set_timeslice(&gv_lease, &mut op, &mut sched, true, 0x100) },
            Ok(())
        );
        assert_eq!(
            sched.events,
            std::vec![("disable", 0x1234_5678), ("enable", 0x8000_0100)]
        );
        // SAFETY: Reads back mock MMIO register 0x2a0c written by `set_timeslice`.
        assert_eq!(unsafe { fixture_mmio_get(0x2a0c) }, 0x8000_0100);
    }
}
