//! Cold POST ("cold devinit") of a Tesla P100 (GP100) for the GP100 runtime: the kernel side
//! of `nv_rs_core::gpu::gp100_cold_post`. Only reached when the module parameter
//! `gp100_cold_post` is set; with it off the runtime never calls into this file.
//!
//! This file supplies the register access (under the caller's BAR0 lock), the PMU reset
//! (`gp100_pmu_reset::reset_pmu`, Nouveau `gm200_flcn_disable` + `gm200_flcn_enable`),
//! the 1 ms busy wait, the bring-up notes and a 256 KiB PROM buffer.
use core::ffi::c_void;

use nv_rs_core::gpu::gp100_cold_devinit_pio::Io;
use nv_rs_core::gpu::gp100_cold_fb::{self as cold_fb, FbIo};
use nv_rs_core::gpu::gp100_cold_post::{self as cold, DeviceLatch, Outcome, PROM_BYTES};

use crate::devinit_bringup::HeapBuf;
use crate::gpu::LockedGpuRegisters;

unsafe extern "C" {
    fn nv_rs_bringup_note(pci: *mut c_void, code: u32, value: u32);
    fn nv_rs_os_busy_us(microseconds: u32);
    fn nv_rs_gp100_cold_fb() -> u32;
    fn nv_rs_legacy_fw_log(pci: *mut c_void, what: *const u8, err: i32);
}

/// Errno for every refusal: the same `-ENODEV` the runtime returns today when it finds a
/// cold card (`0x100ce0` at or below 512 MiB).
const REFUSED: i32 = -19;

struct KernelIo<'a> {
    guard: &'a mut LockedGpuRegisters,
    pci: *mut c_void,
}

impl Io for KernelIo<'_> {
    fn read32(&mut self, register: u32) -> Result<u32, i32> {
        self.guard.read(register)
    }

    fn write32(&mut self, register: u32, value: u32) -> Result<(), i32> {
        self.guard.write(register, value)
    }

    fn wait_one_ms(&mut self) {
        // SAFETY: `nv_rs_os_busy_us` is a C kernel delay wrapper with no pointer arguments.
        unsafe { nv_rs_os_busy_us(1000) };
    }

    fn reset_pmu(&mut self) -> Result<(), i32> {
        crate::gp100_pmu_reset::reset_pmu(self.guard)
    }

    fn note(&mut self, code: u32, value: u32) {
        // SAFETY: `self.pci` is the live `nv_rs_pci` token owned by `self.guard`.
        unsafe { nv_rs_bringup_note(self.pci, code, value) };
    }
}

impl FbIo for KernelIo<'_> {
    fn read32(&mut self, register: u32) -> Result<u32, i32> {
        self.guard.read(register)
    }

    fn write32(&mut self, register: u32, value: u32) -> Result<(), i32> {
        self.guard.write(register, value)
    }

    fn note(&mut self, code: u32, value: u32) {
        // SAFETY: `self.pci` is the live `nv_rs_pci` token owned by `self.guard`.
        unsafe { nv_rs_bringup_note(self.pci, code, value) };
    }
}

/// Run the cold POST if the card is cold, do nothing if it is warm, refuse otherwise.
/// Called from the GP100 runtime branch before `read_usable_bytes`, under the BAR0 lock.
#[inline(never)]
pub(crate) fn post_if_cold(guard: &mut LockedGpuRegisters) -> Result<(), i32> {
    let pci = guard.pci_token();
    let mut latch = match guard.probe_inputs() {
        Ok((identity, _)) => DeviceLatch::new(identity.domain_bus_device()),
        Err(error) => {
            // SAFETY: `pci` is the live `nv_rs_pci` token of `guard`.
            unsafe {
                nv_rs_bringup_note(pci, cold::note::CLASS, cold::Class::Refused as u32);
                nv_rs_bringup_note(pci, cold::note::REASON, error as u32);
            }
            return Err(REFUSED);
        }
    };
    // Allocated before any register access; a failed allocation refuses a cold card only.
    let mut buffer = HeapBuf::alloc(PROM_BYTES);
    let rom = buffer.as_mut().map(|b| b.as_mut_slice());
    let mut io = KernelIo { guard, pci };
    match cold::post_if_cold(&mut io, rom, &mut latch) {
        Ok(Outcome::Warm) => Ok(()),
        Ok(Outcome::Posted { .. }) => {
            // gp100_cold_fb (default 7, 0 = off): the FBPA words NVIDIA's driver sets at every
            // start, on a card we POSTed ourselves only. Its result is in notes 0x4c47_0440..;
            // a refusal leaves the card as POSTed and the start goes on.
            // SAFETY: `nv_rs_gp100_cold_fb` reads a scalar C module parameter with no pointers.
            let _ = cold_fb::apply(&mut io, unsafe { nv_rs_gp100_cold_fb() });
            Ok(())
        }
        Err(refusal) => {
            // SAFETY: `pci` is the live token of `guard`, the text is static and NUL-terminated.
            unsafe { nv_rs_legacy_fw_log(pci, refusal.log().as_ptr(), REFUSED) };
            Err(REFUSED)
        }
    }
}

#[cfg(test)]
#[cfg(feature = "host")]
mod tests {
    use super::*;
    use crate::gp100_signed_gr::tests::{log_lines, Restore};
    use crate::gpu::{
        nv_rs_gpu_mark_removed, nv_rs_gpu_prepare_owned, nv_rs_gpu_release_driver,
        nv_rs_gpu_set_probe_identity, GpuLease, KernelGpu, ProbeInfo,
    };
    use core::mem::MaybeUninit;
    use std::boxed::Box;

    unsafe extern "C" {
        fn fixture_pci_create() -> *mut c_void;
        fn fixture_pci_remove(pci: *mut c_void);
        fn fixture_pci_close(pci: *mut c_void) -> i32;
        fn fixture_mmio_enable();
        fn fixture_mmio_disable();
        fn fixture_mmio_set(offset: u64, value: u32);
        fn fixture_mmio_writes() -> u32;
        fn fixture_gpu_owner_lock(owner: *mut c_void) -> i32;
        fn fixture_gpu_owner_unlock(owner: *mut c_void);
    }

    unsafe extern "C" fn noop_owner(_owner: *mut c_void) {}

    const EXPECTED_REFUSAL_LOG: &str = "Tesla P100 cold start refused before anything was started (reason: bringup note 4c470351, see gp100_cold_post in docs/MODULE_PARAMETERS.md): -19\n";

    struct MockGpu {
        pci: *mut c_void,
        storage: Box<MaybeUninit<KernelGpu>>,
        removed: bool,
    }

    impl MockGpu {
        fn new(boot0: u32, device: u16, bus: u8) -> Self {
            // SAFETY: Creates an isolated mock PCI device for unit tests.
            let pci = unsafe { fixture_pci_create() };
            assert!(!pci.is_null());
            let mut storage = Box::new(MaybeUninit::<KernelGpu>::uninit());
            let info = ProbeInfo {
                vendor: 0x10de,
                device,
                subvendor: 0x10de,
                subdevice: device,
                boot0,
                boot1: 0,
                boot42: boot0,
            };
            // SAFETY: `storage` is pinned in a Box for the lifetime of `MockGpu`; `pci` is valid.
            let rc = unsafe {
                nv_rs_gpu_prepare_owned(
                    pci,
                    &info,
                    storage.as_mut_ptr(),
                    pci,
                    Some(noop_owner),
                    Some(noop_owner),
                    Some(fixture_gpu_owner_lock),
                    Some(fixture_gpu_owner_unlock),
                )
            };
            assert_eq!(rc, 0, "nv_rs_gpu_prepare_owned failed: {rc}");
            // SAFETY: `storage` was initialized by `nv_rs_gpu_prepare_owned` above.
            unsafe {
                nv_rs_gpu_set_probe_identity(storage.as_mut_ptr(), 0, u32::from(bus), 0, 0, 0)
            };
            Self {
                pci,
                storage,
                removed: false,
            }
        }

        fn lease(&self) -> GpuLease {
            // SAFETY: `storage` holds a prepared `KernelGpu` alive for `self`.
            unsafe { GpuLease::acquire_pinned(self.storage.as_ptr().cast_mut()) }
                .expect("acquire mock GPU lease")
        }

        fn mark_removed(&mut self) {
            if !self.removed {
                self.removed = true;
                // SAFETY: Marks the mock GPU removed; `storage` remains allocated until `Drop`.
                unsafe {
                    nv_rs_gpu_mark_removed(self.storage.as_mut_ptr());
                    fixture_pci_remove(self.pci);
                }
            }
        }
    }

    impl Drop for MockGpu {
        fn drop(&mut self) {
            self.mark_removed();
            // SAFETY: Releases the single driver reference acquired by `nv_rs_gpu_prepare_owned`
            // after marking removal and before closing the mock PCI fixture.
            let close_rc = unsafe {
                nv_rs_gpu_release_driver(self.storage.as_mut_ptr());
                fixture_pci_close(self.pci)
            };
            if !std::thread::panicking() {
                assert_eq!(close_rc, 0, "fixture_pci_close failed: {close_rc}");
            }
        }
    }

    #[test]
    fn post_if_cold_returns_ok_for_warm_gp100_without_writes_or_logs() {
        // SAFETY: Enables mock MMIO register store; `_restore` disables it even on panic.
        unsafe { fixture_mmio_enable() };
        let _restore = Restore(|| {
            // SAFETY: Restores default MMIO state after the test.
            unsafe { fixture_mmio_disable() };
        });
        let _ = log_lines();

        let gpu = MockGpu::new(cold::GP100_BOOT0, 0x15f8, 0x21);
        // SAFETY: Configures BAR0 registers representing a warm, already-POSTed P100.
        unsafe {
            fixture_mmio_set(u64::from(cold::BOOT0), cold::GP100_BOOT0);
            fixture_mmio_set(u64::from(cold::POST), cold::POST_DONE);
            fixture_mmio_set(u64::from(cold::CSTATUS), 0x4000);
            fixture_mmio_set(u64::from(cold::PMC_ENABLE), 0x1000_0000);
            fixture_mmio_set(0x0010_a100, 0); // PMU CPUCTL
            fixture_mmio_set(0x0010_a040, 0); // PMU MAILBOX0
        }

        let lease = gpu.lease();
        // SAFETY: Acquires BAR0 lock on the live mock GPU.
        let mut guard = unsafe { lease.lock_register_io() }.expect("lock register io");
        assert_eq!(post_if_cold(&mut guard), Ok(()));
        // SAFETY: Reads the mock MMIO write counter.
        assert_eq!(unsafe { fixture_mmio_writes() }, 0);
        assert!(log_lines().is_empty());
    }

    #[test]
    fn post_if_cold_refuses_non_gp100_mixed_state_and_removed_probe_inputs() {
        // SAFETY: Enables mock MMIO register store; `_restore` disables it even on panic.
        unsafe { fixture_mmio_enable() };
        let _restore = Restore(|| {
            // SAFETY: Restores default MMIO state after the test.
            unsafe { fixture_mmio_disable() };
        });
        let _ = log_lines();

        // 1. Cold non-GP100 BOOT0 (GV100) is refused before any write and logs the refusal line.
        let gpu = MockGpu::new(cold::GP100_BOOT0, 0x15f8, 0x22);
        // SAFETY: Configures cold registers with a non-GP100 BOOT0.
        unsafe {
            fixture_mmio_set(u64::from(cold::BOOT0), 0x1400_00a1);
            fixture_mmio_set(u64::from(cold::POST), 0);
            fixture_mmio_set(u64::from(cold::CSTATUS), 0);
        }
        let lease = gpu.lease();
        // SAFETY: Acquires BAR0 lock on the live mock GPU.
        let mut guard = unsafe { lease.lock_register_io() }.expect("lock register io");
        assert_eq!(post_if_cold(&mut guard), Err(REFUSED));
        // SAFETY: Reads the mock MMIO write counter.
        assert_eq!(unsafe { fixture_mmio_writes() }, 0);
        assert_eq!(log_lines(), EXPECTED_REFUSAL_LOG);

        // 2. Mixed GP100 state (POST set, CSTATUS zero) is refused and logged without writes.
        // SAFETY: Configures GP100 BOOT0 with mixed POST_DONE=1 and CSTATUS=0.
        unsafe {
            fixture_mmio_set(u64::from(cold::BOOT0), cold::GP100_BOOT0);
            fixture_mmio_set(u64::from(cold::POST), cold::POST_DONE);
            fixture_mmio_set(u64::from(cold::CSTATUS), 0);
        }
        assert_eq!(post_if_cold(&mut guard), Err(REFUSED));
        // SAFETY: Reads the mock MMIO write counter.
        assert_eq!(unsafe { fixture_mmio_writes() }, 0);
        assert_eq!(log_lines(), EXPECTED_REFUSAL_LOG);
        drop(guard);
        drop(lease);

        // 3. Removed GPU causes `guard.probe_inputs()` to fail with -19 before calling cold::post_if_cold.
        let mut removed_gpu = MockGpu::new(cold::GP100_BOOT0, 0x15f8, 0x23);
        let lease2 = removed_gpu.lease();
        // SAFETY: Acquires BAR0 lock while GPU is live, then marks GPU removed so `probe_inputs` fails.
        let mut guard2 = unsafe { lease2.lock_register_io() }.expect("lock register io");
        removed_gpu.mark_removed();
        assert_eq!(post_if_cold(&mut guard2), Err(REFUSED));
        // SAFETY: Reads the mock MMIO write counter.
        assert_eq!(unsafe { fixture_mmio_writes() }, 0);
        // Probe-input refusal emits bring-up notes directly and does not call `nv_rs_legacy_fw_log`.
        assert!(log_lines().is_empty());
    }
}
