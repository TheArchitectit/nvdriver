//! The UVM tools ioctls that move data through user memory, as nvidia-uvm 580 implements them in
//! `uvm_tools.c`: `UVM_TOOLS_GET_PROCESSOR_UUID_TABLE(_V2)` (`uvm_tools_get_processor_uuid_table_common`)
//! and `UVM_TOOLS_READ/WRITE_PROCESS_MEMORY` (`tools_access_process_memory`).
//!
//! Stock copies to and from user memory with the VA space lock dropped, and so does this: the
//! adapter first runs the ioctl under its locks (route, init check and global status, see
//! `va_space`), releases them, then calls [`finish`], which takes the lock only around each look
//! at the VA space ([`ToolsIo::uuid_table`], [`ToolsIo::access_managed`]). A fault on a user page
//! while the UVM lock is held would invert the order against `mmap` of the UVM file (`mmap_lock`,
//! then the UVM lock).
//!
//! Managed memory is backed by CPU pages only (no VRAM residency yet), so every access is a CPU copy
//! of the backing page, the `UVM_ID_IS_CPU(proc)` branch of `uvm_va_block_read_to_cpu` /
//! `uvm_va_block_write_from_cpu`.
use super::gpu_slots::PARENT_SLOTS;
use super::ioctl::{self, get32, get64, put32, put64};
use super::status;
use nv_rs_abi::NvStatus;

/// `PAGE_SIZE`: one access never crosses a page of the target.
pub const PAGE: u64 = 0x1000;
/// `UVM_PARENT_ID_MAX_SUB_PROCESSORS` (`uvm_types.h`).
pub const SUB_PROCESSORS: usize = 8;
/// `UVM_MAX_PROCESSORS_V1` = `NV_MAX_DEVICES` + 1 (`uvm_types.h`): entries of the version 1 table.
pub const UUID_TABLE_V1_ENTRIES: usize = PARENT_SLOTS + 1;
/// `UVM_ID_MAX_PROCESSORS` = `NV_MAX_DEVICES` * `UVM_PARENT_ID_MAX_SUB_PROCESSORS` + 1
/// (`uvm_processors.h`): entries of the version 2 table.
pub const UUID_TABLE_V2_ENTRIES: usize = PARENT_SLOTS * SUB_PROCESSORS + 1;
/// Bytes of the staging buffer [`finish`] needs: the larger of the version 2 table and one page.
pub const STAGE_BYTES: usize = UUID_TABLE_V2_ENTRIES * 16;

const _: () = assert!(STAGE_BYTES >= PAGE as usize);

/// Whether [`finish`] completes `command`.
pub fn copies_user_memory(command: u32) -> bool {
    matches!(
        command,
        ioctl::UVM_TOOLS_READ_PROCESS_MEMORY
            | ioctl::UVM_TOOLS_WRITE_PROCESS_MEMORY
            | ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE
            | ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE_V2
    )
}

/// `sizeof(NvProcessorUuid) * max_processors_count`: what the UUID table command writes at `tablePtr`.
pub fn uuid_table_bytes(command: u32) -> Option<usize> {
    match command {
        ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE => Some(UUID_TABLE_V1_ENTRIES * 16),
        ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE_V2 => Some(UUID_TABLE_V2_ENTRIES * 16),
        _ => None,
    }
}

/// Table index of sub-processor 0 of `parent_slot`: version 1 uses
/// `uvm_parent_id_value` (index + 1), version 2 `uvm_id_value` (index * 8 + sub-processor + 1).
pub fn uuid_table_slot(command: u32, parent_slot: usize) -> Option<usize> {
    if parent_slot >= PARENT_SLOTS {
        return None;
    }
    match command {
        ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE => Some(parent_slot + 1),
        ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE_V2 => Some(parent_slot * SUB_PROCESSORS + 1),
        _ => None,
    }
}

/// What [`finish`] needs from the OS and from the file's VA space.
pub trait ToolsIo {
    /// `copy_to_user`: false when any byte could not be written.
    fn copy_to_user(&mut self, user: u64, bytes: &[u8]) -> bool;
    /// `copy_from_user`: false when any byte could not be read.
    fn copy_from_user(&mut self, bytes: &mut [u8], user: u64) -> bool;
    /// With the VA space locked: `va_space::VaSpace::fill_processor_uuid_table` into `table`.
    fn uuid_table(&mut self, command: u32, table: &mut [u8]);
    /// With the VA space locked: copy `bytes` from (`is_write`) or to the managed memory at
    /// `target`, which `bytes` does not carry past the end of its page. `NV_ERR_INVALID_ADDRESS`
    /// when the page is not in a managed range.
    fn access_managed(&mut self, target: u64, bytes: &mut [u8], is_write: bool) -> NvStatus;
}

/// Completes a tools command the adapter has run under its locks: `block` is its parameter block
/// as that left it. Does nothing unless the command [`copies_user_memory`] and its `rmStatus` is
/// `NV_OK`. `stage` is a staging buffer of at least [`STAGE_BYTES`], or `None` when allocating it
/// failed (`NV_ERR_NO_MEMORY`, as stock's own allocation).
pub fn finish(io: &mut impl ToolsIo, command: u32, block: &mut [u8], stage: Option<&mut [u8]>) {
    if !copies_user_memory(command) {
        return;
    }
    let Some(route) = ioctl::route_of(command) else {
        return;
    };
    if block.len() != route.size || get32(block, route.status) != status::OK.0 {
        return;
    }
    if uuid_table_bytes(command).is_none() {
        // bytesRead/bytesWritten: zero when the staging allocation below fails.
        put64(block, 24, 0);
    }
    let result = match stage.filter(|stage| stage.len() >= STAGE_BYTES) {
        None => status::NO_MEMORY,
        Some(stage) => match uuid_table_bytes(command) {
            Some(bytes) => uuid_table(io, command, get64(block, 0), &mut stage[..bytes]),
            None => process_memory(
                io,
                block,
                &mut stage[..PAGE as usize],
                command == ioctl::UVM_TOOLS_WRITE_PROCESS_MEMORY,
            ),
        },
    };
    put32(block, route.status, result.0);
}

/// `uvm_tools_get_processor_uuid_table_common`.
fn uuid_table(io: &mut impl ToolsIo, command: u32, table_ptr: u64, table: &mut [u8]) -> NvStatus {
    io.uuid_table(command, table);
    if io.copy_to_user(table_ptr, table) {
        status::OK
    } else {
        status::INVALID_ADDRESS
    }
}

/// `tools_access_process_memory`: `{ buffer, size, targetVa, bytesRead/bytesWritten, rmStatus }`.
/// One target page at a time; the byte count is what completed before an error.
fn process_memory(
    io: &mut impl ToolsIo,
    block: &mut [u8],
    stage: &mut [u8],
    is_write: bool,
) -> NvStatus {
    let buffer = get64(block, 0);
    let size = get64(block, 8);
    let target_va = get64(block, 16);
    let mut done = 0u64;
    put64(block, 24, done);
    while done < size {
        let user = buffer.wrapping_add(done);
        let target = target_va.wrapping_add(done);
        let now = (size - done).min(PAGE - (target & (PAGE - 1)));
        let bytes = &mut stage[..now as usize];
        if is_write && !io.copy_from_user(bytes, user) {
            return status::INVALID_ARGUMENT;
        }
        let result = io.access_managed(target, bytes, is_write);
        if result != status::OK {
            return result;
        }
        if !is_write && !io.copy_to_user(user, bytes) {
            return status::INVALID_ARGUMENT;
        }
        done += now;
        put64(block, 24, done);
    }
    status::OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Chunk {
        target: u64,
        len: usize,
        is_write: bool,
    }

    struct MockToolsIo {
        copy_to_user_fail_at: Option<usize>,
        copy_from_user_fail_at: Option<usize>,
        managed_fail_at: Option<(usize, NvStatus)>,
        to_user_calls: usize,
        from_user_calls: usize,
        uuid_calls: usize,
        managed_calls: usize,
        last_uuid_len: usize,
        last_user_ptr: u64,
        chunks: [Option<Chunk>; 8],
        chunk_len: usize,
    }

    impl MockToolsIo {
        fn new() -> Self {
            Self {
                copy_to_user_fail_at: None,
                copy_from_user_fail_at: None,
                managed_fail_at: None,
                to_user_calls: 0,
                from_user_calls: 0,
                uuid_calls: 0,
                managed_calls: 0,
                last_uuid_len: 0,
                last_user_ptr: 0,
                chunks: [None; 8],
                chunk_len: 0,
            }
        }

        fn total_calls(&self) -> usize {
            self.to_user_calls + self.from_user_calls + self.uuid_calls + self.managed_calls
        }
    }

    impl ToolsIo for MockToolsIo {
        fn copy_to_user(&mut self, user: u64, bytes: &[u8]) -> bool {
            self.to_user_calls += 1;
            self.last_user_ptr = user;
            let _ = bytes.len();
            self.copy_to_user_fail_at != Some(self.to_user_calls)
        }

        fn copy_from_user(&mut self, bytes: &mut [u8], user: u64) -> bool {
            self.from_user_calls += 1;
            self.last_user_ptr = user;
            if self.copy_from_user_fail_at == Some(self.from_user_calls) {
                return false;
            }
            for (i, b) in bytes.iter_mut().enumerate() {
                *b = (i as u8).wrapping_add(0x40);
            }
            true
        }

        fn uuid_table(&mut self, _command: u32, table: &mut [u8]) {
            self.uuid_calls += 1;
            self.last_uuid_len = table.len();
            if let Some(first) = table.first_mut() {
                *first = 0x99;
            }
        }

        fn access_managed(&mut self, target: u64, bytes: &mut [u8], is_write: bool) -> NvStatus {
            self.managed_calls += 1;
            // Every chunk must stay within a single 4 KiB target page.
            assert!((target & (PAGE - 1)) + bytes.len() as u64 <= PAGE);
            if self.chunk_len < self.chunks.len() {
                self.chunks[self.chunk_len] = Some(Chunk {
                    target,
                    len: bytes.len(),
                    is_write,
                });
                self.chunk_len += 1;
            }
            if let Some((at, err)) = self.managed_fail_at {
                if at == self.managed_calls {
                    return err;
                }
            }
            if !is_write {
                for (i, b) in bytes.iter_mut().enumerate() {
                    *b = (i as u8).wrapping_add(1);
                }
            }
            status::OK
        }
    }

    #[test]
    fn command_classification_and_uuid_table_geometry_match_abi() {
        for cmd in [
            ioctl::UVM_TOOLS_READ_PROCESS_MEMORY,
            ioctl::UVM_TOOLS_WRITE_PROCESS_MEMORY,
            ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE,
            ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE_V2,
        ] {
            assert!(copies_user_memory(cmd));
        }
        assert!(!copies_user_memory(ioctl::UVM_INITIALIZE));
        assert!(!copies_user_memory(0));

        assert_eq!(
            uuid_table_bytes(ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE),
            Some(UUID_TABLE_V1_ENTRIES * 16)
        );
        assert_eq!(
            uuid_table_bytes(ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE_V2),
            Some(UUID_TABLE_V2_ENTRIES * 16)
        );
        assert_eq!(uuid_table_bytes(ioctl::UVM_TOOLS_READ_PROCESS_MEMORY), None);

        assert_eq!(
            uuid_table_slot(ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE, 0),
            Some(1)
        );
        assert_eq!(
            uuid_table_slot(ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE, 3),
            Some(4)
        );
        assert_eq!(
            uuid_table_slot(ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE_V2, 0),
            Some(1)
        );
        assert_eq!(
            uuid_table_slot(ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE_V2, 3),
            Some(3 * SUB_PROCESSORS + 1)
        );
        assert_eq!(
            uuid_table_slot(ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE, PARENT_SLOTS),
            None
        );
        assert_eq!(
            uuid_table_slot(ioctl::UVM_TOOLS_READ_PROCESS_MEMORY, 0),
            None
        );
    }

    #[test]
    fn finish_gates_status_size_stage_and_handles_uuid_table_commands() {
        let mut stage = [0u8; STAGE_BYTES];
        let v1_route = ioctl::route_of(ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE).unwrap();
        let v2_route = ioctl::route_of(ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE_V2).unwrap();

        // Non-tools command, wrong block size, and non-OK status do nothing.
        let mut io = MockToolsIo::new();
        let mut block = [0x5au8; 64];
        let before = block;
        finish(&mut io, ioctl::UVM_INITIALIZE, &mut block, Some(&mut stage));
        assert_eq!(block, before);
        finish(
            &mut io,
            ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE,
            &mut block[..v1_route.size - 1],
            Some(&mut stage),
        );
        assert_eq!(block, before);

        let mut err_block = [0u8; 64];
        put32(&mut err_block, v1_route.status, status::INVALID_STATE.0);
        let err_before = err_block;
        finish(
            &mut io,
            ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE,
            &mut err_block[..v1_route.size],
            Some(&mut stage),
        );
        assert_eq!(err_block, err_before);
        assert_eq!(io.total_calls(), 0);

        // Missing or undersized stage returns NO_MEMORY without touching io.
        let mut v1_block = [0u8; 64];
        put64(&mut v1_block, 0, 0x7000_0000);
        put32(&mut v1_block, v1_route.status, status::OK.0);
        finish(
            &mut io,
            ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE,
            &mut v1_block[..v1_route.size],
            None,
        );
        assert_eq!(get32(&v1_block, v1_route.status), status::NO_MEMORY.0);
        put32(&mut v1_block, v1_route.status, status::OK.0);
        finish(
            &mut io,
            ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE,
            &mut v1_block[..v1_route.size],
            Some(&mut stage[..STAGE_BYTES - 1]),
        );
        assert_eq!(get32(&v1_block, v1_route.status), status::NO_MEMORY.0);
        assert_eq!(io.total_calls(), 0);

        // V1 succeeds with exact V1 table size; V2 copy_to_user failure returns INVALID_ADDRESS.
        put32(&mut v1_block, v1_route.status, status::OK.0);
        finish(
            &mut io,
            ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE,
            &mut v1_block[..v1_route.size],
            Some(&mut stage),
        );
        assert_eq!(get32(&v1_block, v1_route.status), status::OK.0);
        assert_eq!(io.last_uuid_len, UUID_TABLE_V1_ENTRIES * 16);
        assert_eq!(io.last_user_ptr, 0x7000_0000);

        let mut io2 = MockToolsIo::new();
        io2.copy_to_user_fail_at = Some(1);
        let mut v2_block = [0u8; 64];
        put64(&mut v2_block, 0, 0x8000_0000);
        put32(&mut v2_block, v2_route.status, status::OK.0);
        finish(
            &mut io2,
            ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE_V2,
            &mut v2_block[..v2_route.size],
            Some(&mut stage),
        );
        assert_eq!(get32(&v2_block, v2_route.status), status::INVALID_ADDRESS.0);
        assert_eq!(io2.last_uuid_len, UUID_TABLE_V2_ENTRIES * 16);
    }

    #[test]
    fn finish_reads_and_writes_process_memory_one_page_at_a_time_and_tracks_partial_progress() {
        let mut stage = [0u8; STAGE_BYTES];
        let read_route = ioctl::route_of(ioctl::UVM_TOOLS_READ_PROCESS_MEMORY).unwrap();
        let write_route = ioctl::route_of(ioctl::UVM_TOOLS_WRITE_PROCESS_MEMORY).unwrap();

        // Cross-page read: target 0x2fe0, size 0x1040 -> chunks (0x2fe0, 0x20), (0x3000, 0x1000), (0x4000, 0x20).
        let mut io = MockToolsIo::new();
        let mut blk = [0u8; 64];
        put64(&mut blk, 0, 0x1000_0000); // buffer
        put64(&mut blk, 8, 0x1040); // size
        put64(&mut blk, 16, 0x2fe0); // targetVa
        put64(&mut blk, 24, 0xdead_beef); // stale bytesRead must be zeroed
        put32(&mut blk, read_route.status, status::OK.0);
        finish(
            &mut io,
            ioctl::UVM_TOOLS_READ_PROCESS_MEMORY,
            &mut blk[..read_route.size],
            Some(&mut stage),
        );
        assert_eq!(get32(&blk, read_route.status), status::OK.0);
        assert_eq!(get64(&blk, 24), 0x1040);
        assert_eq!(
            &io.chunks[..io.chunk_len],
            &[
                Some(Chunk {
                    target: 0x2fe0,
                    len: 0x20,
                    is_write: false,
                }),
                Some(Chunk {
                    target: 0x3000,
                    len: 0x1000,
                    is_write: false,
                }),
                Some(Chunk {
                    target: 0x4000,
                    len: 0x20,
                    is_write: false,
                }),
            ]
        );

        // Read with missing stage zeroes bytesRead and sets NO_MEMORY.
        put64(&mut blk, 24, 0x9999);
        put32(&mut blk, read_route.status, status::OK.0);
        finish(
            &mut io,
            ioctl::UVM_TOOLS_READ_PROCESS_MEMORY,
            &mut blk[..read_route.size],
            None,
        );
        assert_eq!(get64(&blk, 24), 0);
        assert_eq!(get32(&blk, read_route.status), status::NO_MEMORY.0);

        // Read copy_to_user failure on chunk 2 preserves chunk 1's 0x20 bytesRead.
        let mut io = MockToolsIo::new();
        io.copy_to_user_fail_at = Some(2);
        put32(&mut blk, read_route.status, status::OK.0);
        finish(
            &mut io,
            ioctl::UVM_TOOLS_READ_PROCESS_MEMORY,
            &mut blk[..read_route.size],
            Some(&mut stage),
        );
        assert_eq!(get32(&blk, read_route.status), status::INVALID_ARGUMENT.0);
        assert_eq!(get64(&blk, 24), 0x20);

        // Write failure in access_managed on chunk 2 preserves chunk 1's 0x20 bytesWritten.
        let mut io = MockToolsIo::new();
        io.managed_fail_at = Some((2, status::INVALID_ADDRESS));
        put32(&mut blk, write_route.status, status::OK.0);
        finish(
            &mut io,
            ioctl::UVM_TOOLS_WRITE_PROCESS_MEMORY,
            &mut blk[..write_route.size],
            Some(&mut stage),
        );
        assert_eq!(get32(&blk, write_route.status), status::INVALID_ADDRESS.0);
        assert_eq!(get64(&blk, 24), 0x20);

        // Write copy_from_user failure on chunk 2 returns INVALID_ARGUMENT and keeps 0x20.
        let mut io = MockToolsIo::new();
        io.copy_from_user_fail_at = Some(2);
        put32(&mut blk, write_route.status, status::OK.0);
        finish(
            &mut io,
            ioctl::UVM_TOOLS_WRITE_PROCESS_MEMORY,
            &mut blk[..write_route.size],
            Some(&mut stage),
        );
        assert_eq!(get32(&blk, write_route.status), status::INVALID_ARGUMENT.0);
        assert_eq!(get64(&blk, 24), 0x20);
    }
}
