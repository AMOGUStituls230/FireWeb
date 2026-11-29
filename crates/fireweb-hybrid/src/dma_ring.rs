//! Double-buffered async PCIe DMA prefetch ring & pinned host staging pool.
//!
//! When tensors must move from RAM/NVMe to VRAM (e.g., warm expert promotion or
//! large-batch speculative verification), we overlap `cudaMemcpyAsync` on a dedicated
//! Copy Stream with `Compute Stream` execution of the current layer.

use std::collections::VecDeque;

#[derive(Debug, Clone)]
pub struct DmaSlot {
    pub slot_id: usize,
    pub capacity_bytes: u64,
    pub in_flight_tensor: Option<usize>,
    pub ready_at_ns: u64,
}

#[derive(Debug)]
pub struct AsyncDmaRing {
    pub slots: Vec<DmaSlot>,
    pub next_slot: usize,
    pub pcie_bw_bps: f64,
    pub launch_overhead_ns: u64,
    /// Tracks when the PCIe H2D copy engine becomes free.
    pub copy_engine_free_ns: u64,
    pub total_bytes_transferred: u64,
    pub overlapped_ns: u64,
    pub stalled_ns: u64,
    pub recent_transfers: VecDeque<usize>,
}

impl AsyncDmaRing {
    /// Create a double- or triple-buffered GPU staging ring (e.g., 2 x 128 MiB = 256 MiB).
    pub fn new(num_slots: usize, slot_capacity_bytes: u64, pcie_bw_bps: f64) -> Self {
        let slots = (0..num_slots)
            .map(|slot_id| DmaSlot {
                slot_id,
                capacity_bytes: slot_capacity_bytes,
                in_flight_tensor: None,
                ready_at_ns: 0,
            })
            .collect();
        Self {
            slots,
            next_slot: 0,
            pcie_bw_bps,
            launch_overhead_ns: 6_000,
            copy_engine_free_ns: 0,
            total_bytes_transferred: 0,
            overlapped_ns: 0,
            stalled_ns: 0,
            recent_transfers: VecDeque::with_capacity(64),
        }
    }

    /// Issue an asynchronous H2D prefetch for `tensor_idx` of `size_bytes` at `issue_time_ns`.
    /// Returns `(slot_id, ready_at_ns)`.
    pub fn issue_prefetch(&mut self, tensor_idx: usize, size_bytes: u64, issue_time_ns: u64) -> (usize, u64) {
        let slot_id = self.next_slot;
        self.next_slot = (self.next_slot + 1) % self.slots.len();

        let start_ns = issue_time_ns.max(self.copy_engine_free_ns);
        let xfer_ns = ((size_bytes as f64) / self.pcie_bw_bps * 1e9).ceil() as u64 + self.launch_overhead_ns;
        let finish_ns = start_ns + xfer_ns;

        self.copy_engine_free_ns = finish_ns;
        self.total_bytes_transferred += size_bytes;

        let slot = &mut self.slots[slot_id];
        slot.in_flight_tensor = Some(tensor_idx);
        slot.ready_at_ns = finish_ns;

        if self.recent_transfers.len() == 64 {
            self.recent_transfers.pop_front();
        }
        self.recent_transfers.push_back(tensor_idx);

        (slot_id, finish_ns)
    }

    /// Wait for a previously issued slot on the GPU compute stream at `compute_ready_ns`.
    /// Records how much DMA time was hidden behind compute vs stalled.
    pub fn await_slot(&mut self, slot_id: usize, compute_ready_ns: u64, issue_time_ns: u64) -> u64 {
        let ready_ns = self.slots[slot_id].ready_at_ns;
        let total_dma = ready_ns.saturating_sub(issue_time_ns);
        if ready_ns <= compute_ready_ns {
            self.overlapped_ns += total_dma;
            compute_ready_ns
        } else {
            let stall = ready_ns - compute_ready_ns;
            self.stalled_ns += stall;
            self.overlapped_ns += total_dma.saturating_sub(stall);
            ready_ns
        }
    }
}
