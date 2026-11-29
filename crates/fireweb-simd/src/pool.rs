//! Low-latency persistent spin-park thread pool for multi-core SIMD kernels.
//! Zero external dependencies; avoids OS thread-spawn overhead on every matvec/matmul.

use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

struct Task {
    func: fn(*const u8, usize, usize),
    ctx: *const u8,
    total_items: usize,
    active_threads: usize,
}

unsafe impl Send for Task {}
unsafe impl Sync for Task {}

pub struct ThreadPool {
    max_threads: usize,
    active_threads: AtomicUsize,
    epoch: AtomicUsize,
    done_count: AtomicUsize,
    task_ptr: AtomicPtr<Task>,
    mu: Mutex<()>,
    cv: Condvar,
    dispatch_mu: Mutex<()>,
}

static GLOBAL_POOL: OnceLock<&'static ThreadPool> = OnceLock::new();

impl ThreadPool {
    fn new(max_threads: usize) -> Self {
        let max_threads = max_threads.max(1);
        Self {
            max_threads,
            active_threads: AtomicUsize::new(max_threads),
            epoch: AtomicUsize::new(0),
            done_count: AtomicUsize::new(0),
            task_ptr: AtomicPtr::new(std::ptr::null_mut()),
            mu: Mutex::new(()),
            cv: Condvar::new(),
            dispatch_mu: Mutex::new(()),
        }
    }

    fn start_workers(&'static self) {
        for tid in 1..self.max_threads {
            std::thread::Builder::new()
                .name(format!("fireweb-simd-{}", tid))
                .spawn(move || {
                    let mut seen_epoch = 0usize;
                    loop {
                        // Brief spin-wait for back-to-back layer calls (<1 us wakeup)
                        let mut spun = false;
                        for _ in 0..4096 {
                            let cur = self.epoch.load(Ordering::Acquire);
                            if cur != seen_epoch {
                                seen_epoch = cur;
                                spun = true;
                                break;
                            }
                            std::hint::spin_loop();
                        }
                        if !spun {
                            let mut guard = self.mu.lock().unwrap();
                            while self.epoch.load(Ordering::Acquire) == seen_epoch {
                                guard = self.cv.wait(guard).unwrap();
                            }
                            seen_epoch = self.epoch.load(Ordering::Acquire);
                        }

                        let tptr = self.task_ptr.load(Ordering::Acquire);
                        if !tptr.is_null() {
                            let task = unsafe { &*tptr };
                            if tid < task.active_threads {
                                Self::run_slice(task, tid);
                            }
                        }
                        self.done_count.fetch_add(1, Ordering::Release);
                    }
                })
                .expect("failed to spawn SIMD worker thread");
        }
    }

    #[inline(always)]
    fn run_slice(task: &Task, tid: usize) {
        let n = task.total_items;
        let nt = task.active_threads;
        let start = (n * tid) / nt;
        let end = (n * (tid + 1)) / nt;
        if start < end {
            (task.func)(task.ctx, start, end);
        }
    }

    pub fn set_num_threads(&self, n: usize) {
        let clamped = n.clamp(1, self.max_threads);
        self.active_threads.store(clamped, Ordering::Release);
    }

    pub fn num_threads(&self) -> usize {
        self.active_threads.load(Ordering::Acquire)
    }

    pub fn max_threads(&self) -> usize {
        self.max_threads
    }

    /// Execute `func(ctx, start, end)` across `0..total_items` using `active_threads`.
    pub fn parallel_for<C: Sync>(&self, total_items: usize, ctx: &C, func: fn(*const u8, usize, usize)) {
        if total_items == 0 {
            return;
        }
        let nt = self.active_threads.load(Ordering::Acquire).min(total_items);
        if nt <= 1 || self.max_threads == 1 {
            func(ctx as *const C as *const u8, 0, total_items);
            return;
        }

        let _dispatch_guard = self.dispatch_mu.lock().unwrap();
        let mut task = Task {
            func,
            ctx: ctx as *const C as *const u8,
            total_items,
            active_threads: nt,
        };

        self.done_count.store(0, Ordering::Release);
        self.task_ptr.store(&mut task as *mut Task, Ordering::Release);
        {
            let _g = self.mu.lock().unwrap();
            self.epoch.fetch_add(1, Ordering::Release);
            self.cv.notify_all();
        }

        // Main thread executes tid = 0
        Self::run_slice(&task, 0);

        // Wait for all (max_threads - 1) workers to finish their epoch
        let expected = self.max_threads - 1;
        while self.done_count.load(Ordering::Acquire) < expected {
            std::hint::spin_loop();
        }
        self.task_ptr.store(std::ptr::null_mut(), Ordering::Release);
    }
}

pub fn global_pool() -> &'static ThreadPool {
    *GLOBAL_POOL.get_or_init(|| {
        let logical = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let pool: &'static ThreadPool = Box::leak(Box::new(ThreadPool::new(logical)));
        pool.start_workers();
        std::thread::yield_now();
        pool
    })
}
