//! Entering a block does not copy every local. A `repeat` whose body binds nothing used to
//! clone the whole locals map, strings included, on each iteration (`O(iterations * locals)`).
//!
//! The only test in this file: the allocation count is process-wide.

use engine_script::{
    BehaviorRegistry, ExecutionLimits, InteractionIntent, ScriptRuntime, compile_pscript,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);

struct Counting;

// A copy that is made and dropped again leaves no other trace; counting allocations is the
// only way to see it. SAFETY: every call is forwarded unchanged to the system allocator.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: the caller's contract for `alloc` is passed on as it is.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `System.alloc` with this `layout`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Allocations made by one interaction running `repeat times` over a body that binds nothing,
/// with two long string locals in scope.
fn allocations_for(times: u32) -> u64 {
    let long = "x".repeat(512);
    let src = format!(
        "object Walker\n  state steps: Int = 0\n  on interact(player)\n    let a = \"{long}\"\n    let b = \"{long}\"\n    repeat {times}\n      if steps > 1000000\n        set steps = 0\n      end\n    end\n  end\nend\n"
    );
    let compiled = compile_pscript(
        "walker.pscript",
        &src,
        &BehaviorRegistry::with_patina_defaults(),
    );
    assert!(compiled.is_ok(), "{:?}", compiled.diagnostics);
    let mut rt = ScriptRuntime::new().with_limits(ExecutionLimits {
        max_instructions: u32::MAX,
        ..ExecutionLimits::default()
    });
    rt.register_session("local", 3);
    rt.register_behavior(compiled.artifact.expect("artifact"));
    rt.spawn_instance(1, "walker.pscript", BTreeMap::new())
        .expect("spawn");
    let intent = [InteractionIntent {
        session: "local".to_owned(),
        sequence: 1,
        target: 1,
    }];
    let before = ALLOCATIONS.load(Ordering::Relaxed);
    let out = rt.step_tick(0, &intent, None);
    let after = ALLOCATIONS.load(Ordering::Relaxed);
    assert!(out.diagnostics.is_empty(), "{:?}", out.diagnostics);
    after - before
}

#[test]
fn a_repeat_does_not_copy_its_locals_on_every_iteration() {
    let base = allocations_for(2000);
    let doubled = allocations_for(4000);
    // 2000 more iterations; copying two string locals each time costs several allocations
    // apiece. Without copies, the count barely moves.
    let extra = doubled.saturating_sub(base);
    assert!(
        extra < 200,
        "2000 more iterations made {extra} more allocations ({base} -> {doubled})"
    );
}
