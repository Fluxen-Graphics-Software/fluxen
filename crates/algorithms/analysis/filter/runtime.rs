//! Interpreter policy shared by interactive and headless callers.

use super::{BatchView, Error, Parameters, abi};
use std::time::{Duration, Instant};
use wasmi::{
    CompilationMode, Config, EnforcedLimits, Engine, Instance, Module, Store, StoreLimitsBuilder,
    TypedResumableCall, ValType,
};
use wasmparser::{Parser, Payload};

const FUEL: u64 = 1_000_000;
const SLICE: u64 = 10_000;
const PAGE: usize = 65536;
const OUTPUT: usize = 1024;

/// Validated, reusable v1 interpreter module. No guest state survives a call.
pub struct Filter(Module);

impl Filter {
    /// Compile an already approved binary of 1–65536 bytes without running it.
    /// Reject unsupported imports, module layout, memory or signature.
    /// The caller owns identity and authorization.
    pub fn compile(bytes: &[u8]) -> Result<Self, Error> {
        if !(1..=PAGE).contains(&bytes.len()) {
            return Err(Error::Module);
        }
        compile(bytes).map(Self)
    }

    /// Evaluate a borrowed batch or view in a fresh fixed-memory instance. Return sorted
    /// additional exclusions only. A caller deadline can shorten the 250 ms
    /// cooperative limit. Poll cancellation around execution and between fuel
    /// slices. Invalid input, guest errors and invalid output return no IDs.
    pub fn filter<'a>(
        &self,
        batch: impl Into<BatchView<'a>>,
        controls: Parameters,
        deadline: Option<Instant>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<Vec<u64>, Error> {
        run(&self.0, batch.into(), controls, deadline, cancelled)
    }
}

fn compile(bytes: &[u8]) -> Result<Module, Error> {
    for payload in Parser::new(0).parse_all(bytes) {
        match payload.map_err(|_| Error::Module)? {
            Payload::ImportSection(section) if section.count() != 0 => return Err(Error::Imports),
            Payload::StartSection { .. } | Payload::TableSection(_) => return Err(Error::Module),
            _ => {}
        }
    }
    let mut config = Config::default();
    config
        .consume_fuel(true)
        .compilation_mode(CompilationMode::Eager)
        .enforced_limits(EnforcedLimits::strict())
        .set_max_recursion_depth(64)
        .set_max_stack_height(PAGE)
        .floats(false)
        .wasm_memory64(false)
        .wasm_multi_memory(false)
        .wasm_custom_page_sizes(false)
        .wasm_reference_types(false);
    let module = Module::new(&Engine::new(&config), bytes).map_err(|_| Error::Module)?;
    let export = module.get_export("memory").ok_or(Error::Memory)?;
    let memory = export.memory().ok_or(Error::Memory)?;
    if memory.minimum() != 1 || memory.maximum() != Some(1) {
        return Err(Error::Memory);
    }
    let export = module.get_export("filter_v1").ok_or(Error::Module)?;
    let function = export.func().ok_or(Error::Module)?;
    if !function.params().is_empty() || function.results() != [ValType::I32] {
        return Err(Error::Module);
    }
    Ok(module)
}

fn run(
    module: &Module,
    batch: BatchView<'_>,
    controls: Parameters,
    deadline: Option<Instant>,
    mut cancelled: impl FnMut() -> bool,
) -> Result<Vec<u64>, Error> {
    let limit = Instant::now() + Duration::from_millis(250);
    let end = deadline.unwrap_or(limit).min(limit);
    let mut poll = || {
        if cancelled() {
            Err(Error::Cancelled)
        } else if Instant::now() >= end {
            Err(Error::Timeout)
        } else {
            Ok(())
        }
    };
    poll()?;
    let input = abi::encode(batch, controls)?;
    let limits = StoreLimitsBuilder::new()
        .instances(1)
        .memories(1)
        .memory_size(PAGE)
        .tables(0)
        .trap_on_grow_failure(true)
        .build();
    let mut store = Store::new(module.engine(), limits);
    store.limiter(|limits| limits);
    store.set_fuel(SLICE).map_err(|_| Error::Fuel)?;
    let instance = Instance::new(&mut store, module, &[]).map_err(|_| Error::Module)?;
    let memory = instance.get_memory(&store, "memory").ok_or(Error::Memory)?;
    let entry = instance
        .get_typed_func::<(), i32>(&store, "filter_v1")
        .map_err(|_| Error::Module)?;
    let data = memory.data_mut(&mut store);
    data[..OUTPUT + 96].fill(0);
    data[..input.len()].copy_from_slice(&input);
    poll()?;
    let mut remaining = FUEL - SLICE;
    let mut call = entry.call_resumable(&mut store, ());
    let count = loop {
        poll()?;
        match call.map_err(|_| Error::Trap)? {
            TypedResumableCall::Finished(count) => break count,
            TypedResumableCall::HostTrap(_) => return Err(Error::Trap),
            TypedResumableCall::OutOfFuel(pause) => {
                if remaining == 0 {
                    return Err(Error::Fuel);
                }
                let top_up = SLICE.min(remaining);
                remaining -= top_up;
                let unused = store.get_fuel().map_err(|_| Error::Fuel)?;
                store.set_fuel(unused + top_up).map_err(|_| Error::Fuel)?;
                call = pause.resume(&mut store);
            }
        }
    };
    let size = usize::try_from(count)
        .ok()
        .filter(|&n| n <= batch.observations.len())
        .ok_or(Error::Output)?
        * 8;
    let ids = abi::decode(batch, count, &memory.data(&store)[OUTPUT..OUTPUT + size])?;
    poll()?;
    Ok(ids)
}
