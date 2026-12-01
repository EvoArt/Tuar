//! Tuar objects held by other runtimes: handle id -> value. An entry lives until the holder
//! releases it (its proxy was garbage-collected); every send makes a fresh entry.
use tuar_vm::Value;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;

thread_local! {
    static TABLE: RefCell<HashMap<u64, Value>> = RefCell::new(HashMap::new());
    static NEXT: Cell<u64> = const { Cell::new(1) };
}

pub fn register(v: Value) -> u64 {
    let id = NEXT.with(|n| {
        let id = n.get();
        n.set(id + 1);
        id
    });
    TABLE.with(|t| t.borrow_mut().insert(id, v));
    id
}

pub fn lookup(id: u64) -> Option<Value> {
    TABLE.with(|t| t.borrow().get(&id).cloned())
}

pub fn release(id: u64) {
    // drop the value outside the borrow (dropping a foreign proxy queues a release)
    let v = TABLE.with(|t| t.borrow_mut().remove(&id));
    drop(v);
}

/// Number of live entries (tests, leak checks).
pub fn live() -> usize {
    TABLE.with(|t| t.borrow().len())
}
