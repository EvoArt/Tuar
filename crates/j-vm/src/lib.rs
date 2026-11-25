//! J runtime: lowering, values, dispatch and the T0 interpreter.
pub mod broadcast;
pub mod builtins;
pub mod index;
pub mod interp;
pub mod jmath;
pub mod linalg;
pub mod lower;
pub mod rng;
pub mod stats;
pub mod tier;
pub mod value;

pub use interp::{Interp, JError};
pub use value::Value;
