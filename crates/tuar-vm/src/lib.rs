//! Tuar runtime: lowering, values, dispatch and the T0 interpreter.
pub mod ad;
pub mod bayes;
pub mod alloc;
pub mod broadcast;
pub mod foreign;
pub mod builtins;
pub mod index;
pub mod interp;
pub mod jmath;
pub mod linalg;
mod measure;
pub mod lower;
pub mod modules;
pub mod pkg;
pub mod prof;
pub mod plot;
pub mod rng;
pub mod specfun;
pub mod stats;
pub mod table;
mod textwidth;
pub mod tier;
pub mod value;
mod ziggurat;
mod log_ext_table;

pub use interp::{Interp, TuarError};
pub use value::Value;
