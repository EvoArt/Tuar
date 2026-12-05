//! The clock, behind one door: `std::time` on every target that has one. On
//! `wasm32-unknown-unknown` (a Typst plugin, a browser without WASI) std's clock panics, so time
//! stands still there: `Instant::now()` is always the same instant and `since_epoch()` fails.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub use std::time::Instant;

/// Time since the Unix epoch, or an error where there is no clock.
pub fn since_epoch() -> Result<std::time::Duration, ()> {
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    return std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_err(|_| ());
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    return Err(());
}

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
mod frozen {
    use std::time::Duration;

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct Instant;

    impl Instant {
        pub fn now() -> Instant {
            Instant
        }
        pub fn elapsed(&self) -> Duration {
            Duration::ZERO
        }
        pub fn duration_since(&self, _: Instant) -> Duration {
            Duration::ZERO
        }
    }

    impl std::ops::Sub for Instant {
        type Output = Duration;
        fn sub(self, _: Instant) -> Duration {
            Duration::ZERO
        }
    }
}
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
pub use frozen::Instant;
