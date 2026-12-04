//! Switches of the exact float rewrites (`VICTORY_MINMAX_NONZERO`, `VICTORY_MED3_CLAMP`)
//! ported from `cool_fox` (`92bbd73`, mizzied).
//!
//! Each rewrite is exact (the program stores the same bits with it as without) and reduces
//! instruction count on non-RDNA wave32 hosts (NVIDIA). Gated strictly on
//! `lower::host_max_wave() == 32` so wave64 (AMD) output and shader caches remain 100%
//! byte-identical.
//!
//! | Switch | Rewrite |
//! |--------|---------|
//! | `VICTORY_MINMAX_NONZERO` | the test for two zeros in a maximum or minimum is left out where one operand is a constant that is not zero |
//! | `VICTORY_MED3_CLAMP` | the median of a value and two constants is a clamp |

use std::sync::OnceLock;

/// One rewrite of this module's table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rewrite {
    MinMaxNonzero = 1,
    Med3Clamp = 2,
}

/// Every rewrite.
#[cfg(test)]
pub(crate) const ALL: u32 = 3;

/// The switches, by rewrite.
const SWITCHES: [(Rewrite, &str); 2] = [
    (Rewrite::MinMaxNonzero, "VICTORY_MINMAX_NONZERO"),
    (Rewrite::Med3Clamp, "VICTORY_MED3_CLAMP"),
];

/// The rewrites on, as a set of [`Rewrite`] bits, by the environment.
fn from_environment() -> u32 {
    SWITCHES
        .iter()
        .filter(|(_, name)| std::env::var_os(name).is_none_or(|v| v != "0"))
        .fold(0, |set, (r, _)| set | *r as u32)
}

/// Whether `r` is on. Always `false` on wave64 hosts (AMD) unless overridden by
/// [`with`] in unit tests.
pub(crate) fn on(r: Rewrite) -> bool {
    #[cfg(test)]
    if let Some(set) = FOR_TEST.get() {
        return set & r as u32 != 0;
    }
    if super::lower::host_max_wave() != 32 || super::w32_plain() {
        return false;
    }
    static SET: OnceLock<u32> = OnceLock::new();
    *SET.get_or_init(from_environment) & r as u32 != 0
}

#[cfg(test)]
thread_local! {
    /// Tests only: the rewrites on for this thread.
    static FOR_TEST: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// Tests only: runs `f` with exactly the rewrites in `set` on, on this
/// thread (a translation runs on the thread that asks for it).
#[cfg(test)]
pub(crate) fn with<R>(set: u32, f: impl FnOnce() -> R) -> R {
    let old = FOR_TEST.replace(Some(set));
    let r = f();
    FOR_TEST.set(old);
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrites_are_wave32_only_and_toggleable() {
        assert_eq!(from_environment(), ALL);
        let was = super::super::lower::TEST_HOST_WAVE.replace(Some(64));
        assert!(!on(Rewrite::MinMaxNonzero));
        assert!(!on(Rewrite::Med3Clamp));
        super::super::lower::TEST_HOST_WAVE.set(Some(32));
        assert!(on(Rewrite::MinMaxNonzero));
        assert!(on(Rewrite::Med3Clamp));
        super::super::lower::TEST_HOST_WAVE.set(was);

        with(Rewrite::Med3Clamp as u32, || {
            assert!(on(Rewrite::Med3Clamp));
            assert!(!on(Rewrite::MinMaxNonzero));
        });
        with(0, || assert!(!on(Rewrite::Med3Clamp)));
        with(ALL, || assert!(on(Rewrite::MinMaxNonzero)));
    }
}
