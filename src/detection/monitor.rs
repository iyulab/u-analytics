//! What a sequential chart watches for and what it does after a signal, shared
//! by [`Cusum`](super::Cusum) and [`Ewma`](super::Ewma).

/// A side of the target: the one a chart watches, or the one it signalled on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Side {
    /// Shifts either way.
    ///
    /// As the side of a signal: both at once, which only a CUSUM can do (a
    /// large excursion one way and then the other leaves both sums above the
    /// decision interval).
    #[default]
    Both,
    /// Above the target.
    Upper,
    /// Below the target.
    Lower,
}

impl Side {
    /// The side of a signal, given which limits were crossed and which side is
    /// watched: `None` when no watched limit was.
    pub(super) fn crossed(self, upper: bool, lower: bool) -> Option<Side> {
        match (upper && self != Side::Lower, lower && self != Side::Upper) {
            (true, true) => Some(Side::Both),
            (true, false) => Some(Side::Upper),
            (false, true) => Some(Side::Lower),
            (false, false) => None,
        }
    }
}

/// What a sequential chart does at the observation after a signal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AfterSignal {
    /// Carry the accumulated statistic on: every observation signals for as
    /// long as it stays past the limit, which can outlast the shift itself.
    /// For looking back over a finished series.
    #[default]
    Continue,
    /// Start the chart over, as it was before the first observation: each
    /// signal is one alarm. For monitoring that goes on after the cause has
    /// been looked into; a shift that persists signals again once it has
    /// accumulated anew.
    Restart,
}
