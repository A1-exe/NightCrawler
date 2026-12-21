// Decides whether a worker runs its cases in groups or one after another. Each
// kind of work has a pace of its own.
//
// Both ways reach the same results, so a worker may change over at any time. It
// starts with single runs. Now and then it holds a trial: it runs the other way
// for a while, then its own way for as long, and compares what a guest
// instruction cost. Each half starts with a warm-up that does not count, because
// code that has not run for a while costs more at first. Trials grow with the
// session, since the other way also has to translate the program once.

// The way that is not in use gets one part in so many of the time
const SHARE: u64 = 16;
// Cycles before the first trial, about a second. That trial also translates the
// program for the other way, which short sessions could not earn back.
const START: u64 = 4 << 30;
// Shortest and longest half of a trial in cycles
const SHORTEST: u64 = 64 << 20;
const LONGEST: u64 = 1 << 30;
// Part of each half that warms up the code
const WARM_UP: u64 = 4;
// Single runs must win by this factor
const MARGIN: f64 = 1.03;

// Cycles and guest instructions of some cases
#[derive(Clone, Copy, Default)]
pub struct Cost {
    pub cycles: u64,
    pub instrs: u64,
}

impl Cost {
    fn price(self) -> f64 { self.cycles.max(1) as f64 / self.instrs.max(1) as f64 }
}

enum Phase {
    // No trial goes on
    Rest,
    // The way that is not in use runs
    Other,
    // The usual way runs. Holds the cost of the other one.
    Own(Cost),
}

pub struct Pace {
    // How to run the next cases: true stands for groups
    pub grouped: bool,
    // Cycles of all cases, and those meant for the other way in trials
    total: u64,
    other: u64,
    phase: Phase,
    // Cycles that each half of the trial takes, that this one took so far, and
    // what its cases cost after the warm-up
    length: u64,
    spent: u64,
    cost: Cost,
}

impl Pace {
    pub fn new() -> Self {
        Self { grouped: false, total: 0, other: 0, phase: Phase::Rest, length: 0, spent: 0, cost: Cost::default() }
    }

    // Some cases ran as `grouped` says
    pub fn record(&mut self, cost: Cost) {
        self.total += cost.cycles;
        if matches!(self.phase, Phase::Rest) {
            let length = self.other.clamp(SHORTEST, LONGEST);
            if self.total >= START && self.total / SHARE >= self.other + length {
                self.length = length;
                self.grouped = !self.grouped;
                self.phase = Phase::Other;
            }
            return;
        }
        if self.spent >= self.length / WARM_UP {
            self.cost.cycles += cost.cycles;
            self.cost.instrs += cost.instrs;
        }
        self.spent += cost.cycles;
        if self.spent < self.length || self.cost.instrs == 0 { return; }

        self.spent = 0;
        let cost = std::mem::take(&mut self.cost);
        self.phase = match self.phase {
            Phase::Own(other) => {
                let (group, single) = if self.grouped { (cost, other) } else { (other, cost) };
                self.grouped = group.price() < single.price() * MARGIN;
                Phase::Rest
            }
            _ => {
                // The first trial takes longer, because it translates the program.
                // That happens once, so it must not put off the next trial.
                self.other += self.length;
                self.grouped = !self.grouped;
                Phase::Own(cost)
            }
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Run a session for some billion cycles, in which groups cost `ratio` times as
    // much as single runs. Code that did not run for the last 40 million cycles
    // costs three times as much. Returns the part of the time in groups.
    fn session(pace: &mut Pace, billions: u64, ratio: f64) -> f64 {
        let (mut spent, mut last, mut warm) = ([0; 2], pace.grouped, u64::MAX / 2);
        while spent[0] + spent[1] < billions * 1_000_000_000 {
            let grouped = pace.grouped;
            if grouped != last { (last, warm) = (grouped, 0); }
            let cold = if warm < 40_000_000 { 3.0 } else { 1.0 };
            let cycles = (2e6 * cold * if grouped { ratio } else { 1.0 }) as u64;
            warm += cycles;
            spent[grouped as usize] += cycles;
            pace.record(Cost { cycles, instrs: 1_000_000 });
        }
        spent[1] as f64 / (spent[0] + spent[1]) as f64
    }

    #[test]
    fn the_faster_way_gets_nearly_all_of_the_time() {
        let mut pace = Pace::new();
        // A short session never tries groups
        assert_eq!(session(&mut pace, 4, 3.0), 0.0);
        let share = session(&mut pace, 100, 3.0);
        assert!(share > 0.01 && share < 0.07, "{share}");
        // The program enters a phase that suits groups, and leaves it again
        session(&mut pace, 40, 0.8);
        let share = session(&mut pace, 100, 0.8);
        assert!(share > 0.9 && share < 1.0, "{share}");
        session(&mut pace, 40, 1.2);
        let share = session(&mut pace, 100, 1.2);
        assert!(share > 0.0 && share < 0.07, "{share}");
    }

    #[test]
    fn a_draw_goes_to_groups() {
        let mut pace = Pace::new();
        session(&mut pace, 40, 1.01);
        assert!(session(&mut pace, 100, 1.01) > 0.9);
    }
}
