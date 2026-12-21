// Decides whether a worker runs its cases in groups or one after another.
//
// Both ways reach the same results, so a worker may change over at any time. It
// starts with single runs. Now and then it splits a round of cases, runs one half
// each way and compares what a guest instruction cost. Both halves change the
// same corpus entry, so they do similar work. The median of the last comparisons
// decides, because one new translation or one new corpus entry distorts a single
// comparison.

use std::collections::VecDeque;

// The way that is not in use gets one part in so many of the time
const SHARE: u64 = 16;
// Cycles before the first comparison, as a part of that share. Short sessions
// never pay for a second set of translations.
const START: u64 = 64 << 20;
// Comparisons that take part in the decision, and how many it needs
const KEPT: usize = 15;
const NEEDED: usize = 5;
// Groups stay in use until single runs win by this factor
const MARGIN: f64 = 1.03;

pub struct Pace {
    // Whether groups are in use
    pub grouped: bool,
    // Cycles of all rounds, and of those halves that ran the other way
    total: u64,
    other: u64,
    // Cost in groups divided by the cost of single runs, newest last
    ratios: VecDeque<f64>,
    // Which half of the next comparison runs first
    flip: bool,
}

// Cycles and guest instructions of one half of a round
#[derive(Clone, Copy, Default)]
pub struct Cost {
    pub cycles: u64,
    pub instrs: u64,
}

impl Pace {
    pub fn new() -> Self {
        Self { grouped: false, total: 0, other: 0, ratios: VecDeque::new(), flip: false }
    }

    // How to run the halves of the next round: true stands for groups
    pub fn plan(&mut self) -> [bool; 2] {
        if self.total / SHARE < self.other + START { return [self.grouped; 2]; }
        self.flip = !self.flip;
        [self.flip, !self.flip]
    }

    pub fn record(&mut self, plan: [bool; 2], costs: [Cost; 2]) {
        self.total += costs[0].cycles + costs[1].cycles;
        if plan[0] == plan[1] { return; }
        let [group, single] = if plan[0] { costs } else { [costs[1], costs[0]] };
        self.other += if self.grouped { single.cycles } else { group.cycles };
        let price = |cost: Cost| cost.cycles.max(1) as f64 / cost.instrs.max(1) as f64;
        if self.ratios.len() == KEPT { self.ratios.pop_front(); }
        self.ratios.push_back(price(group) / price(single));
        if self.ratios.len() < NEEDED { return; }
        let mut sorted: Vec<f64> = self.ratios.iter().copied().collect();
        sorted.sort_by(f64::total_cmp);
        let median = sorted[sorted.len() / 2];
        self.grouped = median < if self.grouped { MARGIN } else { 1.0 };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Run rounds in which a case costs 100 cycles alone and `ratio` times as much
    // in a group. Returns the cycles in total and those in groups.
    fn rounds(pace: &mut Pace, count: usize, ratio: f64) -> (u64, u64) {
        let mut spent = [0; 2];
        for round in 0..count {
            let plan = pace.plan();
            let costs = plan.map(|grouped| {
                // Every tenth round hits something that takes much longer
                let extra = if round % 10 == 3 { 50.0 } else { 1.0 };
                let cycles = 1e6 * extra * if grouped { ratio } else { 1.0 };
                spent[grouped as usize] += cycles as u64;
                Cost { cycles: cycles as u64, instrs: 10_000 }
            });
            pace.record(plan, costs);
        }
        (spent[0] + spent[1], spent[1])
    }

    #[test]
    fn the_faster_way_gets_nearly_all_of_the_time() {
        let mut pace = Pace::new();
        // A short session never tries groups
        assert_eq!(rounds(&mut pace, 50, 3.0).1, 0);
        let (total, groups) = rounds(&mut pace, 5000, 3.0);
        assert!(!pace.grouped && groups > 0 && groups < total / 10, "{groups} of {total}");
        // The program enters a phase that suits groups, and leaves it again
        rounds(&mut pace, 5000, 0.4);
        assert!(pace.grouped);
        let (total, groups) = rounds(&mut pace, 5000, 0.4);
        assert!(groups > total * 8 / 10 && groups < total, "{groups} of {total}");
        rounds(&mut pace, 20000, 1.5);
        assert!(!pace.grouped);
    }

    #[test]
    fn equal_speed_does_not_make_it_jump() {
        let mut pace = Pace::new();
        rounds(&mut pace, 5000, 0.99);
        assert!(pace.grouped);
        rounds(&mut pace, 5000, 1.02);
        assert!(pace.grouped);
    }
}
