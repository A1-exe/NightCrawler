// Register coverage: what the input does to registers.
//
// The lanes of a group start from one state and differ in their input alone, so
// registers that differ at one instruction depend on the input. That makes it
// affordable to record values: all the others never reach this code. The idea
// comes from gamozolabs, who calls it the main reason for vectorized emulation.
//
// Vector code compares the registers that a block wrote with those of lane 0 at
// each exit of the block. If all lanes match, it goes on. Otherwise it calls
// `visit`, which looks for news at this place. Lanes that ran alone wrote registers
// without such a check, so the scheduler compares all of them when the lanes meet
// or part.
//
// A register with few values at a place looks like a state, and one with many like
// a number. So the first values of a register count as events, and after those only
// a new lowest or highest one. Each caller of a function counts separately, because
// a shared loop or table walk would otherwise use up the values for all of them.
//
// An event only counts if its case ended well, so `take` settles the events of a
// run after it.

use std::arch::x86_64::*;

use crate::emu::Emulator;
use crate::hash::FastMap;
use crate::jit::group::LANES;
use crate::jit::runtime::{DIFFER, EMU};
use crate::profile::{self, Activity};
use crate::state::PC;

// Values that a place reports for one register, unless the user chose a number
pub const LIMIT: usize = 16;
// Tags of values in one row
const ROW: usize = 8;
// Callers that a place tells apart. All further ones count together.
const CALLERS: usize = 8;
const RETURNS: usize = 1024;

// What the guest did at one instruction
struct Place {
    key: u64,
    callers: Vec<Caller>,
}

// A caller of the function around a place, with a cell for each register that
// differed there
struct Caller {
    address: u64,
    cells: [u32; 32],
}

// Something that looks at registers of a place. The translator copies loops and
// joins blocks, so one instruction can have checks for different registers.
struct Check {
    place: u32,
    slots: u32,
    // Whether the guest just jumped to the address in PC
    jumps: bool,
}

// What a place knows about one register
#[derive(Clone, Copy)]
struct Cell {
    // Place, register and caller, in all workers of a session
    key: u64,
    low: u64,
    high: u64,
    values: u32,
    // Events of this run that hold `low` and `high`
    pending: [u32; 2],
}

impl Cell {
    fn new(key: u64) -> Self { Self { key, low: !0, high: 0, values: 0, pending: [0; 2] } }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind { Value, Low, High }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Event {
    // Key of the cell
    pub cell: u64,
    pub kind: Kind,
    pub value: u64,
    // Place in this worker, and register
    pub place: u32,
    pub slot: u8,
}

// An event of a run that has not ended yet
struct Pending {
    event: Event,
    lane: u8,
    cell: u32,
    // The value that a new extreme replaced
    before: u64,
}

// Where checks happen: at an exit of a block, or outside of generated code
#[derive(Clone, Copy)]
pub enum Site { Meet, Split, Served, Exit }

pub struct Differ {
    // Values of a register that count at a place, before only extremes do
    limit: usize,
    // Whether the cases that run now may report events
    pub recording: bool,
    places: Vec<Place>,
    checks: Vec<Check>,
    // Numbers of the places and checks by what they are
    place_at: FastMap<(u64, u8), u32>,
    check_at: FastMap<(u32, u32, bool), u32>,
    // The first cell belongs to nobody
    cells: Vec<Cell>,
    // Tags of the values, `rows` rows for each cell
    tags: Vec<[u32; ROW]>,
    rows: usize,
    // Addresses to which calls return, each at the place that its bits choose
    returns: Box<[u64; RETURNS]>,
    found: Vec<Pending>,
    // Events to look for instead of new ones, and which of them each lane had
    targets: Vec<Event>,
    hits: [u64; LANES],
}

fn mix(a: u64, b: u64) -> u64 {
    let x = (a.rotate_left(23) ^ b).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^ x >> 32
}

fn tag(value: u64) -> u32 { mix(1, value) as u32 | 1 }

impl Differ {
    pub fn new(limit: usize) -> Self {
        let rows = limit.div_ceil(ROW);
        Self {
            limit,
            recording: true,
            places: Vec::new(),
            checks: Vec::new(),
            place_at: FastMap::default(),
            check_at: FastMap::default(),
            cells: vec![Cell::new(0)],
            tags: vec![[0; ROW]; rows],
            rows,
            returns: vec![0; RETURNS].into_boxed_slice().try_into().unwrap(),
            found: Vec::new(),
            targets: Vec::new(),
            hits: [0; LANES],
        }
    }

    // Number of the check for these registers of a place. `jumps` tells whether it
    // stands behind an indirect jump.
    pub fn check(&mut self, at: u64, site: Site, slots: u32, jumps: bool) -> usize {
        let place = *self.place_at.entry((at, site as u8)).or_insert(self.places.len() as u32);
        if place as usize == self.places.len() { self.places.push(Place { key: mix(at, site as u64), callers: Vec::new() }); }
        let check = *self.check_at.entry((place, slots, jumps)).or_insert(self.checks.len() as u32);
        if check as usize == self.checks.len() { self.checks.push(Check { place, slots, jumps }); }
        check as usize
    }

    // Some call returns to this address
    pub fn returns_to(&mut self, address: u64) { self.returns[Self::slot_of(address)] = address; }

    fn slot_of(address: u64) -> usize { (address ^ address >> 10) as usize % RETURNS }

    // Number of the function's caller at the place of a check, as lane 0 sees it.
    // The target of a return tells it, and otherwise only a function that still has
    // its return address where the call left it.
    fn caller(&mut self, slots: *mut u64, check: usize) -> usize {
        let Check { place, jumps, .. } = self.checks[check];
        // SAFETY: the slots lead to the lanes, which nothing changes meanwhile
        let emu = unsafe { &*(*slots.add(EMU * LANES) as *const Emulator) };
        let target = jumps.then(|| emu.regs.get(PC));
        let known = |at: &u64| self.returns[Self::slot_of(*at)] == *at;
        let address = target.filter(known).or_else(|| emu.return_target(0).filter(known)).unwrap_or(0);
        let callers = &mut self.places[place as usize].callers;
        if let Some(caller) = callers.iter().position(|caller| caller.address == address) { return caller; }
        if callers.len() < CALLERS { callers.push(Caller { address, cells: [0; 32] }); }
        callers.len() - 1
    }

    fn cell(&mut self, place: usize, caller: usize, slot: usize) -> usize {
        let place = &mut self.places[place];
        let caller = &mut place.callers[caller];
        if caller.cells[slot] == 0 {
            caller.cells[slot] = self.cells.len() as u32;
            self.cells.push(Cell::new(mix(mix(place.key, caller.address), slot as u64)));
            self.tags.resize(self.cells.len() * self.rows, [0; ROW]);
        }
        caller.cells[slot] as usize
    }

    // Look for news in the registers of a place where the lanes differ
    //
    // SAFETY: `slots` leads to the registers of a group
    #[target_feature(enable = "avx2")]
    unsafe fn look(&mut self, slots: *mut u64, check: usize) {
        if !self.recording { return; }
        if !self.targets.is_empty() { return self.compare(slots, check); }
        let Check { place, slots: mut written, .. } = self.checks[check];
        let place = place as usize;
        let mut caller = None;
        while written != 0 {
            let slot = written.trailing_zeros() as usize;
            written &= written - 1;
            // SAFETY: the bank holds a row for each slot
            let (row, same) = unsafe {
                let row = slots.add(slot * LANES) as *const [u64; LANES];
                let all = _mm256_loadu_si256(row as *const __m256i);
                let equal = _mm256_cmpeq_epi64(all, _mm256_permute4x64_epi64::<0>(all));
                (*row, _mm256_movemask_pd(_mm256_castsi256_pd(equal)) == 15)
            };
            if same { continue; }
            let caller = *caller.get_or_insert_with(|| self.caller(slots, check));
            let cell = self.cell(place, caller, slot);
            self.note(place, slot, cell, row);
        }
    }

    fn note(&mut self, place: usize, slot: usize, cell: usize, row: [u64; LANES]) {
        if (self.cells[cell].values as usize) < self.limit {
            for (lane, value) in row.into_iter().enumerate() {
                if self.cells[cell].values as usize >= self.limit { break; }
                let tag = tag(value);
                let tags = &mut self.tags[cell * self.rows..][..self.rows];
                if tags.iter().fold(false, |found, row| row.iter().fold(found, |found, &t| found | (t == tag))) { continue; }
                let count = &mut self.cells[cell].values;
                tags[*count as usize / ROW][*count as usize % ROW] = tag;
                *count += 1;
                self.add(place, slot, cell, lane, Kind::Value, value, 0);
            }
            return;
        }
        let highest = (1..LANES).fold(0, |best, lane| if row[lane] > row[best] { lane } else { best });
        let lowest = (1..LANES).fold(0, |best, lane| if row[lane] < row[best] { lane } else { best });
        let known = self.cells[cell];
        if row[highest] > known.high {
            self.cells[cell].high = row[highest];
            self.extreme(place, slot, cell, highest, Kind::High, row[highest], known.high);
        }
        if row[lowest] < known.low {
            self.cells[cell].low = row[lowest];
            self.extreme(place, slot, cell, lowest, Kind::Low, row[lowest], known.low);
        }
    }

    // A loop may beat its own record in every round. Only the last one counts.
    fn extreme(&mut self, place: usize, slot: usize, cell: usize, lane: usize, kind: Kind, value: u64, before: u64) {
        let side = (kind == Kind::High) as usize;
        let at = self.cells[cell].pending[side] as usize;
        if let Some(pending) = self.found.get_mut(at) {
            if pending.cell as usize == cell && pending.event.kind == kind {
                (pending.lane, pending.event.value) = (lane as u8, value);
                return;
            }
        }
        self.cells[cell].pending[side] = self.found.len() as u32;
        self.add(place, slot, cell, lane, kind, value, before);
    }

    fn add(&mut self, place: usize, slot: usize, cell: usize, lane: usize, kind: Kind, value: u64, before: u64) {
        let event = Event { cell: self.cells[cell].key, kind, value, place: place as u32, slot: slot as u8 };
        self.found.push(Pending { event, lane: lane as u8, cell: cell as u32, before });
    }

    // From now on, look which lanes repeat these events, or for new ones if the
    // list is empty
    pub fn aim(&mut self, targets: &[Event]) {
        self.targets.clear();
        self.targets.extend_from_slice(&targets[..targets.len().min(64)]);
        self.hits = [0; LANES];
    }

    // Lanes that repeated all of the events since the last call
    pub fn hits(&mut self) -> [bool; LANES] {
        let all = !0 >> (64 - self.targets.len());
        std::mem::take(&mut self.hits).map(|hits| hits == all)
    }

    #[cold]
    fn compare(&mut self, slots: *mut u64, check: usize) {
        let Check { place, slots: written, .. } = self.checks[check];
        if self.targets.iter().all(|target| target.place != place) { return; }
        let caller = self.caller(slots, check);
        for i in 0..self.targets.len() {
            let target = self.targets[i];
            if target.place != place || written >> target.slot & 1 == 0 { continue; }
            let cell = self.cell(place as usize, caller, target.slot as usize);
            if self.cells[cell].key != target.cell { continue; }
            // SAFETY: the bank holds a row for each slot
            let row = unsafe { *(slots.add(target.slot as usize * LANES) as *const [u64; LANES]) };
            for (hits, value) in self.hits.iter_mut().zip(row) {
                let hit = match target.kind {
                    Kind::Value => value == target.value,
                    Kind::Low => value <= target.value,
                    Kind::High => value >= target.value,
                };
                *hits |= (hit as u64) << i;
            }
        }
    }

    // Look at registers outside of generated code
    //
    // SAFETY: `slots` leads to the registers of a group
    pub unsafe fn look_at(&mut self, slots: *mut u64, at: u64, site: Site, registers: u32) {
        if !self.recording { return; }
        let _scope = profile::scope(Activity::Differ);
        let check = self.check(at, site, registers, false);
        // SAFETY: the engines check for AVX2 at the start
        unsafe { self.look(slots, check); }
    }

    // The events of the last run, for each lane whose case counts. The others
    // take their events back, so that a later case can report them.
    pub fn take(&mut self, counts: [bool; LANES]) -> [Vec<Event>; LANES] {
        let mut events: [Vec<Event>; LANES] = Default::default();
        if self.found.is_empty() { return events; }
        let found = std::mem::take(&mut self.found);
        for pending in found.iter().rev().filter(|pending| !counts[pending.lane as usize]) { self.undo(pending); }
        for pending in found.iter().filter(|pending| counts[pending.lane as usize]) {
            let event = pending.event;
            if event.kind == Kind::Value {
                let cell = &mut self.cells[pending.cell as usize];
                (cell.low, cell.high) = (cell.low.min(event.value), cell.high.max(event.value));
            }
            events[pending.lane as usize].push(event);
        }
        events
    }

    fn undo(&mut self, pending: &Pending) {
        let cell = pending.cell as usize;
        let known = &mut self.cells[cell];
        match pending.event.kind {
            Kind::High => known.high = pending.before,
            Kind::Low => known.low = pending.before,
            Kind::Value => {
                known.values -= 1;
                // The last tag takes the place of the one that goes
                let last = known.values as usize;
                let tags = &mut self.tags[cell * self.rows..][..self.rows];
                let end = std::mem::take(&mut tags[last / ROW][last % ROW]);
                let gone = tag(pending.event.value);
                if end != gone { *tags.iter_mut().flatten().find(|tag| **tag == gone).expect("the tag of a pending value") = end; }
            }
        }
    }
}

// Generated code calls this if the lanes differ in a register of a check
//
// SAFETY: `slots` leads to the registers of a group, and DIFFER to its `Differ`
#[target_feature(enable = "avx2")]
pub unsafe extern "C" fn visit(slots: *mut u64, check: u64) {
    let _scope = profile::scope(Activity::Differ);
    unsafe { (*(*slots.add(DIFFER * LANES) as *mut Differ)).look(slots, check as usize); }
}

// The same for the result of a function that the emulator served. The lanes stand
// where it returned to.
//
// SAFETY: as for `visit`
pub unsafe extern "C" fn served(slots: *mut u64, register: u64) {
    unsafe {
        let differ = &mut *(*slots.add(DIFFER * LANES) as *mut Differ);
        differ.look_at(slots, *slots.add(PC * LANES), Site::Served, 1 << register);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::Arch;
    use crate::mmu::UninitMode;

    const SLOT: usize = 13;
    const NONE: [Vec<(Kind, u64)>; LANES] = [const { Vec::new() }; LANES];

    struct Guest {
        lanes: Vec<Emulator>,
        differ: Differ,
    }

    impl Guest {
        fn new(limit: usize) -> Self {
            let mut lanes = Emulator::new(Arch::Riscv64, 1 << 20, UninitMode::Off).fork_lanes(LANES);
            for lane in &mut lanes { crate::jit::runtime::prepare_slots(lane); }
            Self { lanes, differ: Differ::new(limit) }
        }

        // Look at two registers with these values
        fn look(&mut self, rows: [[u64; LANES]; 2]) {
            for (slot, row) in rows.into_iter().enumerate() {
                for (lane, value) in self.lanes.iter_mut().zip(row) { lane.regs.set(SLOT + slot, value); }
            }
            // SAFETY: the pointer leads to the registers of these lanes
            unsafe { self.differ.look_at(self.lanes[0].regs.base, 0x1000, Site::Meet, 3 << SLOT); }
        }

        // Look at one register, and return the events of each lane that counts
        fn events(&mut self, row: [u64; LANES], counts: [bool; LANES]) -> [Vec<(Kind, u64)>; LANES] {
            self.look([row, [5; LANES]]);
            self.differ.take(counts).map(|events| events.iter().map(|event| (event.kind, event.value)).collect())
        }
    }

    #[test]
    fn values_count_once_and_up_to_the_limit() {
        let mut guest = Guest::new(10);
        let value = |value| vec![(Kind::Value, value)];
        assert_eq!(guest.events([7; 4], [true; 4]), NONE);
        assert_eq!(guest.events([7, 7, 8, 7], [true; 4]), [value(7), vec![], value(8), vec![]]);
        // The case in lane 1 failed, so its value is still new
        assert_eq!(guest.events([7, 9, 10, 11], [true, false, true, true]), [vec![], vec![], value(10), value(11)]);
        assert_eq!(guest.events([9, 7, 10, 11], [true; 4]), [value(9), vec![], vec![], vec![]]);
        assert_eq!(guest.events([20, 21, 22, 23], [true; 4]), [20, 21, 22, 23].map(value));
        // Room for one more, which a failed case leaves open
        assert_eq!(guest.events([30, 31, 32, 33], [false; 4]), NONE);
        assert_eq!(guest.events([30, 31, 32, 33], [true; 4]), [value(30), vec![], vec![], vec![]]);
        // From now on, only the extremes count
        assert_eq!(guest.events([12, 41, 29, 30], [true; 4]), [vec![], vec![(Kind::High, 41)], vec![], vec![]]);
    }

    #[test]
    fn extremes_replace_each_other_and_come_back_after_a_failure() {
        let mut guest = Guest::new(2);
        guest.events([5, 9, 9, 5], [true; 4]);
        assert_eq!(guest.events([5, 9, 7, 6], [true; 4]), NONE);
        assert_eq!(guest.events([5, 12, 7, 2], [true, false, true, false]), NONE);
        assert_eq!(guest.events([5, 5, 10, 4], [true; 4]), [vec![], vec![], vec![(Kind::High, 10)], vec![(Kind::Low, 4)]]);
        // A loop beats its own record. Only the end counts.
        for step in 11..20 { guest.look([[5, step, 5, 5], [5; LANES]]); }
        assert_eq!(guest.events([5, 20, 5, 5], [true; 4]), [vec![], vec![(Kind::High, 20)], vec![], vec![]]);
    }

    // Shortening asks which lanes still cause the events of a hint
    #[test]
    fn hits_name_the_lanes_that_repeat_all_events() {
        let mut guest = Guest::new(2);
        guest.look([[1, 2, 1, 1], [6, 5, 5, 5]]);
        guest.differ.take([true; 4]);
        guest.look([[9, 1, 1, 1], [0, 5, 5, 5]]);
        let events = guest.differ.take([true; 4])[0].clone();
        assert_eq!(events.iter().map(|event| event.kind).collect::<Vec<_>>(), [Kind::High, Kind::Low]);
        guest.differ.aim(&events);
        guest.look([[9, 10, 8, 9], [0, 0, 0, 1]]);
        assert_eq!(guest.differ.hits(), [true, true, false, false]);
        assert!(guest.differ.take([true; 4]).iter().all(Vec::is_empty));
    }
}
