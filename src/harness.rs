// Where a case starts, where its input goes, and where the case ends.
//
// By default a case starts at the first read from stdin, finds its input there,
// and ends with the process. The options --snapshot, --input and --until move
// each of the three. They describe places by symbols, addresses, registers and
// memory. docs/harness.md explains them with examples.

use std::sync::Arc;

use crate::arch::{Arch, Argument};
use crate::emu::{EmuExit, Emulator};
use crate::files::AT_FDCWD;
use crate::il::mask;
use crate::loader::find_symbol;
use crate::mmu::VirtAddr;
use crate::settle;
use crate::sys::uses_input;

// ---- Expressions ----

#[derive(Clone, Debug, PartialEq)]
enum Term {
    Number(u64),
    // A symbol of the program or of a library, or the name of one of these files
    Symbol(String),
    Register(usize),
    // The pointer-sized word at an address
    Word(Expression),
}

// A term plus a constant
#[derive(Clone, Debug, PartialEq)]
struct Expression {
    term: Box<Term>,
    offset: u64,
}

// Somewhere to store a pointer or a length
#[derive(Clone, Debug, PartialEq)]
enum Place {
    Register(usize),
    // The size is zero for one word of the guest
    Memory(Expression, usize),
}

fn number(text: &str) -> Option<u64> {
    match text.strip_prefix("0x") {
        Some(digits) => u64::from_str_radix(digits, 16).ok(),
        None => text.parse().ok(),
    }
}

// Split `text` at the first `separator` outside of brackets
fn split(text: &str, separator: char) -> Option<(&str, &str)> {
    let mut depth = 0;
    for (at, c) in text.char_indices() {
        match c {
            '[' => depth += 1,
            ']' => depth -= 1,
            c if c == separator && depth == 0 => return Some((&text[..at], &text[at + c.len_utf8()..])),
            _ => {}
        }
    }
    None
}

// Position of the operator in front of the last constant, if there is one. Names
// of files may hold a minus sign as well, so a digit has to follow, and the rest
// has to be a number.
fn operator(text: &str) -> Option<usize> {
    let at = text.rfind(['+', '-']).filter(|&at| at > 0)?;
    number(&text[at + 1..]).map(|_| at)
}

// Whose registers and calling convention an expression uses
#[derive(Clone, Copy)]
pub struct Convention { pub arch: Arch, pub windows: bool }

impl From<Arch> for Convention {
    fn from(arch: Arch) -> Self { Self { arch, windows: false } }
}

impl From<&Emulator> for Convention {
    fn from(emu: &Emulator) -> Self { Self { arch: emu.arch, windows: emu.windows() } }
}

// The address that a place without registers stands for
pub fn place_address(emu: &Emulator, text: &str) -> Result<u64, String> {
    let place = Expression::parse(text, emu)?;
    if !place.is_fixed() { return Err(format!("'{text}' is neither a symbol nor an address")); }
    place.value(emu)
}

impl Expression {
    fn parse(text: &str, convention: impl Into<Convention>) -> Result<Self, String> {
        let convention = convention.into();
        let arch = convention.arch;
        let text = text.trim();
        if let Some(at) = operator(text) {
            let mut sum = Self::parse(&text[..at], convention)?;
            let constant = number(&text[at + 1..]).unwrap();
            sum.offset = if text[at..].starts_with('-') { sum.offset.wrapping_sub(constant) } else { sum.offset.wrapping_add(constant) };
            return Ok(sum);
        }
        let single = |term| Ok(Self { term: Box::new(term), offset: 0 });
        if let Some(inner) = text.strip_prefix('[') {
            let inner = inner.strip_suffix(']').ok_or_else(|| format!("'{text}' lacks a closing bracket"))?;
            return single(Term::Word(Self::parse(inner, convention)?));
        }
        if text.starts_with(|c: char| c.is_ascii_digit()) {
            return single(Term::Number(number(text).ok_or_else(|| format!("'{text}' is no number"))?));
        }
        if text.is_empty() || text.contains(['[', ']', ',', '=', '+']) || text.contains(char::is_whitespace) {
            return Err(format!("'{text}' names no place"));
        }
        if let Some(argument) = text.strip_prefix("arg").and_then(|n| n.parse().ok()) {
            return Ok(match arch.argument_of(argument, convention.windows) {
                Argument::Register(slot) => Self { term: Box::new(Term::Register(slot)), offset: 0 },
                Argument::Stack(offset) => {
                    let address = Self { term: Box::new(Term::Register(arch.abi().stack_pointer)), offset };
                    Self { term: Box::new(Term::Word(address)), offset: 0 }
                }
            });
        }
        single(match arch.register(text) {
            Some(slot) => Term::Register(slot),
            None => Term::Symbol(text.to_string()),
        })
    }

    // Whether the value depends on nothing but the addresses of files
    fn is_fixed(&self) -> bool { matches!(*self.term, Term::Number(_) | Term::Symbol(_)) }

    // Whether this is the start of a function
    fn is_symbol(&self) -> bool { matches!(*self.term, Term::Symbol(_)) && self.offset == 0 }

    // None if no file that the guest has loaded so far defines the symbol
    fn find(&self, emu: &Emulator) -> Result<Option<u64>, String> {
        let base = match &*self.term {
            Term::Number(number) => *number,
            Term::Symbol(name) => match find_symbol(emu, name) {
                Some(address) => address,
                None => return Ok(None),
            },
            Term::Register(slot) => emu.regs.get(*slot),
            Term::Word(address) => match address.find(emu)? {
                Some(at) => emu.read_word(at, 0).map_err(|exit| format!("the snapshot holds no word at {at:#x}: {exit:x?}"))?,
                None => return Ok(None),
            },
        };
        Ok(Some(base.wrapping_add(self.offset) & mask(8 * emu.arch.word() as u8)))
    }

    fn value(&self, emu: &Emulator) -> Result<u64, String> {
        self.find(emu)?.ok_or_else(|| format!("no file of the guest defines {}", self.name()))
    }

    // The symbol inside, for messages
    fn name(&self) -> String {
        match &*self.term {
            Term::Symbol(name) => format!("'{name}'"),
            Term::Word(address) => address.name(),
            _ => "this place".to_string(),
        }
    }
}

impl Place {
    fn parse(text: &str, convention: Convention) -> Result<Self, String> {
        let (text, size) = match text.rsplit_once(':') {
            Some((text, size)) => match size {
                "1" | "2" | "4" | "8" => (text, size.parse().unwrap()),
                _ => return Err(format!("a size is 1, 2, 4 or 8 bytes, not '{size}'")),
            },
            None => (text, 0),
        };
        let place = Expression::parse(text, convention)?;
        match (*place.term, place.offset) {
            (Term::Register(slot), 0) if size == 0 => Ok(Place::Register(slot)),
            (Term::Word(address), 0) => Ok(Place::Memory(address, size)),
            _ => Err(format!("'{text}' cannot hold a value. Name an argument, a register, or memory such as [symbol]:4")),
        }
    }
}

// ---- Options ----

#[derive(Clone, Debug, PartialEq)]
enum Input {
    Stdin,
    // Contents of the file with this path
    File(String),
    Memory {
        // Existing memory for the input. Without it, each case allocates a block
        // of exactly the right size.
        at: Option<Expression>,
        pointers: Vec<Place>,
        // Where the address behind the last byte goes
        ends: Vec<Place>,
        lengths: Vec<Place>,
        // Whether a zero byte follows the input
        zero: bool,
    },
}

#[derive(Clone, Debug, PartialEq)]
enum End { Exit, Return, At(Expression) }

#[derive(Clone, Debug, PartialEq)]
enum Start {
    // Right before the first use of the input
    Input,
    // In the state that a snapshot from outside holds
    Here,
    // At a place, and the visit that counts
    Place(Expression, u64),
}

pub struct Harness {
    start: Start,
    input: Input,
    until: Vec<End>,
}

fn parse_snapshot(text: &str, convention: Convention) -> Result<Start, String> {
    if text == "input" { return Ok(Start::Input); }
    // Versions of symbols follow the same character, but they are no numbers
    let (place, visit) = match text.rsplit_once('@').and_then(|(place, n)| Some((place, n.parse::<u64>().ok()?))) {
        Some((_, 0)) => return Err("--snapshot counts visits from 1".to_string()),
        Some(split) => split,
        None => (text, 1),
    };
    let place = Expression::parse(place, convention)?;
    if !place.is_fixed() { return Err(format!("--snapshot needs a symbol or an address, got '{text}'")); }
    Ok(Start::Place(place, visit))
}

fn parse_input(text: &str, convention: Convention) -> Result<Input, String> {
    if text == "stdin" { return Ok(Input::Stdin); }
    if let Some(path) = text.strip_prefix("file:") {
        if path.is_empty() { return Err("--input file: needs a path".to_string()); }
        return Ok(Input::File(path.to_string()));
    }
    let (mut at, mut pointers, mut ends, mut lengths, mut zero) = (None, Vec::new(), Vec::new(), Vec::new(), false);
    let mut rest = Some(text);
    while let Some(text) = rest {
        let part;
        (part, rest) = split(text, ',').map_or((text, None), |(part, rest)| (part, Some(rest)));
        match part.split_once('=') {
            Some(("at", place)) if at.is_none() => at = Some(Expression::parse(place, convention)?),
            Some(("pointer", place)) => pointers.push(Place::parse(place, convention)?),
            Some(("end", place)) => ends.push(Place::parse(place, convention)?),
            Some(("length", place)) => lengths.push(Place::parse(place, convention)?),
            None if part == "zero" => zero = true,
            _ => return Err(format!("--input needs stdin, file:<path>, or a list of at=, pointer=, end=, length= and zero, got '{part}'")),
        }
    }
    if at.is_none() && pointers.is_empty() {
        return Err("--input needs at= or pointer=, otherwise the guest cannot find the input".to_string());
    }
    Ok(Input::Memory { at, pointers, ends, lengths, zero })
}

impl Harness {
    // `waits` tells whether the guest runs up to its first use of the input unless
    // the user names a place. Snapshots of kernels and firmware start as they are.
    pub fn parse(
        convention: impl Into<Convention>, waits: bool, snapshot: Option<&str>, input: Option<&str>, until: Option<&str>,
    ) -> Result<Self, String> {
        let convention = convention.into();
        let input = parse_input(input.unwrap_or("stdin"), convention)?;
        let in_memory = matches!(input, Input::Memory { .. });
        let start = match snapshot {
            Some(text) => parse_snapshot(text, convention)?,
            None if waits => Start::Input,
            None => Start::Here,
        };
        if in_memory && start == Start::Input {
            return Err("an input in memory needs --snapshot, because no system call asks for it".to_string());
        }
        // Whether the snapshot may be the start of a function
        let in_function = match &start {
            Start::Input => false,
            Start::Here => true,
            Start::Place(place, _) => place.is_symbol(),
        };
        let until = match until {
            Some(text) => text.split(',').map(|place| Ok(match place {
                "exit" => End::Exit,
                "return" => End::Return,
                place => End::At(Expression::parse(place, convention)?),
            })).collect::<Result<_, String>>()?,
            // The function that receives the input is the whole case
            None if in_memory && in_function => vec![End::Return],
            None => vec![End::Exit],
        };
        if start == Start::Input && until.contains(&End::Return) {
            return Err("--until return needs a --snapshot at the start of a function".to_string());
        }
        Ok(Self { start, input, until })
    }

    // Run `emu` up to the snapshot, and prepare it for the cases. `on_uninit`
    // receives what `run_guest` reports to it.
    pub fn reach(&self, emu: &mut Emulator, mut on_uninit: impl FnMut(&mut Emulator, &EmuExit)) -> Result<Placement, String> {
        if let Input::File(path) = &self.input {
            let path = emu.resolve(AT_FDCWD, path).map_err(|e| format!("cannot use the path {path}: error {e}"))?;
            emu.files.create_input(&path);
        }
        // Libraries appear while the guest runs
        let mut images = usize::MAX;
        let mut marked = false;
        let mut visits = if let Start::Place(_, visits) = self.start { visits } else { 0 };
        while self.start != Start::Here {
            if let Start::Place(place, _) = &self.start {
                if !marked && emu.images.len() != images {
                    images = emu.images.len();
                    if let Some(address) = place.find(emu)? {
                        emu.set_marks(&[(address, 0)]);
                        marked = true;
                    }
                }
            }
            let exit = emu.run();
            let exit = match exit {
                EmuExit::Arrived => {
                    visits -= 1;
                    if visits == 0 { break; }
                    match emu.pass_mark() {
                        Ok(()) => continue,
                        Err(exit) => exit,
                    }
                }
                exit => exit,
            };
            if exit == EmuExit::Syscall && uses_input(emu) {
                let Start::Place(place, _) = &self.start else { break };
                if !matches!(self.input, Input::Memory { .. }) {
                    let known = if marked { String::new() } else { format!(", and no file of the guest defines {}", place.name()) };
                    return Err(format!("the program uses its input at pc {}, before it reaches the snapshot{known}", emu.location()));
                }
            }
            let Some(exit) = settle(emu, exit, |_| false, &mut on_uninit) else { continue };
            let what = match &self.start {
                Start::Input | Start::Here => "stopped before it used its input".to_string(),
                Start::Place(place, _) if !marked => return Err(format!("no file of the guest defines {}. The program ended with {exit:x?}", place.name())),
                Start::Place(_, 1) => "stopped before it reached the snapshot".to_string(),
                Start::Place(_, wanted) => format!("stopped after {} of the {wanted} visits that the snapshot waits for", wanted - visits),
            };
            return Err(format!("the program {what}: {} at pc {}", exit.describe(emu.arch), emu.location_of(&exit)));
        }
        emu.hook_routines();
        self.settle_places(emu)
    }

    // Everything that the cases share follows from the state at the snapshot
    fn settle_places(&self, emu: &mut Emulator) -> Result<Placement, String> {
        let target = |place: &Place| -> Result<Target, String> {
            Ok(match place {
                Place::Register(slot) => Target::Register(*slot),
                Place::Memory(address, size) => {
                    Target::Memory(address.value(emu)?, if *size == 0 { emu.arch.word() } else { *size })
                }
            })
        };
        let placement = match &self.input {
            Input::Stdin => Placement::Stdin,
            Input::File(_) => Placement::File,
            Input::Memory { at, pointers, ends, lengths, zero } => Placement::Memory {
                at: at.as_ref().map(|at| at.value(emu)).transpose()?,
                pointers: pointers.iter().map(target).collect::<Result<_, _>>()?,
                ends: ends.iter().map(target).collect::<Result<_, _>>()?,
                lengths: lengths.iter().map(target).collect::<Result<_, _>>()?,
                zero: *zero,
            },
        };
        let mut marks = Vec::new();
        for end in &self.until {
            marks.push(match end {
                End::Exit => continue,
                End::Return => {
                    let (target, stack) = emu.return_address().map_err(|exit| format!("the snapshot has no return address: {exit:x?}"))?;
                    if self.start == Start::Here { emu.check_return(target)?; }
                    (target, stack)
                }
                End::At(place) => (place.value(emu)?, 0),
            });
        }
        emu.set_marks(&marks);
        Ok(placement)
    }
}

// ---- Cases ----

#[derive(Clone, Copy, Debug)]
pub enum Target {
    Register(usize),
    Memory(u64, usize),
}

// How to put an input into a copy of the snapshot
pub enum Placement {
    Stdin,
    File,
    Memory { at: Option<u64>, pointers: Vec<Target>, ends: Vec<Target>, lengths: Vec<Target>, zero: bool },
}

impl Placement {
    pub fn place(&self, emu: &mut Emulator, input: &[u8]) -> Result<(), EmuExit> {
        let Placement::Memory { at, pointers, ends, lengths, zero } = self else {
            // This reuses the buffer of the previous case
            let buffer = Arc::make_mut(if matches!(self, Placement::File) { emu.files.input_file() } else { &mut emu.files.input });
            buffer.clear();
            buffer.extend_from_slice(input);
            return Ok(());
        };
        let size = input.len() + *zero as usize;
        let address = match *at {
            Some(address) => VirtAddr(address as usize),
            None => emu.memory.alloc(size)?,
        };
        emu.memory.write_from(address, input)?;
        if *zero { emu.memory.write_from(VirtAddr(address.0 + input.len()), &[0])?; }
        let (start, length) = (address.0 as u64, input.len() as u64);
        for (targets, val) in [(pointers, start), (ends, start + length), (lengths, length)] {
            for target in targets {
                match *target {
                    Target::Register(slot) => emu.set_gpr(slot, val),
                    Target::Memory(address, size) => emu.write_fields(address, &[(size, val)])?,
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::MipsAbi;

    fn symbol(name: &str, offset: u64) -> Expression {
        Expression { term: Box::new(Term::Symbol(name.to_string())), offset }
    }

    fn register(slot: usize, offset: u64) -> Expression {
        Expression { term: Box::new(Term::Register(slot)), offset }
    }

    fn word(address: Expression) -> Expression {
        Expression { term: Box::new(Term::Word(address)), offset: 0 }
    }

    #[test]
    fn expressions_name_symbols_registers_and_memory() {
        let parse = |text: &str| Expression::parse(text, Arch::Riscv64);
        assert_eq!(parse("parse_value"), Ok(symbol("parse_value", 0)));
        assert_eq!(parse("parse_value+0x1c"), Ok(symbol("parse_value", 0x1c)));
        assert_eq!(parse("a0"), Ok(register(10, 0)));
        assert_eq!(parse("sp-16+8"), Ok(register(2, -8i64 as u64)));
        assert_eq!(parse("arg7"), Ok(register(17, 0)));
        assert_eq!(parse("arg8"), Ok(word(register(2, 0))));
        assert_eq!(parse("[[context]+8]"), Ok(word(Expression { offset: 8, ..word(symbol("context", 0)) })));
        assert_eq!(parse("0x10a3c"), Ok(Expression { term: Box::new(Term::Number(0x10a3c)), offset: 0 }));
        // The form in which NightCrawler prints places
        assert_eq!(parse("ld-linux-riscv64-lp64d.so.1+0x82"), Ok(symbol("ld-linux-riscv64-lp64d.so.1", 0x82)));
        assert_eq!(parse("_ZN3foo3barEv"), Ok(symbol("_ZN3foo3barEv", 0)));
        for wrong in ["", "[a0", "a0]", "0xzz", "12ab", "a b", "+4", "x+y"] {
            assert!(parse(wrong).is_err(), "{wrong}: {:?}", parse(wrong));
        }
    }

    #[test]
    fn arguments_follow_the_calling_convention() {
        let argument = |arch, n: usize| Expression::parse(&format!("arg{n}"), arch).unwrap();
        assert_eq!(argument(Arch::X86_64, 0), register(7, 0));
        assert_eq!(argument(Arch::X86_64, 3), register(1, 0));
        assert_eq!(argument(Arch::X86_64, 6), word(register(4, 8)));
        // The return address comes first
        assert_eq!(argument(Arch::I386, 0), word(register(4, 4)));
        assert_eq!(argument(Arch::I386, 2), word(register(4, 12)));
        assert_eq!(argument(Arch::Arm, 3), register(3, 0));
        assert_eq!(argument(Arch::Arm, 5), word(register(13, 4)));
        assert_eq!(argument(Arch::Aarch64, 7), register(7, 0));
        let mips = |abi| Arch::Mips { abi, big: false };
        // The stack has room for the first four arguments as well
        assert_eq!(argument(mips(MipsAbi::O32), 4), word(register(29, 16)));
        assert_eq!(argument(mips(MipsAbi::N64), 4), register(8, 0));
        assert_eq!(argument(mips(MipsAbi::N64), 8), word(register(29, 0)));
    }

    #[test]
    fn options_fill_in_what_the_user_left_out() {
        let parse = |snapshot, input, until| Harness::parse(Arch::Riscv64, true, snapshot, input, until);
        let plain = parse(None, None, None).unwrap();
        assert_eq!((plain.start, plain.input, plain.until), (Start::Input, Input::Stdin, vec![End::Exit]));

        let call = parse(Some("parse@3"), Some("pointer=arg0,length=arg1,length=[size]:4,end=[limit],zero"), None).unwrap();
        assert_eq!(call.start, Start::Place(symbol("parse", 0), 3));
        assert_eq!(call.input, Input::Memory {
            at: None, zero: true, pointers: vec![Place::Register(10)],
            ends: vec![Place::Memory(symbol("limit", 0), 0)],
            lengths: vec![Place::Register(11), Place::Memory(symbol("size", 0), 4)],
        });
        assert_eq!(call.until, [End::Return]);

        // The code in the middle of a function has no known return address
        let middle = parse(Some("parse+8"), Some("at=[buffer]"), None).unwrap();
        assert_eq!(middle.until, [End::Exit]);
        let two = parse(Some("parse"), Some("file:/tmp/input"), Some("return,fail")).unwrap();
        assert_eq!((two.input, two.until), (Input::File("/tmp/input".to_string()), vec![End::Return, End::At(symbol("fail", 0))]));

        // A state from outside is a place to start from
        let here = Harness::parse(Convention { arch: Arch::X86_64, windows: true }, false, None, Some("pointer=arg0"), None).unwrap();
        assert_eq!((here.start, here.until), (Start::Here, vec![End::Return]));
        let Input::Memory { pointers, .. } = here.input else { panic!("the input goes into memory") };
        assert_eq!(pointers, [Place::Register(1)]);

        for (snapshot, input, until) in [
            (None, Some("pointer=arg0"), None),
            (None, None, Some("return")),
            (Some("parse@0"), None, None),
            (Some("a0"), None, None),
            (Some("parse"), Some("length=arg1"), None),
            (Some("parse"), Some("end=arg1"), None),
            (Some("parse"), Some("pointer=parse"), None),
            (Some("parse"), Some("pointer=a0+4"), None),
            (Some("parse"), Some("at=a0,length=[a1]:3"), None),
            (Some("parse"), Some("a0"), None),
            (Some("parse"), Some("file:"), None),
        ] {
            assert!(parse(snapshot, input, until).is_err(), "{snapshot:?} {input:?} {until:?}");
        }
    }
}
