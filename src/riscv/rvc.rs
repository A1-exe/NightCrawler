// Compressed instructions (C, Zcb and Zcmop).
//
// Every 16-bit instruction has a 32-bit equivalent. `expand` returns that
// equivalent, so the emulator needs only one implementation of each operation.

use std::sync::OnceLock;

const LOAD: u32 = 0x03;
const LOAD_FP: u32 = 0x07;
const OP_IMM: u32 = 0x13;
const OP_IMM_32: u32 = 0x1b;
const STORE: u32 = 0x23;
const STORE_FP: u32 = 0x27;
const OP: u32 = 0x33;
const LUI: u32 = 0x37;
const OP_32: u32 = 0x3b;
const BRANCH: u32 = 0x63;
const JALR: u32 = 0x67;
const JAL: u32 = 0x6f;
const EBREAK: u32 = 0x0010_0073;
const NOP: u32 = OP_IMM;

const ZERO: u32 = 0;
const RA: u32 = 1;
const SP: u32 = 2;

fn r_type(funct7: u32, rs2: u32, rs1: u32, funct3: u32, rd: u32, opcode: u32) -> u32 {
    funct7 << 25 | rs2 << 20 | rs1 << 15 | funct3 << 12 | rd << 7 | opcode
}

fn i_type(imm: u32, rs1: u32, funct3: u32, rd: u32, opcode: u32) -> u32 {
    (imm & 0xfff) << 20 | rs1 << 15 | funct3 << 12 | rd << 7 | opcode
}

fn s_type(imm: u32, rs2: u32, rs1: u32, funct3: u32, opcode: u32) -> u32 {
    ((imm >> 5) & 0x7f) << 25 | rs2 << 20 | rs1 << 15 | funct3 << 12 | (imm & 0x1f) << 7 | opcode
}

fn b_type(imm: u32, rs1: u32, funct3: u32) -> u32 {
    ((imm >> 12) & 1) << 31 | ((imm >> 5) & 0x3f) << 25 | rs1 << 15 | funct3 << 12
        | ((imm >> 1) & 0xf) << 8 | ((imm >> 11) & 1) << 7 | BRANCH
}

fn j_type(imm: u32, rd: u32) -> u32 {
    ((imm >> 20) & 1) << 31 | ((imm >> 1) & 0x3ff) << 21 | ((imm >> 11) & 1) << 20
        | ((imm >> 12) & 0xff) << 12 | rd << 7 | JAL
}

// Precomputed results of `expand` for every input, with zero for illegal ones
pub fn table(wide: bool) -> &'static [u32; 1 << 16] {
    static TABLES: [OnceLock<Box<[u32; 1 << 16]>>; 2] = [OnceLock::new(), OnceLock::new()];
    TABLES[wide as usize].get_or_init(|| {
        let entries: Vec<u32> = (0..=u16::MAX).map(|inst| expand(inst, wide).unwrap_or(0)).collect();
        entries.try_into().unwrap()
    })
}

// Expand a 16-bit instruction, or return None if the encoding is illegal. RV32
// uses some encodings of RV64 for other instructions.
pub fn expand(inst: u16, wide: bool) -> Option<u32> {
    let c = inst as u32;

    // Move bits [hi:lo] of the instruction so that bit `lo` lands at `to`
    let field = |hi: u32, lo: u32, to: u32| ((c >> lo) & ((1 << (hi - lo + 1)) - 1)) << to;
    let sext = |val: u32, bits: u32| (((val << (32 - bits)) as i32) >> (32 - bits)) as u32;

    let rd = field(11, 7, 0);
    let rs2 = field(6, 2, 0);
    let rd_short = 8 + field(4, 2, 0); // Also rs2'
    let rs1_short = 8 + field(9, 7, 0); // Also rd' in quadrant 1
    let imm6 = sext(field(12, 12, 5) | field(6, 2, 0), 6);
    let shamt = field(12, 12, 5) | field(6, 2, 0);
    let jump = sext(field(12, 12, 11) | field(11, 11, 4) | field(10, 9, 8) | field(8, 8, 10)
        | field(7, 7, 6) | field(6, 6, 7) | field(5, 3, 1) | field(2, 2, 5), 12);

    Some(match (c & 0b11, c >> 13) {
        // Quadrant 0
        (0b00, 0b000) => {
            // C.ADDI4SPN
            let imm = field(12, 11, 4) | field(10, 7, 6) | field(6, 6, 2) | field(5, 5, 3);
            if imm == 0 { return None; }
            i_type(imm, SP, 0b000, rd_short, OP_IMM)
        }
        (0b00, funct3 @ (0b001 | 0b010 | 0b011 | 0b101 | 0b110 | 0b111)) => {
            let imm_d = field(12, 10, 3) | field(6, 5, 6);
            let imm_w = field(12, 10, 3) | field(6, 6, 2) | field(5, 5, 6);
            match funct3 {
                /* C.FLD */ 0b001 => i_type(imm_d, rs1_short, 0b011, rd_short, LOAD_FP),
                /* C.LW */ 0b010 => i_type(imm_w, rs1_short, 0b010, rd_short, LOAD),
                /* C.FLW */ 0b011 if !wide => i_type(imm_w, rs1_short, 0b010, rd_short, LOAD_FP),
                /* C.LD */ 0b011 => i_type(imm_d, rs1_short, 0b011, rd_short, LOAD),
                /* C.FSD */ 0b101 => s_type(imm_d, rd_short, rs1_short, 0b011, STORE_FP),
                /* C.SW */ 0b110 => s_type(imm_w, rd_short, rs1_short, 0b010, STORE),
                /* C.FSW */ _ if !wide => s_type(imm_w, rd_short, rs1_short, 0b010, STORE_FP),
                /* C.SD */ _ => s_type(imm_d, rd_short, rs1_short, 0b011, STORE),
            }
        }
        (0b00, 0b100) => {
            // Zcb loads and stores
            let imm_b = field(6, 6, 0) | field(5, 5, 1);
            let imm_h = field(5, 5, 1);
            match (field(12, 10, 0), field(6, 6, 0)) {
                /* C.LBU */ (0b000, _) => i_type(imm_b, rs1_short, 0b100, rd_short, LOAD),
                /* C.LHU */ (0b001, 0) => i_type(imm_h, rs1_short, 0b101, rd_short, LOAD),
                /* C.LH */ (0b001, _) => i_type(imm_h, rs1_short, 0b001, rd_short, LOAD),
                /* C.SB */ (0b010, _) => s_type(imm_b, rd_short, rs1_short, 0b000, STORE),
                /* C.SH */ (0b011, 0) => s_type(imm_h, rd_short, rs1_short, 0b001, STORE),
                _ => return None,
            }
        }

        // Quadrant 1
        /* C.ADDI, C.NOP */ (0b01, 0b000) => i_type(imm6, rd, 0b000, rd, OP_IMM),
        /* C.JAL */ (0b01, 0b001) if !wide => j_type(jump, RA),
        (0b01, 0b001) => {
            // C.ADDIW
            if rd == ZERO { return None; }
            i_type(imm6, rd, 0b000, rd, OP_IMM_32)
        }
        /* C.LI */ (0b01, 0b010) => i_type(imm6, ZERO, 0b000, rd, OP_IMM),
        (0b01, 0b011) if rd == SP => {
            // C.ADDI16SP
            let imm = field(12, 12, 9) | field(6, 6, 4) | field(5, 5, 6) | field(4, 3, 7) | field(2, 2, 5);
            if imm == 0 { return None; }
            i_type(sext(imm, 10), SP, 0b000, SP, OP_IMM)
        }
        (0b01, 0b011) => {
            // C.LUI, or C.MOP.n when the immediate is zero
            if imm6 != 0 {
                (imm6 << 12) | rd << 7 | LUI
            } else if rd < 16 && rd & 1 == 1 {
                NOP
            } else {
                return None;
            }
        }
        (0b01, 0b100) => {
            let reg = rs1_short;
            let op = |funct7, funct3, opcode| r_type(funct7, rd_short, reg, funct3, reg, opcode);
            match (field(11, 10, 0), field(12, 12, 0), field(6, 5, 0)) {
                // Shifts by 32 and more, and instructions on words
                (0b00 | 0b01, 1, _) | (0b11, 1, 0b00 | 0b01) if !wide => return None,
                /* C.SRLI */ (0b00, _, _) => i_type(shamt, reg, 0b101, reg, OP_IMM),
                /* C.SRAI */ (0b01, _, _) => i_type(0x400 | shamt, reg, 0b101, reg, OP_IMM),
                /* C.ANDI */ (0b10, _, _) => i_type(imm6, reg, 0b111, reg, OP_IMM),
                /* C.SUB */ (_, 0, 0b00) => op(0x20, 0b000, OP),
                /* C.XOR */ (_, 0, 0b01) => op(0x00, 0b100, OP),
                /* C.OR */ (_, 0, 0b10) => op(0x00, 0b110, OP),
                /* C.AND */ (_, 0, _) => op(0x00, 0b111, OP),
                /* C.SUBW */ (_, _, 0b00) => op(0x20, 0b000, OP_32),
                /* C.ADDW */ (_, _, 0b01) => op(0x00, 0b000, OP_32),
                /* C.MUL */ (_, _, 0b10) => op(0x01, 0b000, OP),
                _ => match field(4, 2, 0) {
                    /* C.ZEXT.B */ 0b000 => i_type(0xff, reg, 0b111, reg, OP_IMM),
                    /* C.SEXT.B */ 0b001 => i_type(0x604, reg, 0b001, reg, OP_IMM),
                    /* C.ZEXT.H */ 0b010 => r_type(0x04, ZERO, reg, 0b100, reg, if wide { OP_32 } else { OP }),
                    /* C.SEXT.H */ 0b011 => i_type(0x605, reg, 0b001, reg, OP_IMM),
                    /* C.ZEXT.W */ 0b100 if wide => r_type(0x04, ZERO, reg, 0b000, reg, OP_32),
                    /* C.NOT */ 0b101 => i_type(0xfff, reg, 0b100, reg, OP_IMM),
                    _ => return None,
                },
            }
        }
        /* C.J */ (0b01, 0b101) => j_type(jump, ZERO),
        (0b01, funct3) => {
            // C.BEQZ, C.BNEZ
            let imm = field(12, 12, 8) | field(11, 10, 3) | field(6, 5, 6) | field(4, 3, 1) | field(2, 2, 5);
            b_type(sext(imm, 9), rs1_short, funct3 & 1)
        }

        // Quadrant 2
        /* C.SLLI */ (0b10, 0b000) if !wide && shamt >= 32 => return None,
        (0b10, 0b000) => i_type(shamt, rd, 0b001, rd, OP_IMM),
        (0b10, 0b011) if !wide => {
            // C.FLWSP
            i_type(field(12, 12, 5) | field(6, 4, 2) | field(3, 2, 6), SP, 0b010, rd, LOAD_FP)
        }
        (0b10, funct3 @ (0b001 | 0b011)) => {
            // C.FLDSP, C.LDSP
            let imm = field(12, 12, 5) | field(6, 5, 3) | field(4, 2, 6);
            if funct3 == 0b001 {
                i_type(imm, SP, 0b011, rd, LOAD_FP)
            } else if rd != ZERO {
                i_type(imm, SP, 0b011, rd, LOAD)
            } else {
                return None;
            }
        }
        (0b10, 0b010) => {
            // C.LWSP
            if rd == ZERO { return None; }
            let imm = field(12, 12, 5) | field(6, 4, 2) | field(3, 2, 6);
            i_type(imm, SP, 0b010, rd, LOAD)
        }
        (0b10, 0b100) => match (field(12, 12, 0), rd, rs2) {
            (0, ZERO, ZERO) => return None,
            /* C.JR */ (0, _, ZERO) => i_type(0, rd, 0b000, ZERO, JALR),
            /* C.MV */ (0, _, _) => r_type(0, rs2, ZERO, 0b000, rd, OP),
            /* C.EBREAK */ (_, ZERO, ZERO) => EBREAK,
            /* C.JALR */ (_, _, ZERO) => i_type(0, rd, 0b000, RA, JALR),
            /* C.ADD */ _ => r_type(0, rs2, rd, 0b000, rd, OP),
        },
        (0b10, 0b110) => {
            // C.SWSP
            s_type(field(12, 9, 2) | field(8, 7, 6), rs2, SP, 0b010, STORE)
        }
        (0b10, 0b111) if !wide => {
            // C.FSWSP
            s_type(field(12, 9, 2) | field(8, 7, 6), rs2, SP, 0b010, STORE_FP)
        }
        (0b10, funct3) => {
            // C.FSDSP, C.SDSP
            let imm = field(12, 10, 3) | field(9, 7, 6);
            s_type(imm, rs2, SP, 0b011, if funct3 == 0b101 { STORE_FP } else { STORE })
        }

        // The low bits 0b11 mark a 32-bit instruction
        _ => return None,
    })
}
