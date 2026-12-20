pub mod x87;

// Features in EDX of CPUID leaf 1: FPU, TSC, CX8, CMOV, CLFSH, MMX, FXSR, SSE and SSE2
pub const FEATURES_EDX: u32 = 1 | 1 << 4 | 1 << 8 | 1 << 15 | 1 << 19 | 1 << 23 | 1 << 24 | 1 << 25 | 1 << 26;
