// openTPU ISA constants, the decoded command passed from the sequencer to the units, and the
// memory footprints the sequencer's scoreboard uses to let units run concurrently.
package otpu_pkg;
  localparam logic [7:0] OP_NOP = 8'h00, OP_HALT = 8'h01, OP_LI = 8'h02, OP_ADDI = 8'h03,
                         OP_LOOP = 8'h04, OP_BAR = 8'h05, OP_RLD = 8'h06, OP_WAITW = 8'h07,
                         OP_LD = 8'h10,
                         OP_ST = 8'h11,
                         OP_LDX = 8'h14,   // the indexed row gather (docs/isa.md "LDX")
                         OP_DSTEP = 8'h12, OP_STREAM = 8'h13, OP_MM = 8'h20, OP_QACT = 8'h21,
                         OP_QST = 8'h22, OP_TMM = 8'h23,
                         OP_VOP = 8'h30, OP_GATHER = 8'h40;

  localparam logic [7:0] V_ADD = 0, V_SUB = 1, V_RSUB = 2, V_MUL = 3, V_MAX = 4, V_MIN = 5,
                         V_OUTER = 6, V_MAC = 7, V_COPY = 8, V_EXP2 = 9, V_RECIP = 10, V_RSQRT = 11,
                         V_ABS = 12, V_FILL = 13, V_EXP2SUB = 14, V_LOG2 = 15, V_RSUM = 16,
                         V_RMAX = 17, V_RSSQ = 18, V_RDOT = 19, V_ARGMAX = 20,
                         V_CMP_GT = 21, V_CMP_EQ = 22, V_SEL = 23,
                         V_U8_0 = 24, V_U8_1 = 25, V_U8_2 = 26, V_U8_3 = 27,
                         V_RAND = 28, V_BFLY = 29, V_AFF = 30,
                         V_CSWP = 31;
  // TFN, the table functions (docs/isa.md "Table functions"): 0x20 + fn, fn < V_TFN_N, on
  // otpu_se_comp only (the stream engine's composites)
  localparam logic [7:0] V_TFN0 = 8'h20;
  localparam int         V_TFN_N = 11;
  function automatic logic is_tfn(input logic [7:0] f);
    return f >= V_TFN0 && f < V_TFN0 + 8'(V_TFN_N);
  endfunction
  // HALT flag bit0 CHAIN: load R[rb] instructions from DRAM R[ra] and start them; RLD flag
  // bit0 RAW: the word's bits instead of f2i, bit1 MUL: times R[rb] + w2 (docs/isa.md)
  localparam int HF_CHAIN = 0, RF_RAW = 0, RF_MUL = 1;
  // the composite functions' classes (otpu_se_comp's microcode; the VPU decodes a chunk's as it
  // loads it)
  localparam logic [2:0] CC_NONE = 3'd0, CC_EXP = 3'd1, CC_EXS = 3'd2, CC_RCP = 3'd3,
                         CC_RSQ = 3'd4, CC_LOG = 3'd5, CC_TFN = 3'd6, CC_AFF = 3'd7;
  function automatic logic [2:0] f_cc(input logic [7:0] f);
    case (f)
      V_EXP2:    return CC_EXP;
      V_EXP2SUB: return CC_EXS;
      V_RECIP:   return CC_RCP;
      V_RSQRT:   return CC_RSQ;
      V_LOG2:    return CC_LOG;
      V_AFF:     return CC_AFF;
      default:   return is_tfn(f) ? CC_TFN : CC_NONE;
    endcase
  endfunction
  // VOP OUTER flags: one decay word T[d] for all columns / decay 1.0 (T[d] not read)
  localparam int VF_DSCALAR = 0, VF_DONE = 1;
  // DSTEP / STREAM flags: the state starts at +0 (DRAM not read); STREAM's TMEM source and
  // destination and no write-back (not in the hardware subset)
  localparam int DF_ZERO = 0, STF_SRC_T = 1, STF_DST_T = 2, STF_NODST = 3;

  localparam logic [1:0] B_FULL = 0, B_ROW = 1, B_COL = 2, B_SCALAR = 3;

  // The stream engine (docs/stream.md, section 4.3): the tail's modes of a DRAM stream (DSTEP
  // or STREAM), set by the DMA while it holds SE (ss_req)
  typedef struct packed {
    logic [5:0] ns;      // segments per row (cols / 8)
    logic [8:0] rows;    // 1..256
    logic       a_en;    // REDUCE A on (else kv = +0)
    logic       a_sel;   // A's vector: 0 slot 1 (k), 1 slot 2 (a)
    logic [1:0] dmode;   // 0 DELTA, 1 DELTA1, 2 SCALE, 3 DOT
    logic [1:0] g_src;   // 0 K0, 1 slot 3 column, 2 one
    logic       q_en;    // O on
    logic       pad64;   // cols = 64 presented as ns = 16: columns 64..127 read +0 (one tree)
  } ss_cfg_t;
  localparam logic [1:0] SD_DELTA = 0, SD_DELTA1 = 1, SD_SCALE = 2, SD_DOT = 3;
  localparam logic [1:0] SG_K0 = 0, SG_COL = 1, SG_ONE = 2;
  typedef struct packed {  // the X-stage meta of a segment (otpu_se_tail's xm)
    logic v, first, final_, row_last; logic [7:0] sub; logic [4:0] j;
  } ss_meta_t;
  // the fill's kinds: q (slot 0), k (slot 1), x (the rows), K0, K1, a (slot 2), g (slot 3)
  localparam logic [2:0] SF_NONE = 0, SF_Q = 1, SF_K = 2, SF_X = 3, SF_K0 = 4, SF_K1 = 5,
                         SF_A = 6, SF_G = 7;

  // Execution units. Each runs its own instructions in program order; different units run
  // concurrently whenever their memory footprints do not conflict.
  localparam int U_DMA = 0, U_MXU = 1, U_Q = 2, U_VPU = 3, U_COLL = 4, NUNITS = 5;

  // Instruction with register-relative fields already resolved: w1 += R[ra], w2 += R[rb],
  // w3 += R[rc] (docs/isa.md).
  typedef struct packed {
    logic [7:0]  op;
    logic [7:0]  flags;
    logic [31:0] w1, w2, w3, w4, w5, w6, w7;
  } cmd_t;

  // Address ranges [lo, hi) in one of three spaces.
  localparam logic [1:0] SP_TMEM = 0, SP_DRAM = 1, SP_ACT = 2;
  typedef struct packed {
    logic        v;
    logic [1:0]  sp;
    logic [31:0] lo, hi;
  } rng_t;
  typedef struct packed {
    logic            all;       // BAR: conflicts with everything
    rng_t [3:0]      rd;
    rng_t [2:0]      wr;        // wr[2]: STREAM's destination
  } fp_t;

  function automatic int unit_of(input logic [7:0] op);
    case (op)
      OP_LD, OP_LDX, OP_ST, OP_DSTEP, OP_STREAM, OP_WAITW: return U_DMA;
      OP_MM, OP_TMM:     return U_MXU;
      OP_QACT, OP_QST:   return U_Q;
      OP_VOP:            return U_VPU;
      OP_BAR, OP_GATHER, OP_RLD: return U_COLL;   // RLD: read locally (otpu_slice)
      default:           return -1;
    endcase
  endfunction

  // If a range reaches or crosses 2^32, conservatively cover the whole address space;
  // the exact-end case also widens to keep the carry off a long reduction path.
  // The lost byte
  // never decides an overlap: every DRAM range starts at a word (DMA, MXU, WAITW) or covers its
  // beats' words (QST, beats()), so a range holding the last byte also holds the word 0xFFFFFFFC.
  // TMEM ranges that reach 2^32 do not fit the scoreboard's TAW bits anyway (otpu_seq: all).
  function automatic rng_t mk(input logic [1:0] sp, input logic [31:0] lo, input logic [31:0] len);
    rng_t r;
    logic [32:0] hi;
    hi = {1'b0, lo} + {1'b0, len};
    r.v = (len != 0);
    r.sp = sp;
    r.lo = hi[32] ? '0 : lo;
    r.hi = hi[32] ? '1 : hi[31:0];
    return r;
  endfunction

  // Cover a product plus a tail; if either overflowed, no single narrower
  // interval can safely represent the possible wrapped addresses.
  function automatic rng_t mk_product_span(input logic [1:0] sp, input logic [31:0] lo,
                                            input logic [31:0] product, input logic [31:0] tail,
                                            input logic product_overflow);
    logic [32:0] size;
    size = {1'b0, product} + {1'b0, tail};
    if (product_overflow || size[32]) return mk(sp, 32'd0, 32'hffff_ffff);
    return mk(sp, lo, size[31:0]);
  endfunction

  // A QST's DRAM range widened to every word of the 64-byte beats it touches: [lo & ~63,
  // hi | 63). The board's DRAM adapter writes a QST's partial beat whole after reading it (its
  // fill read; otpu_native_dram), so another unit's write to the beat's other bytes in between
  // would be lost: an ST, DSTEP or STREAM into one of these beats now waits for the QST, or the
  // QST for it. (No carry: the ends only gain bits; an end on a beat boundary also takes the next
  // beat but its last byte, a false conflict at worst.)
  function automatic rng_t beats(input rng_t r);
    rng_t o;
    o = r;
    o.lo = {r.lo[31:6], 6'd0};
    o.hi = r.hi | 32'd63;
    return o;
  endfunction

  function automatic logic ov(input rng_t a, input rng_t b);
    return a.v && b.v && a.sp == b.sp && a.lo < b.hi && b.lo < a.hi;
  endfunction

  // RAW, WAR or WAW between two instructions.
  function automatic logic conflict(input fp_t n, input fp_t e);
    if (n.all || e.all) return 1'b1;
    for (int i = 0; i < 3; i++) begin
      for (int j = 0; j < 4; j++)
        if (ov(n.wr[i], e.rd[j]) || ov(e.wr[i], n.rd[j])) return 1'b1;
      for (int j = 0; j < 3; j++)
        if (ov(n.wr[i], e.wr[j])) return 1'b1;
    end
    return 1'b0;
  endfunction

  // Like conflict(), restricted to DRAM ranges (an MM may stream once these are clear).
  function automatic logic conflict_dram(input fp_t n, input fp_t e);
    fp_t nd, ed;
    if (n.all || e.all) return 1'b1;
    nd = n; ed = e;
    for (int i = 0; i < 4; i++) begin
      if (nd.rd[i].sp != SP_DRAM) nd.rd[i].v = 1'b0;
      if (ed.rd[i].sp != SP_DRAM) ed.rd[i].v = 1'b0;
    end
    for (int i = 0; i < 3; i++) begin
      if (nd.wr[i].sp != SP_DRAM) nd.wr[i].v = 1'b0;
      if (ed.wr[i].sp != SP_DRAM) ed.wr[i].v = 1'b0;
    end
    return conflict(nd, ed);
  endfunction

  function automatic logic is_binary(input logic [7:0] f);
    return f == V_ADD || f == V_SUB || f == V_RSUB || f == V_MUL || f == V_MAX || f == V_MIN ||
           f == V_FILL || f == V_EXP2SUB || f == V_MAC || f == V_CMP_GT ||
           f == V_CMP_EQ || f == V_SEL || f == V_BFLY || f == V_CSWP;
  endfunction

  // the functions that read operand B in its bmode (OUTER's is always B_ROW)
  function automatic logic reads_b(input logic [7:0] f);
    return is_binary(f) || f == V_RDOT || f == V_OUTER || f == V_AFF;
  endfunction

  function automatic logic is_reduce(input logic [7:0] f);
    return f == V_RSUM || f == V_RMAX || f == V_RSSQ || f == V_RDOT || f == V_ARGMAX;
  endfunction

  // RLD's conversion of an fp32 word to a register (docs/isa.md "RLD"): truncation toward zero;
  // |x| < 1 (denormals, +-0) gives 0; |x| >= 2^31, infinities and NaN give 0x80000000
  function automatic logic [31:0] rld_f2i(input logic [31:0] x);
    logic [7:0]  e;
    logic [31:0] m, v;
    e = x[30:23];
    m = {8'd1, x[22:0]};
    if (e < 8'd127) return '0;
    if (e >= 8'd158) return 32'h8000_0000;
    v = (e >= 8'd150) ? m << (e - 8'd150) : m >> (8'd150 - e);
    return x[31] ? -v : v;
  endfunction

  // Everything an instruction may read or write (docs/isa.md), conservatively as intervals.
  // Two steps so that hardware can register in between: fp_prod (the multiplications) and
  // fp_ranges (the intervals); footprint() is their composition.
  typedef struct packed { logic [3:0] ov; logic [31:0] p0, p1, p2, p3; } fpm_t;
  // the multiplications as (a, w) pairs; a < 2^24 whenever the product is used
  typedef struct packed { logic [3:0][23:0] a; logic [3:0][31:0] w; } fpo_t;
  // Partial products and whether either has bits beyond the low 32-bit result.
  // Each a[23:0] * w[15:0] fits the 40-bit result of one DSP.
  typedef struct packed { logic [3:0] ov; logic [3:0][31:0] pl; logic [3:0][15:0] ph; } fpp_t;

  function automatic fpo_t fp_ops(input cmd_t c, input int D, input int S);
    fpo_t o;
    logic [31:0] rows, n, kb, m;
    o = '0;
    case (c.op)
      OP_MM, OP_TMM: begin
        n = 32'(c.w4[15:0]); m = 32'(c.w6[23:16]);
        // TMM GRQ (word 4 bit 28): KB planes, rs and srs apart, not N rows
        if (c.op == OP_TMM && c.w4[28]) n = 32'(c.w4[23:16]);
        o.a[0] = 24'(n - 1); o.w[0] = c.w5;
        o.a[1] = 24'(n - 1); o.w[1] = c.w7;
        o.a[2] = 24'(m - 1); o.w[2] = 32'(c.w6[15:0]);
        o.a[3] = 24'(m);     o.w[3] = 32'(c.w6[15:0]);
      end
      OP_QACT: begin
        rows = 32'(c.w2[7:0]);
        o.a[0] = 24'(rows - 1); o.w[0] = c.w3;
      end
      OP_QST: begin
        rows = 32'(c.w4[15:0]); kb = 32'(c.w4[31:16]);
        o.a[0] = 24'(rows - 1);   o.w[0] = c.w5;
        o.a[1] = 24'(rows - 1);   o.w[1] = c.w6;
        o.a[2] = 24'(kb * D - 1); o.w[2] = c.w7;
        // a scale row's words (not ROW): S and ceil(KB/4) words of d bytes
        o.a[3] = 24'(rows);       o.w[3] = 32'd1 + ((kb + 32'd3) >> 2);
      end
      OP_VOP: begin
        rows = 32'(c.w4[15:0]);
        o.a[0] = 24'(rows - 1); o.w[0] = 32'(c.w5[31:16]);
        o.a[1] = 24'(rows - 1); o.w[1] = 32'(c.w6[15:0]);
        o.a[2] = 24'(rows - 1); o.w[2] = 32'(c.w5[15:0]);
      end
      OP_DSTEP: begin
        o.a[0] = 24'(32'(c.w4[15:0]) - 1); o.w[0] = 32'(c.w4[31:16]);
      end
      OP_LD, OP_ST: begin                // 2-D (w4 rows > 1): the last row's offsets
        rows = 32'(c.w4[15:0]);
        o.a[0] = 24'(rows - 1); o.w[0] = c.w5;
        o.a[1] = 24'(rows - 1); o.w[1] = c.w6;
      end
      OP_LDX: begin                      // the table's last row (E - 1) and the rows written
        o.a[0] = 24'(c.w7 - 1);                  o.w[0] = c.w5;
        o.a[1] = 24'(32'(c.w4[15:0]) - 1);       o.w[1] = c.w6;
      end
      OP_GATHER: begin
        rows = 32'(c.w3[15:0]);
        o.a[0] = 24'(rows - 1); o.w[0] = c.w4;
        o.a[1] = 24'(S - 1);    o.w[1] = c.w6;
        o.a[2] = 24'(rows - 1); o.w[2] = c.w5;
      end
      default: ;
    endcase
    return o;
  endfunction

  function automatic fpp_t fp_part(input fpo_t o);
    fpp_t p;
    for (int i = 0; i < 4; i++) begin
      logic [39:0] low, high;
      low = 40'(o.a[i]) * 40'(o.w[i][15:0]);
      high = 40'(o.a[i]) * 40'(o.w[i][31:16]);
      p.pl[i] = low[31:0];
      p.ph[i] = high[15:0];
      p.ov[i] = (|low[39:32]) || (|high[39:16]);
    end
    return p;
  endfunction

  function automatic fpm_t fp_sum(input fpp_t p);
    fpm_t m;
    logic [3:0][31:0] values;
    logic [32:0] sum;
    for (int i = 0; i < 4; i++) begin
      sum = {1'b0, p.pl[i]} + {1'b0, p.ph[i], 16'd0};
      values[i] = sum[31:0];
      m.ov[i] = p.ov[i] || sum[32];
    end
    m.p0 = values[0]; m.p1 = values[1]; m.p2 = values[2]; m.p3 = values[3];
    return m;
  endfunction

  function automatic fpm_t fp_prod(input cmd_t c, input int D, input int S);
    return fp_sum(fp_part(fp_ops(c, D, S)));
  endfunction

  function automatic fp_t fp_ranges(input cmd_t c, input fpm_t p, input int D, input int S);
    fp_t f;
    logic [31:0] rows, cols, n, kb, m;
    logic [33:0] qst_span, qst_src_span, qst_scale_span, gather_span;
    logic [34:0] dstep_span;
    f = '0;
    case (c.op)
      OP_LD: begin
        if (c.w4[31:16] == '0 && c.w4[15:0] > 16'd1) begin   // 2-D: rows w5 bytes / w6 words apart
          f.rd[0] = (|c.w3[31:30]) ? mk(SP_DRAM, 32'd0, 32'hffff_ffff) :
                    mk_product_span(SP_DRAM, c.w1, p.p0, c.w3 << 2, p.ov[0]);
          f.wr[0] = mk_product_span(SP_TMEM, c.w2, p.p1, c.w3, p.ov[1]);
        end else begin
          f.rd[0] = (|c.w3[31:30]) ? mk(SP_DRAM, 32'd0, 32'hffff_ffff) :
                    mk(SP_DRAM, c.w1, c.w3 << 2);
          f.wr[0] = mk(SP_TMEM, c.w2, c.w3);
        end
      end
      OP_ST: begin
        if (c.w4[31:16] == '0 && c.w4[15:0] > 16'd1) begin
          f.rd[0] = mk_product_span(SP_TMEM, c.w2, p.p1, c.w3, p.ov[1]);
          f.wr[0] = (|c.w3[31:30]) ? mk(SP_DRAM, 32'd0, 32'hffff_ffff) :
                    mk_product_span(SP_DRAM, c.w1, p.p0, c.w3 << 2, p.ov[0]);
        end else begin
          f.rd[0] = mk(SP_TMEM, c.w2, c.w3);
          f.wr[0] = (|c.w3[31:30]) ? mk(SP_DRAM, 32'd0, 32'hffff_ffff) :
                    mk(SP_DRAM, c.w1, c.w3 << 2);
        end
      end
      OP_LDX: begin
        // any row of the table (rows 0..E-1, srs apart) is read; the indices; the rows written
        rows = 32'(c.w4[15:0]); cols = 32'(c.w4[31:16]);
        if (rows != 0 && cols != 0 && c.w7 != 0) begin
          f.rd[0] = mk_product_span(SP_DRAM, c.w1, p.p0, cols << 2, p.ov[0]);
          f.rd[1] = mk(SP_TMEM, c.w3, rows);
          f.wr[0] = mk_product_span(SP_TMEM, c.w2, p.p1, cols, p.ov[1]);
        end
      end
      OP_STREAM: begin
        // the shape is in the descriptor, which the sequencer cannot read: the hardware
        // subset's largest (rows, cols <= 256; docs/stream.md 4.4), src read and written (in
        // place) and dst written (the same range, or one apart from it); o written; read: the
        // descriptor's first 8 words (w1 = desc | ks << 16), the 4 column slots, x, and the
        // constants K0 = T[k], K1 = T[k + ks]
        f.wr[0] = mk(SP_DRAM, c.w2, 32'(4 * 256 * 256));
        f.wr[2] = mk(SP_DRAM, c.w3, 32'(4 * 256 * 256));
        f.wr[1] = mk(SP_TMEM, c.w7, 32'd256);
        f.rd[0] = mk(SP_TMEM, 32'(c.w1[15:0]), 32'd8);
        f.rd[1] = mk(SP_TMEM, c.w4, 32'(4 * 256));
        f.rd[2] = mk(SP_TMEM, c.w5, 32'd256);
        f.rd[3] = mk(SP_TMEM, c.w6, 32'(c.w1[31:16]) + 32'd1);
      end
      OP_DSTEP: begin
        // the state is read and written in place (a write range); q | k, v, decay .. beta
        // are read, o written
        rows = 32'(c.w4[15:0]); cols = 32'(c.w4[31:16]);
        if (rows != 0 && cols != 0) begin
          dstep_span = ({3'b0, p.p0} + {3'b0, cols}) << 2;
          f.wr[0] = (p.ov[0] || dstep_span[34:32] != 0) ? mk(SP_DRAM, 32'd0, 32'hffff_ffff) :
                    mk(SP_DRAM, c.w1, dstep_span[31:0]);
          f.wr[1] = mk(SP_TMEM, c.w6, rows);
          f.rd[0] = mk(SP_TMEM, c.w2, cols << 1);
          f.rd[1] = mk(SP_TMEM, c.w3, rows);
          f.rd[2] = (c.w7 == 32'hffff_ffff) ? mk(SP_TMEM, 32'd0, 32'hffff_ffff) :
                    mk(SP_TMEM, c.w5, c.w7 + 1);
        end
      end
      OP_MM, OP_TMM: begin
        n = 32'(c.w4[15:0]); kb = 32'(c.w4[23:16]); m = 32'(c.w6[23:16]);
        if (n != 0 && kb != 0 && m != 0) begin
          f.rd[0] = mk_product_span(SP_DRAM, c.w1, p.p0,
                       ((c.op == OP_TMM) ? (c.w4[28] ? ((n >> 2) * D) :     // GRQ: a plane
                                            // T5 (BIN + CQ4, CQ clear): five blocks a chunk,
                                            // ceil(KB / 5) = (KB + 4) * 205 >> 10 (KB < 256)
                                            (c.w4[26] && c.w4[29] && !c.w4[27]) ?
                                              ((((kb + 32'd4) * 32'd205) >> 10) * D) :
                                            c.w4[26] ? (((kb + 32'd7) >> 3) * D) :
                                            // CQ4 (CQ, 4-bit codes): two blocks a chunk
                                            (c.w4[27] && c.w4[29]) ? (((kb + 32'd1) >> 1) * D) :
                                                        (((kb + 32'd3) >> 2) * D)) : kb * D), p.ov[0]);
          // a scale row's bytes up to block k0 + KB's (docs/isa.md "Weight formats"; PAIR's odd
          // KB: one block more): RSC Sw; int8x Sw and a byte a block; int4x / fp4x6 Sw, a
          // reserved word and a word a block; NVFP4 Sw, three reserved words and 8 bytes a block
          if (c.op == OP_TMM) begin
            if (c.flags[7] || c.flags[5])
              f.rd[1] = mk_product_span(SP_DRAM, c.w2, p.p1, (c.w4[28] ? (n << 2) : // GRQ: N words
                                                   c.flags[5] ? (kb << 2) : 32'd4), p.ov[1]);
          end else if (!c.flags[0])
            f.rd[1] = mk_product_span(SP_DRAM, c.w2, p.p1, (c.flags[7] ? 32'd4 :
                         (c.flags[5:4] == 2'd0) ? 32'd4 + 32'(c.w4[31:24]) + kb :
                         (c.flags[5:4] == 2'd3) ? 32'd24 + ((32'(c.w4[31:24]) + kb) << 3) :
                                                  32'd12 + ((32'(c.w4[31:24]) + kb) << 2)), p.ov[1]);
          if (c.flags[3])  f.rd[3] = mk(SP_TMEM, c.w2, m);                         // ASCALE
          f.rd[2] = mk(SP_ACT, 32'(c.w6[31:24]), kb);
          f.wr[0] = mk(SP_TMEM, c.w3, p.p2 + n);
          if (c.flags[2]) f.wr[1] = mk(SP_TMEM, c.w3 + p.p3, m);                   // RMAX
        end
      end
      OP_QACT: begin
        rows = 32'(c.w2[7:0]); kb = 32'(c.w2[31:16]);
        if (rows != 0 && kb != 0) begin
          f.rd[0] = mk_product_span(SP_TMEM, c.w1, p.p0, kb * D, p.ov[0]);
          if (c.flags[1]) f.rd[1] = mk(SP_TMEM, c.w4, kb * D);                     // CSCALE
          if (c.flags[2]) f.rd[2] = mk(SP_TMEM, c.w5, rows);                       // RSCALE
          f.wr[0] = mk(SP_ACT, 32'(c.w2[15:8]), kb);
        end
      end
      OP_QST: begin
        rows = 32'(c.w4[15:0]); kb = 32'(c.w4[31:16]);
        if (rows != 0 && kb != 0) begin
          qst_src_span = {2'b0, p.p0} + 34'(kb * D);
          f.rd[0] = (p.ov[0] || qst_src_span[33:32] != 0) ? mk(SP_TMEM, 32'd0, 32'hffff_ffff) :
                    mk(SP_TMEM, c.w1, qst_src_span[31:0]);
          // The summed span can exceed 32 bits before mk sees it. One range
          // cannot represent the wrapped footprint: score all of DRAM.
          qst_span = {2'b0, p.p1} + {2'b0, p.p2} + 34'd1;
          f.wr[0] = (p.ov[1] || p.ov[2] || qst_span[33:32] != 0) ?
                    mk(SP_DRAM, 32'd0, 32'hffff_ffff) :
                    beats(mk(SP_DRAM, c.w2, qst_span[31:0]));
          qst_scale_span = {2'b0, (c.flags[0] ? rows : p.p3)} << 2;
          f.wr[1] = ((!c.flags[0] && p.ov[3]) || qst_scale_span[33:32] != 0) ?
                    mk(SP_DRAM, 32'd0, 32'hffff_ffff) :
                    beats(mk(SP_DRAM, c.w3, qst_scale_span[31:0]));
        end
      end
      OP_VOP: begin
        rows = 32'(c.w4[15:0]); cols = 32'(c.w4[31:16]);
        if (rows != 0 && cols != 0) begin
          // OUTER reads and writes dst in place (the write range covers the read); its A field
          // is the decay (none with DONE) and w7 the column vector
          if (c.w6[23:16] == V_OUTER) begin
            if (!c.flags[VF_DONE]) f.rd[0] = mk(SP_TMEM, c.w2, c.flags[VF_DSCALAR] ? 1 : cols);
            f.rd[2] = mk(SP_TMEM, c.w7, cols);
          end else if (c.w6[23:16] != V_FILL)
            f.rd[0] = mk(SP_TMEM, c.w2, p.p0 + cols);
          if (c.w6[23:16] == V_MAC || c.w6[23:16] == V_SEL)
            f.rd[2] = mk(SP_TMEM, c.w7, cols);   // MAC's C or SEL's buffered mask
          if (c.w6[23:16] == V_AFF)               // AFF's G, then H (none with DONE)
            f.rd[2] = mk(SP_TMEM, c.w7, c.flags[VF_DONE] ? cols : 2 * cols);
          if (reads_b(c.w6[23:16])) begin
            case (c.w6[25:24])
              B_FULL: f.rd[1] = mk(SP_TMEM, c.w3, p.p1 + cols);
              B_ROW:  f.rd[1] = mk(SP_TMEM, c.w3, p.p1 + 1);
              B_COL:  f.rd[1] = mk(SP_TMEM, c.w3, cols);
              default: ;
            endcase
          end
          if (c.w6[23:16] == V_ARGMAX)            // a (max, index) pair per row
            f.wr[0] = mk(SP_TMEM, c.w1, p.p2 + 2);
          else if (is_reduce(c.w6[23:16]))
            f.wr[0] = mk(SP_TMEM, c.w1, p.p2 + 1);
          else
            f.wr[0] = mk(SP_TMEM, c.w1, p.p2 + cols);
        end
      end
      OP_GATHER: begin
        rows = 32'(c.w3[15:0]); cols = 32'(c.w3[31:16]);
        if (rows != 0 && cols != 0) begin
          f.rd[0] = mk_product_span(SP_TMEM, c.w1, p.p0, cols, p.ov[0]);
          gather_span = {2'b0, p.p1} + {2'b0, p.p2} + {2'b0, cols};
          f.wr[0] = (p.ov[1] || p.ov[2] || gather_span[33:32] != 0) ?
                    mk(SP_TMEM, 32'd0, 32'hffff_ffff) : mk(SP_TMEM, c.w2, gather_span[31:0]);
        end
      end
      OP_BAR: f.all = 1'b1;
      OP_RLD: f.rd[0] = mk(SP_TMEM, c.w1, 32'd1);
      // WAITW: all of DRAM as written (up to the last byte, see mk), so older stores land before
      // its first read and younger DRAM readers see what the host wrote before the word; the one
      // TMEM word
      OP_WAITW: begin
        f.wr[0] = mk(SP_DRAM, 32'd0, 32'hFFFF_FFFF);
        f.wr[1] = mk(SP_TMEM, c.w2, 32'd1);
      end
      default: ;
    endcase
    return f;
  endfunction

  function automatic fp_t footprint(input cmd_t c, input int D, input int S);
    return fp_ranges(c, fp_prod(c, D, S), D, S);
  endfunction

  // ---- activity and trace events (docs/observability.md). Every field describes cycle `cyc`
  // and is reported one cycle later, from flip-flops or from sums of flip-flops. Slot fields
  // hold up to 32 window slots.
  // The sequencer's part: dispatches (D), starts (S), MM releases (G), completions (E).
  typedef struct packed {
    logic [31:0]             cyc;       // the sequencer's cycle counter (0 = the first cycle out of reset)
    logic                    d;         // dispatched: pc into slot d_slot, resolved op and w1..w3
    logic [4:0]              d_slot;
    logic [31:0]             d_pc;
    logic [7:0]              d_op;
    logic [31:0]             d_w1, d_w2, d_w3;
    logic [NUNITS-1:0]       s;         // unit u started slot s_slot[u], ready since s_rdy[u]
    logic [NUNITS-1:0][4:0]  s_slot;
    logic [NUNITS-1:0][31:0] s_rdy;
    logic                    g;         // the MXU was released on slot g_slot
    logic [4:0]              g_slot;
    logic [31:0]             e;         // slots completed
    logic [NUNITS-1:0]       busy;      // the unit has a started, uncompleted instruction
    logic [1:0]              ret;       // instructions retired
  } seq_ev_t;

  // Per-window (P, Q) and per-run (H) counter fields, in trace-line order
  localparam int NP = 9, NQ = 6, NH = 4;
  // The slice's events: the sequencer's, the units' counters at an instruction's end (U), the
  // P/Q window sums (w: a window of w_n cycles ended at cyc) and the port totals at the halt (h).
  typedef struct packed {
    seq_ev_t                 sq;
    logic                    mac;       // the MXU consumed a weight chunk
    logic                    starve;    // the MXU had chunks to consume but none had arrived
    logic                    deny;      // a unit with TMEM requests was not granted
    logic                    bwait;     // a unit's port B request waited for the port
    logic                    dwait;     // a unit's DRAM request (port B, port A, QST) waited
    logic                    u_mxu;     // MXU instruction ended: starve, bp, frz, deny
    logic [3:0][31:0]        u_mxu_v;   // [0] starve ... [3] deny
    logic                    u_q;       // QACT ended: frz
    logic [31:0]             u_q_frz;
    logic                    u_vpu;     // VPU instruction ended: frz
    logic [31:0]             u_vpu_frz;
    logic                    w;
    logic [31:0]             w_n;
    logic [NP-1:0][31:0]     w_p;       // bm bd am aq mx fm fq fv fc
    logic [NQ-1:0][31:0]     w_q;       // bs as ms mb ff ld
    logic                    h;
    logic [NH-1:0][31:0]     h_v;       // bmxu bdma amxu aq
  } perf_t;
endpackage

// A rotator port's read by TMEM bank (otpu_tmem PBR), for a unit to register beside its request
// (here, beside the package, since every unit's source list has this file):
// the lanes are contiguous words from lane 0's (a0 + l), so bank b is lane (b - rot) mod TLANES's
// (rot: a0's bank bits) and its word one row on where the lanes wrap (b < rot): otpu_tmem's
// rotator decode. bad[b] is bank b's word address (its bank bits b).
module otpu_tmem_breq #(
  parameter int LANES  = 8,       // the unit's lanes
  parameter int TLANES = LANES    // TMEM's banks (at least LANES, a power of 2)
) (
  input  logic [LANES-1:0]        en,
  input  logic [31:0]             a0,
  output logic [TLANES-1:0]       ben,
  output logic [TLANES-1:0][31:0] bad
);
  localparam int BW = (TLANES > 1) ? $clog2(TLANES) : 1;
  initial if (TLANES < LANES || (1 << $clog2(TLANES)) != TLANES)
    $fatal(1, "otpu_tmem_breq: TLANES %0d (a power of 2, at least LANES %0d)", TLANES, LANES);
  wire [BW-1:0] rot = (TLANES > 1) ? a0[BW-1:0] : '0;
  always_comb begin
    logic [TLANES-1:0] t;
    t = '0;
    ben = '0;
    ben[LANES-1:0] = en;
    for (int k = 0; k < BW; k++)
      if (TLANES > 1 && rot[k]) begin
        t = ben;
        for (int l = 0; l < TLANES; l++) ben[(l + (1 << k)) % TLANES] = t[l];
      end
    for (int b = 0; b < TLANES; b++)
      bad[b] = (TLANES > 1) ? (((a0 >> BW) + 32'(BW'(b) < rot)) << BW) | 32'(b) : a0;
  end
endmodule
