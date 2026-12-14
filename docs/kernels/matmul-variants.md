# f32 matrix multiply variants

All implementations compute **C = A · B** with the same signature (`crates/kernels/src/matmul/mod.rs`):

- **A** is **m × k**, **B** is **k × n**, **C** is **m × n**
- Row-major, contiguous `f32` slices
- \(C_{i,j} = \sum_{p=0}^{k-1} A_{i,p}\, B_{p,j}\)

Variants differ only in **loop order**, **blocking**, **packing**, and **SIMD** — not in the math. Tests compare every variant to an f64 reference.

This note uses a tiny shape **m = 2, k = 3, n = 2** where a full hand trace is readable. Real speedups show up at much larger sizes, where **cache and memory access** dominate.

---

## Storage (row-major)

Flat index: **A** at `i·k + p`, **B** at `p·n + j`, **C** at `i·n + j`.

```text
A (2×3)              B (3×2)              C (2×2)
┌─────────┐          ┌─────┐              ┌─────┐
│ 1  2  3 │  row 0   │ 7  8│  p=0         │     │
│ 4  5  6 │  row 1   │ 9 10│  p=1         │     │
└─────────┘          │11 12│  p=2         └─────┘
a: [1,2,3, 4,5,6]    b: [7,8,9,10,11,12]  c: zeroed then accumulated
```

**Correct result:**

| | j=0 | j=1 |
|---|-----|-----|
| **i=0** | 58 | 64 |
| **i=1** | 139 | 154 |

---

## Variant map

```mermaid
flowchart LR
  naive["naive\ni → j → k"]
  reordered["reordered\ni → k → j"]
  tiled["tiled\nblock i,k,j\n+ i → k → j inside"]
  packed["packed\nBLIS 5 loops\n+ pack + microkernel"]
  neon["neon\npacked + NEON μkernel"]

  naive -->|"friendly B rows,\nSIMD on j"| reordered
  reordered -->|"L1-sized tiles,\nreuse B in L1"| tiled
  tiled -->|"contiguous panels,\nC in registers"| packed
  packed -->|"FMA vectors\n8×12 tile"| neon
```

| Variant | Source | Main idea |
|---------|--------|-----------|
| `naive` | `naive.rs` | One dot product per **C[i,j]**; inner loop walks **down a column of B** (stride **n**). |
| `reordered` | `reordered.rs` | Same i–k–j idea as BLIS “rank-1 update”: for each **(i,p)**, update whole row **C[i,:]** from row **B[p,:]**. |
| `tiled` | `tiled.rs` | **reordered** on **MB×KB×NB** tiles so a **B** tile fits L1 and is reused across **MB** rows of **A**. |
| `packed` | `packed.rs`, `pack.rs` | Copy tiles into **panels**; **MR×NR** microkernel keeps **C** tile in registers; **C** touched once per tile. |
| `neon` | `neon.rs` | Same blocking as **packed**; **8×12** NEON FMA microkernel instead of scalar **4×8**. |

---

## 1. `naive` — loop order i → j → k

For each output element, sum over the **inner dimension p**.

```mermaid
flowchart TB
  i["for each row i"]
  j["for each column j"]
  k["for p in 0..k: sum += A[i,p] * B[p,j]"]
  i --> j --> k
```

**Pseudo:**

```text
for i in 0..m:
  for j in 0..n:
    sum = 0
    for p in 0..k:
      sum += A[i,p] * B[p,j]
    C[i,j] = sum
```

**Memory on the inner loop (fixed i, j):** visits `B[0,j], B[1,j], …` at indices **j, j+n, j+2n, …** — **strided** through **B**, poor cache-line use.

**Tiny example — only C[0,0]:**

```text
p=0: 1*7  =  7
p=1: 2*9  = 18
p=2: 3*11 = 33   →  C[0,0] = 58
```

Each **C[i,j]** is independent; the inner loop is a **scalar reduction** over **p** (hard for the compiler to vectorise across **p** without changing rounding).

---

## 2. `reordered` — loop order i → k → j

For each row **i** and each **p**, add a **scalar × row** into **C[i,:]**:

\[
C_{i,:} \mathrel{+}= A_{i,p}\, B_{p,:}
\]

```mermaid
flowchart TB
  i["for each row i (a_row, c_row)"]
  p["for each p (a_ip, b_row = B[p,:])"]
  j["for each j: C[i,j] += a_ip * B[p,j]"]
  i --> p --> j
```

**Memory (fixed i, p):** walk **B[p,:]** and **C[i,:]** together — **contiguous** (stride 1). **A[i,p]** is loaded once and reused for all **n** columns.

**Tiny example — row i=0 of C:**

```text
c_row starts [0, 0]

p=0, A[0,0]=1, B[0,:]=[7,8]   →  c_row = [7, 8]
p=1, A[0,1]=2, B[1,:]=[9,10]  →  c_row = [25, 28]
p=2, A[0,2]=3, B[2,:]=[11,12] →  c_row = [58, 64]
```

**Trade-off:** **C[i,:]** is **loaded and stored again for every p** (k times per row). That is still often faster than **naive** because **B** is streamed efficiently and the **j** loop vectorises.

```text
        j ──────────────►
     ┌─────────────────┐
  i  │  C[i,:] updated │  ← same row, k passes
     └─────────────────┘

  B[p,:] ────────────────  one full row per p, linear read
```

---

## 3. `tiled` — cache blocking on top of `reordered`

Same **i → k → j** maths inside each tile. Outer loops chop the matrices into blocks (defaults in `tiled.rs`):

| Constant | Size | Role |
|----------|------|------|
| **MB** | 64 | rows of **A** / **C** per tile |
| **KB** | 64 | depth **p** per tile |
| **NB** | 256 | columns of **B** / **C** per tile |

```mermaid
flowchart TB
  i0["i0: rows of C in steps of MB"]
  p0["p0: depth in steps of KB"]
  j0["j0: cols of C in steps of NB"]
  inner["inside tile: same as reordered on subranges"]
  i0 --> p0 --> j0 --> inner
```

**One tile computes:**

```text
C[i0..i1, j0..j1] += A[i0..i1, p0..p1] · B[p0..p1, j0..j1]
```

```text
Full C (conceptual)          One j-tile column strip of B
┌─── NB ───┐                 ┌─── NB ───┐
│ ░░░░░░░░ │  MB rows        │ B p0..p1 │  KB rows × NB cols
│ ░░░░░░░░ │  of this tile   │  tile    │  loaded → used by all
└──────────┘                 └──────────┘  MB rows in A tile
```

**Why it helps:** For large **n**, **reordered** re-reads all of **B** from L2 for **every row of A**. A **B** tile (~**KB×NB** floats) can sit in L1 while **MB** rows of **A** reuse it — many uses per L2 load.

**Caveat (documented in `tiled.rs`):** Tiles are **views** into row-major **B**; at power-of-two **n**, tile rows can **alias the same L1 cache sets**, so **tiled** can lose to **reordered**. **packed** fixes that by **copying** into contiguous buffers.

**Tiny example (m=k=n=2):** **MB, KB, NB** are larger than 2, so there is **one tile** — behaviour matches **reordered** on the whole matrix.

---

## 4. `packed` — pack panels + register microkernel

Five blocking loops (names from BLIS), then a **microkernel** on an **MR × NR** tile of **C**:

```mermaid
flowchart TB
  jc["jc: column blocks of C (NC)"]
  pc["pc: depth blocks (KC)"]
  packB["pack_b: B block → bp"]
  ic["ic: row blocks of C (MC)"]
  packA["pack_a: A block → ap"]
  jr["jr: NR-wide column panels in packed B"]
  ir["ir: MR-wide row panels in packed A"]
  mu["microkernel: MR×NR tile in registers"]
  jc --> pc --> packB --> ic --> packA --> jr --> ir --> mu
```

**Default sizes (`packed.rs`):** MR=4, NR=8, MC=128, KC=128, NC=1024.

### Packing (`pack.rs`)

Microkernel step **p** needs:

- **Column p** of an **MR-row** strip of **A** → **MR** floats
- **Row p** of an **NR-column** strip of **B** → **NR** floats

In row-major storage those are awkward (strided). Packing lays them out as **linear streams**:

```text
pack_a (MR=4):  panel is column-major per p-slab
  step p reads ap[p*MR .. p*MR + MR]

pack_b (NR=8):  panel is row-major per p-slab
  step p reads bp[p*NR .. p*NR + NR]
```

```mermaid
flowchart LR
  subgraph origA ["A block in memory"]
    Acol["column p: MR floats\nstride lda apart"]
  end
  subgraph packA ["packed A panel"]
    Alin["p=0: a00,a10,a20,a30\np=1: a01,...\ncontiguous"]
  end
  subgraph origB ["B block"]
    Brow["row p: NR floats\nstride ldb apart"]
  end
  subgraph packB ["packed B panel"]
    Blin["p=0: b00..b07\np=1: ...\ncontiguous"]
  end
  Acol --> Alin
  Brow --> Blin
```

Short edges are **zero-padded** so the kernel always runs a full **MR×NR** tile; only the valid **rows×cols** corner is written back to **C**.

### Microkernel (scalar)

```text
acc[MR][NR] = 0   // stays in registers / locals

for p in 0..kc:
  for i in 0..MR:
    for j in 0..NR:
      acc[i,j] += A_panel[p][i] * B_panel[p][j]   // outer product rank-1

write acc → C (overwrite first k-block, add on later blocks)
```

Each **A** value in the tile is reused **NR** times; each **B** value **MR** times; **C** is read/written **once per micro-tile** (not once per **p** like **reordered**).

```text
one MR×NR output tile in acc:

        NR ──►
      ┌────────┐
  MR  │ acc    │  kc rank-1 updates:
      └────────┘  acc += col_p(A) ⊗ row_p(B)
```

**First k-block:** microkernel **overwrites** **C**; later blocks **accumulate** — so **C** does not need a full `fill(0)` up front when **k > 0**.

---

## 5. `neon` — same blocking, vector microkernel

**Only on aarch64.** Uses `packed::blocked` with **MR=8**, **NR=12** and a NEON **FMA** inner loop (`neon.rs`).

```text
8 × 12 tile of C  →  8 rows × 3×float32x4 vectors  (24 accumulators)
each step p:       load 8 floats from A panel, 12 from B panel
                   vfmaq_laneq_f32 rank-1 update into all accumulators
```

Same **pack** layout idea; tile lives in **vector registers** for all **kc** steps, then stores once (full tiles straight to **C**; partial tiles via a stack buffer + `write_tile`).

**Tuned block sizes (`neon.rs`):** MC=128, **KC=1024**, **NC=2040** (= 170 × NR). A longer **KC** means the 24 **C** vectors are loaded, added and stored once per 1024 FMA steps instead of once per 128. With **NC** ≥ 1024, n = 1024 is a single block. The tuning history is in `perf-log.md`.

---

## Side-by-side: innermost work for one output row

Assume **i** fixed, **n = 4** columns, **k = 3**.

| Variant | What the hot loop looks like |
|---------|------------------------------|
| **naive** | 4 separate dot products; each scans **B** down columns |
| **reordered** | 3 passes; each pass updates 4 **C** elements from one **B** row |
| **tiled** | Same as **reordered** but **B** rows may be only **NB** wide in the innermost strip |
| **packed** | Many **4×8** (or **8×12**) tiles; each tile does 3 outer-product steps in **acc**, one writeback |

---

## Further reading in-tree

- Module comments in each `crates/kernels/src/matmul/*.rs` file (roofline, cache sizes, assembly notes).
- [kernels README](../../crates/kernels/README.md) — measurement and `% of peak`.
- [perf log](./perf-log.md) — recorded results over time.