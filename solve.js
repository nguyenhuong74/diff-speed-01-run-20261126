// Fast drop-in for makefun-diff 1.0.0.
//
// Original implementation, written from the competition's RULES spec: a text
// is cut after every "\n" (a "\r" is part of its line, a last line with no "\n"
// is a line too); the edit script keeps the common prefix, then the common
// suffix of what is left, and between them runs Myers's greedy search keeping
// on each diagonal the furthest-reaching path, deletion preferred over
// insertion on ties, never past either text's end, no edge-diagonal pruning,
// following every run of equal lines as far as it goes, the first path to
// reach both ends winning; the patch is rendered with 3 kept lines of context
// around each change run, runs at most 6 kept lines apart sharing a hunk, a
// line with no trailing newline written with one and followed by a "%" line.
//
// Speed comes from: lines interned once to small integer ids (so every line
// comparison in the hot loops is one integer compare), the Myers V arrays kept
// as flat Int32Array snapshots (one per edit depth, for exact backtracking),
// no per-diagonal object allocation at all, and array-join output building.

/** Flag bit marking a line that ends its text with no newline. */
const BARE_BIT = 0x40000000;

const KEEP = 0;
const DELETE = 1;
const INSERT = 2;

/** Number of lines in a text: one per "\n", plus a last line when the text does not end in one. */
function countLines(text) {
  if (text === '') return 0;
  let c = 0;
  let i = -1;
  while ((i = text.indexOf('\n', i + 1)) !== -1) c++;
  return text.endsWith('\n') ? c : c + 1;
}

/**
 * Split a text into its lines (parts, without "\n") and intern each line to an
 * integer id shared across both texts, so equal lines get equal ids. The bare
 * last line (no trailing "\n") gets BARE_BIT set, so it never equals a line
 * that does end in "\n" even when the characters match.
 */
function intern(text, map, next) {
  const parts = text.split('\n');
  const endsNl = text.endsWith('\n');
  const n = text === '' ? 0 : endsNl ? parts.length - 1 : parts.length;
  const ids = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const s = parts[i];
    let id = map.get(s);
    if (id === undefined) {
      id = next.value++;
      map.set(s, id);
    }
    ids[i] = id;
  }
  if (n > 0 && !endsNl) ids[n - 1] |= BARE_BIT;
  return { parts, ids, n, bare: n > 0 && !endsNl };
}

/**
 * The edit script between the trimmed line-id arrays A (length n) and B
 * (length m), as runs [kind, count] with kind 0 = keep, 1 = delete, 2 = insert.
 * Forward Myers with per-depth V snapshots in one flat Int32Array (snapshot
 * for depth d starts at d*d, diagonal k at offset k+d); backtracking replays
 * the exact forward tie-break from the snapshots.
 */
function editRuns(A, B, n, m) {
  if (n === 0) return m === 0 ? [] : [[INSERT, m]];
  if (m === 0) return [[DELETE, n]];

  // Flat snapshot store; grows by doubling as the edit depth grows. x values
  // fit in 16 bits for the generated case sizes, so use a Uint16Array then
  // (half the memory traffic), falling back to Int32Array for huge inputs.
  const use16 = n < 65535 && m < 65535;
  const EMPTY = use16 ? 0xffff : -1;
  let cap = 1 << 20;
  let snap = use16 ? new Uint16Array(cap) : new Int32Array(cap);
  const ensure = (need) => {
    if (need <= cap) return;
    let nc = cap;
    while (nc < need) nc *= 2;
    const ns = use16 ? new Uint16Array(nc) : new Int32Array(nc);
    ns.set(snap);
    snap = ns;
    cap = nc;
  };

  // Depth 0: the snake from (0, 0).
  let x = 0;
  let y = 0;
  while (x < n && y < m && A[x] === B[y]) {
    x++;
    y++;
  }
  snap[0] = x;
  let D = -1;
  let kF = 0;
  if (x >= n && y >= m) {
    D = 0;
  } else {
    // Write each depth's V row straight into its snapshot slot (depth d starts
    // at d*d, diagonal k at offset k+d); the previous row is read from its own
    // slot, so no separate working row or copy is needed. Indices walk by 2 as
    // k steps by 2, and a neighbour diagonal is out of the previous row only
    // on the first (k = -d) and last (k = d) step of this row.
    for (let d = 1; D < 0; d++) {
      ensure((d + 1) * (d + 1));
      const base = (d - 1) * (d - 1);
      const dm1 = d - 1;
      const row = d * d;
      let iDel = base + dm1 - d - 1;
      let iIns = base + dm1 - d + 1;
      let iWrite = row;
      for (let k = -d; k <= d; k += 2) {
        let canDel = false;
        let canIns = false;
        let xDel = -1;
        let xIns = -1;
        if (k !== -d) {
          const pv = snap[iDel];
          if (pv !== EMPTY && pv < n) {
            canDel = true;
            xDel = pv + 1;
          }
        }
        if (k !== d) {
          const pv = snap[iIns];
          if (pv !== EMPTY && pv - (k + 1) < m) {
            canIns = true;
            xIns = pv;
          }
        }
        if (!canDel && !canIns) {
          snap[iWrite] = EMPTY;
        } else {
          let xx = canDel && (!canIns || xDel >= xIns) ? xDel : xIns;
          let yy = xx - k;
          while (xx < n && yy < m && A[xx] === B[yy]) {
            xx++;
            yy++;
          }
          snap[iWrite] = xx;
          if (xx >= n && yy >= m) {
            D = d;
            kF = k;
            break;
          }
        }
        iDel += 2;
        iIns += 2;
        iWrite += 2;
      }
    }
  }

  // Backtrack from (D, kF), replaying the forward tie-break at every depth.
  const segs = [];
  let k = kF;
  x = snap[D * D + (kF + D)];
  for (let d = D; d >= 1; d--) {
    const base = (d - 1) * (d - 1);
    const dm1 = d - 1;
    let canDel = false;
    let canIns = false;
    let pvDel = 0;
    let pvIns = 0;
    if (k - 1 >= -dm1 && k - 1 <= dm1) {
      const pv = snap[base + (k - 1) + dm1];
      if (pv !== EMPTY && pv < n) {
        canDel = true;
        pvDel = pv;
      }
    }
    if (k + 1 >= -dm1 && k + 1 <= dm1) {
      const pv = snap[base + (k + 1) + dm1];
      if (pv !== EMPTY && pv - (k + 1) < m) {
        canIns = true;
        pvIns = pv;
      }
    }
    let xEdit;
    let prevK;
    let kind;
    if (canDel && (!canIns || pvDel + 1 >= pvIns)) {
      xEdit = pvDel + 1;
      prevK = k - 1;
      kind = DELETE;
    } else {
      xEdit = pvIns;
      prevK = k + 1;
      kind = INSERT;
    }
    const snake = x - xEdit;
    if (snake > 0) segs.push([KEEP, snake]);
    segs.push([kind, 1]);
    x = snap[base + prevK + dm1];
    k = prevK;
  }
  if (x > 0) segs.push([KEEP, x]);
  segs.reverse();

  // Merge adjacent runs of the same kind.
  const runs = [];
  for (let i = 0; i < segs.length; i++) {
    const s = segs[i];
    const last = runs[runs.length - 1];
    if (last !== undefined && last[0] === s[0]) last[1] += s[1];
    else runs.push([s[0], s[1]]);
  }
  return runs;
}

/** One patch line: op + the line, a newline, and "%" on its own line when the line had none. */
function written(op, parts, i, n, bare) {
  if (i === n - 1 && bare) return op + parts[i] + '\n%\n';
  return op + parts[i] + '\n';
}

/** makefun-diff 1.0.0's answer for one case's input { old, new }. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const oldText = input.old;
  const newText = input.new;

  // Identical texts: the first line alone.
  if (oldText === newText) {
    const n = countLines(oldText);
    return `makefun-diff/1 old=${n} new=${n} hunks=0 deleted=0 inserted=0\n`;
  }

  const map = new Map();
  const next = { value: 1 };
  const a = intern(oldText, map, next);
  const b = intern(newText, map, next);
  const n = a.n;
  const m = b.n;
  const A = a.ids;
  const B = b.ids;

  // Common prefix, then common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && A[prefix] === B[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && A[n - 1 - suffix] === B[m - 1 - suffix]) suffix++;

  const mid = editRuns(A.subarray(prefix, n - suffix), B.subarray(prefix, m - suffix), n - prefix - suffix, m - prefix - suffix);
  const runs = [];
  if (prefix > 0) runs.push([KEEP, prefix]);
  for (let i = 0; i < mid.length; i++) {
    const s = mid[i];
    const last = runs[runs.length - 1];
    if (last !== undefined && last[0] === s[0]) last[1] += s[1];
    else runs.push([s[0], s[1]]);
  }
  if (suffix > 0) {
    const last = runs[runs.length - 1];
    if (last !== undefined && last[0] === KEEP) last[1] += suffix;
    else runs.push([KEEP, suffix]);
  }

  // Change runs: each a stretch of deletions and insertions between kept lines.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (let r = 0; r < runs.length; r++) {
    const kind = runs[r][0];
    const count = runs[r][1];
    if (kind === KEEP) {
      o += count;
      p += count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (kind === DELETE) {
      c.dels += count;
      o += count;
      deleted += count;
    } else {
      c.ins += count;
      p += count;
      inserted += count;
    }
  }

  // Hunks: change runs at most 6 kept lines apart share one.
  const hunks = [];
  for (let i = 0; i < changes.length; i++) {
    const c = changes[i];
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 6) h.push(c);
    else hunks.push([c]);
  }

  const out = [`makefun-diff/1 old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  const aParts = a.parts;
  const bParts = b.parts;
  for (let hi = 0; hi < hunks.length; hi++) {
    const h = hunks[hi];
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - 3);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(3, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (let ci = 0; ci < h.length; ci++) {
      const c = h[ci];
      for (; at < c.o; at++) out.push(written('=', aParts, at, n, a.bare));
      for (let i = 0; i < c.dels; i++) out.push(written('-', aParts, c.o + i, n, a.bare));
      for (let i = 0; i < c.ins; i++) out.push(written('+', bParts, c.p + i, m, b.bare));
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) out.push(written('=', aParts, at, n, a.bare));
  }
  return out.join('');
}
