"""
prepare_fiscal_master.py  --  PHASE 2 of the eligibility pipeline
==================================================================
Turns raw <CC>_1994_2024_Extended.xlsx files into an ENGINE-READY master
(sheet "Data_Corrected") and applies the automated targeting corrections.
Run this whenever the underlying fiscal data is updated.

EDIT THE CONFIG BLOCK BELOW BEFORE RUNNING.

ENGINE CONTRACT -- do not change these or the R engine will not read the file:
  sheet name        : Data_Corrected
  country column    : `country`, ISO2  (NL, EL, FI, DK, BE, AT, DE, ...)
  targeting columns : <VAR>_corrected   -- NO "EUSILC_" prefix
  in-scope flag     : target_population_found (logical TRUE/FALSE)
  row_id            : unique, and DISJOINT across batches

WHAT IT DOES
  1. drops pre-2004 rows and the HBS_/LFS_/SES_/ECHP_/EU-SILC_ blocks
  2. per EU-SILC variable writes <VAR>_original and <VAR>_corrected
  3. corrections: boilerplate drops, unresolved-placeholder drops,
     vacuous-range drops, all-value enumeration drops, text->code mapping,
     HB110 "with children" -> 6,7,8,9,10, DB040 NUTS1 truncation,
     PL031/PL040A de-duplication
  4. writes correction_notes + n_corrections (full audit trail)
"""

import pandas as pd, numpy as np, re, collections

# ============================== CONFIG ==============================
CCS     = ['NLD', 'HEL', 'FIN', 'DNK', 'BEL', 'AUT']   # countries in THIS batch
SRC     = '/mnt/user-data/uploads/{}_1994_2024_Extended.xlsx'
ROW_ID0 = 100001          # starting row_id -- keep batches disjoint!
                          # original six occupy 1..6218
DEST    = '/mnt/user-data/outputs/Fiscal_Dataset_BATCH_MASTER.xlsx'
YEAR_MIN = 2004
ISO = {'NLD':'NL','HEL':'EL','FIN':'FI','DNK':'DK','BEL':'BE','AUT':'AT',
       'DEU':'DE','ESP':'ES','FRA':'FR','IRL':'IE','ITA':'IT','PRT':'PT'}
# ====================================================================

# ---------------------------------------------------------- load + purge
frames = []
for cc in CCS:
    d = pd.read_excel(SRC.format(cc), sheet_name='Data')
    frames.append(d[d.Year >= YEAR_MIN].copy())
raw = pd.concat(frames, ignore_index=True, sort=False)
raw = raw[[c for c in raw.columns
           if not str(c).startswith(('HBS_', 'LFS_', 'SES_', 'ECHP_', 'EU-SILC_'))]].copy()
EUS = [c for c in sorted(raw.columns) if c.startswith('EUSILC_') and raw[c].notna().any()]

# ---------------------------------------------------------- rule helpers
BOILER = re.compile(r'^\s*(not\s+blank|not\s+specified.*|not\s+applicable.*|not\s+restricted|'
                    r'not\s+age-restricted|no\s+restriction.*|none|n/?a|any|unspecified|'
                    r'varied|.*or\s+varied)\s*$', re.I)
UNRESOLVED  = re.compile(r'threshold|<=\s*X\b|>=\s*X\b|YYYY|current_year|_value\b', re.I)
VACUOUS_NUM = re.compile(r'^\s*(0\s*-\s*9{5,}(\.\d+)?|>=?\s*0(\.0+)?|>\s*0(\.0+)?)\s*$')

strip_gloss = lambda s: re.sub(r'\s*\([^)]*\)\s*', '', s).strip()
def norm_seps(s):
    s = re.sub(r'\s+or\s+', ',', s, flags=re.I)
    s = re.sub(r'\s+to\s+', '-', s, flags=re.I)
    return re.sub(r'\s*,\s*', ',', s.replace('|', ',')).strip()
norm_floats = lambda s: re.sub(r'\b(\d+)\.0+\b', r'\1', s)

def expand_range(s):
    m = re.fullmatch(r'(\d{1,2})-(\d{1,2})', s)
    if not m: return None
    a, b = int(m.group(1)), int(m.group(2))
    return [str(x) for x in range(a, b + 1)] if 0 <= a <= b <= 12 else None

PL031_TEXT = {r'self[- ]employ':'3,4', r'\bemployee':'1,2', r'unemploy':'5',
              r'retir|pension':'7', r'student|education':'6',
              r'disab|unable to work':'8', r'domestic|household task':'9'}
RB211_TEXT = {r'not employed|unemploy':'2', r'\bemploy':'1', r'retir|pension':'3',
              r'unable to work|disab':'4', r'student|education':'5'}
HB110_CHILD   = re.compile(r'depend\w*\s+child|with\s+child|child\w*\s+present', re.I)
HB110_NOCHILD = re.compile(r'without\s+child|no\s+child|childless|couples?\s+only', re.I)

def clean_value(var, val):
    """returns (corrected_value_or_nan, note_or_None)"""
    if pd.isna(val): return (np.nan, None)
    s = str(val).strip()
    if s == '': return (np.nan, None)
    if BOILER.match(s):
        return (np.nan, f'{var}: dropped boilerplate/placeholder ("{s[:40]}")')
    if UNRESOLVED.search(s) and not re.search(r'\d{3,}', s):
        return (np.nan, f'{var}: dropped unresolved placeholder ("{s[:40]}")')

    base = norm_floats(norm_seps(strip_gloss(s)))
    if VACUOUS_NUM.match(base):
        return (np.nan, f'{var}: dropped vacuous/non-restricting range ("{s[:40]}")')
    v = var.replace('EUSILC_', '')

    if v == 'HB110':
        if HB110_NOCHILD.search(s): return ('1,2,3,4,5', 'HB110: recoded "no children" -> 1,2,3,4,5')
        if HB110_CHILD.search(s):   return ('6,7,8,9,10', 'HB110: recoded "with dependent children" -> 6,7,8,9,10')
        rng = expand_range(base)
        if rng is not None:
            if set(rng) >= {str(i) for i in range(1, 9)}:
                return (np.nan, f'HB110: dropped all-values range ("{s[:30]}")')
            return (','.join(rng), f'HB110: expanded "{base}"')
        return (base, None) if re.fullmatch(r'[\d,]+', base) else \
               (np.nan, f'HB110: dropped unmappable text ("{s[:40]}")')

    if v in ('PL031', 'RB211'):
        if not re.search(r'\d', base):
            table = PL031_TEXT if v == 'PL031' else RB211_TEXT
            for pat, code in table.items():
                if re.search(pat, s, re.I):
                    return (code, f'{v}: mapped text "{s[:30]}" -> {code}')
            return (np.nan, f'{v}: dropped unmappable text ("{s[:40]}")')
        rng = expand_range(base)
        codes = rng if rng is not None else [x for x in base.split(',') if x]
        allc = {'1','2','3','4','5','6','7','8'} if v == 'PL031' else {'1','2','3','4','5','6','7'}
        if set(codes) >= allc:
            return (np.nan, f'{v}: dropped all-status enumeration ("{s[:30]}")')
        return (','.join(codes), f'{v}: expanded range "{base}"' if rng is not None else None)

    if v == 'DB040':
        out, notes = [], []
        for t in [t.strip() for t in base.split(',') if t.strip()]:
            if len(t) == 2:
                notes.append(f'DB040: dropped country-level code "{t}"')
            elif len(t) > 3:
                notes.append(f'DB040: truncated "{t}" -> "{t[:3]}" (EU-SILC releases NUTS1)')
                out.append(t[:3])
            else:
                out.append(t)
        out = sorted(set(out))
        if not out: return (np.nan, '; '.join(notes) or f'DB040: dropped ("{s[:30]}")')
        return (','.join(out), '; '.join(notes) or None)

    if v in ('RB080', 'RB081'):
        if not re.search(r'\d', base):
            return (np.nan, f'{v}: dropped non-numeric age spec ("{s[:40]}")')
        return (base, None)

    return (base if base != s else s, None)

# ---------------------------------------------------------- apply
corrected = {c: [] for c in EUS}
notes_all, ncorr = [], []
for _, row in raw.iterrows():
    rnotes, vals = [], {}
    for c in EUS:
        vals[c], note = clean_value(c, row[c])
        if note: rnotes.append(note)
    if pd.notna(vals.get('EUSILC_PL031', np.nan)) and pd.notna(vals.get('EUSILC_PL040A', np.nan)):
        vals['EUSILC_PL040A'] = np.nan
        rnotes.append('PL040A: dropped redundant duplicate of PL031 on same row')
    for c in EUS: corrected[c].append(vals[c])
    notes_all.append('; '.join(rnotes)); ncorr.append(len(rnotes))

out = raw.copy()
for c in EUS:
    out[c + '_original']  = raw[c]
    out[c + '_corrected'] = corrected[c]
out = out.drop(columns=EUS)
out['correction_notes'] = notes_all
out['n_corrections']    = ncorr
out.insert(0, 'row_id', range(ROW_ID0, ROW_ID0 + len(out)))
out.insert(2, 'country', out.Country.map(ISO))

# engine naming: <VAR>_corrected (strip the EUSILC_ prefix)
out = out.rename(columns={c: c.replace('EUSILC_', '', 1) for c in out.columns
                          if c.startswith('EUSILC_') and c.endswith(('_original', '_corrected'))})

with pd.ExcelWriter(DEST, engine='openpyxl') as w:
    out.to_excel(w, sheet_name='Data_Corrected', index=False)

# ---------------------------------------------------------- report
print(f"rows (>= {YEAR_MIN}): {len(out)}")
print(f"EU-SILC variables retained: {len(EUS)}")
print(f"corrections: {sum(ncorr)} on {int((np.array(ncorr) > 0).sum())} rows")
print(f"in-scope (target_population_found): {int(out.target_population_found.sum())}")
print(f"row_id range: {out.row_id.min()}-{out.row_id.max()}")
types = collections.Counter()
for n in notes_all:
    for p in filter(None, n.split('; ')):
        types[re.sub(r'\("[^"]*"\)', '', p).strip()] += 1
print("\ntop correction types:")
for k, v in types.most_common(12):
    print(f"  {v:5d}  {k[:88]}")
print(f"\nENGINE-READY master written: {DEST}")
