"""
Apply the multi-year impact correction to a workbook that is too large to send
through the Claude file bridge (the 40 MB AppendixTables_AFG.xlsx).

It reproduces exactly what was applied to the other files in this project:

  Defect 1 - double differencing.  Increments from the source table were entered
  into the pipeline's LEVELS field, so fiscal_narrative_pipeline.py differenced
  them a second time.  Fix: corrected t+k = cumulative sum of the columns through k.
  Applies to: DEU, ESP, PRT (all years) and ITA 2011-2013.

  Defect 2 - un-forward-filled tail.  Levels were entered correctly, but horizons
  beyond the source table's coverage were typed as 0 rather than left blank.  The
  pipeline forward-fills BLANKS, not zeros, so each row snapped back to zero one
  year past its source horizon.  Fix: carry the last non-zero level forward and
  re-difference.  Never touches Impact t or Impact t+1.
  Applies to: IRL, NLD, FRA and ITA (all years except 2011-2013).

  Rows reading (x, -x, 0, 0, 0, 0) are left alone.  AFG codes 43 of 44 such
  matched rows exactly that way, so they are genuine one-offs, not defects.

  AUT, BEL, DNK, FIN and HEL are not touched at all.

NOT COVERED BY THIS SCRIPT
  Three PRT rows carry a separate sign error (right magnitude, wrong sign against
  AFG): 2012 SAL reinstatement of the 13th/14th month (+1.369, AFG has -1.369),
  2014 SAL reinstatement of 20% of the wage reduction (+0.070 vs -0.070), and
  2014 OTSUB extinction of the CES (+0.561 vs -0.561).  Those were corrected by
  hand in PRT_1994_2024_corrected.xlsx and are not detectable from the numbers
  alone, so fix them manually here too if this workbook contains them.

"Impact t" is never modified, so annual net t0 and every Table A1 figure still hold.
The transformation is scale-free, so it is correct whether a row is in euro, lire,
escudos or punts.

USAGE
    python apply_impact_correction.py "Excel Input AFG\\AppendixTables_AFG.xlsx"

A timestamped backup is written next to the file before anything is changed.
Requires openpyxl (already installed in this project).
"""

import sys
import os
import shutil
import datetime
import numpy as np
import openpyxl

IMPACT = ["Impact t", "Impact t+1", "Impact t+2",
          "Impact t+3", "Impact t+4", "Impact t+5"]

DEFECT_1_COUNTRIES = {"DEU", "ESP", "PRT"}
ITA_DEFECT_1_YEARS = {2011, 2012, 2013}
DEFECT_2_COUNTRIES = {"IRL", "NLD", "FRA", "ITA"}
UNTOUCHED = {"AUT", "BEL", "DNK", "FIN", "HEL"}


def correct(values, country, year):
    """Return (corrected 6-vector, defect label) or (values, None) if nothing to do."""
    I = np.asarray(values, dtype=float)

    if country in UNTOUCHED:
        return I, None

    double_differenced = (
        country in DEFECT_1_COUNTRIES
        or (country == "ITA" and year in ITA_DEFECT_1_YEARS)
    )

    if double_differenced:                       # defect 1
        # Only rows carrying the signature: all six columns summing to exactly
        # zero.  Telescoping a differenced series gives d5, which is 0 for every
        # measure whose source table did not run past t+5.  Rows without the
        # signature were entered as genuine level paths and are already correct.
        if abs(I.sum()) > 1e-6:
            return I, None
        return np.cumsum(I), "1"

    if country not in DEFECT_2_COUNTRIES:
        return I, None

    L = np.cumsum(I)                             # defect 2
    nonzero = np.where(np.abs(L) > 1e-9)[0]
    if len(nonzero) == 0:
        return I, None
    j = nonzero[-1]
    if j == 5:                                   # nothing was zeroed at the end
        return I, None
    if j == 0:                                   # single-step: a genuine one-off
        return I, None
    L2 = L.copy()
    L2[j + 1:] = L[j]
    out = np.empty(6)
    out[0] = L2[0]
    out[1:] = np.diff(L2)
    return out, "2"


def header_map(ws):
    hdr = {}
    for c in range(1, ws.max_column + 1):
        v = ws.cell(1, c).value
        if isinstance(v, str):
            hdr[v.strip()] = c
    return hdr


def main(path):
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = f"{os.path.splitext(path)[0]}_backup_{stamp}.xlsx"
    shutil.copy2(path, backup)
    print(f"backup written: {backup}")

    wb = openpyxl.load_workbook(path)
    per_sheet = {}
    total = 0

    for ws in wb.worksheets:
        hdr = header_map(ws)
        if not all(k in hdr for k in ["Country", "Year"] + IMPACT):
            continue
        changed = 0
        for r in range(2, ws.max_row + 1):
            country = ws.cell(r, hdr["Country"]).value
            if not isinstance(country, str):
                continue
            country = country.strip().upper()
            try:
                year = int(ws.cell(r, hdr["Year"]).value)
            except (TypeError, ValueError):
                continue

            I = np.array([float(ws.cell(r, hdr[k]).value or 0) for k in IMPACT])
            new, defect = correct(I, country, year)
            if defect is None or np.allclose(new, I, atol=1e-9):
                continue

            for j, k in enumerate(IMPACT):
                if j == 0:                        # Impact t is never modified
                    continue
                if abs(new[j] - I[j]) <= 1e-9:    # keep original precision
                    continue
                ws.cell(r, hdr[k]).value = float(round(new[j], 4))
            changed += 1
        if changed:
            per_sheet[ws.title] = changed
            total += changed

    wb.save(path)
    print(f"\nrows changed per sheet:")
    for name, n in per_sheet.items():
        print(f"   {name}: {n}")
    print(f"\ntotal rows changed: {total}")
    print(f"saved in place: {path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1])
