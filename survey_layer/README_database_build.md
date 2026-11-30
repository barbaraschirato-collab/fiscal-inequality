# EU-SILC R loading pipeline

Loads all EU-SILC cross-sectional and longitudinal microdata (D/R/H/P
files) across your country sample and year range into two consolidated
`.rds` databases. Direct port of the MATLAB version -- same architecture,
same files, R idioms.

Only external dependency: **data.table** (`install.packages("data.table")`).

## Files

|File|Purpose|
|-|-|
|`eusilc\_config.R`|All paths, country list, year range, naming convention. Edit this first.|
|`eusilc\_build\_inventory.R`|Scans the expected folder tree, lists every file and whether it exists.|
|`eusilc\_read\_file.R`|Reads one CSV robustly (handles `"NA"` tokens and inconsistent quoting).|
|`eusilc\_stack\_union.R`|Stacks tables even when columns differ across years (schema drift).|
|`eusilc\_load\_register.R`|Loads + stacks every file for one register type (D, R, H, or P).|
|`build\_eusilc\_database.R`|Main driver: builds and saves both databases.|
|`eusilc\_to\_numeric.R`|Converts selected columns from character to numeric, on demand.|
|`eusilc\_build\_household.R`|Joins D + H into one household-year dataset.|
|`eusilc\_build\_person.R`|Joins R + P into one person-year dataset, with a `current\_member` flag from RB110.|
|`eusilc\_build\_merged.R`|Joins the person dataset onto the household dataset (via RB040=DB030) into one analysis-ready table.|
|`eusilc\_build\_views.R`|Convenience wrapper: builds household + person + merged in one call (needs all 4 raw tables in memory at once -- see the low-memory alternative below if that's too much).|
|`eusilc\_split\_master.R`|Splits the combined master .rds into one file per table, so later steps can load only what they need.|
|`eusilc\_build\_views\_lowmem.R`|Same result as `eusilc\_build\_views.R`, but loads/builds/saves/frees one pair of tables at a time -- use this if the all-at-once version runs out of memory.|
|`eusilc\_smoke\_test.R`|Validates the reader against your Italy public-use sample first.|
|`00\_load\_pipeline.R`|Convenience script: sources all the function files above.|

## How to run

1. **Edit `eusilc\_config.R`.** Worth double-checking:

   * `cfg$type\_prefix`: already set to `cross = "c"`, `long = "l"`,
matching `UDB\_lIT24D` for the longitudinal IT 2024 D-file.
   * `cfg$countries`: currently the 13-country PhD sample using Eurostat
codes (`AT BE DE DK EL ES FI FR IE IT NL PT SE`). Greece is `EL`,
not the ISO code `GR` -- check this against your actual folder name.
   * The root paths use forward slashes; R on Windows handles these
fine, but swap in your real paths either way.
2. **Load the functions and run the smoke test.** Open `00\_load\_pipeline.R`
and set `pipeline\_dir` at the top to the exact folder containing these
`.R` files (use forward slashes, e.g. `"C:/Users/you/.../EU\_SILC\_R"` --
backslashes in R strings are escape characters and will error on
anything like `\\Users`). Then:

```r
   source("C:/full/path/to/00\_load\_pipeline.R")

   # edit sample\_dir inside eusilc\_smoke\_test.R to point at your
   # Italy public-use sample files, then:
   source("C:/full/path/to/eusilc\_smoke\_test.R")
   ```

   This confirms the reader handles Eurostat's `"NA"` tokens and
inconsistent quoting correctly in your R environment, without
touching the real restricted-access data.

3. **Run the real build:**

   ```r
   cfg <- eusilc\_config()
   build\_eusilc\_database(cfg)
   ```

   This produces, in `cfg$output\_dir`:

   * `EU\_SILC\_CROSS\_master.rds` -- list with `D`, `R`, `H`, `P`, `file\_inventory`
   * `EU\_SILC\_LONG\_master.rds` -- same structure, longitudinal release
   * `file\_inventory\_cross.csv` / `file\_inventory\_long.csv` -- human-readable
audit of which country-year-register files were found vs. missing
4. **Load and use:**

   ```r
   cross <- readRDS(file.path(cfg$output\_dir, "EU\_SILC\_CROSS\_master.rds"))
   cross$D <- eusilc\_to\_numeric(cross$D, c("DB090", "DB062"))
   ```

   Every column starts as character (to make the schema-drift stacking
safe); convert whichever columns you need to numeric with
`eusilc\_to\_numeric()` before computing on them.

   ## Design notes

* **All-character read.** Every file is read with every column forced
to character, rather than letting type inference run file-by-file.
This avoids type clashes when stacking 21 years x 13 countries that
don't all have identical schemas (EU-SILC adds/drops variables across
waves), and never silently loses a value to a bad type guess.
* **Column-union stacking.** `data.table::rbindlist(..., fill = TRUE)`
fills any variable missing from a given table with NA rather than
erroring -- see `eusilc\_stack\_union.R`.
* **Per-file fault tolerance.** A single unreadable/missing file
produces a warning, not a crash; the inventory tells you exactly
what's missing.
* **Scale.** Across 13 countries and 21 years, person-level EU-SILC
files will land somewhere in the single- to low-double-digit millions
of rows. `data.table` handles that comfortably in memory on a normal
laptop -- no need for out-of-core tooling (`arrow`/`duckdb`) at this size.

  ## Derived views: household, person, and merged datasets

  On top of the four raw register tables, three derived datasets are
available, each built from the layer below it -- so you can always
drop back down to the raw tables if a derived view doesn't have what
you need:

  ```r
cfg   <- eusilc\_config()
cross <- readRDS(file.path(cfg$output\_dir, "EU\_SILC\_CROSS\_master.rds"))
views <- eusilc\_build\_views(cross)

views$household  # D + H, one row per household-year
views$person      # R + P, one row per person-year, with a current\_member flag
views$merged      # person joined onto household via RB040 = DB030

saveRDS(views, file.path(cfg$output\_dir, "EU\_SILC\_CROSS\_views.rds"))
```

  ### If that runs out of memory: the low-memory version

  The above needs all four raw tables (D, R, H, P) plus the three
derived ones in memory at the same time, which can be too much once
you're working with real country files rather than the Italy
public-use sample. `eusilc\_build\_views\_lowmem()` does the same thing
but one pair of tables at a time, freeing each pair before moving to
the next step:

  ```r
cfg <- eusilc\_config()

# one-time: split the combined master file into one file per table
eusilc\_split\_master(cfg, "cross")

# build household, person, and merged, one step at a time -- only
# ever holds two tables + their join result in memory at once
eusilc\_build\_views\_lowmem(cfg, "cross")
```

  This writes `EU\_SILC\_CROSS\_household.rds`, `EU\_SILC\_CROSS\_person.rds`,
and `EU\_SILC\_CROSS\_merged.rds` directly into `cfg$output\_dir`. Run the
same two calls with `"long"` for the longitudinal release -- ideally
in a fresh R session, so cross-sectional's memory isn't still sitting
around when you start on longitudinal.

  This follows the EU-SILC methodological guidelines (Annex 5: Register
files in EU-SILC) for the merge keys and a known edge case:

* **D+H** join on year/country/household ID (DB030 = HB030). D has
every sampled household; H only those with a usable interview, so
it's a left join with D as the base.
* **R+P** join on year/country/personal ID (RB030 = PB030). R has
everyone currently or formerly in the household; P only eligible
16+ respondents, so again a left join with R as the base.
* **Person+household** joins on RB040 = DB030 (NOT on RB030/personal
ID directly). RB030 is assigned once and stays fixed for a person
across waves even through a household split-off; RB040 is the
variable that's updated each wave to point at wherever the person
currently lives, so it's the correct key for attaching that year's
household variables to a person.
* **The double-counted mover.** When someone moves households mid-panel,
the guidelines describe them being recorded twice in the same R-file:
once for the household they left (RB110 = 5) and once for the one
they moved into (RB110 = 2). RB110's own value list splits 1-4 as
"current household members" vs. 5-6 as "not current," so
`eusilc\_build\_person()` flags this as `current\_member`, and
`eusilc\_build\_merged()` drops confirmed-FALSE rows by default before
merging (set `filter\_current\_members = FALSE` to keep everything,
e.g. if you're studying mobility/exits directly). Rows where RB110
itself is missing (it's only in use since 2005, so 2004 will be
entirely NA) are kept rather than dropped, so an early year with no
RB110 doesn't silently disappear.

