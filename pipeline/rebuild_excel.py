"""
rebuild_excel.py
─────────────────────────────────────────────────────────────────────────────
Rebuilds the Excel output from existing checkpoint JSON files.
No API calls — reads only from disk.

Usage:
  python rebuild_excel.py                          # FRA 1994-2024
  python rebuild_excel.py --country FRA --years 2010 2011 2012
  python rebuild_excel.py --country ITA --years 2013 2014
─────────────────────────────────────────────────────────────────────────────
"""

import argparse
from output import export_to_excel, print_quality_report
from loaders import load_example_sheet, example_as_seed
from validation import validate_against_seed, print_seed_validation_report
import time

def rebuild(country: str, years: list[str]):
    print(f"\nRebuilding Excel for {country} {' + '.join(years)} from checkpoints...\n")

    from output import load_latest_checkpoint, OUTPUT_DIR

    results_by_year    = {}
    validation_by_year = {}

    for year in sorted(years):
        results, n = load_latest_checkpoint(country, year)
        if not results:
            print(f"  WARNING: no checkpoint found for {country} {year} — skipping.")
            continue
        results_by_year[year] = results

        # Re-run seed validation (fast, no API)
        example_df, _ = load_example_sheet(country=country, year=year)
        from loaders import example_as_seed
        seed_data = example_as_seed(example_df)
        val_report = validate_against_seed(results, seed_data)
        validation_by_year[year] = val_report
        print(f"  {country} {year}: {n} measures loaded.")

    if not results_by_year:
        print("No data found. Have you run the pipeline yet?")
        return

    print(f"\nExporting Excel...")
    output_path = export_to_excel(
        results_by_year=results_by_year,
        country=country,
        validation_by_year=validation_by_year,
    )
    print(f"\nDone: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rebuild Excel from checkpoints")
    parser.add_argument("--country", default="FRA")
    parser.add_argument("--years", nargs="+",
                        default=[str(y) for y in range(1994, 2025)])
    args = parser.parse_args()
    rebuild(country=args.country, years=args.years)
