import pandas as pd

def run_raw_audit(flights_path: str, airlines_path: str, airports_path: str) -> dict:
    """Audits raw CSV schemas, row counts, numeric airport codes, HHMM edge cases, and nulls."""
    airlines = pd.read_csv(airlines_path)
    airports = pd.read_csv(airports_path)
    flights = pd.read_csv(flights_path, low_memory=False)

    total_rows = len(flights)
    cancelled_cnt = int((flights['CANCELLED'] == 1).sum())
    diverted_cnt = int((flights['DIVERTED'] == 1).sum())
    completed_normal_cnt = int(((flights['CANCELLED'] == 0) & (flights['DIVERTED'] == 0)).sum())

    orig_str = flights['ORIGIN_AIRPORT'].astype(str).str.strip()
    dest_str = flights['DESTINATION_AIRPORT'].astype(str).str.strip()
    non_iata_orig = int((~orig_str.str.match(r'^[A-Z]{3}$')).sum())
    non_iata_dest = int((~dest_str.str.match(r'^[A-Z]{3}$')).sum())

    sched_dep_2400 = int((flights['SCHEDULED_DEPARTURE'] == 2400).sum())
    arr_time_2400 = int((flights['ARRIVAL_TIME'] == 2400).sum())

    delayed_mask = flights['ARRIVAL_DELAY'] >= 15
    delayed_cnt = int(delayed_mask.sum())
    delayed_missing_cause = int(flights.loc[delayed_mask, 'AIRLINE_DELAY'].isna().sum())

    dup_keys = ['YEAR', 'MONTH', 'DAY', 'AIRLINE', 'FLIGHT_NUMBER', 'ORIGIN_AIRPORT', 'SCHEDULED_DEPARTURE']
    exact_dups = int(flights.duplicated(subset=dup_keys).sum())

    return {
        'total_raw_rows': total_rows,
        'airlines_rows': len(airlines),
        'airports_rows': len(airports),
        'completed_normal_rows': completed_normal_cnt,
        'cancelled_rows': cancelled_cnt,
        'diverted_rows': diverted_cnt,
        'partition_check_ok': (cancelled_cnt + diverted_cnt + completed_normal_cnt) == total_rows,
        'non_iata_origin_rows': non_iata_orig,
        'non_iata_dest_rows': non_iata_dest,
        'sched_dep_2400': sched_dep_2400,
        'arr_time_2400': arr_time_2400,
        'delayed_flights_count': delayed_cnt,
        'delayed_missing_cause_rows': delayed_missing_cause,
        'exact_duplicate_rows': exact_dups
    }
