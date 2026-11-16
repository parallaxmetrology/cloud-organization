"""MET1 (PROTOCOL_MET.json): fetch MERRA-2 SLV (hourly) and Np 700 hPa (3-hourly) box cut-outs for every UTC day
needed to cover the Terra pass +-3 h of every P1 pair (2007-2017, then untouched years). Re-run to resume."""
import sys, time, pandas as pd
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, 'scripts'); import merra2 as M
from passtime import pass_utc

if __name__ == '__main__':
    jobs = []
    for f in ('out/p1_outcome.csv', 'out/p1_outcome_r1.csv'):
        seen = set()
        for d, r in pd.read_csv(f)[['date', 'region']].drop_duplicates().itertuples(index=False):
            for day in M.days_needed(pass_utc(d, r)):
                if (r, day) not in seen: seen.add((r, day)); jobs += [(p, r, day) for p in ('slv', 'np')]
    print('requests', len(jobs), flush=True)
    res = []
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 12) as ex:
        for i, s in enumerate(ex.map(lambda j: M.fetch(*j), jobs)):
            res.append(s.split(':')[0])
            if s.startswith('fail'): print('FAIL', jobs[i], s, flush=True)
            if i % 500 == 0: print(i, pd.Series(res).value_counts().to_dict(), time.strftime('%H:%M'), flush=True)
    print('done', pd.Series(res).value_counts().to_dict(), flush=True)
