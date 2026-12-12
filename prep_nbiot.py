"""Convert the Oslo/Rome NB-IoT drive-test spreadsheets (De Nardis et al., Zenodo 7674299) into one compact CSV:
for every measurement instant and carrier (EARFCN, one per operator band), the strongest cell's NRSRP and NSINR.
Usage: python prep_nbiot.py <data_dir>      (expects <data_dir>/NB-IoT_dataset/{Oslo,Rome}/NB-IoT_coverage_C*.xlsx)
"""
import os, sys, glob
import numpy as np
import pandas as pd

d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
rows = []
for f in sorted(glob.glob(os.path.join(d, 'NB-IoT_dataset', '*', 'NB-IoT_coverage_C*.xlsx'))):
    if os.path.basename(f).startswith('~$'):
        continue
    city = os.path.basename(os.path.dirname(f)); camp = os.path.basename(f).split('_C')[-1].split('.')[0]
    df = pd.read_excel(f)
    df['rsrp'] = df[['NRSRP-Tx0', 'NRSRP-Tx1']].max(axis=1)
    df['sinr'] = df[['NSINR-Tx0', 'NSINR-Tx1']].max(axis=1)
    df['t'] = pd.to_datetime(df['Date'] + ' ' + df['Time'].astype(str), format='%d.%m.%Y %H:%M:%S.%f', errors='coerce')
    df = df.dropna(subset=['rsrp', 'Latitude', 'Longitude', 't'])
    df['ts'] = df['t'].dt.floor('1s')
    i = df.groupby(['EARFCN', 'ts'])['rsrp'].idxmax()
    g = df.loc[i, ['EARFCN', 'ts', 'Latitude', 'Longitude', 'Speed', 'NPCI', 'rsrp', 'sinr']]
    g.insert(0, 'campaign', camp); g.insert(0, 'city', city)
    rows.append(g)
    print(city, camp, len(df), '->', len(g), flush=True)
out = pd.concat(rows).sort_values(['city', 'campaign', 'EARFCN', 'ts'])
out.to_csv(os.path.join(d, 'nbiot_serving.csv'), index=False)
print('rows', len(out), 'carriers', out.groupby(['city', 'EARFCN']).size().to_dict())
