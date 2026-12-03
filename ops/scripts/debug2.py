import pandas as pd
import numpy as np

processed_file = r"C:\Users\Lenovo\Desktop\Work\Coding\AI-Multi-Disaster-System\data_pipeline\processed\cyclones.csv"
df = pd.read_csv(processed_file, low_memory=False)
for col in ['LAT','LON','WMO_WIND','WMO_PRES']:
    df[col] = pd.to_numeric(df[col], errors='coerce')
df = df.dropna(subset=['LAT','LON','WMO_WIND','WMO_PRES','ISO_TIME','NAME'])
df['LON'] = df['LON'].apply(lambda x: x-360 if x>180 else x)
df = df[(df['LAT']>=-90)&(df['LAT']<=90)&(df['LON']>=-180)&(df['LON']<=180)]
df = df[(df['WMO_WIND']>=0)&(df['WMO_WIND']<=250)&(df['WMO_PRES']>=850)&(df['WMO_PRES']<=1050)]
df['ISO_TIME'] = pd.to_datetime(df['ISO_TIME'], errors='coerce')
df = df.dropna(subset=['ISO_TIME'])
df['YEAR'] = df['ISO_TIME'].dt.year
df['STORM_ID'] = df['NAME'].astype(str)+'_'+df['YEAR'].astype(str)

# Check storm sizes
sizes = df.groupby('STORM_ID').size()
print(f"Total unique STORM_IDs: {len(sizes)}")
print(f"Storm size distribution: min={sizes.min()} median={sizes.median():.0f} max={sizes.max()}")
print(f"Storms with >=5 rows: {(sizes>=5).sum()}")

# Show the problematic area - storms near LAT=-16, LON=140
mask = (df['LAT'].between(-25,-10)) & (df['LON'].between(130,155))
regional = df[mask]
print(f"\nStorms in Australia/Pacific region (LAT -25 to -10, LON 130-155): {regional['STORM_ID'].nunique()} storms, {len(regional)} rows")

# Show what a clean single storm looks like
sample_storm = df[df['STORM_ID']==sizes[sizes>=20].index[0]]
sample_storm = sample_storm.sort_values('ISO_TIME')
print(f"\nSample clean storm: {sizes[sizes>=20].index[0]}")
print(sample_storm[['ISO_TIME','LAT','LON','WMO_WIND','WMO_PRES']].head(8).to_string())

# Check: are predictions near the MEAN of all training data?
print(f"\nMean LAT: {df['LAT'].mean():.2f}  Mean LON: {df['LON'].mean():.2f}")
print(f"Std  LAT: {df['LAT'].std():.2f}   Std  LON: {df['LON'].std():.2f}")

# Check consecutive step sizes within clean storms
diffs = []
for _, group in df.groupby('STORM_ID'):
    if len(group) < 5: continue
    group = group.sort_values('ISO_TIME')
    lats = group['LAT'].values
    lons = group['LON'].values
    for i in range(1, len(lats)):
        dlat = abs(lats[i]-lats[i-1])
        dlon = abs(lons[i]-lons[i-1])
        diffs.append((dlat, dlon))

diffs = np.array(diffs)
print(f"\nTypical step between consecutive positions:")
print(f"  dLAT: mean={diffs[:,0].mean():.3f} median={np.median(diffs[:,0]):.3f} max={diffs[:,0].max():.3f}")
print(f"  dLON: mean={diffs[:,1].mean():.3f} median={np.median(diffs[:,1]):.3f} max={diffs[:,1].max():.3f}")
print(f"  Large jumps (dLON>5): {(diffs[:,1]>5).sum()} = {100*(diffs[:,1]>5).mean():.1f}% of steps")