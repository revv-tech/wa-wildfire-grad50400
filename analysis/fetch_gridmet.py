import os, sys, urllib.request, shutil, calendar, traceback
import numpy as np
from netCDF4 import Dataset

VENV_OK=True
OUT='/Users/revvro/Git/ProjectCheckpoint1/data/gridmet'
TMP='/private/tmp/claude-501/-Users-revvro-Git-ProjectCheckpoint1/ccb63163-2a9d-4c72-b9af-8e1c7abce7d1/scratchpad/tmp_nc'
os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)
N,S,W,E = 49.10, 45.48, -124.85, -116.80
VARS=['erc','bi','fm100','fm1000','vpd','tmmx','rmin','vs','pr']
YEARS=list(range(2026,2007,-1))   # full span 2008-2026, newest first

def valid(path, year):
    import datetime as _dt
    exp = 366 if calendar.isleap(year) else 365
    today = _dt.date.today()
    partial = (year == today.year)
    try:
        with Dataset(path) as nc:
            nd = len(nc.dimensions['day'])
            if partial:
                if nd < 300: return False          # need the whole fire season at least
            elif nd != exp: return False
            if not np.isfinite(nc['lat'][:]).all(): return False
            if float(np.ptp(nc['lat'][:]))<1.0: return False
            if float(np.ptp(nc['day'][:]))<300: return False
        return True
    except Exception:
        return False

def do(v, y):
    dst=f'{OUT}/{v}_{y}.nc'
    if valid(dst,y): print(f'skip  {v}_{y}', flush=True); return
    url=f'https://www.northwestknowledge.net/metdata/data/{v}_{y}.nc'
    tmp=f'{TMP}/{v}_{y}.full.nc'
    for a in range(3):
        try:
            with urllib.request.urlopen(url, timeout=1800) as r, open(tmp,'wb') as f:
                shutil.copyfileobj(r, f, 1<<20)
            break
        except Exception as e:
            print(f'  dl retry {a+1} {v}_{y}: {e}', flush=True)
            if a==2: print(f'FAIL-DL {v}_{y}', flush=True); return
    try:
        with Dataset(tmp) as src:
            lat=src['lat'][:]; lon=src['lon'][:]
            ri=np.where((lat<=N)&(lat>=S))[0]; ci=np.where((lon>=W)&(lon<=E))[0]
            r0,r1=ri.min(),ri.max()+1; c0,c1=ci.min(),ci.max()+1
            name=[k for k in src.variables if src.variables[k].ndim==3][0]
            with Dataset(dst,'w',format='NETCDF4') as o:
                o.createDimension('day',len(src.dimensions['day']))
                o.createDimension('lat',r1-r0); o.createDimension('lon',c1-c0)
                for k,dims in (('day',('day',)),('lat',('lat',)),('lon',('lon',))):
                    var=o.createVariable(k,'f8',dims)
                    var[:] = src[k][r0:r1] if k=='lat' else (src[k][c0:c1] if k=='lon' else src[k][:])
                    for at in src[k].ncattrs():
                        if at.startswith('_'): continue
                        var.setncattr(at, src[k].getncattr(at))
                ov=o.createVariable(name,'f4',('day','lat','lon'),zlib=True,complevel=4,
                                    fill_value=np.float32(np.nan))
                CH=61
                for t0 in range(0,len(src.dimensions['day']),CH):
                    ov[t0:t0+CH,:,:]=src[name][t0:t0+CH, r0:r1, c0:c1]
                for at in src[name].ncattrs():
                    if at in ('_FillValue','missing_value','scale_factor','add_offset'): continue
                    ov.setncattr(at, src[name].getncattr(at))   # setattr() collides with reserved names like 'dimensions'
                o.setncattr('subset_of',url); o.setncattr('subset_bbox',f'N{N} S{S} W{W} E{E}')
                o.setncattr('note','clipped from authoritative gridMET CONUS file; NCSS subset service returned corrupt coords/values')
        ok=valid(dst,y)
        with Dataset(dst) as c: mx=float(np.nanmax(c[name][:]))
        print(f'{"ok   " if ok else "BAD  "} {v}_{y}  {os.path.getsize(dst)/1048576:.1f}MB  max={mx:.1f}', flush=True)
    except Exception:
        print(f'FAIL-CLIP {v}_{y}', flush=True); traceback.print_exc()
    finally:
        if os.path.exists(tmp): os.remove(tmp)

def _w(t):
    v,y=t
    try: do(v,y)
    except Exception: print(f'FAIL {v}_{y}', flush=True); traceback.print_exc()

if __name__=='__main__':
    import multiprocessing as mp
    tasks=[(v,y) for y in YEARS for v in VARS]
    # separate processes: each writes its own file, avoids HDF5 thread issues
    with mp.Pool(4) as pool:
        for _ in pool.imap_unordered(_w, tasks): pass
    print('=== ALL DONE ===', flush=True)
