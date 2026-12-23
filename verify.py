"""Check the packaged evidence, or compare regenerated CSVs to the study records."""
from pathlib import Path
import argparse, csv, hashlib, math
import numpy as np
from direct import benchmark, waves, db, phase, test, M
from nested import scan
from geometry import getdata

ROOT=Path(__file__).resolve().parent
REF=ROOT/'results'

def rows(name,base=REF,**where):
    with (base/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return [r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in where.items())]

def total(data,col):
    return sum(int(row[col]) for row in data)

def check_paper():
    for method,h in [('neural',57675),('derivative',52350),('moment',73142),('fusion',65591),('peak32',74998)]:
        assert total(rows('overall',method=method,k=8),'hits')==h
        assert total(rows('conditions',method=method,k=8),'hits')==h
    for group,hit,cert in [('direct',74998,74997),('fresh_certificate',75000,74999)]:
        data=rows(group,Q=32)
        assert total(data,'hits')==hit and total(data,'cert')==cert
        assert total(data,'n')==75000
    assert len(rows('exceptions'))==3
    assert total(rows('fresh_network',method='main_fused'),'hits')==65484
    assert total(rows('fresh_analytic',method='moment'),'hits')==73144
    assert total(rows('transfer_lists',method='comb_mapped'),'hits')==65591
    assert total(rows('transfer_lists',method='comb_unmapped'),'hits')==12144
    assert total(rows('transfer_lists',method='CSM8'),'hits')==4645
    t=rows('transfer')
    assert len(t)==261 and sum(r['J_eff']=='128' and r['M_eff']=='640' for r in t)==116
    assert max(float(r[k]) for r in t for k in ('coarse_error','full_error'))<6.3e-12
    for case,h,c in [('low8',4096,4096),('comb9',4096,4096),('sparse8',255,0)]:
        trial=rows('geometry',allocation=case,Q=32,K=8)
        assert total(trial,'optimal')==h and total(trial,'cert')==c
    assert max(float(d['max_error']) for d in rows('nested'))<1e-9
    for case in ('archive','fresh'):
        assert total(rows('nested',allocation=case),'n')==75000
    print('Archived, fresh, transfer and allocation totals agree.')
    for comp in ['neural','derivative','moment','peak32']:
        data=rows('fresh_paired',competitor=comp)
        assert len(data)==5 and sum(total(data,k) for k in ['lower_fusion','higher_fusion','tied'])==75000
        # Two-sided t interval for the five paired seed differences (df=4).
        for k in ['delta_hit_pp','delta_regret']:
            x=np.array([float(r[k]) for r in data])
            e=2.7764451051977987*x.std(ddof=1)/math.sqrt(len(x))
            print('%-11s %-13s %11.7f [%11.7f, %11.7f]'%(comp,k,x.mean(),x.mean()-e,x.mean()+e))
    for name in ['main','Full','NoCircular','NoAFDM','OneStep','NoMHA']:
        for seed in range(8192,8197):
            with np.load(ROOT/'weights'/f'{name}_{seed}.npz',allow_pickle=False) as f:
                assert f['x_mean'].size==83 and f['c2_grid'].size==128
                assert all(np.isfinite(f[key]).all() for key in f.files)
    print('All 30 numerical states can be loaded without pickle.')

def quick_simulation():
    x=benchmark(8195)[[756,757,758]]
    a=x[:,None,:]*phase[:,:8]
    den=(abs(x)**2).sum(1)
    y=db((abs(waves(a,M))**2).max(2),den)
    p=db((abs(waves(a,32))**2).max(2),den)
    v=test(p,y,8)
    assert int(v[0,4])==9 and not v[0,0] and not v[0,1]
    np.testing.assert_allclose(v[0,2],.0039922152632208,atol=1.e-11,rtol=0)
    print('Reproduced the ninth-candidate miss of seed 8195, row 756.')
    for tones,d in [(np.arange(8),7),(np.arange(8)*9,7),(np.array([0,1,4,11,22,34,49,63]),63)]:
        u=getdata()[:8,:8]
        _,z,_,cost=scan(u,tones,d)
        y=db((abs(waves(u[:,None,:]*phase[:,tones],M,tones))**2).max(2),(abs(u)**2).sum(1))
        np.testing.assert_allclose(z,y.min(1),atol=1.e-9,rtol=0)
        assert max(cost)<=128*640
    print('Nested search agrees with the three exhaustive checks.')

def compare(base):
    # Full-archive error logs depend on the historical reference arrays.
    # Timing varies by machine. Float32 neural scores near ties can vary by backend.
    ignore={'speed','timing','full_audit'}
    for f in sorted(REF.glob('*.csv')):
        name=f.stem
        if name in ignore:
            continue
        left,right=rows(name),rows(name,base)
        assert len(left)==len(right),(name,len(left),len(right))
        for i,(a,b) in enumerate(zip(left,right)):
            if name=='audit':
                a.pop('max_rebuild_error')
            assert a.keys()==b.keys(),(name,i)
            for k in a:
                if a[k]==b[k]:
                    continue
                tol=2e-5 if name=='network_audit' and k=='max_abs_score' else 1.e-9
                try: ok=abs(float(a[k])-float(b[k]))<=tol
                except ValueError: ok=False
                if not ok:
                    raise ValueError((name,i,k,a[k],b[k]))
        print('Checked',name)

def integrity():
    for line in (ROOT/'SHA256SUMS').read_text(encoding='utf8').splitlines():
        expected,name=line.split('  ',1)
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected,name
    print('File checksums agree.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--compare',type=Path,help='Regenerated CSV directory')
    p.add_argument('--integrity',action='store_true',help='Check an unmodified download')
    opts=p.parse_args()
    if opts.integrity:
        integrity()
    check_paper()
    quick_simulation()
    if opts.compare:
        compare(opts.compare)
