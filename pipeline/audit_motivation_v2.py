"""
audit_motivation_v2.py - integrity audit of the v2 columns.

Checks, for every country file, the master and the crosswalk:
  * original (v1) columns and rows are byte-for-byte unchanged vs the .bak copies
  * no duplicated headers; all v2 columns present and filled
  * internal consistency (label/code, pair, multi, exog flags, trigger windows)
  * year sheets carry the same v2 values as the Data sheet
  * crosswalk == country Data sheets; master == crosswalk on exact-key rows

    python audit_motivation_v2.py
"""
import pandas as pd, numpy as np, openpyxl, sys, glob, os, json
from motivation_v2 import MOTIVATION_V2_COLS as V2, TIMING_TAXONOMY, TRIGGERS
from run_motivation_v2 import ROOT as U
issues=[]; summary=[]
def iss(scope,msg,n=None,ex=None): issues.append(dict(scope=scope,issue=msg,n=n,example=ex))

def header_dups(path):
    wb=openpyxl.load_workbook(path,read_only=True); out={}
    for ws in wb.worksheets:
        h=[c for c in next(ws.iter_rows(min_row=1,max_row=1,values_only=True),()) if c is not None]
        d=[x for x in set(h) if h.count(x)>1]
        if d: out[ws.title]=d
    wb.close(); return out

def validity(df,scope):
    t=df.motivation_timing; p=df.motivation_category; s=df.motivation_category_2
    chk={
     'timing null': t.isna(),
     'timing invalid': t.notna()&~t.isin(list(TIMING_TAXONOMY)),
     'timing label mismatch': t.notna()&(df.motivation_timing_label!=t.map(lambda x: TIMING_TAXONOMY.get(int(x),('?',))[0] if pd.notna(x) else None)),
     'trigger invalid': ~df.motivation_trigger.isin(TRIGGERS),
     'secondary out of 1-7': s.notna()&~s.isin(range(1,8)),
     'secondary == primary': s.notna()&(s==p),
     'multi inconsistent': df.motivation_multi.astype(str).str.lower().map({'true':True,'false':False})!=s.notna(),
     'exog_cycle inconsistent': df.exog_cycle.astype(str).str.lower().map({'true':True,'false':False})!=(t!=1),
     'exog_distribution inconsistent': df.exog_distribution.astype(str).str.lower().map({'true':True,'false':False})!=((p!=3)&(s!=3)),
     'confidence out of 0-100': ~pd.to_numeric(df.motivation_v2_confidence,errors='coerce').between(0,100),
     'review null': df.motivation_v2_review.isna(),
     'rule secondary invalid': df.motivation_category_2_rule.notna()&~df.motivation_category_2_rule.isin(range(1,8)),
    }
    pair=[ (f'{min(a,b):.0f}+{max(a,b):.0f}' if pd.notna(b) else (f'{a:.0f}' if pd.notna(a) else '')) for a,b in zip(p,s)]
    chk['pair inconsistent']=df.motivation_pair.fillna('').astype(str).str.replace(r'\.0$','',regex=True)!=pd.Series(pair,index=df.index)
    # trigger windows after postfix
    y=df.Year
    chk['COVID trigger before 2020']=(df.motivation_trigger=='COVID_19')&(y<2020)
    chk['ENERGY trigger before 2021']=(df.motivation_trigger=='ENERGY_CRISIS')&(y<2021)
    chk['WAR trigger before 2022']=(df.motivation_trigger=='WAR_UKRAINE')&(y<2022)
    for k,m in chk.items():
        m=m.fillna(False)
        if m.any(): iss(scope,k,int(m.sum()),str(df.loc[m,'Measure'].iloc[0])[:80])

def same(a,b):
    a=pd.Series(a).reset_index(drop=True); b=pd.Series(b).reset_index(drop=True)
    na=(a.isna()&b.isna())
    an=pd.to_numeric(a.astype(object),errors='coerce').astype(float); bn=pd.to_numeric(b.astype(object),errors='coerce').astype(float)
    numeq=((an-bn).abs()<1e-9).fillna(False)
    streq=a.astype(object).map(lambda v: '' if v is None or (isinstance(v,float) and v!=v) else str(v))==b.astype(object).map(lambda v: '' if v is None or (isinstance(v,float) and v!=v) else str(v))
    return (na|numeq|streq).values

cw_parts=[]
for f in sorted(glob.glob(U+'/Excel Output/*_1994_2024_Extended.xlsx')):
    c=os.path.basename(f)[:3]
    new=pd.read_excel(f,sheet_name=None); old=pd.read_excel(f+'.bak',sheet_name=None)
    d=header_dups(f)
    if d: iss(c,'duplicate headers',None,json.dumps(d)[:120])
    if list(new)!=list(old): iss(c,'sheet list changed',None,str(set(new)^set(old)))
    data=new['Data']; cw_parts.append(data)
    miss=[x for x in V2 if x not in data]; 
    if miss: iss(c,'missing v2 columns in Data',len(miss),str(miss))
    validity(data,c+' Data')
    # per-sheet: original columns unchanged, rows unchanged, v2 filled, equal to Data
    dk=data.assign(_o=data.groupby(['Year','Measure']).cumcount())
    ysheets=0; ymiss=0; ydiff=0; changed=0; resynced=[]
    for sh,df in new.items():
        o=old[sh]
        oc=[x for x in o.columns if x in df.columns]
        if len(oc)!=len(o.columns): iss(c,f'original columns lost in {sh}',len(o.columns)-len(oc))
        # sheets rewritten from Data by sync_year_sheets.py are expected to differ
        # from the pre-v2 backup; they are checked against the Data sheet instead
        skip_orig=False
        if sh.isdigit() and os.path.exists(f+'.pre_sync.bak'):
            dy=data[data.Year.astype(str)==sh].reset_index(drop=True); dfr=df.reset_index(drop=True)
            differs=len(df)!=len(o) or any(not same(df[col],o[col]).all() for col in oc)
            if differs:
                cols=[x for x in dfr.columns if x in dy.columns]
                if len(dfr)==len(dy) and all(same(dfr[x],dy[x]).all() for x in cols):
                    resynced.append(sh); skip_orig=True
        if not skip_orig and len(df)!=len(o): iss(c,f'row count changed in sheet {sh}',len(df)-len(o))
        if not skip_orig and len(df)==len(o):
            for col in oc:
                if not same(df[col],o[col]).all(): changed+=1; iss(c,f'original column changed: {sh}.{col}',int((~same(df[col],o[col])).sum()))
        if sh in ('Data','Dictionary','Seed Validation') or 'Measure' not in df: continue
        ysheets+=1
        if 'motivation_timing' not in df: iss(c,f'no v2 in year sheet {sh}'); continue
        rows=df[df.Measure.notna()]
        ymiss+=int(rows.motivation_timing.isna().sum())
        if (rows.Year.astype(str)!=str(sh)).any(): iss(c,f'Year != sheet name in {sh}',int((rows.Year.astype(str)!=str(sh)).sum()))
        r=rows.assign(_o=rows.groupby(['Year','Measure']).cumcount()).merge(dk[['Year','Measure','_o']+V2],on=['Year','Measure','_o'],how='left',suffixes=('','_d'))
        for col in ['motivation_timing','motivation_category_2','motivation_trigger','motivation_v2_review']:
            ydiff+=int((~same(r[col],r[col+'_d'])).sum())
    if ymiss: iss(c,'year-sheet rows without v2',ymiss)
    if ydiff: iss(c,'year sheet v2 differs from Data',ydiff)
    summary.append(dict(country=c,measures=len(data),years=ysheets,v2_filled=int(data.motivation_timing.notna().sum()),
        cyclical=int((data.motivation_timing==1).sum()),structural=int((data.motivation_timing==2).sum()),neither=int((data.motivation_timing==3).sum()),
        noneco=int((data.motivation_timing==4).sum()),unclear=int((data.motivation_timing==9).sum()),secondary=int(data.motivation_category_2.notna().sum()),
        sec_lenient=int(data.motivation_category_2_rule.notna().sum()),review=int(data.motivation_v2_review.astype(str).str.lower().eq('true').sum()),
        original_cols_changed=changed, year_sheets_resynced=len(resynced)))

# crosswalk
cw=pd.read_csv(U+'/Cross-Country Files/motivation_v2_crosswalk.csv')
allc=pd.concat(cw_parts,ignore_index=True)
if len(cw)!=len(allc): iss('crosswalk','row count differs from country files',len(cw)-len(allc))
else:
    for col in ['Country','Year','Measure','motivation_timing','motivation_category_2','motivation_trigger','motivation_v2_review']:
        n=int((~same(cw[col],allc[col])).sum())
        if n: iss('crosswalk',f'{col} differs from country files',n)
validity(cw,'crosswalk')

# master
M=U+'/Cross-Country Files/Fiscal_Dataset_2004_2024_Extended_Corrected_12_countries.xlsx'
m=pd.read_excel(M); mo=pd.read_excel(M+'.bak')
d=header_dups(M)
if d: iss('master','duplicate headers',None,str(d))
if len(m)!=len(mo): iss('master','row count changed',len(m)-len(mo))
oc=list(mo.columns)
if list(m.columns[:len(oc)])!=oc: iss('master','original column order changed')
for col in oc:
    if col not in m: iss('master',f'original column lost {col}'); continue
    n=int((~same(m[col],mo[col])).sum())
    if n: iss('master',f'original column changed: {col}',n)
validity(m,'master')
k=['Country','Year','Measure']
x=m.merge(cw.drop_duplicates(k,keep=False)[k+['motivation_timing','motivation_trigger','motivation_category_2']],on=k,how='inner',suffixes=('','_cw'))
for col in ['motivation_timing','motivation_trigger','motivation_category_2']:
    n=int((~same(x[col],x[col+'_cw'])).sum())
    if n: iss('master',f'{col} differs from crosswalk (exact-key rows)',n)
S=pd.DataFrame(summary); I=pd.DataFrame(issues)
print(S.to_string(index=False)); print(); print(I.to_string(index=False) if len(I) else 'NO ISSUES')
print('\nmaster',m.shape,'bak',mo.shape,'v2 filled',m.motivation_timing.notna().sum(),'exact-key rows compared',len(x))
os.makedirs(os.path.join(U,'Motivation v2'),exist_ok=True); S.to_csv(os.path.join(U,'Motivation v2','audit_summary.csv'),index=False); I.to_csv(os.path.join(U,'Motivation v2','audit_issues.csv'),index=False)
