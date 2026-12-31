#!/usr/bin/env python3
"""สร้างตารางผล (tables/*.tex) และกราฟเปรียบเทียบ จาก CSV ของชุดข้อมูล round 1
usage: python3 gen_assets.py <โฟลเดอร์ csv ที่มีโฟลเดอร์ย่อยรายท่า>"""
import sys
from pathlib import Path
import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
C=Path(sys.argv[1]); O=Path(__file__).resolve().parent
SC=['walk05','walkdef','run15','run20','jump']
TH={'walk05':'เดิน 0.5 m/s','walkdef':'เดินปกติ','run15':'วิ่ง 1.5 m/s','run20':'วิ่ง 2.0 m/s','jump':'กระโดดขาเดียว'}
EN={'walk05':'Walk 0.5','walkdef':'Walk default','run15':'Run 1.5','run20':'Run 2.0','jump':'One-leg jump'}
PH={'idle_pre':'ยืนก่อนเริ่ม','start_transition':'เริ่มเคลื่อนที่','steady':'ความเร็วคงที่','stop_transition':'หยุด','idle_post':'ยืนหลังหยุด','clip':'ระหว่างท่า','tail':'หลังจบท่า','all_after_t0':'ทั้ง run'}
D=lambda s:C/s if (C/s).is_dir() else C
A={s:pd.read_csv(D(s)/f'summary_joints_{s}_across_seeds.csv') for s in SC}
Y={s:pd.read_csv(D(s)/f'summary_system_{s}.csv') for s in SC}
f=lambda x,d=0:f'{x+0:,.{d}f}'.replace('-0','0') if abs(x)<.5*10**-d else f'{x:,.{d}f}'.replace('-','$-$')
def jn(j):
    j=j.replace('_joint','')
    for a,b in(('left_','ซ้าย'),('right_','ขวา')):
        if j.startswith(a): return j[len(a):].replace('_',' ')+' '+b
    return j.replace('_',' ')
def cell(r,c,d=0,k=1): return f'{f(r[c+"_median"]*k,d)} ({f(r[c+"_max"]*k,d)})'
for _d in('tables','figures'): (O/_d).mkdir(exist_ok=True)
COL=[('tau_peak_Nm',0,1),('tau_sust_50ms_Nm',0,1),('tau_rms_Nm',1,1),('omega_max_rad_s',1,1),('P_pos_peak_W',0,1),('P_neg_peak_W',0,1),('time_ge_100%_s',0,1000)]
HEAD=(r'ข้อต่อ & {\scriptsize ctrlrange} & $|\tau|$ peak & $|\tau|$ 50 ms & $\tau$ RMS & $|\omega|$ max & $P^+$ peak & $P^-$ peak & ชนเพดาน \\'+'\n'
      r'& (N·m) & (N·m) & (N·m) & (N·m) & (rad/s) & (W) & (W) & (ms) \\')
KEY=[a+b+'_joint' for b in('hip_pitch','hip_roll','hip_yaw','knee','ankle_pitch') for a in('left_','right_')]
for s in SC:
    a=A[s][A[s].phase=='all_after_t0'].set_index('joint')
    row=lambda j:' & '.join([jn(j),f(a.loc[j].ctrlrange_Nm)]+[cell(a.loc[j],*c) for c in COL])+r' \\'
    (O/f'tables/key_{s}.tex').write_text('\\begin{tabular}{@{}lrrrrrrrr@{}}\n\\toprule\n'+HEAD+'\n\\midrule\n'+'\n'.join(map(row,KEY))+'\n\\bottomrule\n\\end{tabular}\n')
    (O/f'tables/full_{s}.tex').write_text('\\begin{tabular}{@{}lrrrrrrrr@{}}\n\\toprule\n'+HEAD+'\n\\midrule\n'+'\n'.join(map(row,a.index))+'\n\\bottomrule\n\\end{tabular}\n')
# ระดับทั้งตัว
SY=[('P_sys_pos_peak_W',0),('P_sys_neg_peak_W',0),('P_sys_neg_sust_50ms_W',0),('E_sys_pos_J',0),('E_sys_neg_J',0)]
L=[]
for s in SC:
    g=Y[s].groupby('phase'); md,mx=g.median(numeric_only=True),g.max(numeric_only=True)
    order=[p for p in PH if p in md.index and p not in('idle_pre','idle_post','tail')]
    if s=='jump': order=['all_after_t0']
    for i,ph in enumerate(order):
        L.append((r'\multirow{%d}{*}{%s}'%(len(order),TH[s]) if i==0 else '')+f' & {PH[ph]} & {f(md.loc[ph,"duration_s"],1)} & {f(md.loc[ph,"mean_speed_m_s"],2)} & '+' & '.join(f'{f(md.loc[ph,c],d)} ({f(mx.loc[ph,c],d)})' for c,d in SY)+r' \\')
    L.append(r'\midrule')
(O/'tables/system.tex').write_text('\\begin{tabular}{@{}llrrrrrrr@{}}\n\\toprule\nท่า & ช่วง & เวลา & ความเร็ว & $P_\\mathrm{sys}^+$ peak & $P_\\mathrm{sys}^-$ peak & $P_\\mathrm{sys}^-$ 50 ms & $E_\\mathrm{sys}^+$ & $E_\\mathrm{sys}^-$ \\\\\n & & (s) & (m/s) & (W) & (W) & (W) & (J) & (J) \\\\\n\\midrule\n'+'\n'.join(L[:-1])+'\n\\bottomrule\n\\end{tabular}\n')
# กราฟเปรียบเทียบ
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
CO=['#9ec5e8','#5b9bd5','#2a6fb0','#123f6d','#d9822b']
B=['hip_pitch','hip_roll','hip_yaw','knee','ankle_pitch','ankle_roll']
fig,ax=plt.subplots(figsize=(6.7,3.1))
for i,s in enumerate(SC):
    a=A[s][A[s].phase=='all_after_t0'].set_index('joint')
    for k,b in enumerate(B):
        r=max((a.loc[f'{x}_{b}_joint'] for x in('left','right')),key=lambda q:(q.tau_peak_Nm_max,q.tau_peak_Nm_median))
        m,M=(100*r[f'tau_peak_Nm_{z}']/r.ctrlrange_Nm for z in('median','max'))
        ax.bar(k+(i-2)*.16,m,.15,color=CO[i],label=EN[s] if k==0 else None); ax.plot([k+(i-2)*.16]*2,[m,M],color='#222',lw=1)
ax.axhline(100,color='#222',lw=.8,ls='--'); ax.text(5.45,101.5,'MJCF ctrlrange',ha='right',fontsize=8)
ax.set_xticks(range(6),[b.replace('_',' ') for b in B]); ax.set_ylabel('Peak |torque| (% of ctrlrange)'); ax.set_ylim(0,112)
ax.legend(ncol=5,fontsize=7.5,frameon=False,loc='lower center',bbox_to_anchor=(.5,1.0),columnspacing=1,handlelength=1.2)
fig.tight_layout(); fig.savefig(O/'figures/cmp_torque.pdf'); plt.close(fig)
fig,ax=plt.subplots(figsize=(6.7,2.9)); W=[('P_sys_neg_peak_W','0.1'),('P_sys_neg_sust_10ms_W','10'),('P_sys_neg_sust_50ms_W','50'),('P_sys_neg_sust_100ms_W','100'),('P_sys_neg_sust_500ms_W','500')]
for i,s in enumerate(SC):
    y=Y[s][Y[s].phase=='all_after_t0']; m=[y[c].median() for c,_ in W]; M=[y[c].max() for c,_ in W]
    ax.errorbar([k+(i-2)*.05 for k in range(5)],m,yerr=[[0]*5,[b-a for a,b in zip(m,M)]],color=CO[i],marker='o',ms=4,lw=1.6,elinewidth=1,capsize=2,label=EN[s])
ax.set_xticks(range(5),[w for _,w in W]); ax.set_xlabel('Averaging window (ms); 0.1 = single physics step'); ax.set_ylabel(r'Net returned power $P_{sys}^-$ (W)'); ax.set_ylim(0); ax.grid(axis='y',alpha=.3)
ax.legend(fontsize=8,frameon=False); fig.tight_layout(); fig.savefig(O/'figures/cmp_psys.pdf'); plt.close(fig)
print('ok')
