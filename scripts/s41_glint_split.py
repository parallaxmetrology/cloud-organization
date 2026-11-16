"""POST HOC: SK2c window-median kernel gain on D_cancel (ridge, LOYO) within glint subsets. Printed to out/s41_log.txt."""
import sys,numpy as np,warnings;warnings.filterwarnings('ignore');sys.path.insert(0,'scripts')
import s36_seek as S
EX=['cimg','cfm','cimg_x_cfm','cimg_var','cfm_var','mcommon_frac','glint25','glint40']
for m in ['r1','n1','orig']:
    gm,X=S.scenes(m);X=X[X.sat_aqua==0].reset_index(drop=True);X['D_cancel']=2*np.minimum(X.FP,X.FN)
    for lab,sub in [('all',X),('glint25 area 0',X[X.glint25==0]),('glint25 area >0',X[X.glint25>0]),('glint40 area <0.1',X[X.glint40<0.1])]:
        sub=sub.reset_index(drop=True);y,yr=sub.D_cancel.values,sub.year.values;Cs=gm['B']+EX
        p0=S._oof(sub[Cs].values,y,yr,S.ridge);p1=S._oof(sub[Cs+gm['K']].values,y,yr,S.ridge)
        print(m,lab,len(sub),round(S._r2(y,p1)-S._r2(y,p0),4),flush=True)
