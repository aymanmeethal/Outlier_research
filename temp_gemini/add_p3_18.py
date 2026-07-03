import json, warnings, sys
from pathlib import Path
sys.path.insert(0, '.'); warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from pipeline3_hnsw_sparse_hdbscan import HnswSparseHdbscanAutoGlosh

REPO = Path('/sessions/laughing-ecstatic-ptolemy/mnt/outlier_detection_final/paper1_repo/paper1_repo')
DS = REPO / 'datasets'
TAB = {'MVTec':('CV_by_ViT','MVTec-AD_zipper'),'HEPATITIS':('Classical','15_Hepatitis'),
       'LETTER':('Classical','20_letter'),'PIMA':('Classical','29_Pima'),'STAMPS':('Classical','37_Stamps'),
       'VERTEBRAL':('Classical','39_vertebral'),'VOWELS':('Classical','40_vowels'),'WDBC':('Classical','43_WDBC'),
       'WINE':('Classical','45_wine'),'WPBC':('Classical','46_WPBC'),'YEAST':('Classical','47_yeast'),
       'BREASTW':('Classical','4_breastw'),'CARDIO':('Classical','6_cardio'),'CARDIOGRAPHY':('Classical','7_Cardiotocography'),
       '20news':('NLP_by_BERT','20news_3')}
SYN = {'Anisotropic':{'G':'global/anisotropic_1.csv','C':'clumps/anisotropic_1.csv','L':'local/anisotropic_8.csv'},
       'Banana':{'G':'global/banana_1.csv','C':'clumps/banana_1.csv','L':'local/banana_4.csv'},
       'Circular':{'G':'global/circular_1.csv','C':'clumps/circular_1.csv','L':'local/circular_7.csv'}}

def tab_path(grp,d,v):
    if v=='M': return DS/'real'/grp/d/(d+'_test.csv')
    sub={'G':'global','C':'cluster','L':'local'}[v]
    return DS/'semi-synthetic'/sub/grp/d/'test.csv'

def load(p):
    df=pd.read_csv(p)
    if str(df.columns[0]).startswith('Unnamed') or df.columns[0]=='': df=df.drop(columns=df.columns[0])
    return df.iloc[:,:-1].values.astype(np.float64), df.iloc[:,-1].values.astype(int)

def pn(s,y):
    no=int(y.sum()); return float(y[np.argsort(s)[-no:]].sum()/no) if no else 0.0

P3=HnswSparseHdbscanAutoGlosh()
R=json.loads(open('pipeline_results.json',encoding='utf-8').read().split(chr(0))[0])

def add(name, X, y):
    r=P3.run(X)
    R[name][v]['p3']={'lam':r['lam'],'pn':round(pn(r['scores'],y),4),'time':round(r['time'],5)}

for name,(grp,d) in TAB.items():
    for v in ['G','C','L','M']:
        X,y=load(tab_path(grp,d,v)); add(name,X,y)
    print(' ',name,'done',flush=True)
for name,paths in SYN.items():
    for v in ['G','C','L']:
        X,y=load(DS/'synthetic'/paths[v]); add(name,X,y)
    print(' ',name,'done',flush=True)
json.dump(R,open('pipeline_results.json','w',encoding='utf-8'),indent=2)
print('merged p3 into pipeline_results.json')
