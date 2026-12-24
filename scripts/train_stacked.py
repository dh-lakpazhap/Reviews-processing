"""Stack train-only base predictions and review-text style features.

The second stage is trained on an internal subset of train not used to fit
the base classifiers. Validation is used for model/offset selection only.
"""
import sys,time,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import HistGradientBoostingClassifier
from scripts.ml_common import load_clean,split,overlap_counts,metrics,sha256
from advanced_model import CLASSES,StackedSentiment
from scipy.special import logsumexp

def optimize(scores,y):
    idx=np.searchsorted(CLASSES,y); support=np.bincount(idx,minlength=3)
    best=None
    def sweep(aa,bb):
        nonlocal best
        for a in aa:
            for b in bb:
                pred=(scores+np.array([0,a,b])).argmax(axis=1)
                cm=np.bincount(3*idx+pred,minlength=9).reshape(3,3)
                f=float((2*cm.diagonal()/np.maximum(support+cm.sum(axis=0),1)).mean())
                r=float(cm[0,0]/support[0]); n=float(cm[1,1]/support[1])
                if r>=.85 and (best is None or f>best[0]):best=(f,r,n,float(a),float(b))
    sweep(np.arange(-1,4.01,.15),np.arange(-.8,1.31,.15))
    if best:
        a,b=best[3:];sweep(np.arange(a-.15,a+.151,.025),np.arange(b-.15,b+.151,.025))
    return best

def main():
    out=ROOT/"stacked_results";out.mkdir(exist_ok=True)
    data,path=load_clean(ROOT);t,v,te=split(data)
    vectorizer=joblib.load(ROOT/"advanced_results/vectorizer.joblib")
    X=vectorizer.transform(t.content).tocsr(); V=vectorizer.transform(v.content).tocsr()
    w=len(vectorizer.transformer_list[0][1].vocabulary_)
    y=t.sentiment.to_numpy(); yv=v.sentiment.to_numpy()
    a,b=train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=117)
    print("base train / meta train",len(a),len(b),flush=True)
    specs=[
        ("word-svm",LinearSVC(C=.5,dual="auto",random_state=42),"word","svm",y),
        ("char-svm",LinearSVC(C=.5,dual="auto",random_state=42),"char","svm",y),
        ("weighted-svm",LinearSVC(C=.5,class_weight={"negative":1,"neutral":3,"positive":1},dual="auto",random_state=42),"all","svm",y),
        ("ordinal",LogisticRegression(C=2,max_iter=200,solver="lbfgs",random_state=42),"all","ordinal",t.score.to_numpy())
    ]
    models=[]
    for name,m,part,mode,labels in specs:
        st=time.time()
        x=X[a,:w] if part=="word" else X[a,w:] if part=="char" else X[a]
        m.fit(x,labels[a]);models.append((m,part,mode));print(name,round(time.time()-st,1),flush=True)
    stack=StackedSentiment(vectorizer,models,w,None,[0,0,0])
    F=stack.meta_features(X[b],t.content.iloc[b].tolist()); G=stack.meta_features(V,v.content.tolist())
    log=[]
    for name,head in [
        ("meta-LR",LogisticRegression(C=1,max_iter=300,random_state=42)),
        ("meta-HGB-d3",HistGradientBoostingClassifier(max_iter=130,max_leaf_nodes=8,l2_regularization=1.5,learning_rate=.07,random_state=42)),
        ("meta-HGB-d5",HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=24,l2_regularization=4,learning_rate=.06,random_state=42)),
    ]:
        st=time.time(); head.fit(F,y[b]);s=np.log(np.maximum(head.predict_proba(G),1e-12))
        best=optimize(s,yv);log.append({"name":name,"result":best})
        print(name,best,round(time.time()-st,1),flush=True)
        cand=StackedSentiment(vectorizer,models,w,head,[0,*best[3:]])
        joblib.dump(cand,out/(name+".joblib"),compress=3);np.save(out/(name+".npy"),s)
    log.sort(key=lambda i:i["result"][0],reverse=True)
    (out/"validation_results.json").write_text(json.dumps({"method":"Base models fitted on 75% of train. Meta head fitted on disjoint 25% of train; TF-IDF vocabulary fit on complete train only. No test prediction.","candidates":log,"base_train":len(a),"meta_train":len(b)},indent=2))
    print("BEST STACK",log[0],flush=True)

if __name__=="__main__":main()
