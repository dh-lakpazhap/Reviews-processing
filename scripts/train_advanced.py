"""Compare stronger CPU classifiers on validation only, then freeze one model."""
import sys, os, time, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report,confusion_matrix
from scripts.ml_common import load_clean,split,overlap_counts,metrics,sha256,text_keys_sha256
from advanced_model import CLASSES, NBSVM, AdvancedSentiment,log_scores
from itertools import combinations
def main():
    out=ROOT/"advanced_results";out.mkdir(exist_ok=True)
    data,path=load_clean(ROOT);t,v,te=split(data)
    y=t.sentiment.to_numpy(); yv=v.sentiment.to_numpy(); yi=np.searchsorted(CLASSES,yv)
    print("SPLIT",len(t),len(v),len(te),overlap_counts(t,v,te),flush=True)
    vect=FeatureUnion([
        ("word",TfidfVectorizer(ngram_range=(1,3),max_features=100000,min_df=2,sublinear_tf=True,dtype=np.float32,token_pattern=r"(?u)\b\w+\b")),
        ("char",TfidfVectorizer(analyzer="char_wb",ngram_range=(2,5),max_features=150000,min_df=2,sublinear_tf=True,dtype=np.float32)),
    ])
    st=time.time(); X=vect.fit_transform(t.content).tocsr(); V=vect.transform(v.content).tocsr()
    print("X",X.shape,X.nnz,"sec",time.time()-st,flush=True)
    joblib.dump(vect,out/"vectorizer.joblib",compress=2)
    models=[
        ("LR-C4",LogisticRegression(C=4,max_iter=300,solver="lbfgs",random_state=42),"prob",y),
        ("LR-C12",LogisticRegression(C=12,max_iter=300,solver="lbfgs",random_state=42),"prob",y),
        ("LR-W3",LogisticRegression(C=4,max_iter=300,solver="lbfgs",class_weight={"negative":1,"neutral":3,"positive":1},random_state=42),"prob",y),
        ("SVM-C025",LinearSVC(C=.25,dual="auto",random_state=42),"svm",y),
        ("SVM-C1",LinearSVC(C=1,dual="auto",random_state=42),"svm",y),
        ("NB-SVM",NBSVM(C=8,alpha=.5),"svm",y),
        ("Ordinal5",LogisticRegression(C=4,max_iter=350,solver="lbfgs",random_state=42),"ordinal",t.score.to_numpy()),
    ]
    scores={};config={};summary=[]
    support=np.bincount(yi,minlength=3)
    # Search class-specific additive offsets on validation only. Keep the negative recall floor.
    def opt(s):
        def calc(a,b):
            pred=(s+np.array([0,a,b])).argmax(axis=1)
            cm=np.bincount(3*yi+pred,minlength=9).reshape(3,3)
            f1=2*cm.diagonal()/(support+cm.sum(axis=0))
            return float(f1.mean()),float(cm[0,0]/support[0]),float(cm[1,1]/support[1])
        best=None
        def sweep(aa,bb):
            nonlocal best
            for a in aa:
                for b in bb:
                    f,r,n=calc(a,b)
                    if r>=.85 and (best is None or f>best[0]):
                        best=(f,r,n,float(a),float(b))
        sweep(np.arange(-1,4.01,.15),np.arange(-.8,1.31,.15))
        if best:
            a,b=best[3:];sweep(np.arange(a-.15,a+.151,.025),np.arange(b-.15,b+.151,.025))
        return best
    for name,m,mode,labels in models:
        st=time.time();m.fit(X,labels);s=log_scores(m,V,mode);scores[name]=s
        np.save(out/(name+".npy"),s)
        joblib.dump(m,out/(name+".joblib"),compress=2)
        config[name]=mode
        best=opt(s); summary.append({"models":[name],"weights":[1.0],"result":best})
        print(name,best,"seconds",round(time.time()-st,1),flush=True)
        (out/"progress.json").write_text(json.dumps(summary,indent=2))
    names=list(scores)
    # For similar classifier families, compare equal and non-equal blends of log scores.
    for a,b in combinations(names,2):
        for wa in [.25,.5,.75]:
            # coarse-then-fine offset optimization over ensemble scores
            best=opt(wa*scores[a]+(1-wa)*scores[b]);summary.append({"models":[a,b],"weights":[wa,1-wa],"result":best})
    for subset in [names,["LR-C4","SVM-C1","NB-SVM","Ordinal5"],["LR-C12","NB-SVM","Ordinal5"]]:
        w=1/len(subset);best=opt(sum(w*scores[a] for a in subset));summary.append({"models":subset,"weights":[w]*len(subset),"result":best})
    summary.sort(key=lambda i:i["result"][0] if i["result"] else -1,reverse=True)
    win=summary[0];print("WINNER",win,flush=True)
    final=AdvancedSentiment(vect,[(joblib.load(out/(n+".joblib")),config[n]) for n in win["models"]],win["weights"],[0,*win["result"][3:]])
    pred=final.predict(v.content); vm=metrics(yv,pred)
    joblib.dump(final,out/"selected_model.joblib",compress=3)
    report={"method":"Train-only fit; selection and offsets on validation only. No test prediction in this script.", "dataset_sha256":sha256(path),"split":[len(t),len(v),len(te)],"validation":vm,"winner":win,"all_candidates":summary,"sklearn":__import__("sklearn").__version__}
    (out/"validation_results.json").write_text(json.dumps(report,indent=2))
    print("VALIDATION",vm["macro_f1"],vm["recall_negative"],vm["recall_neutral"],flush=True)
if __name__=="__main__":main()
