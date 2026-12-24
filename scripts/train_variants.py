"""Extra regularization and feature-mixing trials on validation only."""
import sys,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.linear_model import RidgeClassifier
from sklearn.naive_bayes import ComplementNB
from scripts.ml_common import load_clean,split
from scripts.train_stacked import optimize
from advanced_model import AdvancedSentiment,log_scores
import joblib
def main():
    out=ROOT/"variant_results";out.mkdir(exist_ok=True)
    data,_=load_clean(ROOT);t,v,te=split(data);y=t.sentiment.to_numpy();yv=v.sentiment.to_numpy()
    vect=joblib.load(ROOT/"advanced_results/vectorizer.joblib")
    X=vect.transform(t.content).tocsr();V=vect.transform(v.content).tocsr()
    variants=[
      ("SVM-C003",LinearSVC(C=.03,dual="auto",random_state=42),"svm"),
      ("SVM-C006",LinearSVC(C=.06,dual="auto",random_state=42),"svm"),
      ("SVM-C012",LinearSVC(C=.12,dual="auto",random_state=42),"svm"),
      ("SVM-W2",LinearSVC(C=.12,class_weight={"negative":1,"neutral":2,"positive":1},dual="auto",random_state=42),"svm"),
      ("Ridge3",RidgeClassifier(alpha=3,solver="lsqr"),"svm"),
      ("ComplementNB",ComplementNB(alpha=.1),"prob")
    ]
    log=[]
    for name,m,mode in variants:
      st=time.time();m.fit(X,y); s=log_scores(m,V,mode); best=optimize(s,yv)
      log.append({"name":name,"result":best})
      cand=AdvancedSentiment(vect,[(m,mode)],[1],[0,*best[3:]])
      joblib.dump(cand,out/(name+".joblib"),compress=3);np.save(out/(name+".npy"),s)
      print(name,best,round(time.time()-st,1),flush=True)
      (out/"progress.json").write_text(json.dumps(log,indent=2))
    print("DONE",flush=True)
if __name__=="__main__":main()
