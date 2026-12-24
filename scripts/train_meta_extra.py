"""Nonlinear second-stage experiments using exactly the existing inner train split."""
import sys,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.neural_network import MLPClassifier
from scripts.ml_common import load_clean,split
from scripts.train_stacked import optimize
from advanced_model import StackedSentiment
def main():
    out=ROOT/"stacked_results";data,_=load_clean(ROOT);t,v,te=split(data);y=t.sentiment.to_numpy();yv=v.sentiment.to_numpy()
    a,b=train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=117)
    stack=joblib.load(out/"meta-LR.joblib");vec=stack.vectorizer
    F=stack.meta_features(vec.transform(t.content.iloc[b]).tocsr(),t.content.iloc[b].tolist())
    G=stack.meta_features(vec.transform(v.content).tocsr(),v.content.tolist())
    log=json.loads((out/"validation_results.json").read_text())
    for name,head in [
       ("meta-scaled-LR",make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000,random_state=42))),
       ("meta-polynomial",make_pipeline(StandardScaler(),PolynomialFeatures(2,include_bias=False),StandardScaler(),LogisticRegression(C=.1,max_iter=1000,random_state=42))),
       ("meta-MLP",make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(48,16),alpha=.03,max_iter=100,early_stopping=False,random_state=42)))
    ]:
       st=time.time();head.fit(F,y[b]);s=np.log(np.maximum(head.predict_proba(G),1e-12));best=optimize(s,yv)
       log["candidates"].append({"name":name,"result":best})
       cand=StackedSentiment(vec,stack.models,stack.word_dim,head,[0,*best[3:]])
       joblib.dump(cand,out/(name+".joblib"),compress=3);np.save(out/(name+".npy"),s)
       print(name,best,round(time.time()-st,1),flush=True)
    log["candidates"].sort(key=lambda i:i["result"][0],reverse=True)
    (out/"validation_results.json").write_text(json.dumps(log,indent=2))
if __name__=="__main__":main()
