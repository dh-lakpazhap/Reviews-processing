"""Freeze the highest-scoring validation-only candidate and record its hash.

No prediction on the test partition is made in this script.
"""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import logsumexp
import joblib
from scripts.ml_common import load_clean,split,metrics,sha256,overlap_counts,text_keys_sha256
from scripts.train_stacked import optimize
from advanced_model import BlendedSentiment

def main():
    data,dataset=load_clean(ROOT);tr,v,te=split(data);y=v.sentiment.to_numpy()
    ar=ROOT/"advanced_results";sr=ROOT/"stacked_results";vr=ROOT/"variant_results"
    a=json.loads((ar/"validation_results.json").read_text())
    s=json.loads((sr/"validation_results.json").read_text())
    g=json.loads((vr/"progress.json").read_text())
    models={}
    models["advanced"]=(ar/"selected_model.joblib",a["winner"]["result"])
    for row in s["candidates"]:
        models[row["name"]]=(sr/(row["name"]+".joblib"),row["result"])
    for row in g:
        models[row["name"]]=(vr/(row["name"]+".joblib"),row["result"])
    candidates=[{"name":k,"family":k,"validation_macro_f1":b[0],"validation_recall_negative":b[1],"validation_recall_neutral":b[2],"candidate_model_path":str(p.relative_to(ROOT))} for k,(p,b) in models.items()]
    top=sorted(models,key=lambda k:models[k][1][0],reverse=True)[:5]
    # Compare finalists across families, without reading any test predictions.
    scores={}
    for k in top:
        m=joblib.load(models[k][0]); raw=m.decision_function(v.content)
        scores[k]=raw-logsumexp(raw,axis=1,keepdims=True)
    from itertools import combinations
    for i,j in combinations(top,2):
        for wi in [.25,.5,.75]:
            best=optimize(wi*scores[i]+(1-wi)*scores[j],y)
            if best is not None:
                candidates.append({"name":f"blend:{i}:{j}:{wi}","family":"blend","models":[i,j],"weights":[wi,1-wi],"offsets":[0,*best[3:]],"validation_macro_f1":best[0],"validation_recall_negative":best[1],"validation_recall_neutral":best[2]})
    candidates.sort(key=lambda i:i["validation_macro_f1"],reverse=True)
    win=candidates[0]
    if win["family"]=="blend":
        m=BlendedSentiment([joblib.load(models[k][0]) for k in win["models"]],win["weights"],win["offsets"])
    else:m=joblib.load(ROOT/win["candidate_model_path"])
    validation=metrics(y,m.predict(v.content))
    assert abs(validation["macro_f1"]-win["validation_macro_f1"])<1e-8
    assert validation["recall_negative"]>=.85
    out=ROOT/"sentiment_model.joblib";joblib.dump(m,out,compress=3)
    evidence={"method":"Train-only model fitting (including inner train-only holdout for stacking); final selection on original validation only. Test not predicted or used to select parameters. Ratings used solely to construct labels and in ordinal training targets, never as inference inputs.","dataset_sha256":sha256(dataset),"model_sha256":sha256(out),"test_text_keys_sha256":text_keys_sha256(te.text_key),"split":{"train":len(tr),"validation":len(v),"test":len(te),"seed":42},"overlaps":overlap_counts(tr,v,te),"selection_rule":"max validation Macro-F1 with Recall negative >= 0.85","winner":win,"validation":validation,"finalists":candidates,"advanced_experiments":a["all_candidates"],"stacked_experiments":s,"regularization_experiments":g,"versions":{"python":sys.version,"sklearn":__import__("sklearn").__version__,"numpy":np.__version__,"pandas":__import__("pandas").__version__,"joblib":joblib.__version__}}
    dest=ROOT/"evidence/ml/advanced_validation.json";dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(evidence,indent=2))
    print("FROZEN",json.dumps(win),"validation",validation["macro_f1"],validation["recall_negative"],"sha256",sha256(out),flush=True)

if __name__=="__main__":main()
