"""One fixed evaluation of the validation-selected model on the reused test."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import joblib
from scripts.ml_common import load_clean,split,metrics,sha256,text_keys_sha256
def main():
    e=ROOT/"evidence/ml/advanced_validation.json";config=json.loads(e.read_text())
    p=ROOT/"sentiment_model.joblib"
    assert sha256(p)==config["model_sha256"],"Frozen hash mismatch"
    data,dataset=load_clean(ROOT);tr,v,te=split(data)
    assert sha256(dataset)==config["dataset_sha256"]
    assert text_keys_sha256(te.text_key)==config["test_text_keys_sha256"]
    m=joblib.load(p);pred=m.predict(te.content);report=metrics(te.sentiment,pred)
    conf=report["confusion_matrix"]
    evidence={"method":"One evaluation of the frozen validation-selected model; repeated historical test is not a new independent holdout.","selection_evidence":str(e.relative_to(ROOT)),"model_sha256":sha256(p),"dataset_sha256":sha256(dataset),"test_text_keys_sha256":text_keys_sha256(te.text_key),"test_size":len(te),"winner":config["winner"],"test":report,"TP_negative":conf[0][0],"FN_negative":sum(conf[0][1:]),"acceptance":{"macro_f1_at_least_0.80":report["macro_f1"]>=.8,"recall_negative_at_least_0.85":report["recall_negative"]>=.85},"limitations":"Historical test has already been used for earlier models, and its split is reconstructed. No new independently labeled holdout or proof of quality on English-only real-world reviews."}
    (ROOT/"evidence/ml/advanced_test.json").write_text(json.dumps(evidence,indent=2));print(json.dumps(evidence,indent=2))
if __name__=="__main__":main()
