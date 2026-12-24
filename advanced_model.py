"""Reproducible CPU sentiment classifier; only review text is used at inference."""
import numpy as np
from scipy.special import logsumexp

CLASSES=np.array(["negative","neutral","positive"])
def log_scores(model, X, mode):
    if mode=="ordinal":
        p=model.predict_proba(X)
        raw=np.column_stack([p[:,0]+p[:,1],p[:,2],p[:,3]+p[:,4]])
        return np.log(np.maximum(raw,1e-12))
    if mode=="prob":
        return np.log(np.maximum(model.predict_proba(X),1e-12))
    raw=model.decision_function(X)
    # SVM scores converted to a common three-class log-softmax scale.
    return raw-logsumexp(raw,axis=1,keepdims=True)
class NBSVM:
    def __init__(self,C=4.0,alpha=1.0,weight=1.0):
        self.C=C; self.alpha=alpha; self.weight=weight
    def fit(self,X,y):
        from sklearn.linear_model import LogisticRegression
        self.ratios=[];self.models=[]
        for i,k in enumerate(CLASSES):
            pos=(y==k);neg=~pos
            p=np.asarray(X[pos].sum(axis=0)).ravel()+self.alpha
            q=np.asarray(X[neg].sum(axis=0)).ravel()+self.alpha
            r=np.log((p/p.sum())/(q/q.sum())).astype(np.float32)
            weights={0:1,1:self.weight if k=="neutral" else 1}
            model=LogisticRegression(C=self.C,solver="liblinear",max_iter=200,class_weight=weights,random_state=42)
            model.fit(X.multiply(r).tocsr(),pos.astype(int))
            self.ratios.append(r); self.models.append(model)
        return self
    def decision_function(self,X):
        return np.column_stack([m.decision_function(X.multiply(r).tocsr()) for r,m in zip(self.ratios,self.models)])

class AdvancedSentiment:
    def __init__(self, vectorizer, models, weights, offsets):
        self.vectorizer=vectorizer
        self.models=models
        self.weights=np.asarray(weights)
        self.offsets=np.asarray(offsets)
        self.classes_=CLASSES
    def decision_function(self,texts):
        X=self.vectorizer.transform(texts)
        return sum(w*log_scores(m,X,mode) for (m,mode),w in zip(self.models,self.weights))+self.offsets
    def predict(self,texts):
        return self.classes_[self.decision_function(texts).argmax(axis=1)]
    def predict_proba(self,texts):
        # Scores are tuned for classification, not calibrated confidence.
        s=self.decision_function(texts)
        return np.exp(s-logsumexp(s,axis=1,keepdims=True))

def style_features(texts):
    """Text-only length, tokenization and punctuation; no rating or user metadata."""
    import re
    rows=[]
    for text in texts:
        words=re.findall(r"\w+",text.lower())
        n=len(text); nw=len(words)
        counts=[text.count(k) for k in ("!","?",".",",","\n",":","(",")","*")]
        rows.append([np.log1p(n),np.log1p(nw),len(set(words))/max(nw,1),
                     sum(map(len,words))/max(nw,1),
                     sum(c.isupper() for c in text)/max(n,1),
                     sum(c.isdigit() for c in text)/max(n,1),
                     sum(ord(c)>127 for c in text)/max(n,1),
                     sum(c.isspace() for c in text)/max(n,1),
                     max((len(w) for w in words),default=0),
                     len(re.findall(r"(.)\1{2,}",text.lower())),
                     *[np.log1p(c) for c in counts]])
    return np.asarray(rows,dtype=np.float32)

class StackedSentiment:
    def __init__(self, vectorizer, models, word_dim, head, offsets):
        self.vectorizer=vectorizer;self.models=models;self.word_dim=word_dim
        self.head=head;self.offsets=np.asarray(offsets);self.classes_=CLASSES
    def meta_features(self,X,texts):
        w=self.word_dim
        return np.column_stack([log_scores(m, X[:, :w] if part=="word" else X[:,w:] if part=="char" else X, mode) for m,part,mode in self.models]+[style_features(texts)])
    def decision_function(self,texts):
        texts=list(texts); X=self.vectorizer.transform(texts).tocsr()
        f=self.meta_features(X,texts)
        return np.log(np.maximum(self.head.predict_proba(f),1e-12))+self.offsets
    def predict(self,texts):
        return self.classes_[self.decision_function(texts).argmax(axis=1)]
    def predict_proba(self,texts):
        s=self.decision_function(texts);return np.exp(s-logsumexp(s,axis=1,keepdims=True))

class BlendedSentiment:
    def __init__(self,models,weights,offsets):
        self.models=models; self.weights=weights; self.offsets=np.asarray(offsets);self.classes_=CLASSES
    def decision_function(self,texts):
        texts=list(texts)
        scores=[m.decision_function(texts) for m in self.models]
        return sum(w*(s-logsumexp(s,axis=1,keepdims=True)) for s,w in zip(scores,self.weights))+self.offsets
    def predict(self,texts):
        return self.classes_[self.decision_function(texts).argmax(axis=1)]
