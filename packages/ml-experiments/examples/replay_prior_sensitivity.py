"""Offline policy replay: fixed validation surfaces, no protected test scores."""
import json, math, random, time, warnings
from hashlib import sha256
from sklearn.datasets import load_wine, load_breast_cancer, make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from sklearn.exceptions import ConvergenceWarning
from fluxcommon_optimization import search_catalogue

GRID = tuple((c, m) for c in [.001,.01,.1,1.,10.,100.] for m in ['logistic','linear-svm'])
SEEDS=range(3)
BUDGET=4

def kernel(a,b):
    return math.exp(-.5*((math.log10(a[0])-math.log10(b[0]))**2+(a[1]!=b[1])))

def shared_offset(a,b):
    return .09 + .01*kernel(a,b)

def main():
    rows=[]; dataset_hashes={}; warning_counts={}
    for name, (x,y) in [('wine',load_wine(return_X_y=True)),('breast_cancer',load_breast_cancer(return_X_y=True)),('synthetic',make_classification(n_samples=600,n_features=20,n_informative=6,n_redundant=4,flip_y=.15,class_sep=.7,random_state=115))]:
        train, rem = train_test_split(list(range(len(y))), test_size=.4, random_state=42, stratify=y)
        val,test=train_test_split(rem,test_size=.5,random_state=42,stratify=y[rem])
        dataset_hashes[name]={'data_sha256':sha256(x.tobytes()+y.tobytes()).hexdigest(),'split_sha256':sha256(json.dumps([train,val,test]).encode()).hexdigest()}
        for seed in SEEDS:
            surface={}
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always',ConvergenceWarning)
                for c,m in GRID:
                    estimator=LogisticRegression(C=c,max_iter=2000,random_state=seed) if m=='logistic' else LinearSVC(C=c,random_state=seed,max_iter=2000)
                    model=make_pipeline(StandardScaler(),estimator)
                    model.fit(x[train],y[train]); surface[(c,m)]=float(f1_score(y[val],model.predict(x[val]),average='macro'))
            warning_counts[f'{name}:{seed}']=sum(issubclass(w.category,ConvergenceWarning) for w in caught)
            rng=random.Random(seed); initial=rng.randrange(len(GRID)); remaining=[k for i,k in enumerate(GRID) if i!=initial]; rng.shuffle(remaining)
            baseline=[GRID[initial],*remaining[:BUDGET-1]]
            for method,cov in [('random_grid',None),('unit_rbf',kernel),('shared_offset',shared_offset)]:
                t=time.perf_counter()
                if cov is None:
                    trials=[(k,surface[k]) for k in baseline]
                else:
                    trials=search_catalogue(GRID,surface.__getitem__,cov,evaluation_budget=BUDGET,initial_index=initial,timeout_seconds=10)['trials']
                assert len(trials)==len(set(k for k,_ in trials))==BUDGET
                rows.append({'dataset':name,'seed':seed,'method':method,'best':max(v for _,v in trials),'oracle_best':max(surface.values()),'trace':trials,'proposal_replay_seconds':time.perf_counter()-t})
    print(json.dumps({'datasets':dataset_hashes,'warnings':warning_counts,'rows':rows},indent=2,allow_nan=False))
if __name__=='__main__':main()
