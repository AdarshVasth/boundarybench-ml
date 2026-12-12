"""Nonlinear feature learning comparison with a fixed random Fourier map."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

COLUMNS=['x','y']


def values(frame):
    if not isinstance(frame,pd.DataFrame) or list(frame.columns)!=COLUMNS:
        raise ValueError('Expected x and y columns in that order')
    a=frame.to_numpy(dtype=float)
    if not 1<=len(a)<=5000 or not np.isfinite(a).all() or (np.abs(a)>10).any():
        raise ValueError('Use 1–5000 finite points with coordinates in [-10,10]')
    return a


def generate(n=500,seed=29):
    if not isinstance(n,int) or not 20<=n<=2000:raise ValueError('Use 20–2000 points')
    rng=np.random.default_rng(seed)
    labels=np.arange(n)%2;angle=rng.uniform(0,np.pi,n)
    x=np.where(labels==0,np.cos(angle),1-np.cos(angle))
    y=np.where(labels==0,np.sin(angle),.5-np.sin(angle))
    xy=np.column_stack([x,y])+rng.normal(0,.16,(n,2))
    order=rng.permutation(n);ids=[f's{seed}_{i}' for i in order]
    points=pd.DataFrame(xy[order],columns=COLUMNS,index=ids)
    return points,pd.Series(labels[order],index=ids,name='label')


def rbf_matrix(a,gamma=1.):
    a=np.asarray(a,dtype=float)
    if a.ndim!=2 or not len(a) or not np.isfinite(a).all() or gamma<=0:
        raise ValueError('Use a nonempty finite feature matrix and positive gamma')
    return np.exp(-gamma*((a[:,None,:]-a[None,:,:])**2).sum(axis=2))


@dataclass
class BoundaryBench:
    scaler: StandardScaler
    mapper: RBFSampler
    linear: LogisticRegression
    fourier: LogisticRegression
    kernel: SVC

    def predict(self,points):
        z=self.scaler.transform(values(points));features=self.mapper.transform(z)
        return {'Linear logistic':self.linear.predict(z),
                'Fourier logistic':self.fourier.predict(features),
                'RBF SVC':self.kernel.predict(z)}


def fit(points,labels):
    x=values(points)
    if not isinstance(labels,pd.Series) or not labels.index.equals(points.index) or set(labels.unique())!={0,1} or len(points)<20:
        raise ValueError('Supply at least 20 aligned points with both binary labels')
    scaler=StandardScaler().fit(x);z=scaler.transform(x)
    mapper=RBFSampler(gamma=1.,n_components=128,random_state=29).fit(z)
    linear=LogisticRegression(alpha=1.,max_iter=1000,solver='lbfgs').fit(z,labels.to_numpy())
    fourier=LogisticRegression(alpha=1.,max_iter=1000,solver='lbfgs').fit(mapper.transform(z),labels.to_numpy())
    kernel=SVC(C=1.,gamma=1.,kernel='rbf').fit(z,labels.to_numpy())
    return BoundaryBench(scaler,mapper,linear,fourier,kernel)


def evaluate(model,points,labels):
    values(points)
    if not isinstance(labels,pd.Series) or not labels.index.equals(points.index) or not labels.isin([0,1]).all():
        raise ValueError('Align binary test labels with points')
    predictions=model.predict(points);rows=[];audit=points.join(labels)
    for name,prediction in predictions.items():
        rows.append({'method':name,'accuracy':float(accuracy_score(labels,prediction)),
                     'balanced_accuracy':float(balanced_accuracy_score(labels,prediction)),
                     'f1_class_1':float(f1_score(labels,prediction,zero_division=0)),
                     'errors':int(np.sum(prediction!=labels.to_numpy()))})
        audit[name]=prediction
    # Fixed-size kernel diagnostic on test features; no fitting or parameter selection.
    z=model.scaler.transform(values(points))[:80];phi=model.mapper.transform(z)
    exact=rbf_matrix(z);approx=phi@phi.T;mask=~np.eye(len(z),dtype=bool)
    diagnostic={'kernel_probe_points':len(z),'off_diagonal_kernel_mae':float(np.mean(np.abs(exact[mask]-approx[mask])))}
    return pd.DataFrame(rows),audit,diagnostic


def decision_grid(model,method):
    x,y=np.meshgrid(np.linspace(-1.7,2.7,40),np.linspace(-1.2,1.7,40))
    grid=pd.DataFrame({'x':x.ravel(),'y':y.ravel()})
    if method not in ['Linear logistic','Fourier logistic','RBF SVC']:raise ValueError('Unknown model')
    grid['region']=model.predict(grid)[method].astype(str)
    return grid
