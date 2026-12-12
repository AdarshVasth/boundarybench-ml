import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from model import generate,fit,evaluate,rbf_matrix,decision_grid

@pytest.fixture(scope='module')
def experiment():
    train,y=generate();test,truth=generate(300,10029)
    return fit(train,y),train,y,test,truth


def test_kernel_hand_example():
    k=rbf_matrix([[0,0],[1,0]],gamma=2)
    np.testing.assert_allclose(k,[[1,np.exp(-2)],[np.exp(-2),1]])
    assert np.linalg.eigvalsh(k).min()>=0
    with pytest.raises(ValueError):rbf_matrix([[0]],gamma=0)


def test_train_only_transforms_and_models(monkeypatch):
    train,y=generate();test,truth=generate(300,10029)
    seen={'scaler':[],'map':[],'logistic':[],'svc':[]}
    originals=[StandardScaler.fit,RBFSampler.fit,LogisticRegression.fit,SVC.fit]
    def scaler(self,x,*args,**kw):seen['scaler'].append(x.copy());return originals[0](self,x,*args,**kw)
    def mapper(self,x,*args,**kw):seen['map'].append(x.copy());return originals[1](self,x,*args,**kw)
    def logistic(self,x,y,*args,**kw):seen['logistic'].append((x.copy(),y.copy()));return originals[2](self,x,y,*args,**kw)
    def svc(self,x,y,*args,**kw):seen['svc'].append((x.copy(),y.copy()));return originals[3](self,x,y,*args,**kw)
    monkeypatch.setattr(StandardScaler,'fit',scaler);monkeypatch.setattr(RBFSampler,'fit',mapper)
    monkeypatch.setattr(LogisticRegression,'fit',logistic);monkeypatch.setattr(SVC,'fit',svc)
    m=fit(train,y)
    np.testing.assert_array_equal(seen['scaler'][0],train.to_numpy())
    np.testing.assert_allclose(seen['map'][0],m.scaler.transform(train.to_numpy()))
    assert [x.shape for x,_ in seen['logistic']]==[(500,2),(500,128)]
    for _,target in seen['logistic']+seen['svc']:np.testing.assert_array_equal(target,y.to_numpy())
    assert set(train.index).isdisjoint(test.index)
    before={k:len(v) for k,v in seen.items()};evaluate(m,test,truth);decision_grid(m,'Fourier logistic')
    assert {k:len(v) for k,v in seen.items()}==before


def test_fourier_map_and_approximation_diagnostic(experiment):
    m,_,_,test,truth=experiment;z=m.scaler.transform(test.to_numpy())[:80]
    phi=m.mapper.transform(z)
    assert phi.shape==(80,128) and np.isfinite(phi).all()
    manual=np.sqrt(2/128)*np.cos(z@m.mapper.random_weights_+m.mapper.random_offset_)
    np.testing.assert_allclose(phi,manual)
    mask=~np.eye(80,dtype=bool)
    manual_error=np.abs((phi@phi.T)-rbf_matrix(z))[mask].mean()
    _,_,diagnostic=evaluate(m,test,truth)
    assert diagnostic['off_diagonal_kernel_mae']==pytest.approx(manual_error)
    # Approximation is deliberately not asserted to equal the exact kernel.
    assert 0<manual_error<.2


def test_actual_metrics_recomputed(experiment):
    m,_,_,test,truth=experiment;summary,audit,_=evaluate(m,test,truth)
    assert len(audit)==300
    for _,row in summary.iterrows():
        pred=audit[row.method].to_numpy();y=truth.to_numpy()
        tp=np.sum((y==1)&(pred==1));fp=np.sum((y==0)&(pred==1));fn=np.sum((y==1)&(pred==0))
        assert row.accuracy==np.mean(pred==y)
        assert row.errors==np.sum(pred!=y)
        assert row.balanced_accuracy==pytest.approx(np.mean([np.mean(pred[y==k]==k) for k in [0,1]]))
        assert row.f1_class_1==pytest.approx(2*tp/(2*tp+fp+fn))
    assert set(audit.label)=={0,1}


def test_reproducible_predictions_and_reindexing(experiment):
    m,train,y,test,truth=experiment
    a,b=generate();pd.testing.assert_frame_equal(a,train);pd.testing.assert_series_equal(b,y)
    other=fit(a,b)
    for method,pred in m.predict(test).items():
        np.testing.assert_array_equal(pred,other.predict(test)[method])
        np.testing.assert_array_equal(pred,m.predict(test.set_axis([f'new{i}' for i in range(300)]))[method])
    assert m.linear.n_iter_[0]<1000 and m.fourier.n_iter_[0]<1000 and m.kernel.fit_status_==0


def test_grid_shape_and_decisions(experiment):
    m,*_=experiment;grid=decision_grid(m,'RBF SVC')
    assert grid.shape==(1600,3) and set(grid.region)=={'0','1'}
    np.testing.assert_array_equal(grid.region.to_numpy(),m.predict(grid[['x','y']])['RBF SVC'].astype(str))
    with pytest.raises(ValueError):decision_grid(m,'missing')


@pytest.mark.parametrize('kind',['nan','columns','empty','range','alignment','oneclass'])
def test_invalid_input(kind):
    points,labels=generate(40)
    if kind=='nan':points.iloc[0,0]=np.nan
    if kind=='columns':points=points[['y','x']]
    if kind=='empty':points=points.iloc[:0]
    if kind=='range':points.iloc[0,0]=11
    if kind=='alignment':labels=labels.iloc[::-1]
    if kind=='oneclass':labels.iloc[:]=0
    with pytest.raises(ValueError):fit(points,labels)
