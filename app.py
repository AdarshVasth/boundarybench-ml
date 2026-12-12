import pandas as pd
import streamlit as st
from model import generate,fit,evaluate,decision_grid

st.set_page_config(page_title='BoundaryBench ML',layout='wide')
st.title('BoundaryBench ML')
st.write('Explore linear, random Fourier feature and RBF-kernel decision boundaries on two noisy fictional arcs.')
st.caption('Real classifiers trained locally on original generated points. No physical sensor meaning, paid inference or downloaded weights.')

@st.cache_resource
def experiment():
    train,y=generate();test,truth=generate(300,10029);model=fit(train,y)
    return model,test,truth,evaluate(model,test,truth)

model,test,truth,(summary,audit,diagnostic)=experiment()
method=st.selectbox('Boundary to inspect',['Linear logistic','Fourier logistic','RBF SVC'],index=1)
c1,c2=st.columns(2)
x=c1.slider('Query x',-1.7,2.7,.5,.05);y=c2.slider('Query y',-1.2,1.7,.25,.05)
query=pd.DataFrame({'x':[x],'y':[y]})
pred=model.predict(query)
st.dataframe(pd.DataFrame({'model':list(pred),'predicted_class':[int(v[0]) for v in pred.values()]}))
left,right=st.columns(2)
with left:
    st.subheader('Predicted regions and query')
    grid=decision_grid(model,method);grid['region']='Class '+grid.region
    plot=pd.concat([grid,pd.DataFrame({'x':[x],'y':[y],'region':['Query']})],ignore_index=True)
    st.scatter_chart(plot,x='x',y='y',color='region')
with right:
    st.subheader('Held-out points: true class')
    observed=test.assign(label=truth.astype(str));st.scatter_chart(observed,x='x',y='y',color='label')
st.caption('The region plot samples a 40×40 mesh, not a continuous contour. Query predictions are class decisions, not calibrated probabilities. Empty regions outside the arcs are extrapolation.')
with st.expander('Separate test evaluation and kernel diagnostic',expanded=True):
    st.dataframe(summary);st.json(diagnostic)
    st.download_button('Download test audit',audit.to_csv(index_label='point_id'),'boundarybench_audit.csv','text/csv')
    st.write('500 training points, seed 29; 300 independent test points, seed 10029. Fixed gamma 1 and 128 random Fourier features; no test tuning. Logistic models share alpha 1; SVC uses a different loss and regularization convention.')
st.warning('This is an educational geometric benchmark. The arcs deliberately favor nonlinear methods. It is not evidence about real tasks or that Fourier features are faster, smaller or universally more accurate.')
